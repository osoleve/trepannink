"""Instrument one unpadded Inkling-2-Mini sequence.

Use a dedicated model instance. Hooks and pass count are scoped to a call,
but the underlying module must not be shared with concurrent forwards.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Sequence

if TYPE_CHECKING:
    from torch import Tensor
    from transformers.cache_utils import DynamicCache


NATIVE_DEPTH = 3
_IMPLEMENTATION = "1c8e65b45a11c13ecad86c088105acd5e4567123ef6599844a95912d242e9f28"
_TOKENIZER = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"
_SHARD = "model-00001-of-00001.safetensors"
# Pin each config to its corresponding single-shard checkpoint.
_WEIGHTS_BY_CONFIG = {
    # TML-d24 research
    "9c58290648b81bab547e1c34274a73d265214e0d2a3c997e888d8727be819219":
        "18756e5a54028d10b9785ddc32ab3fd53ea6cd716509cc3e5757ea22c4e14cbf",
    # Inkling-2-Mini release
    "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2":
        "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1",
}


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify_checkpoint(root: Path) -> None:
    expected = _WEIGHTS_BY_CONFIG.get(_digest(root / "config.json"))
    if not expected or _digest(root / "tokenizer.json") != _TOKENIZER:
        raise ValueError("Unrecognized Inkling config or tokenizer")
    # Ensure the file Transformers will actually open is the one we hash.
    shard = root / _SHARD
    single = root / "model.safetensors"
    index = root / "model.safetensors.index.json"
    if (root / "adapter_config.json").exists():
        raise ValueError("Checkpoint must not include a PEFT adapter")
    if single.exists():
        if not single.samefile(shard):
            raise ValueError("Unverified model.safetensors would take precedence")
    elif set(json.loads(index.read_bytes())["weight_map"].values()) != {_SHARD}:
        raise ValueError("Unexpected safetensors shard mapping")
    if _digest(shard) != expected:
        raise ValueError("Wrong weights for this Inkling config")


def load_model(path: str | Path, *, attention: str = "eager", experts: str = "eager"):
    """Load a verified local BF16 checkpoint on the visible GB10."""
    root = Path(path).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Expected a local checkpoint directory")
    if attention != "eager" or experts not in ("eager", "grouped_mm", "batched_mm"):
        raise ValueError("Expected a built-in Inkling backend")

    import torch
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopForConditionalGeneration as Model,
    )

    if _digest(Path(inspect.getfile(Model))) != _IMPLEMENTATION:
        raise RuntimeError("Unexpected Inkling implementation")
    if torch.cuda.device_count() != 1 or "GB10" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected one visible GB10")
    _verify_checkpoint(root)
    model, info = Model.from_pretrained(
        str(root), local_files_only=True, use_safetensors=True,
        dtype=torch.bfloat16, device_map={"": "cuda:0"}, output_loading_info=True,
        attn_implementation=attention, experts_implementation=experts,
    )
    if any(info.values()):
        raise RuntimeError(f"Incomplete model load: {[k for k, v in info.items() if v]}")
    net = model.eval().model.language_model
    cfg = net.config
    if (cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.loop_num_passes,
            cfg.hidden_size, len(net.layers)) != (6, 18, NATIVE_DEPTH, 2304, 24):
        raise RuntimeError("Unexpected Inkling architecture")
    if (cfg._attn_implementation, cfg._experts_implementation) != (attention, experts):
        raise RuntimeError("Unexpected attention or expert backend")
    if any(weight.dtype != torch.bfloat16 for layer in net.layers
           for weight in (layer.mlp.experts.gate_up_proj, layer.mlp.experts.down_proj)):
        raise RuntimeError("Expected BF16 experts")
    return model


@dataclass(frozen=True)
class Trace:
    """Selected rows in caller order. All four tensors remain on the model device."""

    stage_input: Tensor  # [positions, hidden] before layer 6, shared across passes
    passes: Tensor       # [depth, positions, hidden] after layer 17 and any edits
    final: Tensor        # [positions, hidden] after final_input and norm
    logits: Tensor       # [positions, unpadded_vocab_size] softcapped FP32
    greedy: Tensor | None = None


def forward(
    model,
    tokens: Tensor,
    *,
    depth: int = NATIVE_DEPTH,
    positions: Sequence[int] | None = None,
    intervene: Callable[[int, Tensor], Tensor | None] | None = None,
    cache: DynamicCache | None = None,
    head=None,
) -> Trace:
    """Capture a [S] or [1,S] long tensor. Positions default to the last token.

    Depths other than three are experimental. The callback receives a one-based
    pass number and a private copy of the selected rows. Return replacement
    rows with matching shape, device and dtype, or None to leave the pass alone.
    Edits feed the next pass's messages or, on the last pass, the post-loop stack.

    For native cached decoding, pass DynamicCache(config=model.model.language_model.config)
    to the prefill, then reuse it with just the new tokens. Positions index the
    current chunk. The cache updates in place. Discard it if a forward fails.
    """
    import torch

    if type(depth) is not int or depth < 1:
        raise ValueError("Expected a positive integer depth")
    if cache is not None and depth != NATIVE_DEPTH:
        raise ValueError("A cache requires native depth")
    if tokens.ndim == 1:
        tokens = tokens.unsqueeze(0)
    if tokens.ndim != 2 or tokens.shape[0] != 1 or not tokens.shape[1] or tokens.dtype != torch.long:
        raise ValueError("Expected a single nonempty sequence of torch.long token IDs")
    size = tokens.shape[1]
    rows = (size - 1,) if positions is None else tuple(positions)
    if not rows or any(type(p) is not int or not 0 <= p < size for p in rows):
        raise ValueError("Expected at least one valid zero-based position")
    if len(set(rows)) != len(rows):
        raise ValueError("Duplicate positions")

    net = model.model.language_model
    start = None
    passes = []

    def stage_input(_module, args):
        nonlocal start
        if start is None:
            start = args[0][0].index_select(0, indices)

    def pass_end(_module, _args, output):
        selected = output[0].index_select(0, indices)
        replacement = None if intervene is None else intervene(len(passes) + 1, selected.clone())
        if replacement is None:
            passes.append(selected)
            return None
        if (not isinstance(replacement, torch.Tensor) or replacement.shape != selected.shape
                or replacement.dtype != selected.dtype or replacement.device != selected.device):
            raise ValueError("Replacement must match the selected rows' shape, dtype and device")
        edited = output.index_copy(1, indices, replacement.unsqueeze(0))
        passes.append(edited[0].index_select(0, indices))
        return edited

    with torch.inference_mode():
        indices = torch.tensor(rows, dtype=torch.long, device=tokens.device)
        with ExitStack() as cleanup:
            cleanup.callback(setattr, net.config, "loop_num_passes", net.config.loop_num_passes)
            net.config.loop_num_passes = depth
            cleanup.callback(net.layers[6].register_forward_pre_hook(stage_input).remove)
            cleanup.callback(net.layers[17].register_forward_hook(pass_end).remove)
            if cache is None:
                hidden = net(input_ids=tokens, use_cache=False).last_hidden_state
            else:
                hidden = net(input_ids=tokens, use_cache=True, cache=cache).last_hidden_state
        if start is None or len(passes) != depth:
            raise RuntimeError("Incomplete recurrent stack trace")
        final = hidden[0].index_select(0, indices)
        if head is not None:
            logits, greedy = head(final, model.lm_head.weight)
            return Trace(start, torch.stack(passes), final, logits, greedy)
        logits = model.logit_softcap(model.lm_head(final).float())
        return Trace(start, torch.stack(passes), final, logits)
