"""Pinned release text reference, independent of the native forward pass.

Run offline in a fresh process. Supply a new private output directory.
Only selected expert matrices are materialized. Routing, attention,
normalization, residuals and the expert forward pass belong to Transformers.
"""
import argparse
from contextlib import ExitStack
from functools import lru_cache
import hashlib
import inspect
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors import safe_open
import torch
from transformers.cache_utils import DynamicCache
from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave
from transformers.models.inkling2_loop import modeling_inkling2_loop as hf

from bench.oracle import ORDER
from bench.sequences import cases
from trepannink.loop import _IMPLEMENTATION, _SHARD, _verify_checkpoint, _digest
from trepannink.serve import RELEASE


class Sparse(hf.Inkling2LoopExperts):
    """Keep the pinned eager forward. Defer its two large parameters."""

    def __init__(self, config):
        torch.nn.Module.__init__(self)
        self.config = config
        self.gate_up_proj = torch.empty(0)
        self.down_proj = torch.empty(0)
        self.num_experts = config.n_routed_experts
        self.act_fn = hf.Inkling2LoopSoftcappedSwiGLU(config)
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size


class Matrix:
    def __init__(self, layer, name, source, keys):
        self.prefix = f"model.llm.layers.{layer}.mlp.experts.{name}_weight"
        self.up = name == "w13"
        self.source = source
        self.keys = keys

    def __getitem__(self, index):
        return self.materialize(int(index))

    @lru_cache(maxsize=448)
    def materialize(self, index):
        names = ["", "_scale", "_amax", "_outer_scale_denominator"]
        pieces = {}
        for suffix in names:
            key = self.prefix + suffix
            if key in self.keys:
                tensor = self.source.get_slice(key)
                x = tensor[:] if suffix == names[-1] else tensor[index:index+1]
                pieces[suffix] = x.cuda()
        w = Inkling2LoopDequantizeExperts().convert(pieces, names, ["w"])
        if self.up:
            w = Interleave(dim=1).convert(w, ["w"], ["w"])
        return w["w"][0]


def load(root, source):
    names = set(source.keys())
    state = {k: source.get_tensor(k) for k in names if ".mlp.experts." not in k}
    cfg = hf.Inkling2LoopConfig.from_pretrained(root, local_files_only=True)
    with patch.object(hf, "Inkling2LoopExperts", Sparse):
        model, info = hf.Inkling2LoopForConditionalGeneration.from_pretrained(
            None, config=cfg, state_dict=state, local_files_only=True,
            dtype=torch.bfloat16, device_map={"": "cuda:0"}, output_loading_info=True,
            attn_implementation="eager", experts_implementation="eager")
    if any(info.values()):
        raise RuntimeError(f"incomplete model load {info}")
    for i, layer in enumerate(model.eval().model.language_model.layers):
        e = layer.mlp.experts
        e.gate_up_proj = Matrix(i, "w13", source, names)
        e.down_proj = Matrix(i, "w2", source, names)
    return model


def capture(model, ids, incremental):
    net = model.model.language_model
    cache = DynamicCache(config=net.config) if incremental else None
    index = {m: i for i, m in enumerate(net.layers)}

    def record(x):
        vectors.append(x[0].detach().clone().bfloat16())

    def attention(m, args, kwargs, result):
        q = kwargs["hidden_states"]
        for x in (q, kwargs.get("key_hidden_states", q), kwargs.get("value_hidden_states", q), result[0]):
            record(x)

    def mlp(m, args, result):
        record(args[0])
        record(result)

    def gate(m, args, result):
        logits, weights, chosen = result
        keys, order = chosen.sort(dim=-1)
        selected.append(keys)
        mixing.append(weights.gather(1, order))
        corrected.append(m.score_fn(logits) + m.e_score_correction_bias)

    def block(m, args, result):
        seen.append(index[m])
        record(result)

    chunks = []
    with ExitStack() as hooks:
        hooks.callback(net.layers[0].register_forward_pre_hook(lambda m, a: record(a[0])).remove)
        for layer in net.layers:
            hooks.callback(layer.self_attn.register_forward_hook(attention, with_kwargs=True).remove)
            hooks.callback(layer.mlp.gate.register_forward_hook(gate).remove)
            hooks.callback(layer.mlp.register_forward_hook(mlp).remove)
            hooks.callback(layer.register_forward_hook(block).remove)
        for tokens in ([[i] for i in ids] if incremental else [ids]):
            vectors, seen, selected, mixing, corrected = [], [], [], [], []
            h = net(input_ids=torch.tensor([tokens], device="cuda"), cache=cache,
                    use_cache=cache is not None).last_hidden_state
            record(h)
            if seen != ORDER or len(vectors) != 338 or len(selected) != 48:
                raise RuntimeError("unexpected traversal")
            logits = torch.mm(h[0], model.lm_head.weight.t(), out_dtype=torch.float32)
            chunks.append(dict(states=torch.stack(vectors, 1).view(torch.uint16).cpu().numpy(),
                               scores=model.logit_softcap(logits).cpu().numpy(),
                               ids=torch.stack(selected, 1).int().cpu().numpy(),
                               weights=torch.stack(mixing, 1).float().cpu().numpy(),
                               corrected=torch.stack(corrected, 1).float().cpu().numpy()))
    return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if _digest(args.model/"config.json") != RELEASE or _digest(Path(inspect.getfile(hf))) != _IMPLEMENTATION:
        raise ValueError("expected pinned release and Transformers implementation")
    _verify_checkpoint(args.model)
    args.out.mkdir(mode=0o700)
    with safe_open(args.model/_SHARD, framework="pt", device="cpu") as source:
        model = load(args.model, source)
        for name, (prompt, answer) in cases(args.model).items():
            tokens = prompt + answer[:-1]
            for mode in ("cached", "bulk"):
                rows = capture(model, tokens, mode == "cached")
                path = args.out / f"{name}-{mode}.npz"
                with path.open("xb") as file:
                    np.savez(file, tokens=np.asarray(tokens, dtype="<i4"), **rows)
                winners = rows["scores"].argmax(1)[len(prompt)-1:]
                exact = int(np.sum(winners == answer)) if answer else None
                print(name, mode, len(tokens), "target matches", exact, "of", len(answer),
                      hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
    Matrix.materialize.cache_clear()


if __name__ == "__main__":
    main()
