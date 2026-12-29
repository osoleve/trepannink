"""Check the native head on local weights and synthetic final states in isolation."""
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from native.head import Head
from native.transport import Ring
from trepannink.engine import VOCAB, WIDTH, capture
from trepannink.loop import Trace, _verify_checkpoint


@torch.inference_mode()
def main():
    root = Path("/model")
    _verify_checkpoint(root)
    with safe_open(root / "model-00001-of-00001.safetensors", framework="pt") as f:
        w = f.get_slice("model.llm.unembed.weight")[:VOCAB].cuda()
    if w.shape != (VOCAB, WIDTH) or w.dtype != torch.bfloat16:
        raise ValueError("unexpected projection layout")
    op = Head()
    ring = Ring(2)
    torch.manual_seed(77)
    examples = []
    try:
        for step in range(16):
            # These are independent unit-RMS test vectors, not model activations.
            x = torch.randn((1, WIDTH), device="cuda")
            x = (x / x.square().mean().sqrt()).bfloat16()
            passes = torch.stack((x, -x, x))
            y = torch.nn.functional.linear(x, w).float()
            baseline = torch.tanh(y / 30.) * 30.
            ref = baseline[0].cpu().numpy()
            logits, token = op(x, w)
            chosen, raw = capture(ring, Trace(x, passes, x, logits, token), token, 1, step)
            if raw != passes.view(torch.int16).cpu().numpy().tobytes() + logits.cpu().numpy().tobytes():
                raise RuntimeError("readback differs")
            scores = np.frombuffer(raw, "<f4", count=VOCAB, offset=3*WIDTH*2)
            if not np.isfinite(scores).all() or chosen != int(np.argmax(scores)):
                raise RuntimeError("incorrect selector on its own scores")
            for vec in (baseline, logits):
                if not (int(op.greedy(vec)) == int(vec.argmax()) == int(np.argmax(vec[0].cpu().numpy()))):
                    raise RuntimeError("same scores, different selectors")
            diff = np.abs(scores-ref)
            examples.append(dict(same_id=chosen==int(np.argmax(ref)),
                                 changed=int(np.count_nonzero(diff)),
                                 above_threshold=int(np.count_nonzero(diff>1e-5)),
                                 worst=float(diff.max())))
    finally:
        ring.close()
    result = dict(vectors=len(examples), width=WIDTH, vocabulary=VOCAB, seed=77,
                  selector_agreements=sum(r["same_id"] for r in examples),
                  changed=sum(r["changed"] for r in examples),
                  above_1e_minus_5=sum(r["above_threshold"] for r in examples),
                  identical_buffer_tests=2*len(examples),
                  max_abs=max(r["worst"] for r in examples),
                  checked_bytes=len(examples)*(3*WIDTH*2+VOCAB*4+4))
    print("Projection check", json.dumps(result))


if __name__ == "__main__":
    main()
