"""Capture a private, layer-local reference for the native implementation.

Only run in the offline GPU room. The outputs contain model activations.
The diagnostic sequence teacher-forces the observed service continuation.
"""
from contextlib import ExitStack
import hashlib
from pathlib import Path
import struct

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

from trepannink.loop import load_model

PROMPT = [11, 22, 33]
FORCED = PROMPT + [11, 220, 15, 13, 20, 33, 11]
ORDER = list(range(6)) + 3 * list(range(6, 18)) + list(range(18, 24))


def top2(scores):
    values, ids = scores.float().flatten().topk(2)
    return ids.tolist(), round(float(values[0] - values[1]), 6)


@torch.inference_mode()
def main():
    model = load_model("/model")
    net = model.model.language_model

    def predict(tokens, kv):
        x = torch.tensor([tokens], device="cuda")
        hidden = net(input_ids=x, cache=kv, use_cache=kv is not None).last_hidden_state
        return hidden[0, -1], model.logit_softcap(model.lm_head(hidden[0, -1:]).float())[0]

    cache = DynamicCache(config=net.config)
    generated = []
    for i in range(8):
        _, scores = predict(PROMPT if i == 0 else generated[-1:], cache)
        generated.append(int(scores.argmax()))
        print("Free", i, top2(scores), flush=True)
    print("Free digest", hashlib.sha256(struct.pack("<8I", *generated)).hexdigest(), flush=True)
    cache = DynamicCache(config=net.config)
    records, predictions, full = [], [], []

    def save(x):
        vectors.append(x[0, -1].detach().clone().bfloat16())

    def attention(module, args, kwargs, result):
        q = kwargs["hidden_states"]
        save(q)
        save(kwargs.get("key_hidden_states", q))
        save(kwargs.get("value_hidden_states", q))
        save(result[0])

    def mlp(module, args, result):
        save(args[0])
        save(result)

    def block(module, args, result):
        seen.append(index[module])
        save(result)

    index = {module: i for i, module in enumerate(net.layers)}
    for i, token in enumerate(FORCED):
        vectors, seen = [], []
        with ExitStack() as hooks:
            hooks.callback(net.layers[0].register_forward_pre_hook(lambda m, a: save(a[0])).remove)
            for layer in net.layers:
                hooks.callback(layer.self_attn.register_forward_hook(attention, with_kwargs=True).remove)
                hooks.callback(layer.mlp.register_forward_hook(mlp).remove)
                hooks.callback(layer.register_forward_hook(block).remove)
            h, scores = predict([token], cache)
        if seen != ORDER or len(vectors) != 337:
            raise RuntimeError("incomplete layer trace")
        records.append(torch.stack(vectors + [h]).view(torch.int16).cpu().numpy())
        predictions.append(scores.cpu().numpy())
        _, independent = predict(FORCED[:i+1], None)
        full.append(independent.cpu().numpy())
        print("Forced", i, top2(scores), top2(independent), flush=True)

    arrays = dict(tokens=np.asarray(FORCED, dtype="<i4"), states=np.stack(records),
                  scores=np.stack(predictions), full_scores=np.stack(full))
    if not all(np.isfinite(arrays[name]).all() for name in ("scores", "full_scores")):
        raise RuntimeError("nonfinite oracle")
    with Path("oracle.npz").open("xb") as f:
        np.savez(f, **arrays)
    print("Oracle", hashlib.sha256(Path("oracle.npz").read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
