"""Offline CPU comparison against the installed Transformers Inkling 2 ViT.

Run with a local model directory. No downloads, generation or GPU work.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from trepannink.vision import ImageGrid, VisionEncoder


def _hf_name(key):
    name = key.removeprefix("backbone.")
    aliases = {
        "embeddings.position_embedding": "embeddings.position_embedding.weight",
        "ln_pre": "pre_layernorm",
        "ls_1.gamma": "lambda_1",
        "ls_2.gamma": "lambda_2",
        "ln_1": "layernorm_before",
        "ln_2": "layernorm_after",
        "mlp.c_fc": "mlp.fc1",
        "mlp.c_proj": "mlp.fc2",
        "proj_in": "merger.linear_1",
        "proj_out": "merger.linear_2",
    }
    for source, target in aliases.items():
        name = name.replace(source, target)
    return name


def _reference(encoder, attention):
    import torch
    from transformers.models.inkling2.modeling_inkling2 import (
        Inkling2VisionConfig, Inkling2VisionModel, Inkling2VisionRotaryEmbedding,
    )

    config = Inkling2VisionConfig(text_hidden_size=2304)
    config._attn_implementation = attention
    with torch.device("meta"):
        model = Inkling2VisionModel(config)
    model.rotary_emb = Inkling2VisionRotaryEmbedding(config)
    weights = {_hf_name(k): torch.from_numpy(w.copy()).view(torch.bfloat16)
               for k, w in encoder.weights.items()}
    model.load_state_dict(weights, assign=True)
    return model.eval()


def _compare(model, grid, rows):
    import torch

    h, w = (n // 40 for n in grid.pixels.shape[:2])
    # Match the release renderer before invoking the HF model, which otherwise
    # expects directly normalized cells instead of raw RGB.
    rgb = torch.from_numpy(grid.pixels).float() / 255
    mean = torch.tensor([.48145466, .4578275, .40821073])
    std = torch.tensor([.26862954, .26130258, .27577711])
    clip = ((rgb - mean) / torch.tensor([.26862954, .2613026, .2757771])).bfloat16()
    pixels = (clip.float() * std + mean) * 2 - 1
    cells = pixels.view(h, 40, w, 40, 3).transpose(1, 2).reshape(-1, 40, 40, 3)
    with torch.no_grad():
        out = model(pixel_values=cells, image_grid_thw=torch.tensor([[1, h, w]]))
    reference = out.pooler_output.float()
    got = torch.from_numpy(rows).view(torch.bfloat16).float()
    return dict(min_cosine=float(torch.nn.functional.cosine_similarity(reference, got).min()),
                relative_l2=float((reference - got).norm() / reference.norm()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--reference", action="store_true", help="requires torch and Transformers")
    parser.add_argument("--attention", choices=("eager", "sdpa"), default="eager")
    args = parser.parse_args()
    encoder = VisionEncoder(args.model_dir)
    model = _reference(encoder, args.attention) if args.reference else None
    noise = np.random.default_rng(42).integers(0, 256, size=(80, 120, 3), dtype=np.int16)
    stripes = np.full((120, 80, 3), -1, np.int16)
    stripes[:87, :65] = np.where(np.arange(65)[:, None] % 16 < 8, [255, 0, 0], [0, 255, 0])
    red = np.full((40, 40, 3), [255, 0, 0], np.int16)
    for label, image in [("noise", noise), ("padded_stripes", stripes), ("red", red)]:
        grid = ImageGrid(image)
        start = perf_counter()
        rows = encoder.encode([grid])
        result = dict(case=label, seconds=perf_counter() - start, tokens=len(rows))
        if rows.shape != (grid.count, 2304) or rows.dtype != np.uint16 or not rows.flags.c_contiguous:
            raise RuntimeError("unexpected embedding layout")
        if model is not None:
            result["attention"] = args.attention
            result.update(_compare(model, grid, rows))
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
