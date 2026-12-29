# Vision encoder check

The NumPy CPU encoder uses the release checkpoint's 422 visual tensors. Pillow decodes still PNG, JPEG and WebP images from inline base64 data URLs. No URLs are fetched. Pictures keep their native size and receive right and bottom padding to multiples of 40 pixels. A 640×640 image uses 256 image tokens, plus framing. Check the token budget before embedding.

The encoder projects four 20×20 patches into each 2,304-wide BF16 row. At prompt positions with ID 200054, substitute these rows **after** the text embedding normalization. Keep ID 200005 as an ordinary text lookup. Images are independent and rows follow the same order as the image parts in chat.

## Reproduction

Run from the checkout with a local release checkpoint directory in MODEL_DIR. The basic check uses NumPy alone. The optional comparison also needs CPU PyTorch and Transformers with Inkling 2 support.

```sh
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
python -m bench.vision_check "$MODEL_DIR"
python -m bench.vision_check "$MODEL_DIR" --reference --attention eager
python -m bench.vision_check "$MODEL_DIR" --reference --attention sdpa
```

The comparison loads the same BF16 weights into the Transformers vision model, uses the release's intermediate CLIP normalization and compares the merged rows before text decoding. Each cell below reports minimum row cosine similarity and relative L2 error over the full image. Timings exclude checkpoint setup, media decoding and reference inference.

| Synthetic image | Rows | Eager | Scaled dot-product attention |
|---|---:|---:|---:|
| Seeded RGB noise, 120×80 | 6 | 0.999965 / 0.81% | 0.999972 / 0.70% |
| Red and green stripes, 65×87 padded to 80×120 | 6 | 0.997618 / 5.17% | 0.998701 / 2.96% |
| Solid red, 40×40 | 1 | 0.999889 / 1.50% | 0.999938 / 1.14% |

These are CPU measurements on ARM64 with NumPy 2.3.5 and Transformers 5.27.1. Six-row cases varied from 0.29 to 1.50 seconds across runs. The implementations differ in attention precision, reduction order and activation approximations. This small comparison measures embedding agreement only. It does not establish identical generation, visual task accuracy or throughput on larger images.
