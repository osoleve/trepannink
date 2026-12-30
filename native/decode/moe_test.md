# Packed expert smoke test

From `native/decode` on a GB10 with CUDA 13, run

```sh
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_121 -Xcompiler=-Wall,-fPIC \
  moe.cu moe_test.cpp -o /tmp/trepannink-moe-test
/tmp/trepannink-moe-test
```

This standalone synthetic test needs no checkpoint. It allocates a full layer
at a time, populates the selected rows only, captures one call in a CUDA
graph and checks all 2,304 output values against scalar CPU dequantization
and double-precision dot accumulations. It rejects relative L2 error of
0.002 or greater and prints the exact BF16 match count.

The GB10 run on 2026-12-29 with CUDA 13.0.88 matched 2,304 of 2,304 BF16
outputs for each format. CUDA events over 32 replays gave 215.13 µs for
NVFP4 and 300.62 µs for MXFP8 on the final build. Replays reuse the same
input and experts. These are synthetic measurements on a shared machine.
They do not establish full-model parity or throughput.

The grouped test uses the first router coordinate to vary expert overlap.
Every token initially selects the same eight populated experts. It then
switches to mixed ranks and back on the same captured graph. The test
compares every active BF16 value to serial evaluation and checks a marker
in every inactive row at lengths 32, 1, 7, 4, 3, 2, 5, 31 and 14. This
covers multiple groups per expert and all possible leftover group sizes.

The tensor tests also replay short adaptive and wide expert batches from
8 through 2,048 positions with three routing patterns on each graph.
They compare each row with the default block path, check inactive rows
and require relative L2 error below 0.005 on this synthetic fixture.
The worst observed values on GB10 were 0.000540 for NVFP4 and 0.000419
for MXFP8. [Full-model drift](../../bench/tensor-prefill.md) can be larger.

For memory and synchronization diagnostics, run the same binary with
`compute-sanitizer --tool memcheck` and `compute-sanitizer --tool synccheck`.
See the [expert replay](../../bench/expert-traffic.md) for timings with
actual release inputs.

## Integration

`ink_moe` expects one already-normalized BF16[2304] input aligned to 16 bytes,
a separate BF16[2304] output, and a disjoint 256-byte aligned 2 MiB scratch
region. All six launches use the caller's stream. The caller checks CUDA
launch and completion errors. Key lookup and argument checks precede launch.

The router converts BF16 gate weights to FP32. The correction bias affects
top-eight selection only. Equal corrected scores favor the lower expert ID,
which may differ from framework tie behavior. Selected sigmoid scores are
normalized to sum to eight and expert outputs are combined in increasing ID
order. Layer indices 0–19 use packed E2M1 with the low nibble first, E4M3
scales per 16 columns, and raw FP32 expert amax divided by its matrix's
outer scale denominator. Layers 20–23 use E4M3 with one unsigned exponent
biased by 127 per 32 columns. Both paths round dequantized weights to BF16
before projection. Adjacent gate and up rows feed the softcapped SwiGLU.
The sigmoid sees the original gate. No full dequantized matrix is stored.
