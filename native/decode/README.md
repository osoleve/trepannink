# Inkling 2 Mini on GB10

This is a single-owner library. Use [the Python loader](../../trepannink/native.py)
to verify the checkpoint and packed schema before calling into C++. The C ABI
assumes verified pointers, sizes, tensor names and strides. The native process
requires no PyTorch, Transformers, cuBLAS or Triton.

## One position

1. Normalize the token embedding. Process layers 0–5 once, 6–17 three
   times and 18–23 once. Give each of the 48 visits its own recurrent state.
   On a repeat, restart at the entrance to layer 6. Save the previous pass's
   outputs at 11 and 17 for cross-pass retrieval. An endpoint edit changes
   that pass's layer 17 output before the next stage sees it.
2. Use the attention residual queries and controllers to assemble Q, K and V
   inputs. Run gated attention with eight KV heads, 24 query heads, four
   convolution taps and relative position terms. Every sixth layer has full
   history. Other layers retain a circular 1,024-token window.
3. Convolve the attention result, retrieve the MLP input and route it to
   eight of 128 [packed experts](moe_test.md). Convolve their weighted sum
   and add the residual. The early 20 layers use NVFP4. The last four use
   MXFP8. We unpack only selected weights in the dot products.
4. After the last visit, retrieve the final residual, normalize and apply
   the [output head](../head/README.md). The prefix-only graph skips the head.
   The prediction graph computes all scores and the lowest-ID greedy maximum.
   Publish endpoints, scores and ID to the [ring](../README.md).

The three-slot queue overlaps GPU feedback and CPU consumption. One stream
orders the result, publication and next input. The reader waits for the oldest
event before copying and releasing its slot. A reset clears the histories
without rewinding the transport sequence. Saving a prefix copies the entire
allocated cache on device. Restoring copies it back and restores the position.
Budget for a second cache if you plan to fork.

## Diagnostics

`step(debug=True)` returns the embedding at row 0 and the final normalized
state at row 337. For visit `v`, rows `1 + 7*v` through `7 + 7*v` hold the
Q/K/V inputs before their projections, attention output, MLP input, MLP
output and post-block state. The layer 17 endpoints are rows 126, 210 and
294. Interpret the raw words as BF16. Use the optional `routes` output for
the actual router choices. Each invocation fills 48 consecutive 576-byte
rows in visit order. The expert IDs are in accumulation order, so read
their weights in that same order. The remaining 128 scores are in expert
ID order. The route checker also recomputes top eight and the 8/9 gap on CPU.

`Decoder(..., profile=True)` adds GPU timestamp kernels. Call `d.timings()`
after a serial prediction for time in microseconds. The five columns per
visit cover pre-attention, attention, MLP preparation, expert execution,
and post-MLP work. Disable profiling for speed tests. `graph=False` runs
ordinary launches. `hf_scales=True` rounds NVFP4 maxima and divisors once
on the GPU for a loader sensitivity experiment. The source shard stays
read-only. The default preserves the checkpoint's FP32 scale parameters.

## Standalone kernel checks

Run these from `native/decode` on a GB10. The fixtures use synthetic weights.

```sh
make -j4
OPENBLAS_NUM_THREADS=1 python3 attention_test.py
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_121 residual.cu residual_test.cu -o /tmp/ink-residual
/tmp/ink-residual
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_121 moe.cu moe_test.cpp -o /tmp/ink-moe
/tmp/ink-moe
```

[End-to-end checks and limits](../../bench/native-results.md)
