#pragma once
#include <cuda_runtime_api.h>
#include <string>
#include <unordered_map>

// Optional four-lane cache for immutable row-major NVFP4 scale bytes.
// Keep the destination alive until decoder destruction.
size_t ink_scale_bytes();
void ink_scales(std::unordered_map<std::string,void*>& weights, void* dst, cudaStream_t st);

// Optional load-time experiment for the HF BF16 loader. Pass a complete map
// of writable CUDA copies. Mutates only NVFP4 expert amax and denominator
// values, rounding each independently to BF16 and storing it back in FP32.
// Enqueue after upload and before first use, outside graph capture. Check CUDA
// errors and order any other streams after this one. Reload for raw scales.
// For a fixed input the router is unaffected. Gate weights and correction
// biases stay untouched, as do the MXFP8 layers.
void ink_prepare_hf_scales(const std::unordered_map<std::string, void*>& weights,
                           cudaStream_t stream);

// One pre-normalized BF16[2304] token, disjoint BF16[2304] output and
// 2 MiB 256-byte aligned scratch on the same device. Caller checks CUDA errors.
void ink_moe(const std::unordered_map<std::string, void*>& weights, int layer,
             const void *x, void *y, void *scratch, cudaStream_t stream,
             void *route = nullptr);

// Two independently normalized BF16[2304] inputs and separate BF16[2304]
// outputs. Same scratch allocation and stream contract as ink_moe.
void ink_moe_pair(const std::unordered_map<std::string, void*>& weights, int layer,
                  const void *x0, const void *x1, void *y0, void *y1,
                  void *scratch, cudaStream_t stream);

// Contiguous BF16[token][2304] input/output, 8 MiB scratch. One block
// of consecutive tokens from a single request, all at the same visit.
inline constexpr int InkPromptRows = 32;
void ink_moe_block(const std::unordered_map<std::string, void*>& weights, int layer,
                   const void *x, void *y, void *scratch, cudaStream_t stream,
                   unsigned rows = InkPromptRows, bool adaptive = false);

// Optional tensor-core prefill. Matrix products accumulate in a different
// order from the scalar reference. NVFP4 mode uses a tensor router and
// accepts row-major weights or tiles prepared by ink_pack_nvfp4. Only
// NVFP4 mode accepts a final partial tile (rows not divisible by 32).
inline constexpr int InkWideRows = 2048;
inline constexpr size_t InkWideScratch = (128u << 10) * InkWideRows;
void ink_moe_wide(const std::unordered_map<std::string, void*>& weights, int layer,
                  const void *x, void *y, void *scratch, cudaStream_t stream,
                  unsigned rows, bool nvfp4=false);
bool ink_has_nvfp4();
void ink_pack_nvfp4(std::unordered_map<std::string,void*>& weights,cudaStream_t stream);
