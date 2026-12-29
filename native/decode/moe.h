#pragma once
#include <cuda_runtime_api.h>
#include <string>
#include <unordered_map>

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
