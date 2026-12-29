#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <string>
#include <unordered_map>

// Per layer invocation, including a separate cache for each recurrent pass.
// The one-argument form accommodates either type of layer. The two-argument
// form limits sliding layers to a 1024-token ring. Zero before each sequence.
size_t ink_attention_bytes(int capacity);
size_t ink_attention_bytes(int capacity, int layer);

// Queue one token on stream. Device position is in [0,capacity), advancing
// sequentially from zero. Capacity is 1..32768. Cache and 8 MiB scratch are
// 256-byte aligned device buffers. Inputs are normalized BF16[2304], output
// is BF16[2304]. Projection matrices and input vectors are 16-byte aligned.
// The caller supplies raw checkpoint names and handles the post-attention conv.
void ink_attention(const std::unordered_map<std::string, void*>& weights, int layer,
                   const void* q_in, const void* k_in, const void* v_in, void* out,
                   void* cache, int capacity, const int* position, void* scratch,
                   cudaStream_t stream);
