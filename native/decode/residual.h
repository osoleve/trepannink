#pragma once

#include <cuda_runtime_api.h>
#include <string>
#include <unordered_map>

using InkResidualWeights = std::unordered_map<std::string, void*>;

// Device vectors are BF16[2304]. blocks stores completed blocks before this
// layer. previous is null or the previous pass's contiguous layer 11,17 pair.
// Preserve aligned work (4 MiB) between pre/mid/post. Zero postcache (256 KiB)
// once per sequence per physical layer, including each pass of the loop.
void ink_embed(const InkResidualWeights&, const int* token, void* hidden, cudaStream_t);
void ink_pre(const InkResidualWeights&, int layer, void* blocks, void* hidden, void* previous,
             void* q, void* k, void* v, void* work, cudaStream_t);
void ink_mid(const InkResidualWeights&, int layer, void* blocks, void* hidden, void* attention,
             void* postcache, void* mlp_in, void* work, cudaStream_t);
void ink_post(const InkResidualWeights&, int layer, void* mlp_out, void* postcache, void* out,
              void* work, cudaStream_t);
void ink_final(const InkResidualWeights&, void* blocks, void* hidden, void* final, cudaStream_t);
