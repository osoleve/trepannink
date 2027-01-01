#pragma once

#include <cuda_runtime_api.h>
#include <cublas_v2.h>
#include <cstddef>
#include <string>
#include <unordered_map>

inline constexpr int InkMaxCapacity = 65536;
inline constexpr int InkAttentionRows = 8;  // Default call width.
inline constexpr int InkAttentionTile = 16;
inline constexpr int InkAttentionMaxRows = 32;
inline constexpr size_t InkAttentionExtra = 1u << 20;
inline constexpr int InkAttentionWideRows = 2048;
inline constexpr size_t InkAttentionWideExtra = 96u << 20;

// Per layer invocation, including a separate cache for each recurrent pass.
// The one-argument form accommodates either type of layer. The two-argument
// form limits sliding layers to a 1024-token ring. Zero before each sequence.
size_t ink_attention_bytes(int capacity);
size_t ink_attention_bytes(int capacity, int layer);

// Optional lossless projection cache for all 24 physical layers. Before graph
// capture, call once with ink_attention_pack_bytes() of 256-byte aligned device
// storage. Keep both the storage and raw weights alive for all subsequent calls.
// Packing is asynchronous on stream. Omit this step to use the raw BF16 path.
size_t ink_attention_pack_bytes();
void ink_prepare_attention(std::unordered_map<std::string, void*>& weights,
                           void* packed, cudaStream_t stream);

// Queue one token on stream. Device position is in [0,capacity), advancing
// sequentially from zero. Capacity is 1..65536. Cache and 8 MiB scratch are
// 256-byte aligned device buffers. Inputs are normalized BF16[2304], output
// is BF16[2304]. Projection matrices and input vectors are 16-byte aligned.
// The caller supplies raw checkpoint names and handles the post-attention conv.
void ink_attention(const std::unordered_map<std::string, void*>& weights, int layer,
                   const void* q_in, const void* k_in, const void* v_in, void* out,
                   void* cache, int capacity, const int* position, void* scratch,
                   cudaStream_t stream);

// Two consecutive positions of one sequence. Both input triples must be ready
// before the call. The outputs are separate BF16[2304] vectors. Same cache and
// 8 MiB scratch contract as ink_attention, with *pos1 == *pos0 + 1 < capacity.
// Optional history_after_first receives 12,288 bytes from cache offset zero
// on device. Restore these bytes to replay pos1, overwriting its KV slot.
// With second_cache, positions belong to independent sequences and may
// differ arbitrarily. Supply two disjoint equal-size caches and no undo.
void ink_attention_pair(const std::unordered_map<std::string, void*>& weights, int layer,
                        const void* q0, const void* k0, const void* v0,
                        const void* q1, const void* k1, const void* v1,
                        void* out0, void* out1, void* cache, int capacity,
                        const int* pos0, const int* pos1, void* scratch, cudaStream_t stream,
                        void* history_after_first = nullptr, void* second_cache = nullptr);

// Independent sequences with contiguous BF16 inputs and outputs and a
// disjoint cache per active row. Share projections, never keys or values.
// packed_keys requires decoder-owned caches in the keys.cuh format,
// with 8 * min(capacity, layer window) bytes reserved before each cache.
void ink_attention_lanes(const std::unordered_map<std::string, void*>& weights, int layer,
                         const void* q, const void* k, const void* v, void* out, void* const* caches,
                         int capacity, const int* positions, void* scratch, cudaStream_t stream, int rows,
                         bool packed_keys = false);

// Contiguous BF16[rows][2304], 1..InkAttentionTile consecutive
// device positions. Shared scratch remains 8 MiB. Optional history receives
// the 12,288 bytes of K/V convolution state before the last position.
// History must be BF16-aligned. To process up to InkAttentionMaxRows
// positions, provide a disjoint 16-byte-aligned InkAttentionExtra buffer.
// fast opts into BF16 tensor-core projections and QK scores for 9..32
// rows. This reads raw weights even when packed and changes accumulation
// order in projections, QK, and value mixing.
void ink_attention_block(const std::unordered_map<std::string, void*>& weights, int layer,
                         const void* q, const void* k, const void* v, void* out, void* cache,
                         int capacity, const int* positions, void* scratch, cudaStream_t stream,
                         int rows = InkAttentionRows, void* history_before_last = nullptr,
                         void* extra = nullptr, bool fast = false);

// Opt-in cuBLAS projections across 1..InkAttentionWideRows consecutive
// positions. Same contract as fast block, with InkAttentionWideExtra bytes
// of 16-byte-aligned extra storage. Handle uses host scalars on stream
// and CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION for split-K GEMMs.
// Optional snapshot receives the KV ring and raw tap history at absolute
// position cut. Call on every consecutive chunk of a fresh prompt, cut>=3.
// live_end is optional. When supplied it must cover every position plus
// one in this launch. It bounds temporary attention work, never KV storage.
// Linear continuations require the exact exclusive end of this block.
// Keep the starting position fixed if capturing such a launch in a graph.
void ink_attention_wide(const std::unordered_map<std::string, void*>& weights, int layer,
                        const void* q, const void* k, const void* v, void* out, void* cache,
                        int capacity, const int* positions, void* scratch, cudaStream_t stream,
                        int rows, void* history_before_last, void* extra, cublasHandle_t handle,
                        void* snapshot=nullptr, int cut=0, bool fresh=false, int live_end=0,
                        bool linear_continuation=false);
