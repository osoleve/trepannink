#pragma once

#include <cuda_runtime_api.h>
#include <string>
#include <unordered_map>

using InkResidualWeights = std::unordered_map<std::string, void*>;

// Device vectors are BF16[2304]. blocks stores completed blocks before this
// layer. previous is null or the previous pass's contiguous layer 11,17 pair.
// Optional consecutive rows have contiguous token-major layout for each
// argument, including blocks[rows][4][2304] and previous[rows][2][2304].
// Tensor mode supplies 64 BF16 scratch elements per row in extra. On
// sliding layers without previous, Q is also the K and V input for
// tensor batches of at least 128 rows and for lane decode. On repeat
// visits each controller still produces its own output. A partial tile clamps
// its inactive inputs but never writes beyond the live rows.
// Preserve 128-byte aligned work (128 KiB/row) between pre/mid/post.
// Multi-row post requires disjoint mlp_out and out buffers so earlier
// input rows remain readable by parallel history taps. Zero postcache (256 KiB)
// once per sequence per physical layer, including each pass of the loop.
void ink_embed(const InkResidualWeights&, const int* token, void* hidden, cudaStream_t, int rows = 1);
// Returns true when only Q was written. Pass it to all three projections.
bool ink_pre(const InkResidualWeights&, int layer, void* blocks, void* hidden, void* previous,
             void* q, void* k, void* v, void* work, cudaStream_t, int rows = 1,
             void* extra = nullptr, bool lanes = false);
// For multi-row calls, before_last optionally receives the three BF16
// history rows of this convolution just before the final position.
// Pass active=false when pre had no previous endpoints, to skip the MLP
// gate launches. They would exit without writing anything.
// Optional independent, non-consecutive token rows. One history per row.
struct InkHistories { void* cache[4]{}; };
void ink_mid(const InkResidualWeights&, int layer, void* blocks, void* hidden, void* attention,
             void* postcache, void* mlp_in, void* work, cudaStream_t, int rows = 1,
             void* before_last = nullptr, void* extra = nullptr,
             bool active = true, const InkHistories* lanes = nullptr);
void ink_post(const InkResidualWeights&, int layer, void* mlp_out, void* postcache, void* out,
              void* work, cudaStream_t, int rows = 1, void* before_last = nullptr,
              const InkHistories* lanes = nullptr);
void ink_final(const InkResidualWeights&, void* blocks, void* hidden, void* final, cudaStream_t);
