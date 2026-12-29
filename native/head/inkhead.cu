#include "inkhead.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace {
constexpr unsigned rows = 8;   // one warp per output row
constexpr unsigned width = INK_HEAD_WIDTH;
constexpr unsigned vocab = INK_HEAD_VOCAB;
struct alignas(16) Pack { __nv_bfloat162 pair[4]; };
static_assert(sizeof(Pack) == 16 && width % 256 == 0);

__global__ void project(const Pack *__restrict__ hidden,
                        const Pack *__restrict__ weight, float *out) {
    const unsigned row = blockIdx.x * rows + threadIdx.x / 32;
    if (row >= vocab) return;
    const unsigned lane = threadIdx.x % 32;
    float acc[8] = {};
    #pragma unroll 3
    for (unsigned i = 0; i < width / 256; ++i) {
        const unsigned j = i * 32 + lane;
        const Pack x = hidden[j];
        const Pack w = weight[row * (width / 8) + j];
        #pragma unroll
        for (unsigned p = 0; p < 4; ++p) {
            float2 a = __bfloat1622float2(x.pair[p]);
            float2 b = __bfloat1622float2(w.pair[p]);
            acc[2*p] = fmaf(a.x, b.x, acc[2*p]);
            acc[2*p+1] = fmaf(a.y, b.y, acc[2*p+1]);
        }
    }
    #pragma unroll
    for (unsigned d = 4; d; d /= 2)
        for (unsigned i = 0; i < d; ++i) acc[i] += acc[i+d];
    float sum = acc[0];
    #pragma unroll
    for (unsigned d = 16; d; d /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, d);
    if (!lane) {
        const float bf = __bfloat162float(__float2bfloat16_rn(sum));
        out[row] = tanhf(bf * (1.0f / 30.0f)) * 30.0f;
    }
}

struct Choice { float score; unsigned id; };

__device__ Choice better(Choice a, Choice b) {
    if (isnan(a.score) != isnan(b.score)) return isnan(a.score) ? a : b;
    if (a.score > b.score) return a;
    if (b.score > a.score) return b;
    return a.id < b.id ? a : b;
}

__device__ Choice warp_best(Choice a) {
    #pragma unroll
    for (unsigned d = 16; d; d /= 2) {
        Choice b{__shfl_down_sync(0xffffffffu, a.score, d),
                 __shfl_down_sync(0xffffffffu, a.id, d)};
        a = better(a, b);
    }
    return a;
}

// Read the published, softcapped logits so ties after rounding are observable.
__global__ void greedy(const float *logits, uint32_t *sample) {
    __shared__ Choice results[32];
    unsigned tid = threadIdx.x;
    Choice best{logits[tid], tid};
    for (unsigned i = tid + blockDim.x; i < vocab; i += blockDim.x)
        best = better(best, Choice{logits[i], i});
    best = warp_best(best);
    if (!(tid % 32)) results[tid / 32] = best;
    __syncthreads();
    if (tid < 32) {
        best = warp_best(results[tid]);
        if (!tid) *sample = best.id;
    }
}
}

extern "C" int ink_head(const void *hidden, const void *weight, float *logits,
                        uint32_t *sampled_id, void *stream) {
    if (!hidden || !weight || !logits || !sampled_id ||
        ((uintptr_t(hidden) | uintptr_t(weight)) & 15u) ||
        ((uintptr_t(logits) | uintptr_t(sampled_id)) & 3u)) return -1;
    auto st = static_cast<cudaStream_t>(stream);
    project<<<(vocab + rows - 1) / rows, rows * 32, 0, st>>>(
        static_cast<const Pack *>(hidden), static_cast<const Pack *>(weight), logits);
    if (auto err = cudaGetLastError()) return err;
    return ink_greedy(logits, sampled_id, stream);
}

extern "C" int ink_greedy(const float *logits, uint32_t *sampled_id, void *stream) {
    if (!logits || !sampled_id || ((uintptr_t(logits) | uintptr_t(sampled_id)) & 3u))
        return -1;
    greedy<<<1, 1024, 0, static_cast<cudaStream_t>(stream)>>>(logits, sampled_id);
    return cudaGetLastError();
}
