#include "moe.h"
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <array>
#include <stdexcept>

namespace {
using BF = __nv_bfloat16;
using Byte = unsigned char;
constexpr int H = 2304, M = 1152, E = 128, K = 8;
constexpr int nv4_layers = 20;
constexpr unsigned mask = 0xffffffffu;

struct ScaleCopies {
    float *amax[2*nv4_layers];
    float *denominator[2*nv4_layers];
};

__global__ void round_scales(ScaleCopies copies) {
    const unsigned m = blockIdx.x;
    float *amax = copies.amax[m] + threadIdx.x;
    *amax = __bfloat162float(__float2bfloat16_rn(*amax));
    if (threadIdx.x == 0) {
        float *denom = copies.denominator[m];
        *denom = __bfloat162float(__float2bfloat16_rn(*denom));
    }
}

struct Matrix {
    const Byte *weight, *scale;
    const float *amax, *denominator;  // NVFP4 only
};

struct alignas(128) Work {
    float score[E];
    int id[K];
    float routing[K], first[K], second[K];
    int peer[K];   // Slot in the other token's sorted top eight, or -1.
    alignas(128) BF gate_up[K][2*M];
    alignas(128) BF hidden[K][M];
    alignas(128) BF down[K][H];
};
static_assert(2*sizeof(Work) <= 2*1024*1024);

// Sweep four output rows at a time across the compact list of groups.
// Consecutive groups of the same expert then read the same weight rows
// close together, even when more than four tokens select that expert.
constexpr int GroupWarps = 4;
static_assert(H % GroupWarps == 0);
struct Group {
    int count, slot[4];
};
struct Block {
    Work rows[InkPromptRows];
    Group groups[InkPromptRows*K];
};
static_assert(sizeof(Block) <= 8*1024*1024);

// A slot is token*K + sorted expert rank. A token can enter each bucket
// at most once. Scheduling order changes neither the per-slot dot products
// nor the order used to combine them.
__global__ void group_slots(Block *s) {
    __shared__ int count[E], bucket[E][InkPromptRows], next;
    if (!threadIdx.x) next = 0;
    int slot = threadIdx.x;
    s->groups[slot].count = 0;
    for (int e = slot; e < E; e += blockDim.x) count[e] = 0;
    __syncthreads();
    int id = s->rows[slot/K].id[slot%K];
    bucket[id][atomicAdd(count + id, 1)] = slot;
    __syncthreads();
    for (int e = slot; e < E; e += blockDim.x) {
        const int n = count[e];
        if (!n) continue;
        // Reserve one contiguous range per expert. The total number of
        // groups cannot exceed the number of slots cleared above.
        const int begin = atomicAdd(&next, (n+3)/4);
        for (int j = 0; j < n; j += 4) {
            Group &g = s->groups[begin+j/4];
            g.count = min(4, n-j);
            for (int i = 0; i < g.count; ++i) g.slot[i] = bucket[e][j+i];
        }
    }
}

struct alignas(16) Pack { __nv_bfloat162 pair[4]; };

// Debug-only. Preserve the exact selected IDs and mixing weights, including
// tie breaks, before the next layer reuses the workspace.
struct Route {
    float corrected[E];
    int id[K];
    float weight[K];
};
static_assert(sizeof(Route)==576);
__global__ void snapshot_route(const Work *s, const float *bias, Route *out) {
    int j = threadIdx.x;
    out->corrected[j] = s->score[j] + bias[j];
    if(j<K) {
        out->id[j] = s->id[j];
        out->weight[j] = s->routing[j];
    }
}

__device__ __forceinline__ float sum_warp(float v) {
    #pragma unroll
    for (int i = 16; i; i >>= 1) v += __shfl_down_sync(mask, v, i);
    return v;
}

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// One block per routing row. Both source tensors are BF16, router math FP32.
template<bool paired, bool batch = false>
__global__ void router(const BF *x, const BF *x1, const BF *w, Work *s) {
    if constexpr (batch) { x += blockIdx.y * H; s += blockIdx.y; }
    if constexpr (paired) {
        if (blockIdx.y) { x = x1; ++s; }
    }
    __shared__ float partial[8];
    const int tid = threadIdx.x, row = blockIdx.x;
    float v = 0;
    #pragma unroll
    for (int i = tid; i < H; i += 256)
        v = fmaf(float(x[i]), float(w[row*H+i]), v);
    v = sum_warp(v);
    if (tid % 32 == 0) partial[tid/32] = v;
    __syncthreads();
    if (tid < 32) {
        v = sum_warp(tid < 8 ? partial[tid] : 0.0f);
        if (tid == 0) s->score[row] = sigmoid(v);
    }
}

template<bool paired>
__global__ void select_experts(Work *base, const float *bias, Matrix a, Matrix b) {
    const int lane = threadIdx.x % 32, token = threadIdx.x / 32;
    Work *s = base + token;
    float rank[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float v = s->score[lane+32*i] + bias[lane+32*i];
        // Keep nonfinite inputs from yielding an out-of-range winner.
        // Negative infinity is reserved for already selected experts.
        rank[i] = isnan(v) ? CUDART_INF_F : fmaxf(v, -CUDART_MAX_NORMAL_F);
    }
    float total = 0;
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        float best = fmaxf(fmaxf(rank[0],rank[1]), fmaxf(rank[2],rank[3]));
        #pragma unroll
        for (int d = 16; d; d >>= 1)
            best = fmaxf(best, __shfl_xor_sync(mask, best, d));
        unsigned winner = E;
        #pragma unroll
        for (int i = 3; i >= 0; --i)
            if (rank[i] == best) winner = lane+32*i;
        winner = __reduce_min_sync(mask, winner);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            if (winner == lane+32*i) rank[i] = -CUDART_INF_F;
        if (!lane) s->id[k] = winner;
        total += s->score[winner];
    }
    __syncwarp();
    if (lane < K) {
        // Match eager accumulation in increasing expert index order.
        int id = s->id[lane], pos = 0;
        #pragma unroll
        for (int j = 0; j < K; ++j) pos += s->id[j] < id;
        __syncwarp(0xffu);
        s->id[pos] = id;
        s->routing[pos] = (s->score[id] / (total + 1e-20f)) * 8.0f;
        if (a.amax) {
            s->first[pos] = a.amax[id] / a.denominator[0];
            s->second[pos] = b.amax[id] / b.denominator[0];
        }
    }
    if constexpr (paired) {
        // Two warps selected and independently sorted their experts. Match
        // by ID only, since the same expert may occupy different slots.
        __syncthreads();
        if (lane < K) {
            int other = -1;
            #pragma unroll
            for (int j = 0; j < K; ++j)
                if (s->id[lane] == base[1-token].id[j]) other = j;
            s->peer[lane] = other;
        }
    }
}

// Each lane consumes eight contiguous activations. The CUDA conversion
// instructions unpack low nibbles first. E2M1 * E4M3 is exact in FP16.
template<bool nv4, int N>
__device__ __forceinline__ void dot8_group(const Byte *row, const Byte *scales,
                                           const BF *(&x)[N], int j, float outer, float *(&acc)[N]) {
    Pack input[N];
    #pragma unroll
    for (int t = 0; t < N; ++t) input[t] = reinterpret_cast<const Pack*>(x[t])[j];
    unsigned long long codes;
    __half2 block;
    if constexpr (nv4) {
        codes = reinterpret_cast<const unsigned*>(row)[j];
        __half sf = __nv_cvt_fp8_to_halfraw(scales[j/2], __NV_E4M3);
        block = __half2half2(sf);
    } else {
        codes = reinterpret_cast<const unsigned long long*>(row)[j];
        outer = exp2f(float(scales[j/4]) - 127.0f);
    }
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        __half2 h;
        if constexpr (nv4) {
            h = __nv_cvt_fp4x2_to_halfraw2(Byte(codes >> (p*8)), __NV_E2M1);
            h = __hmul2(h, block);
        } else {
            h = __nv_cvt_fp8x2_to_halfraw2((codes >> (p*16)) & 0xffffu, __NV_E4M3);
        }
        float2 val = __half22float2(h);
        // Round reconstructed weights to the BF16 model dtype before GEMV.
        auto pair = __floats2bfloat162_rn(val.x * outer, val.y * outer);
        float2 w = __bfloat1622float2(pair);
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            float2 t = __bfloat1622float2(input[i].pair[p]);
            acc[i][2*p] = fmaf(t.x, w.x, acc[i][2*p]);
            acc[i][2*p+1] = fmaf(t.y, w.y, acc[i][2*p+1]);
        }
    }
}

__device__ __forceinline__ void store_row(float *acc, BF *out, int row) {
    #pragma unroll
    for (int n = 4; n; n >>= 1)
        for (int i = 0; i < n; ++i) acc[i] += acc[i+n];
    float result = sum_warp(acc[0]);
    if (threadIdx.x % 32 == 0) out[row] = __float2bfloat16_rn(result);
}

template<bool nv4, bool first, bool paired>
__global__ void project(Matrix mat, const BF *x, const BF *x1, Work *s) {
    constexpr int width = first ? H : M;
    const int k = blockIdx.y, row = blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if constexpr (paired) {
        // Token zero owns both outputs of each shared expert. The skip
        // decision is uniform over all warps in a block.
        if (blockIdx.z) {
            ++s;
            if (s->peer[k] >= 0) return;
            x = x1;
        }
    }
    const int r = s->id[k] * H + row;
    const Byte *w = mat.weight + r * (width / (nv4 ? 2 : 1));
    const Byte *sf = mat.scale + r * (width / (nv4 ? 16 : 32));
    const BF *input = first ? x : s->hidden[k];
    float outer = 1;
    if constexpr (nv4) outer = first ? s->first[k] : s->second[k];
    float acc[8] = {};
    BF *out = first ? s->gate_up[k] : s->down[k];
    if constexpr (paired) {
        const int peer = s->peer[k];
        if (peer >= 0) {
            const BF *other = first ? x1 : s[1].hidden[peer];
            float acc1[8] = {};
            const BF *inputs[] = {input, other};
            float *sums[] = {acc, acc1};
            #pragma unroll 2
            for (int j = lane; j < width/8; j += 32)
                dot8_group<nv4>(w, sf, inputs, j, outer, sums);
            store_row(acc, out, row);
            store_row(acc1, first ? s[1].gate_up[peer] : s[1].down[peer], row);
            return;
        }
    }
    const BF *inputs[] = {input};
    float *sums[] = {acc};
    #pragma unroll 2
    for (int j = lane; j < width/8; j += 32)
        dot8_group<nv4>(w, sf, inputs, j, outer, sums);
    store_row(acc, out, row);
}

template<bool nv4, bool first, int N>
__device__ __forceinline__ void grouped_rows(Matrix mat, const BF *x, Work *s, const Group &g) {
    constexpr int width = first ? H : M;
    const int row = blockIdx.y * GroupWarps + threadIdx.x / 32;
    const int k = g.slot[0] % K;
    const Work &leader = s[g.slot[0]/K];
    const int r = leader.id[k] * H + row;
    const Byte *w = mat.weight + r * (width / (nv4 ? 2 : 1));
    const Byte *sf = mat.scale + r * (width / (nv4 ? 16 : 32));
    float outer = 1;
    if constexpr (nv4) outer = first ? leader.first[k] : leader.second[k];
    const BF *inputs[N];
    BF *outputs[N];
    float acc[N][8] = {};
    float *sums[N];
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        int t = g.slot[i]/K, rank = g.slot[i]%K;
        inputs[i] = first ? x + t*H : s[t].hidden[rank];
        outputs[i] = first ? s[t].gate_up[rank] : s[t].down[rank];
        sums[i] = acc[i];
    }
    #pragma unroll
    for (int j = threadIdx.x % 32; j < width/8; j += 32)
        dot8_group<nv4>(w, sf, inputs, j, outer, sums);
    #pragma unroll
    for (int i = 0; i < N; ++i)
        store_row(acc[i], outputs[i], row);
}

template<bool nv4, bool first>
__global__ void grouped(Matrix mat, const BF *x, Block *s) {
    const Group &g = s->groups[blockIdx.x];
    if (!g.count) return;
    if (g.count == 1) grouped_rows<nv4,first,1>(mat, x, s->rows, g);
    else if (g.count == 2) grouped_rows<nv4,first,2>(mat, x, s->rows, g);
    else if (g.count == 3) grouped_rows<nv4,first,3>(mat, x, s->rows, g);
    else grouped_rows<nv4,first,4>(mat, x, s->rows, g);
}

template<bool paired>
__global__ void activate(Work *s) {
    if constexpr (paired) s += blockIdx.z;
    const int k = blockIdx.y, i = blockIdx.x * 128 + threadIdx.x;
    float gate = float(s->gate_up[k][2*i]), up = float(s->gate_up[k][2*i+1]);
    float value = (4.0f * tanhf(gate * .25f)) * sigmoid(gate) *
                  (25.0f * tanhf(up * (1.0f/25.0f)));
    s->hidden[k][i] = __float2bfloat16_rn(value);
}

template<bool paired, bool batch = false>
__global__ void combine(const Work *s, BF *y, BF *y1) {
    if constexpr (batch) { y += blockIdx.y * H; s += blockIdx.y; }
    if constexpr (paired) {
        if (blockIdx.y) { y = y1; ++s; }
    }
    const int i = blockIdx.x * 128 + threadIdx.x;
    float v = 0;
    #pragma unroll
    for (int k = 0; k < K; ++k)
        v += __fmul_rn(s->routing[k], float(s->down[k][i]));
    y[i] = __float2bfloat16_rn(v);
}

// Construct keys at program initialization, outside CUDA stream capture.
const auto keys = [] {
    std::array<std::array<std::string, 10>, 24> table;
    for (unsigned layer = 0; layer < table.size(); ++layer) {
        auto p = "model.llm.layers." + std::to_string(layer) + ".mlp.";
        auto a = p + "experts.w13_weight", b = p + "experts.w2_weight";
        table[layer] = {p+"gate.weight", p+"gate.bias",
                        a, a+"_scale", a+"_amax", a+"_outer_scale_denominator",
                        b, b+"_scale", b+"_amax", b+"_outer_scale_denominator"};
    }
    return table;
}();
}

void ink_prepare_hf_scales(const std::unordered_map<std::string, void*>& weights,
                           cudaStream_t stream) {
    // Resolve every tensor before launching so a missing key cannot leave a
    // partially rounded model. W13 and W2 each have 128 maxima and one divisor.
    ScaleCopies copies{};
    for (int m = 0; m < 2*nv4_layers; ++m) {
        const auto &key = keys[m/2];
        const int i = m % 2 == 0 ? 4 : 8;
        copies.amax[m] = static_cast<float*>(weights.at(key[i]));
        copies.denominator[m] = static_cast<float*>(weights.at(key[i+1]));
        if (!copies.amax[m] || !copies.denominator[m])
            throw std::invalid_argument("null MoE scale pointer");
    }
    round_scales<<<2*nv4_layers, E, 0, stream>>>(copies);
}

template<bool paired, bool batch = false>
static void launch_moe(const std::unordered_map<std::string, void*>& weights, int layer,
                       const void *x, const void *x1, void *y, void *y1, void *scratch,
                       cudaStream_t stream, void *route, unsigned n = 1) {
    const auto &key = keys.at(layer);
    if (!x || !y || !scratch || (uintptr_t(scratch) & 255) ||
        (uintptr_t(x) & 15) || (uintptr_t(y) & 1))
        throw std::invalid_argument("invalid MoE activation or scratch pointer");
    if constexpr (paired) {
        if (!x1 || !y1 || y1 == y || (uintptr_t(x1) & 15) || (uintptr_t(y1) & 1))
            throw std::invalid_argument("invalid second MoE activation");
    }
    auto get = [&](int i) {
        auto p = weights.at(key[i]);
        if (!p) throw std::invalid_argument("null MoE weight");
        return p;
    };
    const bool nv4 = layer < nv4_layers;
    auto matrix = [&](int i) -> Matrix {
        return {static_cast<Byte*>(get(i)), static_cast<Byte*>(get(i+1)),
                nv4 ? static_cast<float*>(get(i+2)) : nullptr,
                nv4 ? static_cast<float*>(get(i+3)) : nullptr};
    };
    auto a = matrix(2), b = matrix(6);
    auto gate = static_cast<BF*>(get(0));
    auto bias = static_cast<float*>(get(1));
    auto input = static_cast<const BF*>(x);
    auto input1 = static_cast<const BF*>(x1);
    auto s = static_cast<Work*>(scratch);
    if constexpr (batch) {
        auto block = static_cast<Block*>(scratch);
        if (!n || n > InkPromptRows) throw std::invalid_argument("invalid expert batch");
        const dim3 jobs(K*n, H/GroupWarps);
        router<false,true><<<dim3(E,n), 256, 0, stream>>>(input, nullptr, gate, s);
        select_experts<false><<<1, 32*n, 0, stream>>>(s, bias, a, b);
        group_slots<<<1, K*n, 0, stream>>>(block);
        if (nv4) grouped<true,true><<<jobs, GroupWarps*32, 0, stream>>>(a, input, block);
        else grouped<false,true><<<jobs, GroupWarps*32, 0, stream>>>(a, input, block);
        activate<true><<<dim3(M/128,K,n), 128, 0, stream>>>(s);
        if (nv4) grouped<true,false><<<jobs, GroupWarps*32, 0, stream>>>(b, input, block);
        else grouped<false,false><<<jobs, GroupWarps*32, 0, stream>>>(b, input, block);
        combine<false,true><<<dim3(H/128,n),128,0,stream>>>(s,static_cast<BF*>(y),nullptr);
        return;
    }
    constexpr unsigned tokens = paired ? 2 : 1;
    const dim3 grid(H/8, K, tokens);
    router<paired><<<dim3(E,tokens), 256, 0, stream>>>(input, input1, gate, s);
    select_experts<paired><<<1, 32*tokens, 0, stream>>>(s, bias, a, b);
    if(route) snapshot_route<<<1, E, 0, stream>>>(s, bias, static_cast<Route*>(route));
    if (nv4) project<true, true, paired><<<grid, 256, 0, stream>>>(a, input, input1, s);
    else project<false, true, paired><<<grid, 256, 0, stream>>>(a, input, input1, s);
    activate<paired><<<dim3(M/128, K, tokens), 128, 0, stream>>>(s);
    if (nv4) project<true, false, paired><<<grid, 256, 0, stream>>>(b, input, input1, s);
    else project<false, false, paired><<<grid, 256, 0, stream>>>(b, input, input1, s);
    combine<paired><<<dim3(H/128,tokens), 128, 0, stream>>>(s, static_cast<BF*>(y), static_cast<BF*>(y1));
}

void ink_moe(const std::unordered_map<std::string, void*>& weights, int layer,
             const void *x, void *y, void *scratch, cudaStream_t stream, void *route) {
    launch_moe<false>(weights,layer,x,nullptr,y,nullptr,scratch,stream,route);
}

void ink_moe_pair(const std::unordered_map<std::string, void*>& weights, int layer,
                  const void *x0, const void *x1, void *y0, void *y1,
                  void *scratch, cudaStream_t stream) {
    launch_moe<true>(weights,layer,x0,x1,y0,y1,scratch,stream,nullptr);
}

void ink_moe_block(const std::unordered_map<std::string, void*>& weights, int layer,
                   const void *x, void *y, void *scratch, cudaStream_t stream, unsigned rows) {
    launch_moe<false,true>(weights,layer,x,nullptr,y,nullptr,scratch,stream,nullptr,rows);
}
