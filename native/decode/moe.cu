#include "moe.h"
#include <cuda_bf16.h>
#include <algorithm>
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
// close together, even when more than five tokens select that expert.
constexpr int GroupWarps = 4;
static_assert(H % GroupWarps == 0);
struct alignas(16) Group {
    float outer1, outer2;
    Byte count, id, slot[6];  // Five active slots plus one padding byte.
};
static_assert(InkPromptRows*K <= 256);
constexpr int Tile = 64, HotWarps = 4, WideWarps = 8;
static_assert(H % (16*WideWarps) == 0 && H % (16*HotWarps) == 0);
struct TileJobs {
    int expert, count, slot[Tile];
};
struct Block {
    Work rows[InkPromptRows];
    Group groups[InkPromptRows*K];
    unsigned jobs;
    TileJobs hot[InkPromptRows];
    unsigned hot_count;
};
static_assert(sizeof(Block) <= 8*1024*1024);

// A slot is token*K + sorted expert rank. A token can enter each bucket
// at most once. Scheduling order changes neither the per-slot dot products
// nor the order used to combine them.
__global__ void group_slots(Block *s, bool nv4, bool adaptive) {
    __shared__ int count[E], bucket[E][InkPromptRows], next, hot;
    if (!threadIdx.x) next = hot = 0;
    int slot = threadIdx.x;
    for (int e = slot; e < E; e += blockDim.x) count[e] = 0;
    __syncthreads();
    int id = s->rows[slot/K].id[slot%K];
    bucket[id][atomicAdd(count + id, 1)] = slot;
    __syncthreads();
    for (int e = slot; e < E; e += blockDim.x) {
        const int n = count[e];
        if (!n) continue;
        // Reserve MMA for experts with enough traffic to fill at least
        // half a tile. Split 17..32 evenly. With K=8 there can be at
        // most one such tile per input row on average.
        static_assert(K == 8 && InkPromptRows == 32);
        if (adaptive && n >= 8) {
            int first = atomicAdd(&hot, n>16 ? 2 : 1);
            int split = n>16 ? n/2 : n;
            for (int j=0; j<n; ++j) {
                TileJobs &g = s->hot[first+(j>=split)];
                int i = j>=split ? j-split : j;
                if (!i) {
                    g.expert = e;
                    g.count = j>=split ? n-split : split;
                }
                g.slot[i] = bucket[e][j];
            }
            continue;
        }
        // Reserve one contiguous range per expert. The total number of
        // groups cannot exceed the number of slots in this input.
        const int begin = atomicAdd(&next, (n+4)/5);
        for (int j = 0; j < n; j += 5) {
            Group &g = s->groups[begin+j/5];
            g.count = min(5, n-j);
            #pragma unroll
            for (int i = 0; i < 6; ++i) g.slot[i] = i < g.count ? bucket[e][j+i] : 0;
            g.id = e;
            int b = bucket[e][0];
            g.outer1 = nv4 ? s->rows[b/K].first[b%K] : 1;
            g.outer2 = nv4 ? s->rows[b/K].second[b%K] : 1;
        }
    }
    __syncthreads();
    if (!slot) {
        s->jobs = next;
        s->hot_count = hot;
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
    const int lane = threadIdx.x % 32, token = (blockIdx.x*blockDim.x + threadIdx.x) / 32;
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

// E2M1 magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6 all have a zero low
// byte in IEEE half precision. Look up four high bytes in registers
// using the low three bits of each nibble, then restore the signs.
// Pair 0 consumes the least significant byte. Preserve negative zero.
__device__ __forceinline__ __half2 unpack_pair(unsigned bits, int p) {
    unsigned hi = __byte_perm(0x3e3c3800u, 0x46444240u, bits >> ((p/2)*16));
    unsigned signs = __byte_perm(bits, bits<<4, p<2 ? 0x1504 : 0x3726);
    hi |= signs & 0x80808080u;
    unsigned pair = __byte_perm(0u, hi, p%2 ? 0x7060 : 0x5040);
    __half2 value;
    memcpy(&value, &pair, sizeof(pair));
    return value;
}

// Each lane consumes eight contiguous activations. E2M1 * E4M3 is exact in FP16.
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
            h = unpack_pair(unsigned(codes), p);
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
    const int r = g.id * H + row;
    const Byte *w = mat.weight + r * (width / (nv4 ? 2 : 1));
    const Byte *sf = mat.scale + r * (width / (nv4 ? 16 : 32));
    float outer = 1;
    if constexpr (nv4) outer = first ? g.outer1 : g.outer2;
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
    for (unsigned index = blockIdx.x; index < s->jobs; index += gridDim.x) {
        const Group g = s->groups[index];
        if (g.count == 1) grouped_rows<nv4,first,1>(mat, x, s->rows, g);
        else if (g.count == 2) grouped_rows<nv4,first,2>(mat, x, s->rows, g);
        else if (g.count == 3) grouped_rows<nv4,first,3>(mat, x, s->rows, g);
        else if (g.count == 4) grouped_rows<nv4,first,4>(mat, x, s->rows, g);
        else grouped_rows<nv4,first,5>(mat, x, s->rows, g);
    }
}

// One list for both projections. Slots stay in token-major order in Work,
// so neither scattering the results nor summing the experts needs atomics.
struct WideBlock {
    Work rows[InkWideRows];
    int bucket[E][InkWideRows];
    TileJobs tiles[InkWideRows*K/Tile+E];
};
static_assert(sizeof(WideBlock)<=InkWideScratch);

__global__ void tile_slots(WideBlock *s, int n, int limit) {
    __shared__ int size[E], offset[E], next;
    int tid = threadIdx.x;
    if (!tid) next = 0;
    if (tid<E) size[tid]=0;
    for (int j=tid; j<limit; j+=blockDim.x) s->tiles[j].count = 0;
    __syncthreads();
    for (int j=tid; j<n*K; j+=blockDim.x) {
        int e=s->rows[j/K].id[j%K];
        s->bucket[e][atomicAdd(size+e,1)]=j;
    }
    __syncthreads();
    if (tid<E) offset[tid]=atomicAdd(&next,(size[tid]+Tile-1)/Tile);
    __syncthreads();
    for (int e=tid/32; e<E; e+=blockDim.x/32) {
        for (int i=tid%32; i<size[e]; i+=32) {
            auto &g=s->tiles[offset[e]+i/Tile];
            if (!(i%Tile)) {
                g.expert=e;
                g.count=min(Tile,size[e]-i);
            }
            g.slot[i%Tile]=s->bucket[e][i];
        }
    }
}

// The four lanes of a quad each own eight adjacent K coordinates. Apply
// the same permutation to the two operands, retaining vector loads even
// though mma.m16n8k16 consumes two pairs eight coordinates apart.
struct Fragment { unsigned p[4]; };
template<bool nv4>
__device__ __forceinline__ Fragment expand8(const Byte *w, const Byte *scale, int j, float outer) {
    unsigned long long codes;
    __half2 block;
    if constexpr (nv4) {
        codes = reinterpret_cast<const unsigned*>(w)[j];
        block = __half2half2(__nv_cvt_fp8_to_halfraw(scale[j/2], __NV_E4M3));
    } else {
        codes = reinterpret_cast<const unsigned long long*>(w)[j];
        outer = exp2f(float(scale[j/4])-127.f);
    }
    Fragment f;
    #pragma unroll
    for (int i=0; i<4; ++i) {
        __half2 v;
        if constexpr (nv4)
            v=__hmul2(unpack_pair(unsigned(codes), i),block);
        else
            v=__nv_cvt_fp8x2_to_halfraw2((codes >> (16*i)) & 65535u,__NV_E4M3);
        auto t=__half22float2(v);
        auto pair=__floats2bfloat162_rn(t.x*outer,t.y*outer);
        memcpy(&f.p[i], &pair, sizeof(unsigned));
    }
    return f;
}

__device__ __forceinline__ void tile_mma(float *out, uint4 a0, uint4 a1, Fragment w) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(out[0]),"+f"(out[1]),"+f"(out[2]),"+f"(out[3])
                 : "r"(a0.x),"r"(a1.x),"r"(a0.y),"r"(a1.y),"r"(w.p[0]),"r"(w.p[1]));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(out[0]),"+f"(out[1]),"+f"(out[2]),"+f"(out[3])
                 : "r"(a0.z),"r"(a1.z),"r"(a0.w),"r"(a1.w),"r"(w.p[2]),"r"(w.p[3]));
}

template<bool nv4, bool first, int Strips, class Storage>
__device__ __forceinline__ void tile_group(Matrix mat, const BF *x, Storage *s, const TileJobs &g,
                                           int n, int first_warp) {
    constexpr int width=first ? H : M;
    constexpr int stride=width/(nv4 ? 2 : 1), step=width/(nv4 ? 16 : 32);
    const int quad=threadIdx.x%32/4, lane=threadIdx.x%4;
    const int column=(first_warp+threadIdx.x/32)*16;
    const int row=g.expert*H+column+quad;
    const Byte *w=mat.weight+row*stride, *sf=mat.scale+row*step;
    float outer=1;
    if constexpr (nv4) outer=mat.amax[g.expert]/mat.denominator[0];
    const uint4 *a[Strips*2];
    #pragma unroll
    for (int u=0; u<Strips*2; ++u) {
        int slot=g.slot[min(n-1,quad+u*8)];
        int t=slot/K, k=slot%K;
        a[u]=reinterpret_cast<const uint4*>(first ? x+t*H : s->rows[t].hidden[k]);
    }
    float acc[Strips][2][4]={};
    #pragma unroll 2
    for (int j=lane; j<width/8; j+=4) {
        Fragment w0=expand8<nv4>(w,sf,j,outer),w1=expand8<nv4>(w+8*stride,sf+8*step,j,outer);
        #pragma unroll
        for (int strip=0;strip<Strips;strip++) {
            uint4 a0=a[2*strip][j],a1=a[2*strip+1][j];
            tile_mma(acc[strip][0],a0,a1,w0);
            tile_mma(acc[strip][1],a0,a1,w1);
        }
    }
    #pragma unroll
    for (int u=0; u<2*Strips; ++u) {
        if (quad+8*u>=n) continue;
        int slot=g.slot[quad+8*u];
        auto out=first ? s->rows[slot/K].gate_up[slot%K] : s->rows[slot/K].down[slot%K];
        #pragma unroll
        for (int b=0; b<2; ++b) {
            const float *f=acc[u/2][b]+(u%2)*2;
            *reinterpret_cast<__nv_bfloat162*>(out+column+8*b+2*lane)=__floats2bfloat162_rn(f[0],f[1]);
        }
    }
}
template<bool nv4, bool first>
__global__ __launch_bounds__(128,5) void hot_tiles(Matrix mat, const BF *x, Block *s) {
    if (blockIdx.y>=s->hot_count) return;
    const auto &g=s->hot[blockIdx.y];
    tile_group<nv4,first,1>(mat,x,s,g,g.count,blockIdx.x*HotWarps);
}

// Walk neighboring expert tiles for a fixed output column block. This
// keeps adjacent tiles of a busy expert near the same packed weights.
// Bound each sweep so activation rows remain reusable across columns.
constexpr unsigned Sweep = 64;
dim3 projection_grid(unsigned count) {
    return dim3(std::min(count,Sweep),H/(WideWarps*16),(count+Sweep-1)/Sweep);
}

// Limit register use for the 64-row case. This also sets the occupancy
// of the 16- and 32-row tail paths in the same kernel on GB10.
template<bool nv4, bool first>
__global__ __launch_bounds__(WideWarps*32,2) void tiled(Matrix mat, const BF *x, WideBlock *s, unsigned count) {
    const unsigned job=blockIdx.z*Sweep+blockIdx.x;
    if(job>=count) return;
    const auto &g=s->tiles[job];
    int n=g.count;
    if (!n) return;
    const int first_warp=blockIdx.y*WideWarps;
    if (n<=16) tile_group<nv4,first,1>(mat,x,s,g,n,first_warp);
    else if(n<=32) tile_group<nv4,first,2>(mat,x,s,g,n,first_warp);
    else tile_group<nv4,first,Tile/16>(mat,x,s,g,n,first_warp);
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

template<bool paired, bool batch = false, bool wide = false>
static void launch_moe(const std::unordered_map<std::string, void*>& weights, int layer,
                       const void *x, const void *x1, void *y, void *y1, void *scratch,
                       cudaStream_t stream, void *route, unsigned n = 1, bool adaptive = false) {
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
    if constexpr (wide) {
        if (!n || n > InkWideRows || n%32) throw std::invalid_argument("invalid wide expert batch");
        const unsigned count = (n*K)/Tile + E;
        auto work = static_cast<WideBlock*>(scratch);
        const dim3 jobs=projection_grid(count);
        router<false,true><<<dim3(E,n), 256, 0, stream>>>(input, nullptr, gate, s);
        select_experts<false><<<n/8,256,0,stream>>>(s, bias, a, b);
        tile_slots<<<1,256,0,stream>>>(work,n,count);
        if (nv4) tiled<true,true><<<jobs,WideWarps*32,0,stream>>>(a, input, work, count);
        else tiled<false,true><<<jobs,WideWarps*32,0,stream>>>(a, input, work, count);
        activate<true><<<dim3(M/128,K,n), 128, 0, stream>>>(s);
        if (nv4) tiled<true,false><<<jobs,WideWarps*32,0,stream>>>(b, input, work, count);
        else tiled<false,false><<<jobs,WideWarps*32,0,stream>>>(b, input, work, count);
        combine<false,true><<<dim3(H/128,n),128,0,stream>>>(s,static_cast<BF*>(y),nullptr);
        return;
    }
    if constexpr (batch) {
        auto block = static_cast<Block*>(scratch);
        if (!n || n > InkPromptRows) throw std::invalid_argument("invalid expert batch");
        const dim3 jobs(adaptive ? 32 : 48, H/GroupWarps);
        const dim3 more(H/(HotWarps*16), n);
        router<false,true><<<dim3(E,n), 256, 0, stream>>>(input, nullptr, gate, s);
        select_experts<false><<<1, 32*n, 0, stream>>>(s, bias, a, b);
        group_slots<<<1, K*n, 0, stream>>>(block, nv4, adaptive);
        if (nv4) grouped<true,true><<<jobs, GroupWarps*32, 0, stream>>>(a, input, block);
        else grouped<false,true><<<jobs, GroupWarps*32, 0, stream>>>(a, input, block);
        if (adaptive) {
            if (nv4) hot_tiles<true,true><<<more,HotWarps*32,0,stream>>>(a,input,block);
            else hot_tiles<false,true><<<more,HotWarps*32,0,stream>>>(a,input,block);
        }
        activate<true><<<dim3(M/128,K,n), 128, 0, stream>>>(s);
        if (nv4) grouped<true,false><<<jobs, GroupWarps*32, 0, stream>>>(b, input, block);
        else grouped<false,false><<<jobs, GroupWarps*32, 0, stream>>>(b, input, block);
        if (adaptive) {
            if (nv4) hot_tiles<true,false><<<more,HotWarps*32,0,stream>>>(b,input,block);
            else hot_tiles<false,false><<<more,HotWarps*32,0,stream>>>(b,input,block);
        }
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
                   const void *x, void *y, void *scratch, cudaStream_t stream, unsigned rows, bool adaptive) {
    launch_moe<false,true>(weights,layer,x,nullptr,y,nullptr,scratch,stream,nullptr,rows,adaptive);
}

void ink_moe_wide(const std::unordered_map<std::string, void*>& weights, int layer,
                  const void *x, void *y, void *scratch, cudaStream_t stream, unsigned rows) {
    launch_moe<false,false,true>(weights,layer,x,nullptr,y,nullptr,scratch,stream,nullptr,rows);
}
