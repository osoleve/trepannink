#include "residual.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace {
using B = __nv_bfloat16;
using W = const InkResidualWeights&;
constexpr int D = 2304, R = 64, T = 256, L = D / T;

struct Vector {
    float x[D];
    B normalized[D];
};
// Keep every row aligned for the tiled loads, including after active.
struct alignas(128) Work {
    Vector branch[3], message[4];
    float down[3][R];
    float residual[D];
    int active;
};
static_assert(sizeof(Work) <= 128 * 1024);
struct History {
    B tap[3][D];
};
struct Cache {
    History attention, mlp;
};
static_assert(sizeof(Cache) <= 256 * 1024);
// Dynamically indexed pointer tables stay in kernel parameter memory with
// __grid_constant__. Otherwise nvcc makes a private copy in each thread.
struct Output {
    B* y[3];
    const B* scale[3];
};
struct Controller {
    const B *down, *forget, *gain;
};
struct Gates {
    Controller branch[3];
};

const B* bf(W w, const std::string& key) { return static_cast<const B*>(w.at("model.llm." + key)); }
const float* fp(W w, const std::string& key) { return static_cast<const float*>(w.at("model.llm." + key)); }
std::string prefix(int layer) { return "layers." + std::to_string(layer) + "."; }

// One CTA owns one query, with nine channels per thread. Each reduction
// gets a fresh row so no warp can race a previous read of the same scratch.
struct Reduction {
    float rows[11][T / 32];
    __device__ float sum(float x, int row) {
        const int lane = threadIdx.x & 31;
        #pragma unroll
        for (int k = 16; k; k >>= 1) x += __shfl_xor_sync(0xffffffff, x, k);
        if (!lane) rows[row][threadIdx.x / 32] = x;
        __syncthreads();
        x = lane < T / 32 ? rows[row][lane] : 0.f;
        #pragma unroll
        for (int k = T / 64; k; k >>= 1) x += __shfl_xor_sync(0xffffffff, x, k);
        return __shfl_sync(0xffffffff, x, 0);
    }
    __device__ float inv_rms(const float (&x)[L], int row) {
        float ss = 0.f;
        #pragma unroll
        for (int j = 0; j < L; ++j) ss = fmaf(x[j], x[j], ss);
        return rsqrtf(sum(ss, row) / D + 1.e-6f);
    }
};

__device__ void write_norm(Reduction& r, const float (&x)[L], B* out, const B* scale) {
    float inv = r.inv_rms(x, 10);
    #pragma unroll
    for (int j = 0; j < L; ++j) {
        int i = threadIdx.x + j * T;
        out[i] = (x[j] * inv) * float(scale[i]);
    }
}

__global__ void embed(const B* table, const int* token, const B* scale, B* out) {
    token += blockIdx.x;
    out += blockIdx.x*D;
    __shared__ Reduction r;
    float x[L];
    #pragma unroll
    for (int j = 0; j < L; ++j) x[j] = table[*token * D + j * T + threadIdx.x];
    write_norm(r, x, out, scale);
}

// Four-tap depthwise causal convolution. The reference promotes its BF16
// weights to float, adds the current input, scales, then rounds to BF16.
__device__ float convolve(const B* x, const B* weights, History& h, int i) {
    float y = 0.f;
    #pragma unroll
    for (int t = 0; t < 3; ++t) y = fmaf(float(h.tap[t][i]), float(weights[4*i+t]), y);
    float current = x[i];
    y = fmaf(current, float(weights[4*i+3]), y);
    h.tap[0][i] = h.tap[1][i];
    h.tap[1][i] = h.tap[2][i];
    h.tap[2][i] = x[i];
    return float(B((current + y) / sqrtf(5.f)));
}

// Attend to RMS-normalized values, including the partial block in FP32.
// count includes that last partial vector. D**-0.5 = 1 / 48.
__device__ void retrieve(Reduction& r, const B* blocks, const B* boundary, int count,
                         const float* query, float (&x)[L]) {
    float values[5][L], logits[5];
    float maximum = -CUDART_INF_F;
    #pragma unroll
    for (int b = 0; b < 5; ++b) {
        if (b >= count) continue;
        const B* src = b == count - 1 ? nullptr :
                       boundary && b == count - 2 ? boundary : blocks + b * D;
        #pragma unroll
        for (int j = 0; j < L; ++j)
            values[b][j] = b == count - 1 ? x[j] : float(src[j*T + threadIdx.x]);
        float inv = r.inv_rms(values[b], 2*b);
        float dot = 0.f;
        #pragma unroll
        for (int j = 0; j < L; ++j) {
            values[b][j] *= inv;
            dot = fmaf(query[j*T + threadIdx.x], values[b][j], dot);
        }
        logits[b] = r.sum(dot, 2*b+1) * (1.f / 48.f);
        maximum = fmaxf(maximum, logits[b]);
    }
    float denom = 0.f;
    #pragma unroll
    for (int b = 0; b < 5; ++b) {
        if (b >= count) continue;
        logits[b] = expf(logits[b] - maximum);
        denom += logits[b];
    }
    #pragma unroll
    for (int j = 0; j < L; ++j) x[j] = 0.f;
    #pragma unroll
    for (int b = 0; b < 5; ++b) {
        if (b >= count) continue;
        float prob = logits[b] / denom;
        #pragma unroll
        for (int j = 0; j < L; ++j) x[j] = fmaf(prob, values[b][j], x[j]);
    }
}

__device__ void stage(Reduction& r, const float (&x)[L], Vector& v) {
    float inv = r.inv_rms(x, 10);
    #pragma unroll
    for (int j = 0; j < L; ++j) {
        int i = j*T + threadIdx.x;
        v.x[i] = x[j];
        v.normalized[i] = x[j] * inv;
    }
}

template<bool FanOut>
__global__ void pre(const B* blocks, int n, const B* hidden, const float* query, bool full,
                    const B* previous, const float* qm, const float* kv, Work* w,
                    const __grid_constant__ Output out, bool shared_input) {
    int offset = blockIdx.z * D;
    blocks += 4*offset;
    hidden += offset;
    if (previous) previous += 2*offset;
    w += blockIdx.z;
    __shared__ Reduction r;
    int b = blockIdx.x;
    if (!b && !threadIdx.x) w->active = previous != nullptr;
    if (shared_input && b) b += 2;
    float x[L];
    if (b >= 3) {
        int m = b - 3;
        const float* q = m == 0 ? qm : m == 1 ? kv : m == 2 ? kv + D : qm + D;
        #pragma unroll
        for (int j = 0; j < L; ++j) x[j] = previous[D + j*T + threadIdx.x];
        retrieve(r, previous, nullptr, 2, q, x);
        stage(r, x, w->message[m]);
        return;
    }
    #pragma unroll
    for (int j = 0; j < L; ++j) x[j] = hidden[j*T + threadIdx.x];
    if (query) retrieve(r, blocks, nullptr, n+1, full ? query + b*D : query, x);
    if (previous) {
        stage(r, x, w->branch[b]);
        if constexpr (FanOut) {
            // The three controllers update their inputs in place. Give
            // each its own copy of the one sliding residual retrieval.
            #pragma unroll
            for (int j = 0; j < L; ++j) {
                int i = j*T + threadIdx.x;
                w->branch[1].x[i] = w->branch[2].x[i] = x[j];
                w->branch[1].normalized[i] = w->branch[2].normalized[i] = w->branch[0].normalized[i];
            }
        }
    } else write_norm(r, x, out.y[b]+offset, out.scale[b]);
}

// Once t >= 3 every tap is in the input tensor. Only the CTA for
// t == 3 touches the persistent cache, including the first three steps.
// This avoids cross-CTA dependencies while preserving scalar FMA order.
template<bool post_mlp>
__global__ void parallel_history(const B* input, const B* conv, Cache* cache, Work* w,
                                 B* out, int rows, History* before_last) {
    int i = blockIdx.x*T + threadIdx.x;
    int t = blockIdx.y + 3;
    if (t == 3) {
        History& h = post_mlp ? cache->mlp : cache->attention;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            float v = convolve(input+j*D, conv, h, i);
            if constexpr (post_mlp) out[j*D+i] = w[j].residual[i] + v;
            else w[j].residual[i] = v;
        }
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (before_last) before_last->tap[j][i] = input[(rows-4+j)*D+i];
            h.tap[j][i] = input[(rows-3+j)*D+i];
        }
    }
    float y = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        y = fmaf(float(input[(t-3+j)*D+i]), float(conv[4*i+j]), y);
    float v = float(B((float(input[t*D+i]) + y) / sqrtf(5.f)));
    if constexpr (post_mlp) out[t*D+i] = w[t].residual[i] + v;
    else w[t].residual[i] = v;
}

// One thread per channel walks the shared history in chronological order.
// The following retrievals can then proceed in parallel across positions.
__global__ void attention_history(const B* attention, const B* conv, Cache* cache, Work* w,
                                  int rows, History* before_last) {
    int i = blockIdx.x*T + threadIdx.x;
    for (int t = 0; t < rows; ++t) {
        if (before_last && t == rows-1)
            for (int j = 0; j < 3; ++j) before_last->tap[j][i] = cache->attention.tap[j][i];
        w[t].residual[i] = convolve(attention+t*D, conv, cache->attention, i);
    }
}

// Unlike prompt blocks these rows have no temporal dependency.
template<bool mlp>
__global__ void lane_history(const B* input, const B* conv, InkHistories caches, Work* w, B* out) {
    int t=blockIdx.y, i=blockIdx.x*T+threadIdx.x;
    auto cache=static_cast<Cache*>(caches.cache[t]);
    float v=convolve(input+t*D,conv,mlp ? cache->mlp : cache->attention,i);
    if constexpr (mlp) out[t*D+i]=w[t].residual[i]+v;
    else w[t].residual[i]=v;
}

template<bool batch>
__global__ void mid(const B* blocks, int n, const B* hidden, bool boundary,
                    const B* attention, const B* conv, Cache* cache, const float* query,
                    Work* w, const __grid_constant__ Output out) {
    int offset = blockIdx.z * D;
    blocks += 4*offset;
    hidden += offset;
    w += blockIdx.z;
    __shared__ Reduction r;
    float x[L];
    #pragma unroll
    for (int j = 0; j < L; ++j) {
        int i = j*T + threadIdx.x;
        if constexpr (batch) x[j] = w->residual[i];
        else x[j] = convolve(attention, conv, cache->attention, i);
        if (!boundary) x[j] += float(hidden[i]);
        w->residual[i] = x[j];
    }
    retrieve(r, blocks, boundary ? hidden : nullptr, n+1+int(boundary), query, x);
    if (w->active) stage(r, x, w->branch[0]);
    else write_norm(r, x, out.y[0]+offset, out.scale[0]);
}

// Each rank row uses [RMS(hidden), RMS(message)] rounded to BF16.
__global__ void gate_down(Work* w, const __grid_constant__ Gates gates, int first) {
    w += blockIdx.z;
    if (!w->active) return;
    __shared__ Reduction r;
    int b = blockIdx.y, row = blockIdx.x;
    const B* weights = gates.branch[b].down + row * 2 * D;
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < L; ++j) {
        int i = j*T + threadIdx.x;
        sum = fmaf(float(weights[i]), float(w->branch[b].normalized[i]), sum);
        sum = fmaf(float(weights[D+i]), float(w->message[first+b].normalized[i]), sum);
    }
    sum = r.sum(sum, 0);
    if (!threadIdx.x) w->down[b][row] = float(B(sum));
}

__global__ void gate_up(Work* w, const __grid_constant__ Gates gates, int first) {
    w += blockIdx.z;
    if (!w->active) return;
    int b = blockIdx.y, lane = threadIdx.x & 31;
    int row = (blockIdx.x * T + threadIdx.x) / 32;
    Controller g = gates.branch[b];
    float forget = 0.f, gain = 0.f;
    #pragma unroll
    for (int i = lane; i < R; i += 32) {
        float x = w->down[b][i];
        forget = fmaf(x, float(g.forget[row*R + i]), forget);
        gain = fmaf(x, float(g.gain[row*R + i]), gain);
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        forget += __shfl_down_sync(0xffffffff, forget, d);
        gain += __shfl_down_sync(0xffffffff, gain, d);
    }
    if (!lane) {
        float& x = w->branch[b].x[row];
        x = (1.f - tanhf(forget))*x + tanhf(gain)*w->message[first+b].x[row];
    }
}

__global__ void gate_norm(Work* w, const __grid_constant__ Output out) {
    w += blockIdx.z;
    if (!w->active) return;
    __shared__ Reduction r;
    int b = blockIdx.x;
    float x[L];
    #pragma unroll
    for (int j = 0; j < L; ++j) x[j] = w->branch[b].x[j*T + threadIdx.x];
    write_norm(r, x, out.y[b]+blockIdx.z*D, out.scale[b]);
}

// A batch shares one previous-pass pointer, so the first active flag
// applies to the whole tile. One warp per token in the up projection.
constexpr int GateTokens = T/32, GateRanks = 4;

// Each thread reuses normalized inputs across M ranks and rank weights
// across N tokens, preserving all 18 FMAs per output in scalar order.
template<bool Tail, int N=GateTokens, int M=GateRanks>
__global__ void gate_down_rows(Work* w, const __grid_constant__ Gates gates, int first, int rows) {
    w += blockIdx.z*N;
    int live = Tail ? min(N, rows-int(blockIdx.z)*N) : N;
    if (!w->active) return;
    int b = blockIdx.y, row = blockIdx.x*M;
    const B* weights = gates.branch[b].down + row * 2 * D;
    float sums[N][M]{};
    #pragma unroll
    for (int j = 0; j < L; ++j) {
        int i = j*T + threadIdx.x;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            float x = weights[2*m*D+i], y = weights[(2*m+1)*D+i];
            #pragma unroll
            for (int t = 0; t < N; ++t) {
                float u = w[min(t,live-1)].branch[b].normalized[i];
                float v = w[min(t,live-1)].message[first+b].normalized[i];
                sums[t][m] = fmaf(y, v, fmaf(x, u, sums[t][m]));
            }
        }
    }
    // Match Reduction::sum, one final 8-lane group per token/rank pair.
    constexpr int warps = T / 32;
    static_assert(N*M*warps <= T && N*M*warps % 32 == 0 && R % M == 0);
    __shared__ float partial[N*M*warps];
    #pragma unroll
    for (int t = 0; t < N; ++t) {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = sums[t][m];
            #pragma unroll
            for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffff, v, d);
            if (!(threadIdx.x & 31)) partial[(t*M+m)*warps + threadIdx.x/32] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x >= N*M*warps) return;
    float v = partial[threadIdx.x];
    #pragma unroll
    for (int d = warps/2; d; d >>= 1) v += __shfl_xor_sync(0xffffffff, v, d);
    int k = threadIdx.x/warps;
    if (k/M < live && !(threadIdx.x % warps)) w[k/M].down[b][row+k%M] = float(B(v));
}

// Reproduce the scalar warp reduction tree in one thread. The scalar
// lane first accumulates offsets 0 and 32, then shuffles by 16,8,4,2,1.
template<int Step>
__device__ __forceinline__ float2 gate_dot(const float* x, const float2* w) {
    if constexpr (Step == 32) {
        float2 a = w[0], b = w[32];
        return make_float2(__fmaf_rn(x[32], b.x, __fmaf_rn(x[0], a.x, 0.f)),
                           __fmaf_rn(x[32], b.y, __fmaf_rn(x[0], a.y, 0.f)));
    } else {
        float2 a = gate_dot<2*Step>(x, w);
        float2 b = gate_dot<2*Step>(x+Step, w+Step);
        return make_float2(__fadd_rn(a.x,b.x), __fadd_rn(a.y,b.y));
    }
}

// Each CTA computes 32 output channels for N tokens. Padding the
// shared rows distributes simultaneous channel reads across banks.
template<bool Tail, int N=GateTokens>
__global__ void gate_up_rows(Work* w, const __grid_constant__ Gates gates, int first, int rows) {
    static_assert(R == 64);
    w += blockIdx.z*N;
    int live = Tail ? min(N, rows-int(blockIdx.z)*N) : N;
    if (!w->active) return;
    int b = blockIdx.y, lane = threadIdx.x & 31;
    int row = blockIdx.x * 32 + lane;
    Controller g = gates.branch[b];
    __shared__ float2 weights[32][R+1];
    __shared__ float down[N][R];
    for (int i = threadIdx.x; i < 32*R; i += N*32) {
        int offset = blockIdx.x * 32*R + i;
        weights[i/R][i%R] = make_float2(float(g.forget[offset]), float(g.gain[offset]));
    }
    for (int i = threadIdx.x; i < live*R; i += N*32)
        down[i/R][i%R] = w[i/R].down[b][i%R];
    __syncthreads();
    int t = threadIdx.x/32;
    if (t >= live) return;
    float2 v = gate_dot<1>(down[t], weights[lane]);
    float& x = w[t].branch[b].x[row];
    // Match gate_up's contraction on SM121. Fusing the gain term
    // instead changes BF16 results after normalization.
    float gain = __fmul_rn(tanhf(v.y), w[t].message[first+b].x[row]);
    x = __fmaf_rn(1.f - tanhf(v.x), x, gain);
}

// All 64 ranks fit in one warp tile. Read the two normalized vectors
// directly from the residual workspace and keep the rank outputs live.
__device__ __forceinline__ void multiply32(float (&d)[4],uint4 a,uint4 b,uint4 w) {
    #pragma unroll
    for(int i=0;i<2;++i)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
                     : "r"(i?a.z:a.x),"r"(i?b.z:b.x),"r"(i?a.w:a.y),"r"(i?b.w:b.y),
                       "r"(i?w.z:w.x),"r"(i?w.w:w.y));
}

__global__ void compress_gate(const Work* w, const B* weight, int b, int message, B* down, int rows) {
    int lane=threadIdx.x%4, group=threadIdx.x%32/4;
    constexpr int slices=8;
    int warp=threadIdx.x/32;
    int t=blockIdx.x*16+group;
    float sums[R/8][4]={};
    #pragma unroll
    for(int side=0;side<2;side++) {
        const Work& a=w[min(t,rows-1)];
        const Work& c=w[min(t+8,rows-1)];
        const B* lo=side ? a.message[message].normalized : a.branch[b].normalized;
        const B* hi=side ? c.message[message].normalized : c.branch[b].normalized;
        #pragma unroll 2
        for(int k=lane*8+32*warp;k<D;k+=32*slices) {
            uint4 a=*reinterpret_cast<const uint4*>(lo+k), c=*reinterpret_cast<const uint4*>(hi+k);
            #pragma unroll
            for(int j=0;j<R/8;j++) {
                auto p=weight+((group+8*j)*2+side)*D+k;
                multiply32(sums[j],a,c,*reinterpret_cast<const uint4*>(p));
            }
        }
    }
    __shared__ float2 partial[slices][16*R/2];
    #pragma unroll
    for(int j=0;j<R/8;j++) {
        #pragma unroll
        for(int i=0;i<2;i++)
            partial[warp][(group+8*i)*R/2+4*j+lane]={sums[j][2*i],sums[j][2*i+1]};
    }
    __syncthreads();
    #pragma unroll
    for(int j=threadIdx.x;j<16*R/2;j+=32*slices) {
        float x=0,y=0;
        #pragma unroll
        for(int i=0;i<slices;i++) {
            x+=partial[i][j].x;
            y+=partial[i][j].y;
        }
        int at=blockIdx.x*16*R/2+j;
        if(at<rows*R/2) reinterpret_cast<__nv_bfloat162*>(down)[at]=__floats2bfloat162_rn(x,y);
    }
}

// Eighteen warps cover 128 channels each for a group of 16 tokens.
// Fuse both rank expansions, residual mixing and normalization. Avoid
// materializing two [rows,2304] FP32 matrices between kernels.
__global__ __launch_bounds__(576) void expand_gate(const Work* work, int b,int message,
                                const B* down,const B* forget,const B* gain,B* dst,const B* scale,int rows) {
    constexpr int N=18;
    __shared__ float partial[16][N];
    int lane=threadIdx.x%4, warp=threadIdx.x/32, group=threadIdx.x%32/4;
    int col=warp*128;
    int row=blockIdx.x*16+group;
    float vals[16][4];
    float ss[2]={};
    uint4 a[2], c[2];
    #pragma unroll
    for(int k=0;k<2;k++) {
        a[k]=*reinterpret_cast<const uint4*>(down+min(row,rows-1)*R+8*lane+32*k);
        c[k]=*reinterpret_cast<const uint4*>(down+min(row+8,rows-1)*R+8*lane+32*k);
    }
    #pragma unroll
    for(int j=0;j<16;j++) {
        float f[4]={},g[4]={};
        #pragma unroll
        for(int k=0;k<2;k++) {
            int w=(col+j*8+group)*R+8*lane+32*k;
            multiply32(f,a[k],c[k],*reinterpret_cast<const uint4*>(forget+w));
            multiply32(g,a[k],c[k],*reinterpret_cast<const uint4*>(gain+w));
        }
        #pragma unroll
        for(int i=0;i<2;i++) {
            const auto& t=work[min(row+8*i,rows-1)];
            int off=col+8*j+2*lane;
            auto x=*reinterpret_cast<const float2*>(t.branch[b].x+off);
            auto y=*reinterpret_cast<const float2*>(t.message[message].x+off);
            #pragma unroll
            for(int h=0;h<2;h++) {
                int idx=i*2+h;
                float u=__fmul_rn(tanhf(g[idx]),h ? y.y : y.x);
                float v=__fmaf_rn(1.f-tanhf(f[idx]),h ? x.y : x.x,u);
                vals[j][idx]=v;
                ss[i]=fmaf(v,v,ss[i]);
            }
        }
    }
    #pragma unroll
    for(int i=0;i<2;i++) {
        ss[i]+=__shfl_xor_sync(0xffffffff,ss[i],2);
        ss[i]+=__shfl_xor_sync(0xffffffff,ss[i],1);
        if(!lane) partial[group+i*8][warp]=ss[i];
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<2;i++) {
        if(row+8*i>=rows) continue;
        float sum=0;
        #pragma unroll
        for(int j=0;j<N;j++) sum+=partial[group+i*8][j];
        float inv=rsqrtf(sum/D+1.e-6f);
        #pragma unroll
        for(int j=0;j<16;j++) {
            int off=col+j*8+lane*2;
            auto s=*reinterpret_cast<const __nv_bfloat162*>(scale+off);
            *reinterpret_cast<__nv_bfloat162*>(dst+(row+8*i)*D+off)=
                __floats2bfloat162_rn(vals[j][2*i]*inv*float(s.x),vals[j][2*i+1]*inv*float(s.y));
        }
    }
}

void gate_gemm(const Gates& gates, int first, int count, Work* work, Output out,
               cudaStream_t st, int rows, void* scratch, bool shared_input) {
    auto down=static_cast<B*>(scratch);
    for(int b=0;b<count;b++) {
        auto g=gates.branch[b];
        int branch=shared_input ? 0 : b;
        int tiles=(rows+15)/16;
        compress_gate<<<tiles,256,0,st>>>(work,g.down,branch,first+b,down,rows);
        expand_gate<<<tiles,576,0,st>>>(work,branch,first+b,down,g.forget,g.gain,out.y[b],out.scale[b],rows);
    }
}

void apply_gates(W weights, const std::string& p, int first, Work* w, Output out, cudaStream_t s, int rows,
                 void* extra, bool shared_input=false) {
    const char* names[] = {"attn", "k", "v", "mlp"};
    int count = first == 0 ? 3 : 1;
    Gates gates{};
    for (int b = 0; b < count; ++b) {
        auto key = p + "controllers." + names[first + b] + ".";
        gates.branch[b] = {bf(weights,key+"down_weight"), bf(weights,key+"forget_weight"),
                           bf(weights,key+"gain_weight")};
    }
    if (extra && rows>=128) {
        gate_gemm(gates,first,count,w,out,s,rows,extra,shared_input);
        return;
    }
    if (rows == 4) {
        // One block per rank keeps the single MLP branch parallel.
        // The up projection uses exactly four warps, one per token.
        gate_down_rows<false,4,1><<<dim3(R,count),T,0,s>>>(w,gates,first,rows);
        gate_up_rows<false,4><<<dim3(D/32,count),4*32,0,s>>>(w,gates,first,rows);
    } else if (rows % GateTokens == 0) {
        int tiles = rows / GateTokens;
        gate_down_rows<false><<<dim3(R/GateRanks, count, tiles), T, 0, s>>>(w, gates, first, rows);
        gate_up_rows<false><<<dim3(D/32, count, tiles), T, 0, s>>>(w, gates, first, rows);
    } else if (rows >= GateTokens) {
        // Clamp unused reads to the final live token and suppress all
        // writes for inactive lanes. No extra step enters the cache.
        int tiles = (rows+GateTokens-1) / GateTokens;
        gate_down_rows<true><<<dim3(R/GateRanks, count, tiles), T, 0, s>>>(w, gates, first, rows);
        gate_up_rows<true><<<dim3(D/32, count, tiles), T, 0, s>>>(w, gates, first, rows);
    } else {
        gate_down<<<dim3(R, count, rows), T, 0, s>>>(w, gates, first);
        gate_up<<<dim3(D*32/T, count, rows), T, 0, s>>>(w, gates, first);
    }
    gate_norm<<<dim3(count, 1, rows), T, 0, s>>>(w, out);
}

__global__ void post(const B* mlp, const B* conv, Cache* cache, const Work* w, B* out,
                     int rows, History* before_last) {
    int i = blockIdx.x*T + threadIdx.x;
    for (int t = 0; t < rows; ++t) {
        if (before_last && t == rows-1)
            for (int j = 0; j < 3; ++j) before_last->tap[j][i] = cache->mlp.tap[j][i];
        out[t*D+i] = w[t].residual[i] + convolve(mlp+t*D, conv, cache->mlp, i);
    }
}

__global__ void finish(const B* blocks, const B* hidden, const float* query,
                       const B* scale, B* out) {
    __shared__ Reduction r;
    float x[L];
    #pragma unroll
    for (int j = 0; j < L; ++j) x[j] = hidden[j*T + threadIdx.x];
    retrieve(r, blocks, nullptr, 5, query, x);
    write_norm(r, x, out, scale);
}
} // namespace

void ink_embed(W w, const int* token, void* hidden, cudaStream_t s, int rows) {
    embed<<<rows,T,0,s>>>(bf(w,"embed.weight"), token, bf(w,"embed_norm.weight"), (B*)hidden);
}

void ink_pre(W w, int layer, void* blocks, void* hidden, void* previous,
             void* q, void* k, void* v, void* work, cudaStream_t s, int rows, void* extra, bool lanes) {
    auto p = prefix(layer);
    bool full = layer % 6 == 5;
    auto query = layer ? fp(w, "attn_res.attn_queries." + std::to_string(layer-1)) : nullptr;
    Output out{{(B*)q,(B*)k,(B*)v},{}};
    const char* keys[] = {"q_input_norm.weight", "k_input_norm.weight", "v_input_norm.weight"};
    for (int b = 0; b < 3; ++b) out.scale[b] = bf(w, p + (full ? keys[b] : "attn_norm.weight"));
    const float *qm = nullptr, *kv = nullptr;
    if (previous) {
        int offset = (layer - 6) * 2 * D;
        qm = fp(w, "middle_cycle_cross_pass_queries") + offset;
        kv = fp(w, "middle_cycle_cross_pass_kv_queries") + offset;
    }
    // Sliding layers use one residual query and normalization for Q/K/V.
    // On later passes all three controllers can read the same branch.
    bool share=!full && (lanes || (extra && rows>=128));
    auto launch=lanes && share && previous ? pre<true> : pre<false>;
    int branches=(share ? 1 : 3) + (previous ? 4 : 0);
    launch<<<dim3(branches,1,rows),T,0,s>>>((B*)blocks, (layer+5)/6, (B*)hidden, query, full,
                                    (B*)previous, qm, kv, (Work*)work, out, share);
    if (previous) apply_gates(w, p, 0, (Work*)work, out, s, rows, extra, share);
}

void ink_mid(W w, int layer, void* blocks, void* hidden, void* attention,
             void* postcache, void* mlp_in, void* work, cudaStream_t s, int rows, void* before_last,
             void* extra, bool active, const InkHistories* lanes) {
    auto p = prefix(layer);
    Output out{{(B*)mlp_in}, {bf(w,p+"mlp_norm.weight")}};
    auto conv = bf(w,p+"attn_sconv.weight");
    if (lanes)
        lane_history<false><<<dim3(D/T,rows),T,0,s>>>((B*)attention,conv,*lanes,(Work*)work,nullptr);
    else if (rows >= 4)
        parallel_history<false><<<dim3(D/T,rows-3),T,0,s>>>(
            (B*)attention,conv,(Cache*)postcache,(Work*)work,nullptr,rows,(History*)before_last);
    else if (rows > 1)
        attention_history<<<D/T,T,0,s>>>((B*)attention,conv,(Cache*)postcache,(Work*)work,rows,
                                        (History*)before_last);
    auto launch = lanes || rows > 1 ? mid<true> : mid<false>;
    launch<<<dim3(1,1,rows),T,0,s>>>((B*)blocks, (layer+5)/6, (B*)hidden, layer%6 == 0,
                                    (B*)attention, conv, (Cache*)postcache,
                                    fp(w,"attn_res.mlp_queries."+std::to_string(layer)), (Work*)work, out);
    if (active && layer >= 6 && layer < 18) apply_gates(w, p, 3, (Work*)work, out, s, rows, extra);
}

void ink_post(W w, int layer, void* mlp_out, void* postcache, void* out, void* work, cudaStream_t s,
              int rows, void* before_last, const InkHistories* lanes) {
    if (lanes) {
        lane_history<true><<<dim3(D/T,rows),T,0,s>>>(
            (B*)mlp_out,bf(w,prefix(layer)+"mlp_sconv.weight"),*lanes,(Work*)work,(B*)out);
        return;
    }
    if (rows >= 4) {
        parallel_history<true><<<dim3(D/T,rows-3),T,0,s>>>(
            (B*)mlp_out,bf(w,prefix(layer)+"mlp_sconv.weight"),(Cache*)postcache,
            (Work*)work,(B*)out,rows,(History*)before_last);
        return;
    }
    post<<<D/T,T,0,s>>>((B*)mlp_out, bf(w,prefix(layer)+"mlp_sconv.weight"),
                        (Cache*)postcache, (Work*)work, (B*)out, rows, (History*)before_last);
}

void ink_final(W w, void* blocks, void* hidden, void* final, cudaStream_t s) {
    finish<<<1,T,0,s>>>((B*)blocks, (B*)hidden, fp(w,"attn_res.output_query"),
                        bf(w,"norm.weight"), (B*)final);
}
