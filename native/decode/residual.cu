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
struct Work {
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

__global__ void pre(const B* blocks, int n, const B* hidden, const float* query, bool full,
                    const B* previous, const float* qm, const float* kv, Work* w,
                    const __grid_constant__ Output out) {
    int offset = blockIdx.z * D;
    blocks += 4*offset;
    hidden += offset;
    if (previous) previous += 2*offset;
    w += blockIdx.z;
    __shared__ Reduction r;
    int b = blockIdx.x;
    if (!b && !threadIdx.x) w->active = previous != nullptr;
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
    if (previous) stage(r, x, w->branch[b]);
    else write_norm(r, x, out.y[b]+offset, out.scale[b]);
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

void apply_gates(W weights, const std::string& p, int first, Work* w, Output out, cudaStream_t s, int rows) {
    const char* names[] = {"attn", "k", "v", "mlp"};
    int count = first == 0 ? 3 : 1;
    Gates gates{};
    for (int b = 0; b < count; ++b) {
        auto key = p + "controllers." + names[first + b] + ".";
        gates.branch[b] = {bf(weights,key+"down_weight"), bf(weights,key+"forget_weight"),
                           bf(weights,key+"gain_weight")};
    }
    gate_down<<<dim3(R, count, rows), T, 0, s>>>(w, gates, first);
    gate_up<<<dim3(D*32/T, count, rows), T, 0, s>>>(w, gates, first);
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
             void* q, void* k, void* v, void* work, cudaStream_t s, int rows) {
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
    pre<<<dim3(previous ? 7 : 3,1,rows),T,0,s>>>((B*)blocks, (layer+5)/6, (B*)hidden, query, full,
                                    (B*)previous, qm, kv, (Work*)work, out);
    if (previous) apply_gates(w, p, 0, (Work*)work, out, s, rows);
}

void ink_mid(W w, int layer, void* blocks, void* hidden, void* attention,
             void* postcache, void* mlp_in, void* work, cudaStream_t s, int rows, void* before_last) {
    auto p = prefix(layer);
    Output out{{(B*)mlp_in}, {bf(w,p+"mlp_norm.weight")}};
    auto conv = bf(w,p+"attn_sconv.weight");
    if (rows > 1)
        attention_history<<<D/T,T,0,s>>>((B*)attention,conv,(Cache*)postcache,(Work*)work,rows,
                                        (History*)before_last);
    auto launch = rows > 1 ? mid<true> : mid<false>;
    launch<<<dim3(1,1,rows),T,0,s>>>((B*)blocks, (layer+5)/6, (B*)hidden, layer%6 == 0,
                                    (B*)attention, conv, (Cache*)postcache,
                                    fp(w,"attn_res.mlp_queries."+std::to_string(layer)), (Work*)work, out);
    if (layer >= 6 && layer < 18) apply_gates(w, p, 3, (Work*)work, out, s, rows);
}

void ink_post(W w, int layer, void* mlp_out, void* postcache, void* out, void* work, cudaStream_t s,
              int rows, void* before_last) {
    post<<<D/T,T,0,s>>>((B*)mlp_out, bf(w,prefix(layer)+"mlp_sconv.weight"),
                        (Cache*)postcache, (Work*)work, (B*)out, rows, (History*)before_last);
}

void ink_final(W w, void* blocks, void* hidden, void* final, cudaStream_t s) {
    finish<<<1,T,0,s>>>((B*)blocks, (B*)hidden, fp(w,"attn_res.output_query"),
                        bf(w,"norm.weight"), (B*)final);
}
