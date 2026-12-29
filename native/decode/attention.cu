#include "attention.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

namespace {
using B = __nv_bfloat16;
constexpr int H = 24, KV = 8, D = 128, R = 16, Window = 1024, MaxLen = 32768;
constexpr int QWidth = H * D, KVWidth = KV * D, MaxParts = 64;
constexpr int Threads = 256, Warps = Threads / 32;

// Segment boundaries for the fused input GEMVs, all multiples of eight rows.
enum Offset {
    Q = 0, K = Q + QWidth, V = K + KVWidth, Gate = V + KVWidth,
    Rel = Gate + QWidth, Sink = Rel + H * R, KTap = Sink + H,
    VTap = KTap + 4 * KV, End = VTap + 4 * KV
};
struct Scratch {
    B projections[End];
    B gated[QWidth];
    float logits[H][MaxLen];
    float parts[MaxParts][QWidth];
};
static_assert(sizeof(Scratch) <= 8 * 1024 * 1024);
struct Matrices {
    const B *q, *k, *v, *gate, *rel, *sink, *ktap, *vtap;
};
struct alignas(16) Pack { B x[8]; };

// Prebuild the checkpoint keys once. A forward, including graph capture,
// only performs lookups and kernel launches.
struct Names {
    std::string q, k, v, gate, rel, sink, ktap, vtap, qs, rs, kc, vc, bias, out;
};
const auto names = [] {
    std::array<Names, 24> all;
    for (unsigned layer = 0; layer < all.size(); ++layer) {
        auto p = "model.llm.layers." + std::to_string(layer) + ".attn.";
        bool full = layer % 6 == 5;
        all[layer] = {
            p+"wq_du.weight", p+"wk_dv.weight", p+"wv_dv.weight",
            p+"gate_attn.weight", p+"wr_du.weight", p+"attn_sink_proj.weight",
            p+"k_sconv.weight_proj", p+"v_sconv.weight_proj",
            p+"q_l2_clip.scale", p+"rel_l2_clip.scale",
            p+(full ? "k_sconv.static_w" : "k_sconv.weight"),
            p+(full ? "v_sconv.static_w" : "v_sconv.weight"),
            p+"rel_logits_proj.proj", p+"wo_ud.weight"
        };
    }
    return all;
}();

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int i = 16; i; i >>= 1) x += __shfl_down_sync(0xffffffff, x, i);
    return __shfl_sync(0xffffffff, x, 0);
}

template<int Width>
__device__ __forceinline__ void project(const B* w, const B* x, B* out) {
    const int lane = threadIdx.x & 31;
    float sums[8] = {};
    #pragma unroll 3
    for (int i = lane; i < Width / 8; i += 32) {
        const Pack a = reinterpret_cast<const Pack*>(w)[i];
        const Pack b = reinterpret_cast<const Pack*>(x)[i];
        #pragma unroll
        for (int j = 0; j < 8; ++j) sums[j] += float(a.x[j]) * float(b.x[j]);
    }
    float total = 0;
    #pragma unroll
    for (float v : sums) total += v;
    total = warp_sum(total);
    if (!lane) *out = __float2bfloat16_rn(total);
}

__global__ void project_inputs(Matrices w, const B* q, const B* k, const B* v, B* y) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const B *mat, *input;
    int offset;
    if      (row < K)    { mat = w.q;    input = q; offset = Q; }
    else if (row < V)    { mat = w.k;    input = k; offset = K; }
    else if (row < Gate) { mat = w.v;    input = v; offset = V; }
    else if (row < Rel)  { mat = w.gate; input = q; offset = Gate; }
    else if (row < Sink) { mat = w.rel;  input = q; offset = Rel; }
    else if (row < KTap) { mat = w.sink; input = q; offset = Sink; }
    else if (row < VTap) { mat = w.ktap; input = k; offset = KTap; }
    else                 { mat = w.vtap; input = v; offset = VTap; }
    project<2304>(mat + (row - offset) * 2304, input, y + row);
}

__global__ void project_output(const B* w, const B* x, B* out) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    project<QWidth>(w + row * QWidth, x, out + row);
}

// Per channel, history[0] holds the previous token's pre-convolution BF16
// projection. Full attention uses backward lag order. Sliding uses Conv1d
// cross-correlation order, with the current token at tap 3.
template<bool Full>
__device__ float convolve(B input, B* history, int channel, const B* coeff, const B* taps) {
    float x[4] = {float(input), float(history[0]), float(history[KVWidth]), float(history[2*KVWidth])};
    history[2*KVWidth] = history[KVWidth];
    history[KVWidth] = history[0];
    history[0] = input;
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if constexpr (Full) {
            float weight = float(coeff[j * KVWidth + channel]) + float(taps[j]);
            sum += __fmul_rn(x[j], weight);
        } else {
            sum += x[3-j] * float(coeff[4 * channel + j]);
        }
    }
    return bf((sum + x[0]) * (Full ? 1.0f/3.0f : 0.44721359549995794f));
}

// One warp per Q, relative, K or V head. The full layers round to BF16
// between clipping and log scaling. K and V are never log scaled.
template<bool Full>
__global__ void prepare(B* y, const B* q_scale, const B* rel_scale,
                        const B* k_conv, const B* v_conv, B* history,
                        B* keys, B* values, const int* position) {
    int lane = threadIdx.x & 31, warp = blockIdx.x;
    int pos = *position;
    bool query = warp < H, relative = warp >= H && warp < 2 * H;
    bool value = warp >= 2 * H + KV;
    int head = query ? warp : relative ? warp - H : (warp - 2 * H) % KV;
    int base = head * (relative ? R : D);
    int slot = Full ? pos : pos % Window;
    B* target = query ? y + Q : relative ? y + Rel :
                (value ? values : keys) + slot * KVWidth;
    float x[4] = {}, sum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32, c = base + d;
        if (relative && d >= R) continue;
        if (query || relative) {
            x[i] = float(target[c]) * float((query ? q_scale : rel_scale)[c]);
        } else {
            x[i] = convolve<Full>(y[(value ? V : K) + c],
                                  history + (value ? 3 * KVWidth : 0) + c, c,
                                  value ? v_conv : k_conv, y + (value ? VTap : KTap) + head * 4);
        }
        sum += x[i] * x[i];
    }
    sum = warp_sum(sum);
    float threshold = relative ? 8.0f : 22.627416997969522f;
    float factor = value ? rsqrtf(sum / D + 1e-6f)
                         : fminf(1.0f, threshold / (sqrtf(sum) + 1e-6f));
    float tau = 1.0f;
    if (Full && (query || relative) && pos >= 8192)
        tau += __fmul_rn(0.1f, logf((pos + 1) / 8192.0f));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        if (!relative || d < R) target[base + d] = __float2bfloat16_rn(bf(x[i] * factor) * tau);
    }
}

template<bool Full>
__device__ int count_at(int pos) { return Full ? pos + 1 : min(pos + 1, Window); }

template<bool Full>
__device__ int slot_at(int first, int i) { return Full ? i : (first + i) % Window; }

// Chronological score order, regardless of the physical wrap point. The
// eager BF16 reference rounds dot, scaled dot, relative bias, and sum.
template<bool Full>
__global__ void scores(const B* keys, const B* bias, const int* position, Scratch* s) {
    int head = blockIdx.y, lane = threadIdx.x & 31;
    int pos = *position, n = count_at<Full>(pos);
    int first = pos + 1 - n;
    for (int i = blockIdx.x * Warps + threadIdx.x / 32; i < n; i += gridDim.x * Warps) {
        int slot = slot_at<Full>(first, i);
        const B* key = keys + slot * KVWidth + (head / 3) * D;
        const B* q = s->projections + Q + head * D;
        float dot = 0;
        #pragma unroll
        for (int d = lane; d < D; d += 32) dot += float(q[d]) * float(key[d]);
        dot = bf(bf(warp_sum(dot)) * 0.08838834764831845f);
        int lag = n - 1 - i;
        if (lag < Window) {
            float rel = lane < R ? float(s->projections[Rel + head * R + lane]) *
                                   float(bias[lane * Window + lag]) : 0.0f;
            dot = bf(dot + bf(warp_sum(rel)));
        }
        if (!lane) s->logits[head][i] = dot;
    }
}

template<bool Max>
__device__ float reduce_block(float x, float* shared) {
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int i = 16; i; i >>= 1) {
        float other = __shfl_down_sync(0xffffffff, x, i);
        x = Max ? fmaxf(x, other) : x + other;
    }
    if (!lane) shared[threadIdx.x / 32] = x;
    __syncthreads();
    x = lane < Warps ? shared[lane] : (Max ? -CUDART_INF_F : 0.0f);
    __syncthreads();
    #pragma unroll
    for (int i = Warps / 2; i; i >>= 1) {
        float other = __shfl_down_sync(0xffffffff, x, i);
        x = Max ? fmaxf(x, other) : x + other;
    }
    return __shfl_sync(0xffffffff, x, 0);
}

template<bool Full>
__global__ void probabilities(Scratch* s, const int* position) {
    __shared__ float shared[Warps];
    int n = count_at<Full>(*position);
    float* a = s->logits[blockIdx.x];
    float sink = float(s->projections[Sink + blockIdx.x]);
    float peak = sink;
    for (int i = threadIdx.x; i < n; i += Threads) peak = fmaxf(peak, a[i]);
    peak = reduce_block<true>(peak, shared);
    float mass = threadIdx.x ? 0.0f : expf(sink - peak);
    for (int i = threadIdx.x; i < n; i += Threads) {
        float x = expf(a[i] - peak);
        mass += x;
        a[i] = x;
    }
    float inv = 1.0f / reduce_block<false>(mass, shared);
    for (int i = threadIdx.x; i < n; i += Threads) a[i] = bf(a[i] * inv);
}

// Each partition processes 512 rows. Short sequences exit unused blocks
// without reading scratch. Long sequences need no position-dependent launches.
constexpr int Chunk = MaxLen / MaxParts;
template<bool Full>
__global__ void mix_values(const B* values, const int* position, Scratch* s) {
    int pos = *position, n = count_at<Full>(pos), begin = blockIdx.x * Chunk;
    if (begin >= n) return;
    const int head = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    __shared__ float partial[Warps][D];
    float sums[4] = {};
    for (int i = begin + warp; i < min(n, begin + Chunk); i += Warps) {
        const B* v = values + slot_at<Full>(pos + 1 - n, i) * KVWidth + (head / 3) * D;
        float prob = s->logits[head][i];
        #pragma unroll
        for (int j = 0; j < 4; ++j) sums[j] += float(v[lane + j * 32]) * prob;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) partial[warp][lane + j * 32] = sums[j];
    __syncthreads();
    if (threadIdx.x < D) {
        float sum = 0;
        #pragma unroll
        for (int i = 0; i < Warps; ++i) sum += partial[i][threadIdx.x];
        s->parts[blockIdx.x][head * D + threadIdx.x] = sum;
    }
}

template<bool Full>
__global__ void apply_gate(Scratch* s, const int* position) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = count_at<Full>(*position);
    float sum = 0;
    for (int i = 0; i * Chunk < n; ++i) sum += s->parts[i][idx];
    float gate = 1.0f / (1.0f + expf(-float(s->projections[Gate + idx])));
    s->gated[idx] = __float2bfloat16_rn(bf(sum) * gate);
}

template<bool Full>
void run_attention(const std::unordered_map<std::string, void*>& weights, int layer,
                   const B* q, const B* k, const B* v, B* out, B* cache, int capacity,
                   const int* position, Scratch* s, cudaStream_t stream) {
    const auto& key = names[layer];
    auto get = [&](const std::string& name) {
        auto p = weights.at(name);
        if (!p || (uintptr_t(p) & 15)) throw std::invalid_argument("invalid attention weight");
        return static_cast<const B*>(p);
    };
    Matrices w{get(key.q), get(key.k), get(key.v), get(key.gate), get(key.rel), get(key.sink),
               Full ? get(key.ktap) : nullptr, Full ? get(key.vtap) : nullptr};
    const B *qs = get(key.qs), *rs = get(key.rs);
    const B *kc = get(key.kc), *vc = get(key.vc);
    const B *bias = get(key.bias), *wo = get(key.out);
    int rows = Full ? capacity : std::min(capacity, Window);
    B* keys = cache + 6 * KVWidth;
    B* values = keys + rows * KVWidth;
    project_inputs<<<(Full ? End : KTap) / Warps, Threads, 0, stream>>>(w, q, k, v, s->projections);
    prepare<Full><<<2 * (H + KV), 32, 0, stream>>>(s->projections, qs, rs, kc, vc,
                                                    cache, keys, values, position);
    dim3 score_grid(std::min(64, (rows + Warps - 1) / Warps), H);
    scores<Full><<<score_grid, Threads, 0, stream>>>(keys, bias, position, s);
    probabilities<Full><<<H, Threads, 0, stream>>>(s, position);
    dim3 mix_grid((rows + Chunk - 1) / Chunk, H);
    mix_values<Full><<<mix_grid, Threads, 0, stream>>>(values, position, s);
    apply_gate<Full><<<QWidth / Threads, Threads, 0, stream>>>(s, position);
    project_output<<<2304 / Warps, Threads, 0, stream>>>(wo, s->gated, out);
}
} // namespace

size_t ink_attention_bytes(int capacity) {
    if (capacity < 1 || capacity > MaxLen) throw std::invalid_argument("attention capacity");
    return sizeof(B) * KVWidth * (6 + 2 * capacity);
}

size_t ink_attention_bytes(int capacity, int layer) {
    if (layer < 0 || layer >= 24) throw std::invalid_argument("attention layer");
    size_t bytes = ink_attention_bytes(capacity);
    return layer % 6 == 5 ? bytes : std::min(bytes, ink_attention_bytes(Window));
}

void ink_attention(const std::unordered_map<std::string, void*>& weights, int layer,
                   const void* q_in, const void* k_in, const void* v_in, void* out,
                   void* cache, int capacity, const int* position, void* scratch,
                   cudaStream_t stream) {
    ink_attention_bytes(capacity, layer);
    if (!q_in || !k_in || !v_in || !out || !cache || !position || !scratch ||
        ((uintptr_t(q_in) | uintptr_t(k_in) | uintptr_t(v_in)) & 15) ||
        ((uintptr_t(cache) | uintptr_t(scratch)) & 255) ||
        (uintptr_t(out) & 1) || (uintptr_t(position) & 3))
        throw std::invalid_argument("invalid attention buffer");
    auto run = layer % 6 == 5 ? run_attention<true> : run_attention<false>;
    run(weights, layer, static_cast<const B*>(q_in), static_cast<const B*>(k_in),
        static_cast<const B*>(v_in), static_cast<B*>(out), static_cast<B*>(cache),
        capacity, position, static_cast<Scratch*>(scratch), stream);
}
