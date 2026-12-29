#include "attention.h"
#include "../head/packed.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

namespace {
using B = __nv_bfloat16;
constexpr int H = 24, KV = 8, D = 128, R = 16, Window = 1024, MaxLen = InkMaxCapacity;
constexpr int QWidth = H * D, KVWidth = KV * D, Chunk = 512, MaxParts = MaxLen / Chunk;
constexpr int History = 6 * KVWidth;
constexpr int Threads = 256, Warps = Threads / 32;

// Segment boundaries for the fused input GEMVs, all multiples of eight rows.
enum Offset {
    Q = 0, K = Q + QWidth, V = K + KVWidth, Gate = V + KVWidth,
    Rel = Gate + QWidth, Sink = Rel + H * R, KTap = Sink + H,
    VTap = KTap + 4 * KV, End = VTap + 4 * KV
};
struct alignas(16) Projected {
    B projections[End];
    B gated[QWidth];
};
// Scores and partial sums are consumed before the next position writes KV.
struct Scratch {
    Projected projected[InkAttentionRows];
    float logits[H][MaxLen];
    float parts[MaxParts][QWidth];
};
static_assert(sizeof(Scratch) <= 8 * 1024 * 1024);
struct Token {
    const B *q, *k, *v;
    B* out;
    const int* position;
};
template<int Count>
struct Batch { Token token[Count]; };
struct Matrix {
    const B* raw;
    const void* packed;
    unsigned tiles;
};
struct Matrices { Matrix q, k, v, gate, rel, sink, ktap, vtap; };
struct alignas(16) Pack { B x[8]; };

// Prebuild the checkpoint keys once. A forward, including graph capture,
// only performs lookups and kernel launches.
struct Names {
    std::string q, k, v, gate, rel, sink, ktap, vtap, qs, rs, kc, vc, bias, out, packed;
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
            p+"rel_logits_proj.proj", p+"wo_ud.weight", p+"_packed12"
        };
    }
    return all;
}();

// Packing and execution share a single per-layer layout. All projections
// consume 2304 columns except the output matrix, which consumes 3072.
enum Projection { Wq, Wk, Wv, Wgate, Wrel, Wsink, Wout, Wktap, Wvtap, NumMatrices };
using ProjectionName = std::string Names::*;
struct ProjectionSpec { ProjectionName name; unsigned tiles; };
constexpr unsigned InputTiles = 2304 / 256;
constexpr ProjectionSpec projections[NumMatrices] = {
    {&Names::q, QWidth * InputTiles}, {&Names::k, KVWidth * InputTiles},
    {&Names::v, KVWidth * InputTiles}, {&Names::gate, QWidth * InputTiles},
    {&Names::rel, H * R * InputTiles}, {&Names::sink, H * InputTiles},
    {&Names::out, 2304 * (QWidth / 256)},
    {&Names::ktap, 4 * KV * InputTiles}, {&Names::vtap, 4 * KV * InputTiles}
};
struct Layout {
    size_t offset[NumMatrices]{}, bytes = 0;
    int count;
    explicit Layout(bool full) : count(full ? NumMatrices : Wktap) {
        for (int i = 0; i < count; ++i) {
            offset[i] = bytes;
            bytes += (ink_pack::bytes(projections[i].tiles) + 255) & ~size_t(255);
        }
    }
};
const Layout sliding_layout(false), full_layout(true);

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int i = 16; i; i >>= 1) x += __shfl_down_sync(0xffffffff, x, i);
    return __shfl_sync(0xffffffff, x, 0);
}

// Use one weight load for all tokens. Each token keeps the same eight lane
// accumulators and reduction order as the one-token kernel.
template<int Width, bool Packed, int Count>
__device__ __forceinline__ void project(Matrix w, unsigned row, const B* (&x)[Count], B* (&out)[Count]) {
    const int lane = threadIdx.x & 31;
    const auto* raw = reinterpret_cast<const Pack*>(w.raw);
    float sums[Count][8] = {};
    #pragma unroll 3
    for (unsigned i = 0; i < Width / 256; ++i) {
        unsigned tile = row * (Width / 256) + i;
        Pack a;
        if constexpr (Packed) a = ink_pack::unpack(w.packed, raw, w.tiles, tile, lane);
        else a = raw[tile * 32 + lane];
        #pragma unroll
        for (int t = 0; t < Count; ++t) {
            const Pack b = reinterpret_cast<const Pack*>(x[t])[i * 32 + lane];
            #pragma unroll
            for (int j = 0; j < 8; ++j) sums[t][j] += float(a.x[j]) * float(b.x[j]);
        }
    }
    #pragma unroll
    for (int t = 0; t < Count; ++t) {
        float total = 0;
        #pragma unroll
        for (float v : sums[t]) total += v;
        total = warp_sum(total);
        if (!lane) *out[t] = __float2bfloat16_rn(total);
    }
}

template<bool Packed, int Count>
__global__ void project_inputs(Matrices w, Batch<Count> batch, Projected* s) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    Matrix mat;
    const B* input[Count];
    B* output[Count];
    int offset;
    if      (row < K)    { mat = w.q;    offset = Q; }
    else if (row < V)    { mat = w.k;    offset = K; }
    else if (row < Gate) { mat = w.v;    offset = V; }
    else if (row < Rel)  { mat = w.gate; offset = Gate; }
    else if (row < Sink) { mat = w.rel;  offset = Rel; }
    else if (row < KTap) { mat = w.sink; offset = Sink; }
    else if (row < VTap) { mat = w.ktap; offset = KTap; }
    else                 { mat = w.vtap; offset = VTap; }
    #pragma unroll
    for (int t = 0; t < Count; ++t) {
        const auto& token = batch.token[t];
        input[t] = (offset == K || offset == KTap) ? token.k :
                   (offset == V || offset == VTap) ? token.v : token.q;
        output[t] = s[t].projections + row;
    }
    project<2304, Packed>(mat, row - offset, input, output);
}

template<bool Packed, int Count>
__global__ void project_output(Matrix w, Batch<Count> batch, const Projected* s) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const B* input[Count];
    B* output[Count];
    #pragma unroll
    for (int t = 0; t < Count; ++t) {
        input[t] = s[t].gated;
        output[t] = batch.token[t].out + row;
    }
    project<QWidth, Packed>(w, row, input, output);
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
__global__ void scores(const B* keys, const B* bias, const int* position, Scratch* s, Projected* p) {
    int head = blockIdx.y, lane = threadIdx.x & 31;
    int pos = *position, n = count_at<Full>(pos);
    int first = pos + 1 - n;
    for (int i = blockIdx.x * Warps + threadIdx.x / 32; i < n; i += gridDim.x * Warps) {
        int slot = slot_at<Full>(first, i);
        const B* key = keys + slot * KVWidth + (head / 3) * D;
        const B* q = p->projections + Q + head * D;
        float dot = 0;
        #pragma unroll
        for (int d = lane; d < D; d += 32) dot += float(q[d]) * float(key[d]);
        dot = bf(bf(warp_sum(dot)) * 0.08838834764831845f);
        int lag = n - 1 - i;
        if (lag < Window) {
            float rel = lane < R ? float(p->projections[Rel + head * R + lane]) *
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
__global__ void probabilities(Scratch* s, const int* position, Projected* p) {
    __shared__ float shared[Warps];
    int n = count_at<Full>(*position);
    float* a = s->logits[blockIdx.x];
    float sink = float(p->projections[Sink + blockIdx.x]);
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
static_assert(MaxLen % Chunk == 0);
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
__global__ void apply_gate(Scratch* s, const int* position, Projected* p) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = count_at<Full>(*position);
    float sum = 0;
    for (int i = 0; i * Chunk < n; ++i) sum += s->parts[i][idx];
    float gate = 1.0f / (1.0f + expf(-float(p->projections[Gate + idx])));
    p->gated[idx] = __float2bfloat16_rn(bf(sum) * gate);
}

template<bool Full, int Count>
void run_attention(const std::unordered_map<std::string, void*>& weights, int layer,
                   Batch<Count> batch, B* cache, int capacity, Scratch* s, cudaStream_t stream,
                   void* history_before_last, B* second_cache) {
    const auto& key = names[layer];
    auto get = [&](const std::string& name) {
        auto p = weights.at(name);
        if (!p || (uintptr_t(p) & 15)) throw std::invalid_argument("invalid attention weight");
        return static_cast<const B*>(p);
    };
    const auto found = weights.find(key.packed);
    auto packed = found == weights.end() ? nullptr : static_cast<const unsigned char*>(found->second);
    const auto& layout = Full ? full_layout : sliding_layout;
    auto matrix = [&](Projection i) {
        const auto& spec = projections[i];
        return Matrix{get(key.*spec.name), packed ? packed + layout.offset[i] : nullptr, spec.tiles};
    };
    Matrices w{matrix(Wq), matrix(Wk), matrix(Wv), matrix(Wgate), matrix(Wrel), matrix(Wsink),
               Full ? matrix(Wktap) : Matrix{}, Full ? matrix(Wvtap) : Matrix{}};
    Matrix wo = matrix(Wout);
    const B *qs = get(key.qs), *rs = get(key.rs);
    const B *kc = get(key.kc), *vc = get(key.vc);
    const B *bias = get(key.bias);
    int rows = Full ? capacity : std::min(capacity, Window);
    dim3 score_grid(std::min(64, (rows + Warps - 1) / Warps), H);
    dim3 mix_grid((rows + Chunk - 1) / Chunk, H);
    // Larger batches keep eight sums per input per lane. Use smaller
    // projection blocks for those register-heavy kernels only.
    constexpr int projWarps = Count > 2 ? 4 : Warps;
    constexpr int blocks = (Full ? End : KTap) / projWarps;
    static_assert((Full ? End : KTap) % projWarps == 0 && 2304 % projWarps == 0);
    if (packed) project_inputs<true><<<blocks, projWarps*32, 0, stream>>>(w, batch, s->projected);
    else project_inputs<false><<<blocks, projWarps*32, 0, stream>>>(w, batch, s->projected);
    // Complete each token's cache reads before preparing the next. This also
    // protects the oldest live slot when a sliding window wraps mid-pair.
    for (int t = 0; t < Count; ++t) {
        B* history = t == 1 && second_cache ? second_cache : cache;
        B* keys = history + History;
        B* values = keys + rows * KVWidth;
        const int* position = batch.token[t].position;
        if (t == Count-1 && history_before_last) {
            auto status = cudaMemcpyAsync(history_before_last, cache, sizeof(B) * History,
                                          cudaMemcpyDeviceToDevice, stream);
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        }
        prepare<Full><<<2 * (H + KV), 32, 0, stream>>>(s->projected[t].projections, qs, rs, kc, vc,
                                                        history, keys, values, position);
        scores<Full><<<score_grid, Threads, 0, stream>>>(keys, bias, position, s, s->projected + t);
        probabilities<Full><<<H, Threads, 0, stream>>>(s, position, s->projected + t);
        mix_values<Full><<<mix_grid, Threads, 0, stream>>>(values, position, s);
        apply_gate<Full><<<QWidth / Threads, Threads, 0, stream>>>(s, position, s->projected + t);
    }
    if (packed) project_output<true><<<2304 / projWarps, projWarps*32, 0, stream>>>(wo, batch, s->projected);
    else project_output<false><<<2304 / projWarps, projWarps*32, 0, stream>>>(wo, batch, s->projected);
}

Token token(const void* q, const void* k, const void* v, void* out, const int* position) {
    if (!q || !k || !v || !out || !position ||
        ((uintptr_t(q) | uintptr_t(k) | uintptr_t(v)) & 15) ||
        (uintptr_t(out) & 1) || (uintptr_t(position) & 3))
        throw std::invalid_argument("invalid attention buffer");
    return {static_cast<const B*>(q), static_cast<const B*>(k), static_cast<const B*>(v),
            static_cast<B*>(out), position};
}

template<int Count>
void dispatch(const std::unordered_map<std::string, void*>& weights, int layer,
              Batch<Count> batch, void* cache, int capacity, void* scratch, cudaStream_t stream,
              void* history_before_last = nullptr, void* second_cache = nullptr) {
    ink_attention_bytes(capacity, layer);
    if (second_cache && (Count != 2 || history_before_last || cache == second_cache ||
                         (uintptr_t(second_cache) & 255)))
        throw std::invalid_argument("invalid second attention cache");
    if (capacity < (second_cache ? 1 : Count) || !cache || !scratch || ((uintptr_t(cache) | uintptr_t(scratch)) & 255))
        throw std::invalid_argument("invalid attention cache or scratch");
    auto run = layer % 6 == 5 ? run_attention<true, Count> : run_attention<false, Count>;
    run(weights, layer, batch, static_cast<B*>(cache), capacity, static_cast<Scratch*>(scratch),
        stream, history_before_last, static_cast<B*>(second_cache));
}
} // namespace

size_t ink_attention_pack_bytes() {
    return 20 * sliding_layout.bytes + 4 * full_layout.bytes;
}

void ink_prepare_attention(std::unordered_map<std::string, void*>& weights,
                           void* packed, cudaStream_t stream) {
    if (!packed || (uintptr_t(packed) & 255))
        throw std::invalid_argument("invalid packed attention storage");
    auto dst = static_cast<unsigned char*>(packed);
    for (unsigned layer = 0; layer < names.size(); ++layer) {
        const auto& key = names[layer];
        const auto& layout = layer % 6 == 5 ? full_layout : sliding_layout;
        for (int i = 0; i < layout.count; ++i) {
            const auto& spec = projections[i];
            auto src = weights.at(key.*spec.name);
            int status = ink_pack::encode(src, dst + layout.offset[i], spec.tiles, stream);
            if (status < 0) throw std::invalid_argument("invalid attention packing input");
            if (status) throw std::runtime_error(cudaGetErrorString(static_cast<cudaError_t>(status)));
        }
        weights.insert_or_assign(key.packed, dst);
        dst += layout.bytes;
    }
}

size_t ink_attention_bytes(int capacity) {
    if (capacity < 1 || capacity > MaxLen) throw std::invalid_argument("attention capacity");
    return sizeof(B) * (History + 2 * size_t(KVWidth) * capacity);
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
    Batch<1> batch{{token(q_in, k_in, v_in, out, position)}};
    dispatch(weights, layer, batch, cache, capacity, scratch, stream);
}

void ink_attention_pair(const std::unordered_map<std::string, void*>& weights, int layer,
                        const void* q0, const void* k0, const void* v0,
                        const void* q1, const void* k1, const void* v1,
                        void* out0, void* out1, void* cache, int capacity,
                        const int* pos0, const int* pos1, void* scratch, cudaStream_t stream,
                        void* history_after_first, void* second_cache) {
    Batch<2> batch{{token(q0, k0, v0, out0, pos0), token(q1, k1, v1, out1, pos1)}};
    dispatch(weights, layer, batch, cache, capacity, scratch, stream, history_after_first, second_cache);
}

template<int Rows>
static void attention_rows(const std::unordered_map<std::string, void*>& weights, int layer,
                           const void* q, const void* k, const void* v, void* out, void* cache,
                           int capacity, const int* positions, void* scratch, cudaStream_t stream,
                           void* history_before_last) {
    Batch<Rows> batch{};
    for (int t = 0; t < Rows; ++t) {
        int i = t*2304;
        batch.token[t] = token(static_cast<const B*>(q)+i, static_cast<const B*>(k)+i,
                               static_cast<const B*>(v)+i, static_cast<B*>(out)+i, positions+t);
    }
    dispatch(weights, layer, batch, cache, capacity, scratch, stream, history_before_last);
}

void ink_attention_block(const std::unordered_map<std::string, void*>& weights, int layer,
                         const void* q, const void* k, const void* v, void* out, void* cache,
                         int capacity, const int* positions, void* scratch, cudaStream_t stream,
                         int rows, void* history_before_last) {
    // Specialize short tails too. Never advance a convolution or KV slot
    // for padding, including at a sliding-window wrap.
    static constexpr decltype(&attention_rows<1>) run[] = {
        attention_rows<1>, attention_rows<2>, attention_rows<3>, attention_rows<4>,
        attention_rows<5>, attention_rows<6>, attention_rows<7>, attention_rows<8>
    };
    static_assert(sizeof(run)/sizeof(*run) == InkAttentionRows);
    if (rows < 1 || rows > InkAttentionRows) throw std::invalid_argument("invalid attention rows");
    run[rows-1](weights, layer, q, k, v, out, cache, capacity, positions, scratch, stream, history_before_last);
}
