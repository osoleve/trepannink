#include "attention.h"
#include "keys.cuh"
#include "../head/packed.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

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
// Bounded scratch, independent of the request length. Prompt keys and
// values are staged until every reader of the old ring has finished.
struct Scratch {
    Projected projected[InkAttentionTile];
    B staged[2][InkAttentionMaxRows * KVWidth];
    float logits[H][MaxLen];
    float parts[MaxParts][QWidth];
};
static_assert(sizeof(Scratch) <= 8 * 1024 * 1024);
static_assert(sizeof(Projected)*InkAttentionMaxRows <= InkAttentionExtra);
static_assert(sizeof(Projected)*InkAttentionWideRows <= InkAttentionWideExtra);
struct Token {
    const B *q, *k, *v;
    B* out;
    const int* position;
};
// Lane addresses are baked into each mask-specific graph. Positions are
// contiguous, while the KV and convolution histories are independent.
struct LaneCaches {
    B* base[4];
    int rows;

    // The slot is uniform across a block. Constant offsets avoid a
    // private copy of the address table for every thread on GB10.
    __device__ __forceinline__ B* at(int i) const {
        return i < 2 ? (i == 0 ? base[0] : base[1]) : (i == 2 ? base[2] : base[3]);
    }
};

// Scalar and paired decode retain independent input and output pointers.
template<int Count>
struct Batch {
    static constexpr int Width = Count;
    static constexpr bool tiled = false;
    Token token[Count];
    __host__ __device__ int size() const { return Count; }
    __device__ int first() const { return 0; }
    __device__ int row() const { return (blockIdx.x * blockDim.x + threadIdx.x) / 32; }
    __device__ int index(int i) const { return i; }
    __device__ Token at(int i) const { return token[i]; }
};

// One block projects one weight row across the prompt. A warp computes
// two or four positions. Unused loads clamp to the last valid input.
template<int Positions>
struct Prompt {
    static constexpr int Width = Positions;
    static constexpr bool tiled = true;
    Token base;
    int rows;
    Projected* extra;
    bool fast;
    B* snapshot=nullptr;
    int cut=0;
    bool fresh=false;
    int live_end=0;
    bool linear_continuation=false;
    __host__ __device__ int size() const { return rows; }
    __device__ int first() const { return (threadIdx.x / 32) * Width; }
    __device__ int row() const { return blockIdx.x; }
    __device__ int index(int i) const { return min(first()+i, rows-1); }
    __device__ Token at(int i) const {
        int offset = 2304 * index(i);
        return {base.q+offset, base.k+offset, base.v+offset, base.out+offset, base.position};
    }
};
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
template<int Width, bool Packed, bool Tiled, int Count>
__device__ __forceinline__ void project(Matrix w, unsigned row, const B* (&x)[Count], B* (&out)[Count], int active) {
    const int lane = threadIdx.x & 31;
    const auto* raw = reinterpret_cast<const Pack*>(w.raw);
    // One load and lossless unpack per packed weight tile. Every warp
    // reaches the barrier, including the warp with a single live position.
    __shared__ Pack decoded[Tiled ? Width / 8 : 1];
    if constexpr (Tiled) {
        for (unsigned i = threadIdx.x / 32; i < Width / 256; i += blockDim.x / 32) {
            unsigned tile = row * (Width / 256) + i;
            Pack a;
            if constexpr (Packed) a = ink_pack::unpack(w.packed, raw, w.tiles, tile, lane);
            else a = raw[tile * 32 + lane];
            decoded[i * 32 + lane] = a;
        }
        __syncthreads();
    }
    float sums[Count][8] = {};
    #pragma unroll (Tiled ? 12 : 3)
    for (unsigned i = 0; i < Width / 256; ++i) {
        unsigned tile = row * (Width / 256) + i;
        Pack a;
        if constexpr (Tiled) a = decoded[i * 32 + lane];
        else if constexpr (Packed) a = ink_pack::unpack(w.packed, raw, w.tiles, tile, lane);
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
        if (!lane && (!Tiled || t < active)) *out[t] = __float2bfloat16_rn(total);
    }
}

template<bool Packed, class Group>
__global__ void project_inputs(Matrices w, Group batch, Projected* s) {
    constexpr int Count = Group::Width;
    const int row = batch.row();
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
        const auto token = batch.at(t);
        input[t] = (offset == K || offset == KTap) ? token.k :
                   (offset == V || offset == VTap) ? token.v : token.q;
        output[t] = s[batch.index(t)].projections + row;
    }
    project<2304, Packed, Group::tiled>(mat, row - offset, input, output, batch.size()-batch.first());
}

template<bool Packed, class Group>
__global__ void project_output(Matrix w, Group batch, const Projected* s) {
    constexpr int Count = Group::Width;
    const int row = batch.row();
    const B* input[Count];
    B* output[Count];
    #pragma unroll
    for (int t = 0; t < Count; ++t) {
        input[t] = s[batch.index(t)].gated;
        output[t] = batch.at(t).out + row;
    }
    project<QWidth, Packed, Group::tiled>(w, row, input, output, batch.size()-batch.first());
}

// Four adjacent lanes read 32 BF16 columns, eight per lane. The two MMAs
// use the low and high halves of each lane in turn, with the same K
// permutation for both inputs. Together they compute a 16 x 8 x 32 tile.
__device__ __forceinline__ void mma32(float (&d)[4], uint4 lo, uint4 hi, uint4 b) {
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(h ? lo.z : lo.x), "r"(h ? hi.z : hi.x),
                       "r"(h ? lo.w : lo.y), "r"(h ? hi.w : hi.y),
                       "r"(h ? b.z : b.x), "r"(h ? b.w : b.y));
}

// Warp tile of 16 or 32 prompt positions by 16 channels.
template<int Width, int Stride, int Rows>
__device__ __forceinline__ void project_mma(const B* weight, const B* input,
                                           Prompt<4> batch, Projected* p, int row, int channels) {
    int lane = threadIdx.x & 31, group = lane / 4, col = (lane % 4) * 8;
    float sum[Rows/16][2][4] = {};
    #pragma unroll 2
    for (int k = 0; k < Width; k += 32) {
        uint4 a[Rows/8], b[2];
        #pragma unroll
        for (int i = 0; i < Rows/8; ++i)
            a[i] = *reinterpret_cast<const uint4*>(input + min(group+8*i,batch.rows-1)*Stride + k + col);
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            b[j] = *reinterpret_cast<const uint4*>(weight + (group+(channels > 8 ? 8*j : 0))*Width + k + col);
        #pragma unroll
        for (int i = 0; i < Rows/16; ++i) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) mma32(sum[i][j], a[2*i], a[2*i+1], b[j]);
        }
    }
    #pragma unroll
    for (int i = 0; i < Rows/8; ++i) {
        int t = group + 8*i;
        if (t >= batch.rows) continue;
        B* dst = Width == 2304 ? p[t].projections : batch.base.out + t*2304;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int c = 8*j + 2*(lane%4);
            if (c >= channels) continue;
            float* pair = sum[i/2][j] + 2*(i%2);
            dst[row+c] = __float2bfloat16_rn(pair[0]);
            dst[row+c+1] = __float2bfloat16_rn(pair[1]);
        }
    }
}

template<bool Full, int Rows>
__global__ void inputs_mma(Matrices w, Prompt<4> batch, Projected* p) {
    int row = 16 * ((blockIdx.x * blockDim.x + threadIdx.x) / 32);
    // Sink has only 24 channels. Pad its final warp by eight in the launch
    // grid and repeat the last eight rows for the unused weight loads.
    if (row >= KTap) row -= 8;
    if (row >= (Full ? End : KTap)) return;
    const B* x = batch.base.q;
    const B* weight;
    int count = 16;
    if      (row < K)    weight = w.q.raw + row*2304;
    else if (row < V)    { weight = w.k.raw + (row-K)*2304; x = batch.base.k; }
    else if (row < Gate) { weight = w.v.raw + (row-V)*2304; x = batch.base.v; }
    else if (row < Rel)  weight = w.gate.raw + (row-Gate)*2304;
    else if (row < Sink) weight = w.rel.raw + (row-Rel)*2304;
    else if (row < KTap) {
        weight = w.sink.raw + (row-Sink)*2304;
        count = KTap-row;
    }
    else if (row < VTap) { weight = w.ktap.raw + (row-KTap)*2304; x = batch.base.k; }
    else                 { weight = w.vtap.raw + (row-VTap)*2304; x = batch.base.v; }
    project_mma<2304,2304,Rows>(weight, x, batch, p, row, count);
}

template<int Rows>
__global__ void output_mma(Matrix w, Prompt<4> batch, Projected* p) {
    int row = 16 * ((blockIdx.x * blockDim.x + threadIdx.x) / 32);
    project_mma<QWidth,sizeof(Projected)/sizeof(B),Rows>(w.raw + row*QWidth, p->gated, batch, p, row, 16);
}

// Per channel, history[0] holds the previous token's pre-convolution BF16
// projection. Full attention uses backward lag order. Sliding uses Conv1d
// cross-correlation order, with the current token at tap 3.
template<bool Full, bool Tile>
__device__ float convolve(B input, B* history, int channel, const B* coeff, const B* taps,
                          const Projected* p, int t, int base) {
    // A tile reads immutable pre-tile history and earlier projections.
    // The single-position path still shifts history in place.
    float x[4] = {float(input)};
    #pragma unroll
    for (int lag = 1; lag <= 3; ++lag)
        x[lag] = Tile && lag <= t ? float(p[t-lag].projections[base+channel])
                                  : float(history[(lag-1-t)*KVWidth]);
    if constexpr (!Tile) {
        history[2*KVWidth] = history[KVWidth];
        history[KVWidth] = history[0];
        history[0] = input;
    }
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
template<bool Full, bool Tile=false, bool Lanes=false, bool PackedKey=false>
__global__ void prepare(B* y, const B* q_scale, const B* rel_scale,
                        const B* k_conv, const B* v_conv, B* history,
                        B* keys, B* values, const int* position, Projected* p = nullptr, LaneCaches lanes = {}) {
    int t = Tile ? blockIdx.y : 0;
    if constexpr (Lanes) {
        // A lane index selects a sequence, never a convolution lag.
        int slot = blockIdx.y;
        history = lanes.at(slot);
        keys = history + History;
        values = keys + lanes.rows * KVWidth;
        y = p[slot].projections;
        position += slot;
    }
    if constexpr (Tile) {
        y = p[t].projections;
        position += t;
        keys += t*KVWidth;
        values += t*KVWidth;
    }
    int lane = threadIdx.x & 31, warp = blockIdx.x;
    int pos = *position;
    bool query = warp < H, relative = warp >= H && warp < 2 * H;
    bool value = warp >= 2 * H + KV;
    int head = query ? warp : relative ? warp - H : (warp - 2 * H) % KV;
    int base = head * (relative ? R : D);
    int slot = Tile ? 0 : Full ? pos : pos % Window;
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
            x[i] = convolve<Full, Tile>(y[(value ? V : K) + c],
                                  history + (value ? 3 * KVWidth : 0) + c, c,
                                  value ? v_conv : k_conv, y + (value ? VTap : KTap) + head * 4,
                                  p, t, value ? V : K);
        }
        sum += x[i] * x[i];
    }
    sum = warp_sum(sum);
    float threshold = relative ? 8.0f : 22.627416997969522f;
    float factor = value ? rsqrtf(sum / D + 1e-6f)
                         : fminf(1.0f, threshold / (sqrtf(sum) + 1e-6f));
    float tau = 1.0f;
    if constexpr (PackedKey) {
        static_assert(Lanes && !Tile && KV==ink_keys::Heads && D==ink_keys::Width);
        if (!query && !relative && !value) {
            B packet[4];
            #pragma unroll
            for (int i=0;i<4;i++) packet[i]=__float2bfloat16_rn(x[i]*factor);
            auto tag=ink_keys::tags(history,lanes.rows)+slot*KV+head;
            ink_keys::put_head(target+base,tag,lane,packet);
            return;
        }
    }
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
template<bool Full, bool Tile=false>
__global__ void scores(const B* keys, const B* bias, const int* position, Scratch* s, Projected* p, int stride=0) {
    int t = Tile ? blockIdx.z : 0;
    position += t;
    p += t;
    int head = blockIdx.y, lane = threadIdx.x & 31;
    int pos = *position, n = count_at<Full>(pos);
    int first = pos + 1 - n;
    for (int i = blockIdx.x * Warps + threadIdx.x / 32; i < n; i += gridDim.x * Warps) {
        int slot = slot_at<Full>(first, i);
        const B* key = keys + slot * KVWidth;
        if (Tile && n-1-i <= t) key = s->staged[0] + (t-(n-1-i))*KVWidth;
        key += (head/3)*D;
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
        if (!lane) s->logits[head][t*stride+i] = dot;
    }
}

// One warp owns a key row and all three query heads that attend to it.
// Accumulate each dot in the same component order as scalar decode.
template<bool Full, bool PackedKey=false>
__global__ void lane_scores(LaneCaches lanes, const B* bias, const int* pos, Scratch* s) {
    int t=blockIdx.z, lane=threadIdx.x & 31, h=3*blockIdx.y;
    const B* keys=lanes.at(t)+History+blockIdx.y*D;
    const B* y=s->projected[t].projections;
    int n=count_at<Full>(pos[t]), first=pos[t]+1-n;
    float query[3][4], relative[3];
    #pragma unroll
    for(int j=0;j<3;j++) {
        #pragma unroll
        for(int k=0;k<4;k++) query[j][k]=float(y[Q+(h+j)*D+lane+k*32]);
        relative[j]=lane<R ? float(y[Rel+(h+j)*R+lane]) : 0.f;
    }
    for (int i=blockIdx.x*Warps+threadIdx.x/32;i<n;i+=gridDim.x*Warps) {
        const B* key=keys+slot_at<Full>(first,i)*KVWidth;
        int lag=n-1-i;
        float rel=lag<Window && lane<R ? float(bias[lane*Window+lag]) : 0.f;
        B decoded[4];
        if constexpr (PackedKey) {
            auto tag=ink_keys::tags(lanes.at(t),lanes.rows)+slot_at<Full>(first,i)*KV+blockIdx.y;
            ink_keys::get_head(key,tag,lane,decoded);
        }
        float sum[3]={};
        #pragma unroll
        for(int k=0;k<4;k++) {
            float v=float(PackedKey ? decoded[k] : key[lane+k*32]);
            #pragma unroll
            for(int j=0;j<3;j++) sum[j]+=v*query[j][k];
        }
        #pragma unroll
        for(int j=0;j<3;j++) {
            float dot=bf(bf(warp_sum(sum[j]))*0.08838834764831845f);
            if(lag<Window) dot=bf(dot+bf(warp_sum(rel*relative[j])));
            if(!lane) s->logits[h+j][t*lanes.rows+i]=dot;
        }
    }
}

// Compute a whole query tile against the same absolute key positions.
// Each warp computes 16 keys x 8 queries. Sliding windows may have
// different starts, so mask and index each result in chronological order.
template<bool Full>
__global__ void tile_scores(const B* keys, const int* position, Scratch* s, Projected* p,
                            int stride, int length) {
    int head = blockIdx.y, lane = threadIdx.x & 31, group = lane/4;
    int t0 = blockIdx.z * 8;
    int first = position[0]+1-count_at<Full>(position[0]);
    int last = position[min(length-1,t0+7)];
    int base = first + 16*(blockIdx.x*Warps + threadIdx.x/32);
    if (base > last) return;
    const B* key[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int at = min(base + group + 8*i, last);
        key[i] = at >= position[0] ? s->staged[0] + (at-position[0])*KVWidth
                                   : keys + (Full ? at : at%Window)*KVWidth;
        key[i] += (head/3)*D + 8*(lane%4);
    }
    const B* q = p[min(length-1,t0+group)].projections + head*D + 8*(lane%4);
    float d[4] = {};
    #pragma unroll
    for (int k = 0; k < D; k += 32) {
        uint4 lo = *reinterpret_cast<const uint4*>(key[0]+k);
        uint4 hi = *reinterpret_cast<const uint4*>(key[1]+k);
        uint4 b = *reinterpret_cast<const uint4*>(q+k);
        mma32(d, lo, hi, b);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int t = t0 + (lane%4)*2 + j%2;
        int at = base + group + 8*(j/2);
        int pos = position[0]+t;
        int idx = at - (pos+1-count_at<Full>(pos));
        if (t < length && idx >= 0 && at <= pos)
            s->logits[head][t*stride+idx] = bf(bf(d[j]) * 0.08838834764831845f);
    }
}

// A warp scores 16 adjacent queries against 32 keys. Put the keys
// on the column side so adjacent lanes store adjacent score pairs.
template<bool Full>
__global__ void prompt_scores(const B* keys, const int* position, Scratch* s, Projected* p,
                              int stride, int length) {
    int head=blockIdx.y, lane=threadIdx.x%32, group=lane/4, col=8*(lane%4);
    int t0=blockIdx.z*16, start=position[0], last=start+min(length,t0+16)-1;
    int first=start+t0+1-count_at<Full>(start+t0);
    int base=first+32*(blockIdx.x*4+threadIdx.x/32);
    if(base>last) return;
    const B *q[2], *key[4];
    #pragma unroll
    for(int j=0;j<2;j++) q[j]=p[min(length-1,t0+group+8*j)].projections+head*D+col;
    #pragma unroll
    for(int j=0;j<4;j++) {
        int at=min(last,base+group+8*j);
        key[j]=(at>=start ? s->staged[0]+(at-start)*KVWidth
                         : keys+(Full ? at : at%Window)*KVWidth)+(head/3)*D+col;
    }
    float d[4][4]={};
    #pragma unroll
    for(int k=0;k<D;k+=32) {
        uint4 a=*reinterpret_cast<const uint4*>(q[0]+k);
        uint4 b=*reinterpret_cast<const uint4*>(q[1]+k);
        #pragma unroll
        for(int j=0;j<4;j++) mma32(d[j],a,b,*reinterpret_cast<const uint4*>(key[j]+k));
    }
    #pragma unroll
    for(int j=0;j<2;j++) {
        int t=t0+group+8*j;
        int pos=start+t, oldest=pos+1-count_at<Full>(pos);
        #pragma unroll
        for(int i=0;i<4;i++) {
            #pragma unroll
            for(int h=0;h<2;h++) {
                int at=base+8*i+2*(lane%4)+h;
                if(t<length && at>=oldest && at<=pos)
                    s->logits[head][t*stride+at-oldest]=bf(bf(d[i][2*j+h])*0.08838834764831845f);
            }
        }
    }
}

// One lane per lag gives contiguous loads of each relative bias row.
// Match the exact reduction tree of warp_sum over 16 nonzero lanes.
template<bool Full>
__global__ void add_relative(const B* bias, const int* position, Scratch* s, Projected* p, int stride) {
    int head = blockIdx.y, t = blockIdx.z, lag = blockIdx.x*Threads+threadIdx.x;
    int n = count_at<Full>(position[t]);
    if (lag >= n) return;
    float a[R];
    #pragma unroll
    for (int j = 0; j < R; ++j)
        a[j] = __fmul_rn(float(p[t].projections[Rel+head*R+j]),float(bias[j*Window+lag]));
    #pragma unroll
    for (int step = R/2; step; step /= 2) {
        #pragma unroll
        for (int j = 0; j < step; ++j) a[j] += a[j+step];
    }
    float& score = s->logits[head][t*stride+n-1-lag];
    score = bf(score + bf(a[0]));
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

template<bool Full, bool Tile=false>
__global__ void probabilities(Scratch* s, const int* position, Projected* p, int stride=0) {
    int t = Tile ? blockIdx.z : 0;
    position += t;
    p += t;
    __shared__ float shared[Warps];
    int n = count_at<Full>(*position);
    float* a = s->logits[blockIdx.x] + t*stride;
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

// Keep the sliding attention scores live across the relative bias,
// peak and mass reductions. Preserve the original per-lane sum order.
__global__ void sliding_probabilities(const B* bias, const int* position, Scratch* s,
                                      const Projected* p, int stride) {
    int head=blockIdx.x, t=blockIdx.z;
    int n=count_at<false>(position[t]);
    float* a=s->logits[head]+t*stride;
    float sink=float(p[t].projections[Sink+head]);
    __shared__ float shared[Warps];
    float rel[R];
    #pragma unroll
    for(int j=0;j<R;j++) rel[j]=float(p[t].projections[Rel+head*R+j]);
    float vals[Window/Threads];
    float peak=sink;
    #pragma unroll
    for(int z=0;z<Window/Threads;z++) {
        int i=threadIdx.x+z*Threads;
        vals[z]=-CUDART_INF_F;
        if(i<n) {
            float sum[R];
            #pragma unroll
            for(int j=0;j<R;j++) sum[j]=__fmul_rn(rel[j],float(bias[j*Window+n-1-i]));
            #pragma unroll
            for(int step=R/2;step;step/=2) {
                #pragma unroll
                for(int j=0;j<step;j++) sum[j]+=sum[j+step];
            }
            vals[z]=bf(a[i]+bf(sum[0]));
            peak=fmaxf(peak,vals[z]);
        }
    }
    peak=reduce_block<true>(peak,shared);
    float mass=threadIdx.x ? 0.f : expf(sink-peak);
    #pragma unroll
    for(int z=0;z<Window/Threads;z++) {
        vals[z]=expf(vals[z]-peak);
        mass+=vals[z];
    }
    float inv=1.f/reduce_block<false>(mass,shared);
    #pragma unroll
    for(int z=0;z<Window/Threads;z++) {
        int i=threadIdx.x+z*Threads;
        if(i<n) a[i]=bf(vals[z]*inv);
    }
}

// Each partition processes 512 rows. Short sequences exit unused blocks
// without reading scratch. Long sequences need no position-dependent launches.
static_assert(MaxLen % Chunk == 0);
template<bool Full, bool Tile=false>
__global__ void mix_values(const B* values, const int* position, Scratch* s, int stride=0) {
    int t = Tile ? blockIdx.z : 0;
    position += t;
    int pos = *position, n = count_at<Full>(pos), begin = blockIdx.x * Chunk;
    if (begin >= n) return;
    const int head = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    __shared__ float partial[Warps][D];
    float sums[4] = {};
    for (int i = begin + warp; i < min(n, begin + Chunk); i += Warps) {
        const B* v = values + slot_at<Full>(pos + 1 - n, i) * KVWidth;
        if (Tile && n-1-i <= t) v = s->staged[1] + (t-(n-1-i))*KVWidth;
        v += (head/3)*D;
        float prob = s->logits[head][t*stride+i];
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
        s->parts[blockIdx.x + t*gridDim.x][head * D + threadIdx.x] = sum;
    }
}

// Each warp reads a contiguous four-channel packet once per lane.
// Keep both the order of keys within each warp and the final reduction.
template<bool Full>
__global__ void vector_mix(const B* values, const int* position, Scratch* s, LaneCaches lanes = {}) {
    int t=blockIdx.z;
    position+=t;
    if (!values) values=lanes.at(t)+History+lanes.rows*KVWidth;
    int pos=*position, n=count_at<Full>(pos), begin=blockIdx.x*Chunk;
    if(begin>=n) return;
    const int head=blockIdx.y, lane=threadIdx.x & 31, warp=threadIdx.x/32;
    __shared__ __align__(16) float partial[Warps][D];
    float sums[4]={};
    #pragma unroll 4
    for(int i=begin+warp;i<min(n,begin+Chunk);i+=Warps) {
        const B* v=values+slot_at<Full>(pos+1-n,i)*KVWidth+(head/3)*D;
        uint2 packet=reinterpret_cast<const uint2*>(v)[lane];
        B x[4];
        memcpy(x,&packet,sizeof(packet));
        float prob=s->logits[head][t*lanes.rows+i];
        #pragma unroll
        for(int j=0;j<4;++j) sums[j]+=float(x[j])*prob;
    }
    *reinterpret_cast<float4*>(&partial[warp][lane*4])=make_float4(sums[0],sums[1],sums[2],sums[3]);
    __syncthreads();
    if(threadIdx.x<D) {
        float sum=0;
        #pragma unroll
        for(int i=0;i<Warps;++i) sum+=partial[i][threadIdx.x];
        s->parts[blockIdx.x+t*gridDim.x][head*D+threadIdx.x]=sum;
    }
}

// Align chunks by absolute position. At a sliding wrap the final chunk
// covers the additional new keys, masking expired and future positions.
// A warp handles 16 adjacent queries and 32 feature channels. Read four
// adjacent uint4 slices per value row. The padded shared stride lets each
// ldmatrix reuse the same 16 probabilities for four sets of eight channels.
template<bool Full>
__global__ void tile_mix(const B* values, const int* position, Scratch* s, int stride, int length) {
    constexpr int groupWarps = 4;
    static_assert(Window == 2*Chunk && D == groupWarps*32);
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    int head = blockIdx.y, t0 = blockIdx.z*16;
    int channel = warp*32;
    int pos = position[t0], last = position[min(t0+16,length)-1];
    int first = pos + 1 - count_at<Full>(pos);
    int begin = first + blockIdx.x*Chunk;
    if (begin > last) return;
    int end = min(last+1,begin+Chunk);
    if (!Full && blockIdx.x == Window/Chunk-1) end = last+1;
    __shared__ uint4 buffer[groupWarps][16][5];
    float d[4][4] = {};
    #pragma unroll 2
    for (int k = begin; k < end; k += 16) {
        #pragma unroll
        for (int i=0; i<2; ++i) {
            int row = lane/4 + 8*i;
            int at = min(k+row, end-1);
            const B* v = at >= position[0] ? s->staged[1] + (at-position[0])*KVWidth
                                          : values + (Full ? at : at%Window)*KVWidth;
            buffer[warp][row][lane%4] = *reinterpret_cast<const uint4*>(v+(head/3)*D+channel+8*(lane%4));
        }
        unsigned a[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int t = t0 + lane/4 + 8*(i%2);
            int key = k + 8*(i/2) + 2*(lane%4);
            int idx = key - (position[0]+t+1-count_at<Full>(position[0]+t));
            float pair[2];
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                pair[j] = t < length && idx+j >= 0 && key+j <= position[0]+t && key+j < end
                    ? s->logits[head][t*stride+idx+j] : 0.0f;
            __nv_bfloat162 z = __floats2bfloat162_rn(pair[0],pair[1]);
            a[i] = __bfloat16_as_ushort(z.x) | (unsigned(__bfloat16_as_ushort(z.y)) << 16);
        }
        __syncwarp();
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            unsigned ptr = __cvta_generic_to_shared(&buffer[warp][lane%16][2*h+lane/16]);
            unsigned b[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(ptr) : "memory");
            #pragma unroll
            for (int i=0; i<2; ++i) {
                float* r = d[2*h+i];
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(r[0]), "+f"(r[1]), "+f"(r[2]), "+f"(r[3])
                             : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[i*2]), "r"(b[i*2+1]));
            }
        }
        __syncwarp();
    }
    #pragma unroll
    for (int i=0; i<4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int t = t0 + lane/4 + 8*(j/2), c = channel + 8*i + 2*(lane%4) + j%2;
            if (t < length) s->parts[blockIdx.x+t*gridDim.x][head*D+c] = d[i][j];
        }
    }
}

// For full attention, reuse each value across four adjacent queries.
template<int Count>
__global__ void full_mix(const B* values, const int* position, Scratch* s, int stride, int length) {
    int head = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    int t0 = blockIdx.z * Count, pos = position[t0];
    int last = position[min(t0+Count,length)-1];
    int begin = blockIdx.x*Chunk;
    if (begin > last) return;
    int end = min(last+1,begin+Chunk);
    float sums[Count][4] = {};
    for (int at = begin+warp; at < end; at += Warps) {
        const B* v = at >= position[0] ? s->staged[1] + (at-position[0])*KVWidth
                                      : values + at*KVWidth;
        v += (head/3)*D;
        float val[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) val[j] = float(v[lane + j*32]);
        #pragma unroll
        for (int i = 0; i < Count; ++i) {
            float prob = t0+i < length && at <= pos+i ?
                         s->logits[head][(t0+i)*stride+at] : 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) sums[i][j] += val[j] * prob;
        }
    }
    __shared__ float partial[Count][Warps][D];
    #pragma unroll
    for (int i = 0; i < Count; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) partial[i][warp][lane+j*32] = sums[i][j];
    __syncthreads();
    for (int d = threadIdx.x; d < Count*D; d += Threads) {
        int i = d/D, c = d%D;
        if (t0+i >= length) break;
        float sum = 0;
        #pragma unroll
        for (int w = 0; w < Warps; ++w) sum += partial[i][w][c];
        s->parts[blockIdx.x+(t0+i)*gridDim.x][head*D+c] = sum;
    }
}

template<bool Full, bool Tile=false>
__global__ void apply_gate(Scratch* s, const int* position, Projected* p, int stride=0) {
    int t = Tile ? blockIdx.z : 0;
    position += t;
    p += t;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = count_at<Full>(*position);
    float sum = 0;
    for (int i = 0; i * Chunk < n; ++i) sum += s->parts[i + t*stride][idx];
    float gate = 1.0f / (1.0f + expf(-float(p->projections[Gate + idx])));
    p->gated[idx] = __float2bfloat16_rn(bf(sum) * gate);
}

// Sliding layers prepend the chronological tail of the old ring. Full
// layers can use their append-only cache directly, even at 65,536 rows.
constexpr int Stripe=256;
struct Linear {
    B staged[2][(InkAttentionWideRows+Window)*KVWidth];
    B score[H*Stripe*InkAttentionWideRows];
};
static_assert(sizeof(Projected)*InkAttentionWideRows+sizeof(Linear)<=InkAttentionWideExtra);
static_assert(Window+Stripe<=InkAttentionWideRows && Stripe*InkAttentionWideRows>=MaxLen);

__global__ void gather_ring(const B* keys, const B* values, Linear* dst, int first) {
    int row=blockIdx.x, plane=blockIdx.y;
    const B* src=(plane ? values : keys)+((first+row)%Window)*KVWidth;
    B* out=dst->staged[plane]+row*KVWidth;
    reinterpret_cast<Pack*>(out)[threadIdx.x]=reinterpret_cast<const Pack*>(src)[threadIdx.x];
}

// A zero column bound selects the long full-attention path. Its scaled
// logits are already BF16, so spill them into the score slab until the
// reductions finish instead of reserving registers for the entire context.
template<bool Full, int Columns>
__global__ void normalize_stripe(const B* bias, const Projected* p, B* scores,
                                 int n, int width, int lead) {
    int h=blockIdx.x,t=blockIdx.y,tid=threadIdx.x;
    const B* x=p[t].projections;
    B* a=scores+(h*n+t)*width;
    __shared__ float shared[Warps];
    float sink=x[Sink+h], peak=sink;
    float rel[R];
    #pragma unroll
    for(int j=0;j<R;j++) rel[j]=float(x[Rel+h*R+j]);
    const int limit=Columns ? Columns : width;
    float z[Columns ? Columns/Threads : 1];
    #pragma unroll
    for(int i=tid;i<limit;i+=Threads) {
        int lag=lead+t-i;
        float v=-CUDART_INF_F;
        if(lag>=0 && (Full || lag<Window)) {
            v=bf(float(a[i])*0.08838834764831845f);
            if(lag<Window) {
                float dot=0;
                #pragma unroll
                for(int r=0;r<R;r++) dot=fmaf(rel[r],float(bias[r*Window+lag]),dot);
                v=bf(v+bf(dot));
            }
        }
        if constexpr (Columns) z[i/Threads]=v;
        else a[i]=B(v);
        peak=fmaxf(peak,v);
    }
    peak=reduce_block<true>(peak,shared);
    float mass=tid ? 0.f : expf(sink-peak);
    #pragma unroll
    for(int i=tid;i<limit;i+=Threads) {
        if constexpr (Columns) {
            z[i/Threads]=expf(z[i/Threads]-peak);
            mass+=z[i/Threads];
        } else mass+=expf(float(a[i])-peak);
    }
    float inv=1.f/reduce_block<false>(mass,shared);
    #pragma unroll
    for(int i=tid;i<limit;i+=Threads) {
        if constexpr (Columns) {
            if(i<width) a[i]=B(z[i/Threads]*inv);
        } else a[i]=B(expf(float(a[i])-peak)*inv);
    }
}

__global__ void scale_output(Projected* p) {
    auto& row=p[blockIdx.y];
    int i=blockIdx.x*Threads+threadIdx.x;
    row.gated[i]=float(row.gated[i])*(1.f/(1.f+expf(-float(row.projections[Gate+i]))));
}

template<bool Full>
void attend_linear(const B* bias,Projected* p,const B* keys,const B* values,B* scores,
                   int N,int prefix,cublasHandle_t handle,cudaStream_t stream) {
    constexpr int pitch=sizeof(Projected)/sizeof(B);
    const float one=1,zero=0;
    int stripe=Stripe;
    if constexpr (Full)
        while(stripe*(prefix+N)>Stripe*InkAttentionWideRows) stripe/=2;
    for(int t=0;t<N;t+=stripe) {
        int n=std::min(N-t,stripe);
        int start=Full ? 0 : std::max(0,prefix+t-Window);
        int lead=prefix+t-start, width=lead+n;
        auto batched=[&](bool score) {
            for(int g=0;g<H/KV;g++) {
                auto key=(score ? keys : values)+start*KVWidth;
                auto prob=scores+g*n*width;
                auto status=cublasGemmStridedBatchedEx(handle,score ? CUBLAS_OP_T : CUBLAS_OP_N,CUBLAS_OP_N,
                    score ? width : D,n,score ? D : width,&one,key,CUDA_R_16BF,KVWidth,D,
                    score ? p[t].projections+g*D : prob,CUDA_R_16BF,score ? pitch : width,
                    score ? 3*D : 3*n*width,&zero,score ? prob : p[t].gated+g*D,CUDA_R_16BF,
                    score ? width : pitch,score ? 3*n*width : 3*D,KV,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
                if(status!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(status));
            }
        };
        batched(true);
        if(width>InkAttentionWideRows)
            normalize_stripe<true,0><<<dim3(H,n),Threads,0,stream>>>(bias,p+t,scores,n,width,lead);
        else
            normalize_stripe<Full,Full ? InkAttentionWideRows : Window+Stripe><<<dim3(H,n),Threads,0,stream>>>(
                bias,p+t,scores,n,width,lead);
        batched(false);
    }
    scale_output<<<dim3(QWidth/Threads,N),Threads,0,stream>>>(p);
}

// The new KV rows stay in scratch during attention. Older queries can
// still see the old contents of every sliding slot. After the last read,
// publish the rows and reconstruct both convolution histories from raw
// projections. Copy oldest first for a tile shorter than three positions.
template<bool Full, bool Snapshot=false, class Stage=Scratch>
__global__ void commit_tile(B* keys, B* values, const int* pos, const Stage* s, const Projected* p,
                            B* history, B* undo, B* snapshot=nullptr, int cut=0, int rows=0,
                            int staged_start=0) {
    int t = blockIdx.x;
    if (t == 0) {
        int length = gridDim.x;
        int base = blockIdx.y ? V : K;
        int offset = blockIdx.y * 3 * KVWidth;
        for (int c = threadIdx.x; c < KVWidth; c += blockDim.x) {
            #pragma unroll
            for (int lag = 3; lag > 0; --lag) {
                int dst = offset + (lag-1)*KVWidth + c;
                int step = length - lag;
                if (undo) undo[dst] = step > 0 ? p[step-1].projections[base+c] : history[offset-step*KVWidth+c];
                history[dst] = step >= 0 ? p[step].projections[base+c] : history[offset+(-step-1)*KVWidth+c];
            }
        }
    }
    int slot = Full ? pos[t] : pos[t] % Window;
    const B* from = s->staged[blockIdx.y] + (staged_start+t)*KVWidth;
    B* to = (blockIdx.y ? values : keys) + slot*KVWidth;
    if (int(gridDim.x)-t<=Window || Full)
        reinterpret_cast<Pack*>(to)[threadIdx.x] = reinterpret_cast<const Pack*>(from)[threadIdx.x];
    if constexpr (Snapshot) {
        // Only the last writer to each slot before the cut can publish.
        // The live ring can wrap again during the rest of this same tile.
        unsigned lag=cut-1-pos[t];
        if (lag<unsigned(rows)) {
            B* dst=snapshot+History+(blockIdx.y*rows+slot)*KVWidth;
            reinterpret_cast<Pack*>(dst)[threadIdx.x]=reinterpret_cast<const Pack*>(from)[threadIdx.x];
        }
        if (lag<3) {
            B* dst=snapshot+(3*blockIdx.y+lag)*KVWidth;
            const B* raw=p[t].projections+(blockIdx.y ? V : K);
            reinterpret_cast<Pack*>(dst)[threadIdx.x]=reinterpret_cast<const Pack*>(raw)[threadIdx.x];
        }
    }
}

template<bool Full, class Group>
void run_attention(const std::unordered_map<std::string, void*>& weights, int layer,
                   Group batch, B* cache, int capacity, Scratch* s, cudaStream_t stream,
                   void* history_before_last, B* second_cache, cublasHandle_t handle, void* const* lanes, bool packed_keys) {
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
    const int cache_rows = Full ? capacity : std::min(capacity, Window);
    // A continuation can have a much shorter history than its reservation.
    // Only logits and partial sums use this smaller stride. Keys, values
    // and snapshots always keep the full physical distance between rings.
    int rows = cache_rows;
    if constexpr (Full && Group::tiled)
        if (batch.live_end) rows = batch.live_end;
    dim3 score_grid(std::min(64, (rows + Warps - 1) / Warps), H);
    dim3 mix_grid((rows + Chunk - 1) / Chunk, H);
    Projected* projected = s->projected;
    if constexpr (Group::tiled) {
        if (batch.extra) projected = batch.extra;
    }
    int threads = Group::tiled ? 32 * ((batch.size()+Group::Width-1)/Group::Width) : Threads;
    int blocks = (Full ? End : KTap) / (Group::tiled ? 1 : Warps);
    int out_blocks = 2304 / (Group::tiled ? 1 : Warps);
    // Row-major W[channels,width] and X[tokens,width] are column-major
    // transposes to cuBLAS. Write each result directly at its field offset.
    auto gemm = [&](Matrix m, int channels, int width, const B* x, int ldx, B* y, int ldy) {
        const float one = 1.0f, zero = 0.0f;
        auto status = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, channels, batch.size(), width,
                                   &one, m.raw, CUDA_R_16BF, width, x, CUDA_R_16BF, ldx,
                                   &zero, y, CUDA_R_16BF, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (status != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error(std::string("attention GEMM failed: ") + cublasGetStatusString(status));
    };
    constexpr int pitch = sizeof(Projected)/sizeof(B);
    bool mma = false;
    if constexpr (Group::tiled && Group::Width == 4) {
        mma = batch.fast;
        if (handle) {
            auto project_field = [&](Matrix m, int channels, const B* x, int offset) {
                gemm(m, channels, 2304, x, 2304, projected->projections + offset, pitch);
            };
            project_field(w.q, QWidth, batch.base.q, Q);
            project_field(w.k, KVWidth, batch.base.k, K);
            project_field(w.v, KVWidth, batch.base.v, V);
            project_field(w.gate, QWidth, batch.base.q, Gate);
            project_field(w.rel, H*R, batch.base.q, Rel);
            project_field(w.sink, H, batch.base.q, Sink);
            if constexpr (Full) {
                project_field(w.ktap, 4*KV, batch.base.k, KTap);
                project_field(w.vtap, 4*KV, batch.base.v, VTap);
            }
        } else if (mma) {
            constexpr int channels = Full ? End : KTap;
            // Eight warps share the shorter prompt. Keep four when the
            // warp needs two 16-row accumulator tiles.
            if (batch.rows <= 16) inputs_mma<Full,16><<<(channels+127)/128,256,0,stream>>>(w, batch, projected);
            else inputs_mma<Full,32><<<(channels+63)/64,128,0,stream>>>(w, batch, projected);
        }
    }
    if (!mma) {
        if (packed) project_inputs<true><<<blocks, threads, 0, stream>>>(w, batch, projected);
        else project_inputs<false><<<blocks, threads, 0, stream>>>(w, batch, projected);
    }
    if constexpr (Group::tiled) {
        B* keys = cache + History;
        B* values = keys + cache_rows * KVWidth;
        // Each position owns rows logits and ceil(rows/Chunk) partial sums
        // per head. Split only the attention work for large context limits.
        const int limit = std::min(mma ? InkAttentionMaxRows : InkAttentionTile, int(MaxParts / mix_grid.x));
        if(handle && (batch.fresh || batch.linear_continuation) && batch.rows>=256) {
            int n=batch.rows;
            const int* pos=batch.base.position;
            auto* linear=reinterpret_cast<Linear*>(projected+InkAttentionWideRows);
            auto* undo=static_cast<B*>(history_before_last);
            int prior=batch.fresh ? 0 : batch.live_end-n;
            int tail=Full ? 0 : std::min(prior,Window-1);
            if(tail)
                gather_ring<<<dim3(tail,2),KVWidth/8,0,stream>>>(keys,values,linear,prior-tail);
            auto k=linear->staged[0], v=linear->staged[1];
            prepare<Full,true><<<dim3(2*(H+KV),n),32,0,stream>>>(nullptr,qs,rs,kc,vc,
                    cache,k+tail*KVWidth,v+tail*KVWidth,pos,projected);
            // Sliding attention now owns a copy of every old row it needs.
            // Publish first so full attention reads a contiguous live prefix.
            if(batch.snapshot)
                commit_tile<Full,true><<<dim3(n,2),KVWidth/8,0,stream>>>(
                    keys,values,pos,linear,projected,cache,undo,batch.snapshot,batch.cut,cache_rows,tail);
            else commit_tile<Full><<<dim3(n,2),KVWidth/8,0,stream>>>(
                    keys,values,pos,linear,projected,cache,undo,nullptr,0,0,tail);
            bool direct=Full && prior;
            attend_linear<Full>(bias,projected,direct ? keys : k,direct ? values : v,
                                linear->score,n,direct ? prior : tail,handle,stream);
        } else for (int start = 0; start < batch.rows; start += limit) {
            int length = std::min(limit, batch.rows-start);
            auto* p = projected + start;
            auto* pos = batch.base.position + start;
            auto* undo = start+length == batch.rows ? static_cast<B*>(history_before_last) : nullptr;
            prepare<Full,true><<<dim3(2*(H+KV),length),32,0,stream>>>(nullptr, qs, rs, kc, vc,
                    cache, s->staged[0], s->staged[1], pos, p);
            score_grid.z = mix_grid.z = length;
            if (handle && length>=16) {
                dim3 grid((rows+15+127)/128,H,(length+15)/16);
                prompt_scores<Full><<<grid,128,0,stream>>>(keys,pos,s,p,rows,length);
                if constexpr (Full)
                    add_relative<Full><<<dim3(Window/Threads,H,length), Threads, 0, stream>>>(bias,pos,s,p,rows);
                else
                    sliding_probabilities<<<dim3(H,1,length),Threads,0,stream>>>(bias,pos,s,p,rows);
            } else if (mma) {
                dim3 grid((rows + length - 2 + 16*Warps)/(16*Warps), H, (length+7)/8);
                tile_scores<Full><<<grid, Threads, 0, stream>>>(keys, pos, s, p, rows, length);
                add_relative<Full><<<dim3(Window/Threads,H,length), Threads, 0, stream>>>(bias, pos, s, p, rows);
            } else scores<Full,true><<<score_grid, Threads, 0, stream>>>(keys, bias, pos, s, p, rows);
            if (Full || !handle || length<16)
                probabilities<Full,true><<<dim3(H,1,length), Threads, 0, stream>>>(s, pos, p, rows);
            if (mma && length >= 16)
                tile_mix<Full><<<dim3(mix_grid.x,H,(length+15)/16), 128, 0, stream>>>(values, pos, s, rows, length);
            else if (mma && Full && length >= 4)
                full_mix<4><<<dim3(mix_grid.x,H,(length+3)/4), Threads, 0, stream>>>(values, pos, s, rows, length);
            else mix_values<Full,true><<<mix_grid, Threads, 0, stream>>>(values, pos, s, rows);
            apply_gate<Full,true><<<dim3(QWidth/Threads,1,length), Threads, 0, stream>>>(
                    s, pos, p, mix_grid.x);
            if (batch.snapshot)
                commit_tile<Full,true><<<dim3(length,2), KVWidth/8, 0, stream>>>(
                    keys,values,pos,s,p,cache,undo,batch.snapshot,batch.cut,cache_rows);
            else
                commit_tile<Full><<<dim3(length,2), KVWidth/8, 0, stream>>>(keys, values, pos, s, p, cache, undo);
        }
    } else {
        constexpr int Count = Group::Width;
        // Share launches across independent decode slots when all logits
        // and partial sums fit the existing fixed-size workspace.
        if (lanes && (Count>1 || packed_keys) && rows*Count <= MaxLen && mix_grid.x*Count <= MaxParts) {
            LaneCaches group{};
            group.rows=rows;
            for(int t=0;t<Count;++t) group.base[t]=static_cast<B*>(lanes[t]);
            const int* pos=batch.token[0].position;
            score_grid.z=mix_grid.z=Count;
            auto score=[&](auto format) {
                constexpr bool encoded=decltype(format)::value;
                prepare<Full,false,true,encoded><<<dim3(2*(H+KV),Count),32,0,stream>>>(
                    nullptr,qs,rs,kc,vc,nullptr,nullptr,nullptr,pos,projected,group);
                lane_scores<Full,encoded><<<dim3(score_grid.x,KV,Count),Threads,0,stream>>>(group,bias,pos,s);
            };
            if (packed_keys) score(std::true_type{});
            else score(std::false_type{});
            probabilities<Full,true><<<dim3(H,1,Count),Threads,0,stream>>>(s,pos,projected,rows);
            vector_mix<Full><<<mix_grid,Threads,0,stream>>>(nullptr,pos,s,group);
            apply_gate<Full,true><<<dim3(QWidth/Threads,1,Count),Threads,0,stream>>>(
                    s,pos,projected,mix_grid.x);
        } else for (int t = 0; t < Count; ++t) {
            // Complete each token's cache reads before preparing the next. This also
            // protects the oldest live slot when a sliding window wraps mid-pair.
            B* history = lanes ? static_cast<B*>(lanes[t]) : (t == 1 && second_cache ? second_cache : cache);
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
            if(lanes) vector_mix<Full><<<mix_grid, Threads, 0, stream>>>(values, position, s);
            else mix_values<Full><<<mix_grid, Threads, 0, stream>>>(values, position, s);
            apply_gate<Full><<<QWidth / Threads, Threads, 0, stream>>>(s, position, s->projected + t);
        }
    }
    if constexpr (Group::tiled && Group::Width == 4) {
        if (handle)
            gemm(wo, 2304, QWidth, projected->gated, pitch, batch.base.out, 2304);
        else if (mma && batch.rows <= 16)
            output_mma<16><<<2304/128,256,0,stream>>>(wo, batch, projected);
        else if (mma)
            output_mma<32><<<2304/64,128,0,stream>>>(wo, batch, projected);
    }
    if (mma) return;
    if (packed) project_output<true><<<out_blocks, threads, 0, stream>>>(wo, batch, projected);
    else project_output<false><<<out_blocks, threads, 0, stream>>>(wo, batch, projected);
}

Token token(const void* q, const void* k, const void* v, void* out, const int* position) {
    if (!q || !k || !v || !out || !position ||
        ((uintptr_t(q) | uintptr_t(k) | uintptr_t(v)) & 15) ||
        (uintptr_t(out) & 1) || (uintptr_t(position) & 3))
        throw std::invalid_argument("invalid attention buffer");
    return {static_cast<const B*>(q), static_cast<const B*>(k), static_cast<const B*>(v),
            static_cast<B*>(out), position};
}

template<class Group>
void dispatch(const std::unordered_map<std::string, void*>& weights, int layer,
              Group batch, void* cache, int capacity, void* scratch, cudaStream_t stream,
              void* history_before_last = nullptr, void* second_cache = nullptr, cublasHandle_t handle = nullptr,
              void* const* lanes = nullptr, bool packed_keys = false) {
    ink_attention_bytes(capacity, layer);
    if (second_cache && (Group::tiled || Group::Width != 2 || history_before_last || cache == second_cache ||
                         (uintptr_t(second_cache) & 255)))
        throw std::invalid_argument("invalid second attention cache");
    if (capacity < (second_cache || lanes ? 1 : batch.size()) || !cache || !scratch || ((uintptr_t(cache) | uintptr_t(scratch)) & 255))
        throw std::invalid_argument("invalid attention cache or scratch");
    auto run = layer % 6 == 5 ? run_attention<true, Group> : run_attention<false, Group>;
    run(weights, layer, batch, static_cast<B*>(cache), capacity, static_cast<Scratch*>(scratch),
        stream, history_before_last, static_cast<B*>(second_cache), handle, lanes, packed_keys);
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

void ink_attention_lanes(const std::unordered_map<std::string, void*>& weights, int layer,
                         const void* q, const void* k, const void* v, void* out, void* const* caches,
                         int capacity, const int* positions, void* scratch, cudaStream_t stream, int rows, bool packed_keys) {
    static_assert(ink_keys::MaxRows*4<=MaxLen && (ink_keys::MaxRows+Chunk-1)/Chunk*4<=MaxParts);
    if (packed_keys && capacity>ink_keys::MaxRows) throw std::invalid_argument("packed key capacity");
    auto run=[&](auto batch) {
        for(int i=0;i<batch.size();++i) {
            auto offset=i*2304;
            batch.token[i]=token(static_cast<const B*>(q)+offset,static_cast<const B*>(k)+offset,
                                 static_cast<const B*>(v)+offset,static_cast<B*>(out)+offset,positions+i);
        }
        dispatch(weights,layer,batch,caches[0],capacity,scratch,stream,nullptr,nullptr,nullptr,caches,packed_keys);
    };
    switch(rows) {
        case 1: return run(Batch<1>{});
        case 2: return run(Batch<2>{});
        case 3: return run(Batch<3>{});
        case 4: return run(Batch<4>{});
        default: throw std::invalid_argument("invalid attention batch");
    }
}

void ink_attention_block(const std::unordered_map<std::string, void*>& weights, int layer,
                         const void* q, const void* k, const void* v, void* out, void* cache,
                         int capacity, const int* positions, void* scratch, cudaStream_t stream,
                         int rows, void* history_before_last, void* extra, bool fast) {
    if (rows < 1 || rows > (extra ? InkAttentionMaxRows : InkAttentionTile)) throw std::invalid_argument("invalid attention rows");
    if (uintptr_t(history_before_last) & 1) throw std::invalid_argument("misaligned history");
    auto first = token(q, k, v, out, positions);
    if (fast && rows >= 9 && rows <= InkAttentionTile) {
        Prompt<4> batch{first, rows, nullptr, true};
        dispatch(weights, layer, batch, cache, capacity, scratch, stream, history_before_last);
    } else if (rows <= InkAttentionTile) {
        Prompt<2> batch{first, rows, nullptr, false};
        dispatch(weights, layer, batch, cache, capacity, scratch, stream, history_before_last);
    } else {
        if (uintptr_t(extra) & 15) throw std::invalid_argument("misaligned attention projection buffer");
        Prompt<4> batch{first, rows, static_cast<Projected*>(extra), fast};
        dispatch(weights, layer, batch, cache, capacity, scratch, stream, history_before_last);
    }
}

void ink_attention_wide(const std::unordered_map<std::string, void*>& weights, int layer,
                        const void* q, const void* k, const void* v, void* out, void* cache,
                        int capacity, const int* positions, void* scratch, cudaStream_t stream,
                        int rows, void* history_before_last, void* extra, cublasHandle_t handle,
                        void* snapshot, int cut, bool fresh, int live_end, bool linear_continuation) {
    if (rows < 1 || rows > InkAttentionWideRows || !handle || !extra || (uintptr_t(extra) & 15) ||
        (live_end && (live_end < rows || live_end > capacity)) ||
        (linear_continuation && (fresh || live_end<=rows)) ||
        (uintptr_t(history_before_last) & 1))
        throw std::invalid_argument("invalid wide attention arguments");
    Prompt<4> batch{token(q, k, v, out, positions), rows, static_cast<Projected*>(extra), true,
                    static_cast<B*>(snapshot), cut, fresh, live_end, linear_continuation};
    dispatch(weights, layer, batch, cache, capacity, scratch, stream, history_before_last, nullptr, handle);
}
