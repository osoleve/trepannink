#include "inkhead.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "packed.cuh"

namespace {
constexpr unsigned rows = 8;   // one warp per output row
constexpr unsigned width = INK_HEAD_WIDTH;
constexpr unsigned vocab = INK_HEAD_VOCAB;
struct alignas(16) Pack { __nv_bfloat162 pair[4]; };
static_assert(sizeof(Pack) == 16 && width % 256 == 0);

constexpr unsigned tiles = vocab * (width / 256);

template<bool FullPrecision>
__device__ __forceinline__ void finish(float (&acc)[8], float* out, unsigned row) {
    #pragma unroll
    for (unsigned d = 4; d; d /= 2)
        for (unsigned i = 0; i < d; ++i) acc[i] += acc[i+d];
    float sum = acc[0];
    #pragma unroll
    for (unsigned d = 16; d; d /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, d);
    if (!(threadIdx.x % 32)) {
        if constexpr (!FullPrecision) sum = __bfloat162float(__float2bfloat16_rn(sum));
        out[row] = tanhf(sum * (1.0f / 30.0f)) * 30.0f;
    }
}

template<bool Pair, bool Compressed, bool FullPrecision>
__global__ void project(const Pack *__restrict__ hidden, const Pack *__restrict__ second,
                        const Pack *__restrict__ weight, float *out, float *other,
                        const void *__restrict__ cache) {
    const unsigned row = blockIdx.x * rows + threadIdx.x / 32;
    if (row >= vocab) return;
    const unsigned lane = threadIdx.x % 32;
    float acc[8] = {}, acc2[8] = {};
    #pragma unroll 3
    for (unsigned i = 0; i < width / 256; ++i) {
        const unsigned j = i * 32 + lane;
        const Pack x = hidden[j];
        Pack y;
        if constexpr (Pair) y = second[j];
        Pack w;
        if constexpr (Compressed) w = ink_pack::unpack(cache, weight, tiles, row * (width/256) + i, lane);
        else w = weight[row * (width / 8) + j];
        #pragma unroll
        for (unsigned p = 0; p < 4; ++p) {
            float2 a = __bfloat1622float2(x.pair[p]);
            float2 b = __bfloat1622float2(w.pair[p]);
            acc[2*p] = fmaf(a.x, b.x, acc[2*p]);
            acc[2*p+1] = fmaf(a.y, b.y, acc[2*p+1]);
            if constexpr (Pair) {
                float2 c = __bfloat1622float2(y.pair[p]);
                acc2[2*p] = fmaf(c.x, b.x, acc2[2*p]);
                acc2[2*p+1] = fmaf(c.y, b.y, acc2[2*p+1]);
            }
        }
    }
    finish<FullPrecision>(acc, out, row);
    if constexpr (Pair) finish<FullPrecision>(acc2, other, row);
}

// Each warp reads a weight tile once for every active sequence.
template<int N, bool Packed, bool FP32, bool Sparse>
__global__ void many(const Pack* hidden, const Pack* weight, const void* cache, float* out) {
    unsigned row = blockIdx.x*rows + threadIdx.x/32, lane=threadIdx.x%32;
    if(row >= vocab) return;
    float acc[N][8]{};
    #pragma unroll 3
    for(unsigned i=0; i<width/256; ++i) {
        const unsigned j=i*32+lane;
        Pack w;
        if constexpr(Packed) w=ink_pack::unpack<Pack,Sparse>(cache,weight,tiles,row*(width/256)+i,lane);
        else w=weight[row*(width/8)+j];
        #pragma unroll
        for(int t=0;t<N;++t) {
            Pack x=hidden[t*(width/8)+j];
            #pragma unroll
            for(int p=0;p<4;++p) {
                float2 a=__bfloat1622float2(x.pair[p]), b=__bfloat1622float2(w.pair[p]);
                acc[t][2*p]=fmaf(a.x,b.x,acc[t][2*p]);
                acc[t][2*p+1]=fmaf(a.y,b.y,acc[t][2*p+1]);
            }
        }
    }
    #pragma unroll
    for(int t=0;t<N;++t) finish<FP32>(acc[t],out+t*vocab,row);
}

template<int N, bool Sparse=false>
int launch_many(const void* h, const void* w, const void* packed, float* logits, uint32_t* ids,
                bool fp32, cudaStream_t st) {
    auto fn=packed ? (fp32 ? many<N,true,true,Sparse> : many<N,true,false,Sparse>)
                   : (fp32 ? many<N,false,true,false> : many<N,false,false,false>);
    fn<<<(vocab+rows-1)/rows,rows*32,0,st>>>(static_cast<const Pack*>(h),
        static_cast<const Pack*>(w),packed,logits);
    if(int err=cudaGetLastError()) return err;
    for(int i=0;i<N;++i) if(int err=ink_greedy(logits+i*vocab,ids+i,st)) return err;
    return 0;
}

// An escaped tile has no packed payload. Use its first word as the
// new index into a dense exception buffer. One warp owns each tile.
__global__ void index_escapes(ink_pack::Tile* cache, const uint4* raw, uint4* out,
                              unsigned capacity, unsigned* count) {
    unsigned t=blockIdx.x*rows+threadIdx.x/32, lane=threadIdx.x%32;
    if (t>=tiles || reinterpret_cast<unsigned char*>(cache+tiles)[t]!=255) return;
    unsigned i=0;
    if (!lane) {
        i=atomicAdd(count,1u);
        cache[t].xy[0].x=i;
    }
    i=__shfl_sync(0xffffffffu,i,0);
    if (i<capacity) out[i*32+lane]=raw[t*32+lane];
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

template<bool Pair, bool Compressed, bool FullPrecision>
int launch(const void *h0, const void *h1, const void *weight, const void *packed,
           float *logits0, float *logits1, uint32_t *id0, uint32_t *id1, void *stream) {
    if (!h0 || !weight || !logits0 || !id0 ||
        (Pair && (!h1 || !logits1 || !id1)) ||
        (Compressed && (!packed || (uintptr_t(packed) & 255u))) ||
        ((uintptr_t(h0) | uintptr_t(h1) | uintptr_t(weight)) & 15u) ||
        ((uintptr_t(logits0) | uintptr_t(logits1) | uintptr_t(id0) | uintptr_t(id1)) & 3u))
        return -1;
    auto st = static_cast<cudaStream_t>(stream);
    project<Pair,Compressed,FullPrecision><<<(vocab + rows - 1) / rows, rows * 32, 0, st>>>(
        static_cast<const Pack *>(h0), static_cast<const Pack *>(h1),
        static_cast<const Pack *>(weight), logits0, logits1, packed);
    if (auto err = cudaGetLastError()) return err;
    if (int err = ink_greedy(logits0, id0, stream)) return err;
    if constexpr (Pair) return ink_greedy(logits1, id1, stream);
    return 0;
}
}

extern "C" int ink_head(const void *hidden, const void *weight, float *logits,
             uint32_t *sampled_id, void *stream) {
    return launch<false,false,false>(hidden, nullptr, weight, nullptr,
                                    logits, nullptr, sampled_id, nullptr, stream);
}

extern "C" int ink_head_pair(const void *h0, const void *h1, const void *weight,
                  float *logits0, float *logits1, uint32_t *id0, uint32_t *id1,
                  void *stream) {
    return launch<true,false,false>(h0, h1, weight, nullptr,
                                    logits0, logits1, id0, id1, stream);
}

extern "C" int ink_head_packed(const void *hidden, const void *weight, const void *packed,
                    float *logits, uint32_t *sampled_id, void *stream) {
    return launch<false,true,false>(hidden, nullptr, weight, packed,
                                    logits, nullptr, sampled_id, nullptr, stream);
}

extern "C" int ink_head_pair_packed(const void *h0, const void *h1, const void *weight,
                         const void *packed, float *logits0, float *logits1,
                         uint32_t *id0, uint32_t *id1, void *stream) {
    return launch<true,true,false>(h0, h1, weight, packed,
                                    logits0, logits1, id0, id1, stream);
}

extern "C" int ink_head_fp32(const void *hidden, const void *weight, float *logits,
             uint32_t *sampled_id, void *stream) {
    return launch<false,false,true>(hidden, nullptr, weight, nullptr,
                                    logits, nullptr, sampled_id, nullptr, stream);
}

extern "C" int ink_head_pair_fp32(const void *h0, const void *h1, const void *weight,
                  float *logits0, float *logits1, uint32_t *id0, uint32_t *id1,
                  void *stream) {
    return launch<true,false,true>(h0, h1, weight, nullptr,
                                    logits0, logits1, id0, id1, stream);
}

extern "C" int ink_head_packed_fp32(const void *hidden, const void *weight, const void *packed,
                    float *logits, uint32_t *sampled_id, void *stream) {
    return launch<false,true,true>(hidden, nullptr, weight, packed,
                                    logits, nullptr, sampled_id, nullptr, stream);
}

extern "C" int ink_head_pair_packed_fp32(const void *h0, const void *h1, const void *weight,
                         const void *packed, float *logits0, float *logits1,
                         uint32_t *id0, uint32_t *id1, void *stream) {
    return launch<true,true,true>(h0, h1, weight, packed,
                                    logits0, logits1, id0, id1, stream);
}

extern "C" size_t ink_head_pack_bytes(void) { return ink_pack::bytes(tiles); }

extern "C" int ink_head_pack(const void *weight, void *packed, void *stream) {
    return ink_pack::encode(weight, packed, tiles, static_cast<cudaStream_t>(stream));
}

extern "C" int ink_greedy(const float *logits, uint32_t *sampled_id, void *stream) {
    if (!logits || !sampled_id || ((uintptr_t(logits) | uintptr_t(sampled_id)) & 3u))
        return -1;
    greedy<<<1, 1024, 0, static_cast<cudaStream_t>(stream)>>>(logits, sampled_id);
    return cudaGetLastError();
}

extern "C" int ink_head_lanes(int n, const void* h, const void* w, const void* packed,
                              float* logits, uint32_t* ids, int fp32, void* stream) {
    if(!h || !w || !logits || !ids || n<1 || n>4) return -1;
    auto run = n==4 ? launch_many<4> : n==3 ? launch_many<3> : n==2 ? launch_many<2> : launch_many<1>;
    return run(h,w,packed,logits,ids,fp32,static_cast<cudaStream_t>(stream));
}

extern "C" int ink_head_exceptions(void* packed, const void* raw, void* dst, size_t bytes,
                                    unsigned* counter, unsigned* total, void* stream) {
    auto st=static_cast<cudaStream_t>(stream);
    if (!packed || !raw || !dst || !counter || !total) return -1;
    if (auto err=cudaMemsetAsync(counter,0,sizeof(unsigned),st)) return err;
    index_escapes<<<(tiles+rows-1)/rows,rows*32,0,st>>>(static_cast<ink_pack::Tile*>(packed),
        static_cast<const uint4*>(raw),static_cast<uint4*>(dst),bytes/512,counter);
    if (auto err=cudaGetLastError()) return err;
    if (auto err=cudaMemcpyAsync(total,counter,sizeof(unsigned),cudaMemcpyDeviceToHost,st)) return err;
    return cudaStreamSynchronize(st);
}

extern "C" int ink_head_sparse_lanes(int n, const void* h, const void* w, const void* packed,
                                     float* logits, uint32_t* ids, int fp32, void* stream) {
    if(!h || !w || !packed || !logits || !ids || n<1 || n>4) return -1;
    auto run = n==4 ? launch_many<4,true> : n==3 ? launch_many<3,true> :
               n==2 ? launch_many<2,true> : launch_many<1,true>;
    return run(h,w,packed,logits,ids,fp32,static_cast<cudaStream_t>(stream));
}
