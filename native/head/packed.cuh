#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

// Device buffers are disjoint. Source is a contiguous BF16 matrix aligned
// to 16 bytes, with tiles = element count / 256. Allocate bytes(tiles) at
// 256-byte alignment. Keep the raw weights for exception tiles.
namespace ink_pack {
// One warp reads 256 consecutive weights per tile. The first six values
// retain their sign, seven mantissa bits and four low exponent bits after
// subtracting the common minimum exponent. The remaining two use the four
// free bits of each of those six words. All operations are integer-exact.
struct Tile { uint2 xy[32]; unsigned z[32]; };
static_assert(sizeof(Tile) == 384);

inline size_t bytes(unsigned tiles) { return size_t(tiles) * (sizeof(Tile) + 1); }

static __global__ void encode_kernel(const uint4 *weight, Tile *cache, unsigned tiles) {
    constexpr unsigned rows = 8;
    const unsigned t = blockIdx.x * rows + threadIdx.x / 32;
    if (t >= tiles) return;
    unsigned lane = threadIdx.x % 32;
    uint4 v = weight[t*32 + lane];
    unsigned lo = 255, hi = 0;
    unsigned pairs[] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (unsigned p : pairs) {
        unsigned a = (p >> 7) & 255, b = (p >> 23) & 255;
        lo = min(lo, min(a,b));
        hi = max(hi, max(a,b));
    }
    lo = __reduce_min_sync(0xffffffffu, lo);
    hi = __reduce_max_sync(0xffffffffu, hi);
    if (hi - lo > 15) lo = 255;
    if (!lane) reinterpret_cast<unsigned char *>(cache + tiles)[t] = lo;
    if (lo == 255) return; // Escape to the original BF16 tile.
    unsigned offset = lo * 0x00800080u;
    unsigned d = v.w - offset;
    unsigned x = (v.x - offset) | ((d & 0x000f000fu) << 11);
    unsigned y = (v.y - offset) | ((d & 0x00f000f0u) << 7);
    unsigned z = (v.z - offset) | ((d & 0x07000700u) << 3) | ((d & 0x80008000u) >> 1);
    cache[t].xy[lane] = make_uint2(x,y);
    cache[t].z[lane] = z;
}

inline int encode(const void *weight, void *packed, unsigned tiles, cudaStream_t stream) {
    if (!weight || !packed || !tiles || (uintptr_t(weight) & 15u) || (uintptr_t(packed) & 255u))
        return -1;
    encode_kernel<<<(tiles + 7) / 8, 256, 0, stream>>>(
        static_cast<const uint4 *>(weight), static_cast<Tile *>(packed), tiles);
    return cudaGetLastError();
}

template<class Pack, bool Sparse=false>
__device__ __forceinline__ Pack unpack(const void *packed, const Pack *weight, unsigned tiles,
                                       unsigned t, unsigned lane) {
    static_assert(sizeof(Pack) == 16);
    auto cache = static_cast<const Tile *>(packed);
    unsigned base = reinterpret_cast<const unsigned char *>(cache + tiles)[t];
    if (base == 255) {
        if constexpr (Sparse) t=cache[t].xy[0].x;
        return weight[t*32 + lane];
    }
    const uint2 xy = cache[t].xy[lane];
    unsigned z = cache[t].z[lane];
    unsigned d = ((xy.x >> 11) & 0x000f000fu) | ((xy.y >> 7) & 0x00f000f0u)
               | ((z >> 3) & 0x07000700u) | ((z << 1) & 0x80008000u);
    unsigned offset = base * 0x00800080u;
    uint4 v = make_uint4((xy.x & 0x87ff87ffu) + offset, (xy.y & 0x87ff87ffu) + offset,
                         (z & 0x87ff87ffu) + offset, d + offset);
    Pack result;
    memcpy(&result, &v, sizeof(result));
    return result;
}
} // namespace ink_pack
