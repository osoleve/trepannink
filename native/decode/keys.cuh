#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

// In-place key format for grouped decode. Keep a full 256-byte slot to
// handle arbitrary BF16 bit patterns without allocation or indirection.
// One warp owns a head. A normal read touches the first 192 bytes and
// a byte of metadata. The fourth plane is read only on escape.
namespace ink_keys {
using B = __nv_bfloat16;
constexpr int Heads = 8, Width = 128, MaxRows = 16384;
struct Packet { unsigned xy[32]; unsigned short z[32], extra[32]; };
static_assert(sizeof(Packet) == Width * sizeof(B));

// The decoder reserves this space immediately before each KV history.
// External attention buffers and ordinary prefill never use this layout.
__device__ __forceinline__ unsigned char* tags(B* history, int rows) {
    return reinterpret_cast<unsigned char*>(history) - rows * Heads;
}

// Subtracting the minimum exponent leaves the sign and 11 low bits.
// Spread word 3's remaining 12 bits across bits 11..14 of words 0..2.
// Neither 16-bit half of the pair borrows from or carries into the other.
__device__ __forceinline__ void put_head(B* dst,unsigned char* tag,int lane, const B (&x)[4]) {
    auto p=reinterpret_cast<Packet*>(dst);
    unsigned a[4], lo=255, hi=0;
    #pragma unroll
    for(int i=0;i<4;i++) {
        a[i]=__bfloat16_as_ushort(x[i]);
        unsigned e=(a[i]>>7)&255;
        lo=min(lo,e);
        hi=max(hi,e);
    }
    lo=__reduce_min_sync(~0u,lo);
    hi=__reduce_max_sync(~0u,hi);
    if(hi-lo>15) lo=255;  // All-exponent-255 heads also use the escape.
    if(!lane) *tag=lo;
    unsigned pair=a[0]|(a[1]<<16);
    if(lo==255){
        p->xy[lane]=pair;
        p->z[lane]=a[2];
        p->extra[lane]=a[3];
    }else {
        unsigned u=a[3]-(lo<<7);
        p->xy[lane]=(pair-lo*0x800080u)|((u&15)<<11)|((u&240)<<23);
        p->z[lane]=(a[2]-(lo<<7))|((u&0x700)<<3)|((u&0x8000)>>1);
    }
}
__device__ __forceinline__ void get_head(const B* src,const unsigned char* tag,int lane,B (&x)[4]) {
    auto p=reinterpret_cast<const Packet*>(src);
    unsigned lo=*tag, pair=p->xy[lane], z=p->z[lane], u;
    if(lo==255) u=p->extra[lane];
    else {
        u=((pair>>11)&15)|((pair>>23)&240)|((z>>3)&0x700)|((z<<1)&0x8000);
        pair=(pair&0x87ff87ff)+lo*0x800080u;
        z=(z&0x87ff)+(lo<<7);
        u+=lo<<7;
    }
    x[0]=__ushort_as_bfloat16(pair);
    x[1]=__ushort_as_bfloat16(pair>>16);
    x[2]=__ushort_as_bfloat16(z);
    x[3]=__ushort_as_bfloat16(u);
}
} // namespace ink_keys
