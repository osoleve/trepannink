// Exercise the two real row strides, every possible scale byte and both
// sides of the escape boundary with the actual grouped projection code.
#include "../../native/decode/moe.cu"
#include <cstdio>

namespace {
constexpr int Rows=256, Count=Rows*H/16;
struct Fixture {
    alignas(16) BF input[H];
    unsigned codes[H/8];
    Byte raw[Count], small[Count/16*9];
    unsigned errors, escapes;
};

__global__ void init(Fixture* f) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<H) f->input[i]=__float2bfloat16(1.f);
    if(i<H/8) f->codes[i]=0x22222222; // Eight E2M1 ones
    int group=i/16, n=i%16;
    switch(group%4) {
        case 0: f->raw[i]=((group/4)%16)*16+n; break;
        case 1: f->raw[i]=n==0 ? 16 : 0; break;
        case 2: f->raw[i]=group/4; break;
        default: f->raw[i]=(group*37+i*19)%256;
    }
}

template<int Width>
__global__ void compare(Fixture* f) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    int j=k%(Width/8), base=k/(Width/8)*Width;
    int i=k/2;
    const BF* x[]={f->input};
    float raw[8]={}, packed[8]={};
    float *a[]={raw}, *b[]={packed};
    auto w=reinterpret_cast<const Byte*>(f->codes);
    dot8_group<true,false>(w,f->raw+base/16,x,j,1.f,a);
    dot8_group<true,false,1,true>(w,f->raw+base/16,x,j,1.f,b,f->small,base);
    for(int t=0;t<8;t++)
        if(__float_as_uint(raw[t])!=__float_as_uint(packed[t])) atomicAdd(&f->errors,1u);
    if constexpr(Width==H) {
        if(k%32==0) {
            Byte lo=255,hi=0;
            for(int t=0;t<16;t++) {
                Byte v=f->raw[i+t];
                lo=lo<v ? lo : v;
                hi=hi>v ? hi : v;
            }
            Byte tag=f->small[i/16*9+8];
            if(tag!=(hi-lo>15 ? 255 : lo)) atomicAdd(&f->errors,1u);
            if(tag==255) atomicAdd(&f->escapes,1u);
        }
    }
}
}

int main() {
    Fixture* f;
    unsigned errors,escapes;
    if(cudaMalloc(&f,sizeof(Fixture)) || cudaMemset(f,0,sizeof(Fixture))) return 2;
    init<<<Count/256,256>>>(f);
    pack_scales<<<Count/256,256>>>(f->raw,f->small,Count);
    compare<H><<<Count*2/256,256>>>(f);
    compare<M><<<Count*2/256,256>>>(f);
    if(cudaGetLastError() ||
       cudaMemcpy(&errors,&f->errors,sizeof(errors),cudaMemcpyDeviceToHost) ||
       cudaMemcpy(&escapes,&f->escapes,sizeof(escapes),cudaMemcpyDeviceToHost) ||
       cudaFree(f)) return 2;
    printf("%d scales, %u escape groups, %u failures\n",Count,escapes,errors);
    return errors || !escapes || escapes==Count/16;
}
