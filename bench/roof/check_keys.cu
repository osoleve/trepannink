// Check storage exactly, including values that normal inference rarely emits.
// Run "make -C bench/roof build/check_keys" on the target Spark.
#include "../../native/decode/keys.cuh"
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace ink_keys;

__global__ void roundtrip(B* data, unsigned char* tag) {
    int h=blockIdx.x, lane=threadIdx.x;
    auto p=data+h*Width;
    B x[4];
    for (int j=0;j<4;j++) x[j]=p[lane+j*32];
    __syncwarp();
    put_head(p,tag+h,lane,x);
    __syncwarp();
    // Read into fresh registers so an unwritten fourth plane cannot pass.
    B y[4];
    get_head(p,tag+h,lane,y);
    __syncwarp();
    for (int j=0;j<4;j++) p[lane+j*32]=y[j];
}

void check(cudaError_t rc) {
    if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

int main() {
    // Every BF16 encoding in each of the four word positions. Vary the
    // minimum exponent and make word three exercise all 4096 codes.
    constexpr int full=65536*4/Width, groups=full*3+2;
    std::vector<unsigned short> input(Width*groups);
    for (int i=0;i<full;i++) {
        int base=(i/128)*16;
        for (int j=0;j<Width;j++) {
            unsigned bits=(i%128)*32+j%32;
            auto value=((bits>>11)<<15) | (base<<7) | (bits&2047);
            input[i*Width+j]=value;
            input[(full+i)*Width+j]=(i*Width+j)*251u;
            input[(2*full+i)*Width+j]=j==0 ? base<<7 : value;
        }
    }
    std::fill(input.end()-2*Width,input.end()-Width,0x7fff);
    std::fill(input.end()-Width,input.end(),0x8000);
    std::vector<unsigned short> actual(input.size());
    std::vector<unsigned char> tag(groups);
    B* data;
    unsigned char* flags;
    size_t size=input.size()*sizeof(B);
    check(cudaMalloc(&data,size));
    check(cudaMalloc(&flags,tag.size()));
    check(cudaMemcpy(data,input.data(),size,cudaMemcpyHostToDevice));
    roundtrip<<<groups,32>>>(data,flags);
    check(cudaGetLastError());
    check(cudaMemcpy(actual.data(),data,size,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(tag.data(),flags,tag.size(),cudaMemcpyDeviceToHost));
    check(cudaFree(flags));
    check(cudaFree(data));
    if (input!=actual) throw std::runtime_error("key bits changed");
    int escaped=0;
    for (int h=0;h<groups;h++) {
        int lo=255, hi=0;
        for (int i=0;i<Width;i++) {
            int e=(input[h*Width+i]>>7)&255;
            lo=std::min(lo,e);
            hi=std::max(hi,e);
        }
        if (tag[h]!=(hi-lo>15 ? 255 : lo)) throw std::runtime_error("invalid tag");
        escaped+=tag[h]==255;
    }
    printf("Verified %zu BF16 values across %d heads (%d raw escapes)\n",input.size(),groups,escaped);
}
