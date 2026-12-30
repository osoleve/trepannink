// Compare all 2^32 packed words on device, including both signed zeros.
#include "../../native/decode/moe.cu"
#include <cuda_fp4.h>
#include <cstdio>

__global__ void compare(unsigned *errors) {
    unsigned start=blockIdx.x*blockDim.x+threadIdx.x;
    for(uint64_t i=start;i<(1ull<<32);i+=blockDim.x*gridDim.x) {
        bool mismatch=false;
        #pragma unroll
        for(int p=0;p<4;p++) {
            __half2 expected=__nv_cvt_fp4x2_to_halfraw2(Byte(i>>(p*8)),__NV_E2M1);
            __half2 actual=unpack_pair(unsigned(i),p);
            unsigned a,b;
            memcpy(&a,&expected,sizeof(a));
            memcpy(&b,&actual,sizeof(b));
            mismatch |= a!=b;
        }
        if(__any_sync(0xffffffffu,mismatch)) {
            if(!(threadIdx.x%32)) atomicExch(errors,1);
            return;
        }
    }
}

int main() {
    unsigned *errors, host=1;
    if(cudaMalloc(&errors,sizeof(host)) || cudaMemset(errors,0,sizeof(host))) return 2;
    compare<<<4096,256>>>(errors);
    if(cudaGetLastError() || cudaMemcpy(&host,errors,sizeof(host),cudaMemcpyDeviceToHost)) return 2;
    if(cudaFree(errors)) return 2;
    puts(host?"E2M1 mismatch":"4294967296 packed words match CUDA");
    return host;
}
