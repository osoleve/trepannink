// Streaming and dense tensor calibration. CUDA events exclude setup and host waits.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <unistd.h>

#define CHECK(call) do {if ((call)!=0) {std::fprintf(stderr,"%s failed\n",#call); std::exit(1);}} while(0)
constexpr int V = 512*1024*1024/sizeof(uint4);
constexpr int threads = 256;
template<bool copy>
__global__ void stream(const uint4 *__restrict__ a, uint4 *__restrict__ b) {
    int i = blockIdx.x*threads*4 + threadIdx.x;
    uint4 s{};
    #pragma unroll
    for (int j=0; j<4; ++j) {
        uint4 v=a[i+j*threads];
        if constexpr(copy) b[i+j*threads]=v;
        else {
            s.x^=v.x; s.y^=v.y; s.z^=v.z; s.w^=v.w;
        }
    }
    if constexpr(!copy) {
        unsigned sum=s.x^s.y^s.z^s.w;
        for(int j=16;j>0;j>>=1) sum^=__shfl_xor_sync(0xffffffff,sum,j);
        if(!(threadIdx.x%32)) reinterpret_cast<unsigned*>(b)[i/32]=sum;
    }
}

long long wall() {
    timespec t;
    clock_gettime(CLOCK_REALTIME,&t);
    return t.tv_sec*1000000000LL+t.tv_nsec;
}

template<class F> void trial(const char* name, int n, F f) {
    cudaEvent_t a,b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    for(int i=0;i<4;i++) f();
    CHECK(cudaDeviceSynchronize());
    usleep(20000);
    auto start=wall();
    CHECK(cudaEventRecord(a));
    for(int i=0;i<n;i++) f();
    CHECK(cudaEventRecord(b));
    CHECK(cudaEventSynchronize(b));
    auto stop=wall();
    float ms;
    CHECK(cudaEventElapsedTime(&ms,a,b));
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
    printf("%s %d %lld %lld %.6f\n",name,n,start,stop,ms);
    fflush(stdout);
    usleep(20000);
}

int main() {
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop,0));
    printf("l2 %d\n",prop.l2CacheSize);
    uint4 *a,*b;
    CHECK(cudaMalloc(&a,V*sizeof(uint4)));
    CHECK(cudaMalloc(&b,V*sizeof(uint4)));
    CHECK(cudaMemset(a,0x3b,V*sizeof(uint4)));
    CHECK(cudaMemset(b,0x3d,V*sizeof(uint4)));
    cublasHandle_t h;
    CHECK(cublasCreate(&h));
    constexpr int d=4096;
    float alpha=1,beta=0;
    for (int j=0;j<5;j++) {
        trial("read",96,[&] {stream<false><<<V/(4*threads),threads>>>(a,b);});
        trial("copy",48,[&] {stream<true><<<V/(4*threads),threads>>>(a,b);});
        trial("bf16",48,[&] {
            CHECK(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,d,d,d,&alpha,
                a,CUDA_R_16BF,d,a+V/2,CUDA_R_16BF,d,&beta,b,CUDA_R_16BF,d,
                CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        });
    }
    CHECK(cublasDestroy(h));
    CHECK(cudaFree(a));
    CHECK(cudaFree(b));
}
