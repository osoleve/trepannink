// Standalone test. Include the implementation to check every unpacked bit.
// nvcc -std=c++17 -O3 -arch=sm_121 packed_test.cu -o packed_test
#include "inkhead.cu"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
void check(int status) {
    if (status) {
        fprintf(stderr, "status %d\n", status);
        std::exit(1);
    }
}

__global__ void generate(unsigned short *w, bool edge) {
    unsigned t = blockIdx.x, i = threadIdx.x, j = t*256+i;
    if (edge && t < 256) {
        // Include every possible BF16 bit pattern, including both zeroes,
        // subnormals, infinities, and NaNs.
        w[j] = (t<<7) | (i&127u) | ((i&128u)<<8);
        return;
    }
    unsigned u = j*2654435761u;
    u = (u ^ (u>>16)) * 2246822519u;
    u ^= u>>13;
    unsigned exp = 107 + (u&15u);
    // About 1.4% of tiles require the raw fallback.
    if (!(t % 71) && !i) exp = 84;
    w[j] = (exp<<7) | (u&0x8000u) | ((u>>19)&127u);
}

__global__ void verify(const Pack *raw, const void *cache, unsigned *bad) {
    unsigned t = blockIdx.x*rows + threadIdx.x/32, lane = threadIdx.x%32;
    if (t >= tiles) return;
    Pack p = ink_pack::unpack(cache,raw,tiles,t,lane);
    uint4 a, b;
    memcpy(&a,&p,sizeof(a));
    memcpy(&b,raw+t*32+lane,sizeof(b));
    if (a.x!=b.x || a.y!=b.y || a.z!=b.z || a.w!=b.w) atomicAdd(bad,1u);
}

struct Result {
    float logits[vocab];
    unsigned id;
};

// Distinct FP32 dots 34.5 and 34.546875 round to the same BF16 value.
// A negative second component reverses the ordering in the other request.
// Fill both tiles with nonzero values so packed projections cannot escape
// to the raw weights. The remaining hidden components are zero.
__global__ void rounding_fixture(__nv_bfloat16 *w, __nv_bfloat16 *h) {
    int i = threadIdx.x;
    w[198*width+i] = i == 0 ? 34.f : .5f;
    w[220*width+i] = i == 0 ? 34.f : .546875f;
    if (i < 2) {
        h[i] = 1.f;
        h[width+i] = i == 0 ? 1.f : -1.f;
    }
}

void check_rounding(unsigned short *w, unsigned short *h, void *packed,
                    Result *r, cudaStream_t s) {
    check(cudaMemsetAsync(w,0,2ull*width*vocab,s));
    check(cudaMemsetAsync(h,0,4*width,s));
    rounding_fixture<<<1,256,0,s>>>((__nv_bfloat16*)w,(__nv_bfloat16*)h);
    check(cudaGetLastError());
    check(ink_head_pack(w,packed,s));
    std::vector<Result> results(8);
    for (bool full : {false,true}) {
        auto single = full ? ink_head_fp32 : ink_head;
        auto cached = full ? ink_head_packed_fp32 : ink_head_packed;
        auto pair = full ? ink_head_pair_fp32 : ink_head_pair;
        auto both = full ? ink_head_pair_packed_fp32 : ink_head_pair_packed;
        for (int i=0;i<2;++i) {
            check(single(h+i*width,w,r[i].logits,&r[i].id,s));
            check(cached(h+i*width,w,packed,r[i+2].logits,&r[i+2].id,s));
        }
        check(pair(h,h+width,w,r[4].logits,r[5].logits,&r[4].id,&r[5].id,s));
        check(both(h,h+width,w,packed,r[6].logits,r[7].logits,&r[6].id,&r[7].id,s));
        check(cudaStreamSynchronize(s));
        check(cudaMemcpy(results.data(),r,8*sizeof(Result),cudaMemcpyDeviceToHost));
        for (int i=0;i<8;++i) {
            auto& result = results[i];
            float sign = i%2 ? -1.f : 1.f;
            float a = 30.f * tanhf((34.f + sign*.5f)/30.f);
            float b = 30.f * tanhf((34.f + sign*(full ? .546875f : .5f))/30.f);
            if (result.id != (full && i%2 == 0 ? 220u : 198u) ||
                !(fabsf(result.logits[198]-a) < 1.e-5f && fabsf(result.logits[220]-b) < 1.e-5f) ||
                (result.logits[198] == result.logits[220]) == full ||
                memcmp(&result,&results[i%2],sizeof(Result))) {
                fprintf(stderr,"softcap rounding mismatch, fp32=%d result=%d id=%u\n",full,i,result.id);
                std::exit(1);
            }
        }
    }
    printf("BF16 tie and FP32 separation verified for single/pair and raw/packed heads\n");
}
}

int main() {
    cudaStream_t s;
    check(cudaStreamCreate(&s));
    unsigned short* w;
    void* packed;
    Result* r;
    check(cudaMalloc(&w,2ull*width*vocab));
    check(cudaMalloc(&packed,ink_head_pack_bytes()));
    check(cudaMalloc(&r,8*sizeof(Result)));
    generate<<<tiles,256,0,s>>>(w,true);
    check(ink_head_pack(w,packed,s));
    check(cudaMemsetAsync(&r->id,0,4,s));
    verify<<<(tiles+rows-1)/rows,rows*32,0,s>>>((Pack*)w,packed,&r->id);
    check(cudaStreamSynchronize(s));
    unsigned mismatches;
    check(cudaMemcpy(&mismatches,&r->id,4,cudaMemcpyDeviceToHost));
    if (mismatches) {
        fprintf(stderr,"unpack failed for %u eight-weight groups\n",mismatches);
        return 1;
    }
    generate<<<256,256,0,s>>>(w,false);
    check(ink_head_pack(w,packed,s));
    // Disjoint hidden vectors with different signs and exponents.
    std::vector<unsigned short> host(2*width);
    for (auto& x : host) x = (std::rand() & 0x807f) | ((124 + std::rand()%5)<<7);
    unsigned short* h;
    check(cudaMalloc(&h,4*width));
    check(cudaMemcpyAsync(h,host.data(),4*width,cudaMemcpyHostToDevice,s));
    check(cudaStreamSynchronize(s));

    cudaGraphExec_t exec[4];
    for (int a=0;a<4;++a) {
        check(cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal));
        if (a==3) {
            check(ink_head_pair_packed(h,h+width,w,packed,r[6].logits,r[7].logits,&r[6].id,&r[7].id,s));
        } else if (a==2) {
            check(ink_head_pair(h,h+width,w,r[4].logits,r[5].logits,&r[4].id,&r[5].id,s));
        } else for (int i=0;i<2;++i) {
            Result& dst=r[a*2+i];
            if (!a) check(ink_head(h+i*width,w,dst.logits,&dst.id,s));
            else check(ink_head_packed(h+i*width,w,packed,dst.logits,&dst.id,s));
        }
        cudaGraph_t g;
        check(cudaStreamEndCapture(s,&g));
        check(cudaGraphInstantiate(&exec[a],g,0));
        check(cudaGraphDestroy(g));
        check(cudaGraphLaunch(exec[a],s));
    }
    check(cudaStreamSynchronize(s));
    std::vector<Result> results(8);
    check(cudaMemcpy(results.data(),r,8*sizeof(Result),cudaMemcpyDeviceToHost));
    for (int i=2;i<8;++i) {
        if (memcmp(&results[i],&results[i%2],sizeof(Result))) {
            fprintf(stderr,"logit or ID mismatch for result %d\n",i);
            return 1;
        }
    }
    printf("bit-exact weights, logits and IDs, %zu cache bytes\n",ink_head_pack_bytes());
    cudaEvent_t start,end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    constexpr int repeats=5;
    for (int round=0;round<6;++round) {
        float ms[4];
        for (int i=0;i<4;++i) {
            int a=(round%2 ? 3-i : i);
            check(cudaEventRecord(start,s));
            for(int k=0;k<repeats;++k) check(cudaGraphLaunch(exec[a],s));
            check(cudaEventRecord(end,s));
            check(cudaEventSynchronize(end));
            check(cudaEventElapsedTime(&ms[a],start,end));
        }
        printf("ms: raw %.4f, packed %.4f, raw pair (both) %.4f, packed pair (both) %.4f\n",
               ms[0]/(2*repeats),ms[1]/(2*repeats),ms[2]/repeats,ms[3]/repeats);
    }
    check_rounding(w,h,packed,r,s);
}
