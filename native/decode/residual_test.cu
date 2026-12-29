// nvcc -std=c++17 -O3 -arch=sm_121 residual.cu residual_test.cu -o residual_test
// Synthetic only. Orthogonal sign vectors make the chosen softmax outputs
// one-hot to BF16 precision. Compare both message selection and mixing.
#include "residual.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using B = __nv_bfloat16;
constexpr int D = 2304;
void check(cudaError_t rc) {
    if (rc != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(rc));
        std::exit(1);
    }
}

template<class T> T* upload(const std::vector<T>& x) {
    T* p;
    check(cudaMalloc(&p, x.size()*sizeof(T)));
    check(cudaMemcpy(p, x.data(), x.size()*sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
float sign_at(int i, int bit) { return i & (1 << bit) ? -1.f : 1.f; }
template<class T> std::vector<T> wave(int bit, int rows = 1) {
    std::vector<T> x(rows*D);
    for (int i = 0; i < rows*D; ++i) x[i] = sign_at(i % D, bit + i / D);
    return x;
}
template<class F> void expect(const char* name, B* p, F expected) {
    std::vector<B> x(D);
    check(cudaMemcpy(x.data(), p, D*sizeof(B), cudaMemcpyDeviceToHost));
    for (int i = 0; i < D; ++i) {
        float target = B(expected(i));
        if (float(x[i]) != target) {
            fprintf(stderr, "%s[%d] expected %g, got %g\n", name, i, target, float(x[i]));
            std::exit(1);
        }
    }
}

int main() {
    InkResidualWeights w;
    const std::string root = "model.llm.";
    auto scale = upload(std::vector<B>(D, B(1.f)));
    w[root+"embed.weight"] = upload(wave<B>(0,3));
    w[root+"embed_norm.weight"] = w[root+"norm.weight"] = scale;
    w[root+"attn_res.output_query"] = upload(wave<float>(3));
    B* blocks = upload(wave<B>(0,4));
    B* previous = upload(wave<B>(3,2));
    // All gates read rank 0. Both normalized inputs start at +1.
    std::vector<B> down(64*2*D, B(0.f)), gain(D*64, B(0.f));
    down[0] = down[D] = B(.25f);
    for (int i = 0; i < D; ++i) gain[i*64] = B(1.f);
    auto d = upload(down), f = upload(gain);
    std::vector<float> qm(24*D), kv(24*D);
    for (int layer : {6,11}) {
        auto p = root+"layers."+std::to_string(layer)+".";
        for (int i = 0; i < 2*D; ++i) {
            int at = (layer-6)*2*D+i;
            qm[at] = sign_at(i%D, 3+i/D);
            kv[at] = sign_at(i%D, 4-i/D);
        }
        int b = 0;
        for (auto name : {"attn", "k", "v", "mlp"}) {
            auto key = p+"controllers."+name+".";
            w[key+"down_weight"] = d;
            w[key+"forget_weight"] = f;
            ++b;
            for (int i = 0; i < D; ++i) gain[i*64] = B(float(b));
            w[key+"gain_weight"] = upload(gain);
        }
        for (auto norm : {"attn_norm", "mlp_norm", "q_input_norm", "k_input_norm", "v_input_norm"})
            w[p+norm+".weight"] = scale;
        w[root+"attn_res.attn_queries."+std::to_string(layer-1)] = upload(wave<float>(0,layer==6?1:3));
        w[root+"attn_res.mlp_queries."+std::to_string(layer)] = upload(wave<float>(layer==6?2:0));
        w[p+"attn_sconv.weight"] = upload(std::vector<B>(4*D,B(.5f)));
        w[p+"mlp_sconv.weight"] = upload(std::vector<B>(4*D,B(.25f)));
    }
    w[root+"middle_cycle_cross_pass_queries"] = upload(qm);
    w[root+"middle_cycle_cross_pass_kv_queries"] = upload(kv);
    auto token = upload(std::vector<int>{2});
    auto att = upload(wave<B>(5)), mlp = upload(wave<B>(6));
    auto buf = upload(std::vector<B>(7*D));
    void *cache, *work;
    check(cudaMalloc(&cache, 256*1024));
    check(cudaMalloc(&work, 4*1024*1024));
    cudaStream_t s;
    check(cudaStreamCreate(&s));
    for (int layer : {6,11}) for (bool gated : {false,true}) {
        check(cudaMemsetAsync(cache, 0, 256*1024, s));
        check(cudaStreamSynchronize(s));
        check(cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal));
        ink_embed(w,token,buf,s);
        ink_pre(w,layer,blocks,buf,gated?previous:nullptr,buf+D,buf+2*D,buf+3*D,work,s);
        ink_mid(w,layer,blocks,buf,att,cache,buf+4*D,work,s);
        ink_post(w,layer,mlp,cache,buf+5*D,work,s);
        ink_final(w,blocks,buf,buf+6*D,s);
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamEndCapture(s,&graph));
        check(cudaGraphInstantiate(&exec,graph,0));
        for (int step = 1; step <= 4; ++step) {
            check(cudaGraphLaunch(exec,s));
            check(cudaStreamSynchronize(s));
            expect("embed",buf,[](int i){ return sign_at(i,2); });
            for (int b = 0; b < 4; ++b) {
                expect("gate",buf+(b+1)*D,[&](int i) {
                    int bit = b == 3 ? (layer == 6 ? 2 : 0) : (layer == 6 ? 0 : b);
                    float x = sign_at(i,bit);
                    if (!gated) return x;
                    float a = 1.f - tanhf(.5f), z = tanhf(.5f*(b+1));
                    return (a*x+z*sign_at(i,3+b%2))/sqrtf(a*a+z*z+1.e-6f);
                });
            }
            expect("post",buf+5*D,[&](int i) {
                float x = B(sign_at(i,5)*(1.f+step*.5f)/sqrtf(5.f));
                float y = B(sign_at(i,6)*(1.f+step*.25f)/sqrtf(5.f));
                return (layer == 6 ? x : x+sign_at(i,2)) + y;
            });
            expect("final",buf+6*D,[](int i){ return sign_at(i,3); });
        }
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
    }
    puts("synthetic residual graph: 16 replays passed");
    check(cudaDeviceReset());
}
