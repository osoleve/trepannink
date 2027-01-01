// nvcc -std=c++17 -O3 -arch=sm_121 residual.cu residual_test.cu -o residual_test
// Synthetic only. Orthogonal sign vectors make the chosen softmax outputs
// one-hot to BF16 precision. Compare both message selection and mixing.
#include "residual.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    constexpr int N = 160;
    check(cudaMalloc(&work, N*128*1024));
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
    // Compare varied token-major rows, including both shared four-tap histories.
    std::vector<int> ids(N);
    for (int i = 0; i < N; ++i) ids[i] = i%3;
    auto tokens = upload(ids);
    unsigned seed = 123;
    auto random_rows = [&](int count) {
        std::vector<B> data(count*N*D);
        for (auto &v : data) {
            seed = 1664525u*seed + 1013904223u;
            v = B(float(int(seed>>24)-128)/64.f);
        }
        return upload(data);
    };
    blocks = random_rows(4);
    previous = random_rows(2);
    att = random_rows(1);
    mlp = random_rows(1);
    constexpr size_t count = 6*N*D;
    auto rows = upload(std::vector<B>(count));
    std::vector<B> expected(count), got(count);
    std::vector<unsigned char> saved(256*1024), after(saved.size());
    for (int layer : {6,11}) for (bool gated : {false,true})
    for (int length : {3, 4, 5, 7, 8, 9, 14, 15, 16, 17, 23, 24, 31, 32, N}) {
        for (int n : {1,length}) {
            check(cudaMemsetAsync(cache, 0, saved.size(), s));
            check(cudaMemsetAsync(rows, 0xff, count*sizeof(B), s));
            for (int t = 0; t < length; t += n) {
                int i = t*D;
                auto h = rows+i;
                ink_embed(w,tokens+t,h,s,n);
                ink_pre(w,layer,blocks+4*i,h,gated?previous+2*i:nullptr,
                        h+N*D,h+2*N*D,h+3*N*D,work,s,n);
                ink_mid(w,layer,blocks+4*i,h,att+i,cache,h+4*N*D,work,s,n);
                ink_post(w,layer,mlp+i,cache,h+5*N*D,work,s,n);
            }
            check(cudaStreamSynchronize(s));
            check(cudaMemcpy((n==1?expected:got).data(), rows, count*sizeof(B), cudaMemcpyDeviceToHost));
            check(cudaMemcpy((n==1?saved:after).data(), cache, saved.size(), cudaMemcpyDeviceToHost));
        }
        if (std::memcmp(expected.data(), got.data(), count*sizeof(B)) || saved != after) {
            fprintf(stderr, "layer %d gated %d rows %d residual block mismatch\n", layer, int(gated), length);
            return 1;
        }
    }
    puts("Full and partial residual blocks and histories match serial at both layers with and without gates");
    // Exercise every rank and channel, with both shared and separate Q/K/V
    // branches. The tensor reductions can round differently from the serial ones.
    auto random_weights=[&](int n,float multiplier) {
        std::vector<B> data(n);
        for(auto& v : data) {
            seed=1664525u*seed+1013904223u;
            v=B((int(seed>>24)-128)*multiplier);
        }
        return upload(data);
    };
    auto extra=upload(std::vector<B>(N*64));
    InkHistories lanes;
    for (auto& slot : lanes.cache) check(cudaMalloc(&slot,saved.size()));
    for(int layer : {6,11}) {
        for(auto name : {"attn","k","v","mlp"}) {
            auto key=root+"layers."+std::to_string(layer)+".controllers."+name+".";
            w[key+"down_weight"]=random_weights(64*2*D,.0002f);
            w[key+"forget_weight"]=random_weights(D*64,.0015f);
            w[key+"gain_weight"]=random_weights(D*64,.0015f);
        }
        int stride=N*D;
        // Compare independent lane histories with one token at a time.
        // Exercise every controller rank and poison the prior work area.
        // Sliding Q/K/V coincide only before cross-pass gating.
        for (bool repeat : {false,true}) for (int width=1;width<=4;++width) {
            for (bool batch : {false,true}) {
                check(cudaMemsetAsync(rows,0xff,count*sizeof(B),s));
                check(cudaMemsetAsync(work,0xff,width*128*1024,s));
                for (auto slot : lanes.cache) check(cudaMemsetAsync(slot,0,saved.size(),s));
                int n=batch ? width : 1;
                for (int t=0;t<width;t+=n) {
                    int i=t*D;
                    auto h=rows+i;
                    ink_embed(w,tokens+t,h,s,n);
                    bool shared=ink_pre(w,layer,blocks+4*i,h,repeat?previous+2*i:nullptr,h+stride,
                                        h+2*stride,h+3*stride,work,s,n,nullptr,batch);
                    if (shared != (batch && layer==6 && !repeat)) return 1;
                    ink_mid(w,layer,blocks+4*i,h,att+i,lanes.cache[t],h+4*stride,work,s,n,
                            nullptr,nullptr,repeat,batch?&lanes:nullptr);
                }
                check(cudaStreamSynchronize(s));
                check(cudaMemcpy((batch?got:expected).data(),rows,count*sizeof(B),cudaMemcpyDeviceToHost));
            }
            if (layer==6 && !repeat) {
                for (int field : {2,3}) {
                    auto p=expected.data()+field*stride;
                    if (std::memcmp(p,expected.data()+stride,width*D*sizeof(B))) return 1;
                    // The caller passes Q to all three projections here.
                    std::memset(p,0xff,width*D*sizeof(B));
                }
            }
            if (std::memcmp(expected.data(),got.data(),count*sizeof(B))) {
                fprintf(stderr,"lane residual mismatch at layer %d repeat %d width %d\n",
                        layer,int(repeat),width);
                return 1;
            }
        }
        puts("Lane inputs match scalar at widths 1-4 with and without gates");
        for(bool fast : {false,true}) {
            check(cudaMemsetAsync(cache,0,saved.size(),s));
            check(cudaMemsetAsync(rows,0xff,count*sizeof(B),s));
            ink_embed(w,tokens,rows,s,N);
            ink_pre(w,layer,blocks,rows,previous,rows+stride,rows+2*stride,rows+3*stride,
                    work,s,N,fast?extra:nullptr);
            ink_mid(w,layer,blocks,rows,att,cache,rows+4*stride,work,s,N,nullptr,fast?extra:nullptr);
            check(cudaStreamSynchronize(s));
            check(cudaMemcpy((fast?got:expected).data(),rows,5*stride*sizeof(B),cudaMemcpyDeviceToHost));
        }
        for(int field=1;field<=4;field++) {
            double diff=0,norm=0;
            for(int j=field*stride;j<(field+1)*stride;j++) {
                double x=float(expected[j]), delta=float(got[j])-x;
                diff+=delta*delta;
                norm+=x*x;
            }
            double error=sqrt(diff/norm);
            printf("tensor gates layer %d field %d relative L2 %.7g\n",layer,field,error);
            if(!(error<.01)) return 1;
        }
        // The fast branch above filled got for a whole tile. Compare
        // partial tiles with its prefix and guard every output boundary.
        for (int n : {128,129,135,136,137,143,145,159}) {
            check(cudaMemsetAsync(cache,0,saved.size(),s));
            check(cudaMemsetAsync(rows,0xff,count*sizeof(B),s));
            ink_embed(w,tokens,rows,s,n);
            ink_pre(w,layer,blocks,rows,previous,rows+stride,rows+2*stride,rows+3*stride,work,s,n,extra);
            ink_mid(w,layer,blocks,rows,att,cache,rows+4*stride,work,s,n,nullptr,extra);
            check(cudaStreamSynchronize(s));
            check(cudaMemcpy(expected.data(),rows,5*stride*sizeof(B),cudaMemcpyDeviceToHost));
            for(int f=1;f<=4;f++) {
                auto a=expected.data()+f*stride;
                if(std::memcmp(a,got.data()+f*stride,n*D*sizeof(B))) return 1;
                for(int j=n*D;j<stride;j++) {
                    unsigned short bits;
                    std::memcpy(&bits,a+j,sizeof(bits));
                    if(bits!=0xffff) return 1;
                }
            }
        }
        puts("Partial tensor gates match active rows and preserve canaries");
    }
    check(cudaDeviceReset());
}
