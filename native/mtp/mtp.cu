#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cub/block/block_reduce.cuh>
#include <new>
#include <math_constants.h>
#include <cuda/functional>

namespace ink_mtp {
using B = __nv_bfloat16;
constexpr int D = 2304, V = 200058, P = 201024, C = 8192, Q = 3072, K = 1024, F = 9216;
constexpr int T = 256;
using Reduce = cub::BlockReduce<float, T>;

struct Layer {
    B mix[D], pre[D], mid[D], qnorm[128], knorm[128], cnorm[128];
    B q[Q*D], k[K*D], v[K*D], ck[K*D], cv[K*D], out[D*Q];
    B gate[F*D], up[F*D], down[D*F];
};

struct Weights {
    Layer layers[3];
    B norm[D], alpha[16], rnn_norm[D], rnn[768*5120], bias[768], prev[P*256];
    B head[P*D], fold[V*256], offset[V];
};

struct Work {
    B taps[C*4*D], mix[C*D], x[8*D], residual[8*D], delta[8*D];
    B q[8*Q], k[(C+8)*K], v[(C+8)*K], attn[8*Q], gate[8*F], up[8*F];
    B base[7*P], rnn_input[7*2*D], state[512], latent[256], last[D];
    float rope[(C+8)*128], scores[7*V], context[7*768], raw[768], correction[V];
    unsigned long long best[7];
};

struct Draft {
    Weights *w = nullptr;
    Work *b = nullptr;
    cudaStream_t stream = nullptr;
    cublasHandle_t handle = nullptr;
    ~Draft() {
        if (stream) cudaStreamSynchronize(stream);
        if (handle) cublasDestroy(handle);
        if (w) cudaFree(w);
        if (b) cudaFree(b);
        if (stream) cudaStreamDestroy(stream);
    }
};

__device__ float round_bf(float x) { return float(__float2bfloat16_rn(x)); }

// One row per CTA. For a residual update normalize the unrounded sum,
// while keeping a BF16 residual for the next sublayer.
__global__ void normalize(B *out, B *res, const B *delta, const B *gamma,
                          const B *features = nullptr, const B *alpha = nullptr) {
    __shared__ Reduce::TempStorage temp;
    __shared__ float scale;
    const int base = blockIdx.x * D;
    float x[D/T], sum = 0;
    #pragma unroll
    for (int j=0; j<D/T; ++j) {
        int i = j*T + threadIdx.x;
        float a = 0;
        if (features) {
            #pragma unroll
            for (int h=0; h<4; ++h)
                a += float(features[4*base + h*D + i]) * float(alpha[h]);
        } else {
            a = float(res[base+i]);
            if (delta) {
                a += float(delta[base+i]);
                res[base+i] = B(a);
            }
        }
        x[j] = a;
        sum += a*a;
    }
    sum = Reduce(temp).Sum(sum);
    if (threadIdx.x == 0) scale = rsqrtf(sum / D + 1.e-6f);
    __syncthreads();
    #pragma unroll
    for (int j=0; j<D/T; ++j) {
        int i = j*T + threadIdx.x;
        out[base+i] = B(x[j]*scale*float(gamma[i]));
    }
}

__global__ void rotate(B *rows, const B *gamma, const float *table, int heads) {
    using Sum = cub::BlockReduce<float, 64>;
    __shared__ Sum::TempStorage temp;
    __shared__ float scale;
    int lane = threadIdx.x;
    auto p = rows + blockIdx.x*128 + lane;
    auto t = table + (blockIdx.x/heads)*128 + lane;
    float a = float(p[0]), b = float(p[64]);
    float sum = Sum(temp).Sum(a*a+b*b);
    if (lane == 0) scale = rsqrtf(sum / 128 + 1.e-6f);
    __syncthreads();
    a = round_bf(a*scale*float(gamma[lane]));
    b = round_bf(b*scale*float(gamma[lane+64]));
    p[0] = B(a*t[0] - b*t[64]);
    p[64] = B(b*t[0] + a*t[64]);
}

// One CTA per query head. Every mask sees the whole block and the
// selected prefix. Query heads 3h..3h+2 share KV head h.
__global__ void attend(Work *b, int n) {
    extern __shared__ float logits[];
    __shared__ Reduce::TempStorage temp;
    __shared__ float maxval, total;
    int id = threadIdx.x, lane = id%32;
    auto query = b->q + blockIdx.x*128;
    int offset = (blockIdx.x%24)/3*128;
    float peak = -CUDART_INF_F;
    for (int i=id/32; i<n; i+=T/32) {
        float dot = 0;
        #pragma unroll
        for (int h=lane; h<128; h+=32)
            dot += float(query[h])*float(b->k[i*K+offset+h]);
        for (int s=16; s; s/=2) dot += __shfl_down_sync(0xffffffff, dot, s);
        if (!lane) {
            float l = dot * 0.08838834764831845f;
            logits[i] = l;
            peak = fmaxf(peak, l);
        }
    }
    peak = Reduce(temp).Reduce(peak, cuda::maximum<>());
    if (!id) maxval = peak;
    __syncthreads();
    float mass = 0;
    for (int i=id; i<n; i+=T) {
        float p = expf(logits[i]-maxval);
        logits[i] = p;
        mass += p;
    }
    mass = Reduce(temp).Sum(mass);
    if (!id) total = mass;
    __syncthreads();
    if (id<128) {
        float value = 0;
        for (int i=0; i<n; ++i)
            value += logits[i]*float(b->v[i*K+offset+id]);
        b->attn[blockIdx.x*128+id] = B(value/total);
    }
}

__global__ void activate(Work *b) {
    int i = blockIdx.x*T + threadIdx.x;
    float g = float(b->gate[i]);
    b->gate[i] = B(g/(1+expf(-g))*float(b->up[i]));
}

__global__ void prepare(Work *b) {
    int i = blockIdx.x*T + threadIdx.x;
    int step = i/D;
    b->rnn_input[2*step*D+i%D] = b->x[D+i];
    b->rnn_input[(2*step+1)*D+i%D] = b->last[i%D];
}

__global__ void previous(Work *b, const Weights *w, int step, int anchor) {
    int id = step ? int(~unsigned(b->best[step-1])) : anchor;
    b->state[256+threadIdx.x] = w->prev[id*256+threadIdx.x];
}

__global__ void update(Work *b, const Weights *w, int step) {
    float x[3];
    int i = threadIdx.x;
    for (int j=0; j<3; ++j) {
        int h = j*256+i;
        x[j] = round_bf((b->context[step*768+h] + float(w->bias[h])) + b->raw[h]);
    }
    float g = round_bf(1/(1+expf(-x[0])));
    float keep = round_bf(g*float(b->state[i]));
    float add = round_bf(round_bf(1-g)*round_bf(tanhf(x[1])));
    b->state[i] = B(keep+add);
    b->latent[i] = B(tanhf(x[2]));
}

__global__ void choose(Work *b, const Weights *w, int step) {
    using Max = cub::BlockReduce<unsigned long long, T>;
    __shared__ Max::TempStorage temp;
    unsigned i = blockIdx.x*T + threadIdx.x;
    unsigned long long key = 0;
    if (i<V) {
        float correction = round_bf(b->correction[i] + float(w->offset[i]));
        float raw = round_bf(float(b->base[step*P+i]) + correction);
        float score = round_bf(30*tanhf(raw/30));
        b->scores[step*V+i] = score;
        // Sort signed IEEE values, coalescing +/-0. Lower token wins ties.
        unsigned bits = __float_as_uint(score == 0 ? 0.f : score);
        unsigned ordered = (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u;
        key = ((unsigned long long)ordered << 32) | ~i;
    }
    auto winner = Max(temp).Reduce(key, cuda::maximum<>());
    if (!threadIdx.x) atomicMax(b->best+step, winner);
}

} // namespace ink_mtp

using namespace ink_mtp;
#define GPU(call) do { cudaError_t rc=(call); if(rc!=cudaSuccess) return cudaGetErrorString(rc); } while(0)
#define BLAS(call) do { cublasStatus_t rc=(call); if(rc!=CUBLAS_STATUS_SUCCESS) return cublasGetStatusString(rc); } while(0)

extern "C" void ink_mtp_close(Draft *d) { delete d; }

extern "C" const char *ink_mtp_open(Draft **out, const void **parts, const size_t *sizes,
                                     int count, const float *rope) {
    Draft *d = *out = new(std::nothrow) Draft;
    if (!d) return "allocation failure";
    GPU(cudaStreamCreateWithFlags(&d->stream, cudaStreamNonBlocking));
    BLAS(cublasCreate(&d->handle));
    BLAS(cublasSetStream(d->handle, d->stream));
    GPU(cudaMalloc(&d->w, sizeof(Weights)));
    GPU(cudaMalloc(&d->b, sizeof(Work)));
    size_t offset = 0;
    for (int i=0; i<count; ++i) {
        if (sizes[i] > sizeof(Weights)-offset) return "excess draft weights";
        GPU(cudaMemcpyAsync(reinterpret_cast<char*>(d->w)+offset, parts[i],
                            sizes[i], cudaMemcpyHostToDevice, d->stream));
        offset += sizes[i];
    }
    if (offset != sizeof(Weights)) return "missing draft weights";
    GPU(cudaMemcpyAsync(d->b->rope, rope, sizeof(d->b->rope), cudaMemcpyHostToDevice, d->stream));
    GPU(cudaStreamSynchronize(d->stream));
    return nullptr;
}

// Row-major X[m,k] @ W[n,k]^T. The recurrent projections take slices
// of a wider matrix. Keep the two contributions in FP32 until the gate.
static cublasStatus_t gemm(Draft *d, const B *x, const B *w, void *y,
                           int m, int n, int k, int stride=0, bool fp32=false) {
    const float one=1, zero=0;
    return cublasGemmEx(d->handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &one,
                        w, CUDA_R_16BF, stride ? stride : k, x, CUDA_R_16BF, k,
                        &zero, y, fp32 ? CUDA_R_32F : CUDA_R_16BF, n,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
}

extern "C" const char *ink_mtp_run(Draft *d, int n, int anchor, const B *taps,
                                    const B *block, float *scores) {
    if (!d || n<1 || n>C || anchor<0 || anchor>=V) return "invalid draft input";
    auto b = d->b;
    auto w = d->w;
    auto s = d->stream;
    GPU(cudaMemcpyAsync(b->taps, taps, n*4*D*sizeof(B), cudaMemcpyHostToDevice, s));
    GPU(cudaMemcpyAsync(b->residual, block, sizeof(b->residual), cudaMemcpyHostToDevice, s));
    for (int i=0; i<3; ++i) {
        auto l = w->layers+i;
        int start = (i==1 || n<=K) ? 0 : n-K;
        int rows = n-start;
        normalize<<<rows,T,0,s>>>(b->mix, nullptr, nullptr, l->mix, b->taps+start*4*D, w->alpha+4*i);
        normalize<<<8,T,0,s>>>(b->x, b->residual, i ? b->delta : nullptr, l->pre);
        BLAS(gemm(d,b->mix,l->ck,b->k,rows,K,D));
        BLAS(gemm(d,b->mix,l->cv,b->v,rows,K,D));
        BLAS(gemm(d,b->x,l->q,b->q,8,Q,D));
        BLAS(gemm(d,b->x,l->k,b->k+rows*K,8,K,D));
        BLAS(gemm(d,b->x,l->v,b->v+rows*K,8,K,D));
        rotate<<<rows*8,64,0,s>>>(b->k,l->cnorm,b->rope+start*128,8);
        rotate<<<8*8,64,0,s>>>(b->k+rows*K,l->knorm,b->rope+n*128,8);
        rotate<<<8*24,64,0,s>>>(b->q,l->qnorm,b->rope+n*128,24);
        attend<<<8*24,T,(rows+8)*sizeof(float),s>>>(b,rows+8);
        BLAS(gemm(d,b->attn,l->out,b->delta,8,D,Q));
        normalize<<<8,T,0,s>>>(b->x,b->residual,b->delta,l->mid);
        BLAS(gemm(d,b->x,l->gate,b->gate,8,F,D));
        BLAS(gemm(d,b->x,l->up,b->up,8,F,D));
        activate<<<8*F/T,T,0,s>>>(b);
        BLAS(gemm(d,b->gate,l->down,b->delta,8,D,F));
    }
    normalize<<<8,T,0,s>>>(b->x,b->residual,b->delta,w->norm);
    normalize<<<1,T,0,s>>>(b->last,nullptr,nullptr,w->rnn_norm,b->taps+(n-1)*4*D,w->alpha+12);
    BLAS(gemm(d,b->x+D,w->head,b->base,7,P,D));
    prepare<<<7*D/T,T,0,s>>>(b);
    BLAS(gemm(d,b->rnn_input,w->rnn+512,b->context,7,768,2*D,5120,true));
    GPU(cudaMemsetAsync(b->best,0,sizeof(b->best),s));
    GPU(cudaMemsetAsync(b->state,0,sizeof(b->state),s));
    for (int i=0; i<7; ++i) {
        previous<<<1,T,0,s>>>(b,w,i,anchor);
        BLAS(gemm(d,b->state,w->rnn,b->raw,1,768,512,5120,true));
        update<<<1,T,0,s>>>(b,w,i);
        BLAS(gemm(d,b->latent,w->fold,b->correction,1,V,256,0,true));
        choose<<<(V+T-1)/T,T,0,s>>>(b,w,i);
    }
    GPU(cudaGetLastError());
    GPU(cudaMemcpyAsync(scores,b->scores,sizeof(b->scores),cudaMemcpyDeviceToHost,s));
    GPU(cudaStreamSynchronize(s));
    return nullptr;
}
