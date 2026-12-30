// Independent scalar reference for the SM121 activation packer and MMA.
#include <memory>
#include "../../native/decode/moe.cu"
#include <cstdio>
#include <random>
#include <cmath>
#include <stdexcept>

namespace {
void check(cudaError_t err) {
    if(err!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}
template<typename T>
T* shared(size_t n=1) {
    T *p;
    check(cudaMallocManaged(&p,n*sizeof(T)));
    return p;
}
float unpack(unsigned code) {
    constexpr float level[]={0,.5,1,1.5,2,3,4,6};
    return code&8 ? -level[code&7] : level[code&7];
}
float scale(unsigned char code) {
    return std::ldexp(float((code&7)+(code<8 ? 0 : 8)),std::max(int(code/8),1)-10);
}
unsigned nearest(float x) {
    unsigned best=0;
    for(unsigned j=1;j<8;j++) {
        float delta=std::abs(std::abs(x)-unpack(j))-std::abs(std::abs(x)-unpack(best));
        if(delta<0 || (delta==0 && j%2==0)) best=j;
    }
    return best+(std::signbit(x) ? 8 : 0);
}
void verify_row(const BF* x,int width,const unsigned* codes,const Byte* sf,float outer) {
    float top=0;
    for(int i=0;i<width;i++) top=std::max(top,fabsf(float(x[i])));
    if(outer!=top*(1.f/1536)) throw std::runtime_error("row scale");
    float enc=std::min(1536.f/top,FLT_MAX);
    for(int i=0;i<width;i+=16) {
        float peak=0,best=INFINITY;
        for(int j=0;j<16;j++) peak=std::max(peak,fabsf(float(x[i+j])));
        unsigned long long bits=0;
        Byte best_scale=0;
        for(float divisor:{6.f,4.f}) {
            float a=peak*(enc*(1.f/divisor));
            Byte chosen=0;
            for(int j=1;j<=126;j++) {
                float d=fabsf(scale(j)-a)-fabsf(scale(chosen)-a);
                if(d<0 || (d==0 && !(j&1))) chosen=j;
            }
            float inv=std::min(1.f/(scale(chosen)*(1.f/enc)),FLT_MAX);
            float errors[16];
            unsigned long long packed=0;
            for(int j=0;j<16;j++) {
                float v=x[i+j];
                unsigned q=nearest(v*inv);
                packed|=(unsigned long long)q<<(4*j);
                errors[j]=fabsf(fmaf(unpack(q)*scale(chosen),outer,-v));
            }
            for(int k=1;k<16;k*=2) for(int j=0;j<16;j+=2*k) errors[j]+=errors[j+k];
            if(errors[0]<best) { best=errors[0]; bits=packed; best_scale=chosen; }
        }
        if(sf[i/16]!=best_scale || memcmp(&bits,codes+i/8,8)) throw std::runtime_error("scale or nibbles");
    }
}

// The same rearranged bytes feed short prompt and scalar decode kernels.
// Their arithmetic stays identical, including the BF16 rounding points.
template<bool up>
void compare_packing(Matrix original, Matrix packed, const BF* x) {
    auto raw=shared<Block>(), tiled_copy=shared<Block>();
    check(cudaMemset(raw,0,sizeof(Block)));
    check(cudaDeviceSynchronize());
    raw->jobs=1;
    raw->hot_count=1;
    auto& g=raw->groups[0];
    auto& h=raw->hot[0];
    g.count=5;
    g.outer1=g.outer2=.25f;
    h.count=11;
    for(int i=0;i<16;i++) {
        auto& r=raw->rows[i];
        r.first[0]=r.second[0]=.25f;
        if(!up) memcpy(r.hidden[0],x+i*M,M*sizeof(BF));
        if(i<5) g.slot[i]=i*K;
        else h.slot[i-5]=i*K;
    }
    check(cudaMemcpy(tiled_copy,raw,sizeof(Block),cudaMemcpyDefault));
    auto compare=[&](int rows) {
        check(cudaDeviceSynchronize());
        for(int i=0;i<rows;i++) {
            auto field=[](Work& v){ return up ? v.gate_up[0] : v.down[0]; };
            if(memcmp(field(raw->rows[i]),field(tiled_copy->rows[i]),H*sizeof(BF)))
                throw std::runtime_error("short path differs after repack");
        }
    };
    project<true,up,false><<<H/8,256>>>(original,x,nullptr,raw->rows);
    project<true,up,false,true><<<H/8,256>>>(packed,x,nullptr,tiled_copy->rows);
    compare(1);
    grouped<true,up><<<dim3(1,H/GroupWarps),GroupWarps*32>>>(original,x,raw);
    grouped<true,up,true><<<dim3(1,H/GroupWarps),GroupWarps*32>>>(packed,x,tiled_copy);
    hot_tiles<true,up><<<H/(HotWarps*16),HotWarps*32>>>(original,x,raw);
    hot_tiles<true,up,true><<<H/(HotWarps*16),HotWarps*32>>>(packed,x,tiled_copy);
    compare(16);
    check(cudaFree(raw)); check(cudaFree(tiled_copy));
}

template<int W>
void test(std::mt19937& rng,WideBlock* s,QuantRows<W>* q) {
    constexpr bool up=W==H;
    constexpr int N=64;
    BF* input=shared<BF>(W*N);
    auto row=[&](int i) {return up ? input+i*W : s->rows[i].hidden[i%K];};
    for(int i=0;i<N;i++) for(int j=0;j<W;j++)
        row(i)[j]=BF(!i || j<16 ? 0.f : (int(rng()%201)-100)*(i+1)*.000015625f);
    quantize4<W><<<up ? N : N*K,up ? 288 : 160>>>(input,s,q);
    check(cudaDeviceSynchronize());
    auto act=[](int i) {return up ? i : i*K+i%K;};
    for(int i=0;i<N;i++)
        verify_row(row(i),W,q->bits[act(i)],reinterpret_cast<Byte*>(q->scale[act(i)]),q->outer[act(i)]);
    Byte* w=shared<Byte>(H*W/2);
    Byte* sf=shared<Byte>(H*W/16);
    for(int i=0;i<H*W/2;i++) w[i]=rng();
    for(int i=0;i<H*W/16;i++) sf[i]=48+rng()%32;
    float* outer=shared<float>(2);
    outer[0]=1; outer[1]=4;
    Matrix mat{w,sf,outer,outer+1};
    auto dot=[&](int i,int col) {
        double sum=0;
        const Byte* scales=reinterpret_cast<const Byte*>(q->scale[act(i)]);
        for(int j=0;j<W;j++) {
            unsigned b=(w[(col*W+j)/2]>>(4*(j%2)))&15;
            unsigned a=(q->bits[act(i)][j/8]>>(4*(j%8)))&15;
            sum+=double(unpack(a)*scale(scales[j/16]))*double(unpack(b)*scale(sf[(col*W+j)/16]));
        }
        return float(BF(float(sum)*(.25f*q->outer[act(i)])));
    };
    auto packed=shared<Byte>(H*W/2);
    auto packed_sf=shared<Byte>(H*W/16);
    check(cudaMemcpy(packed,w,H*W/2,cudaMemcpyDefault));
    check(cudaMemcpy(packed_sf,sf,H*W/16,cudaMemcpyDefault));
    pack4<W><<<H/16,256>>>(reinterpret_cast<uint4*>(packed),reinterpret_cast<unsigned*>(packed_sf));
    check(cudaDeviceSynchronize());
    mat.weight=packed;
    mat.scale=packed_sf;
    if(!up) for(int i=0;i<16;i++) memcpy(input+i*W,row(i+1),W*sizeof(BF));
    compare_packing<up>({w,sf,outer,outer+1},mat,up ? input+W : input);
    int checked=0;
    for(int n:{5,16,23,32,53,64}) {
        s->tiles[0].count=n;
        s->tiles[0].expert=0;
        for(int i=0;i<n;i++) { int r=(29*i+3)%N; s->tiles[0].slot[i]=r*K+r%K; }
        scaled4<W><<<projection_grid(1),WideWarps*32>>>(mat,q,s,1);
        check(cudaDeviceSynchronize());
        auto saved=std::make_unique<Work[]>(N);
        for(int j=0;j<n;j++) {
            int i=(29*j+3)%N;
            saved[i]=s->rows[i];
        }
        scaled4<W,false><<<projection_grid(1),WideWarps*32>>>({w,sf,outer,outer+1},q,s,1);
        check(cudaDeviceSynchronize());
        for(int j=0;j<n;j++) {
            int i=(29*j+3)%N;
            auto result=[&](Work& r) -> BF* {
                return up ? r.hidden[i%K] : r.down[i%K];
            };
            if(memcmp(result(saved[i]),result(s->rows[i]),(up ? M : H)*sizeof(BF)))
                throw std::runtime_error("row-major MMA differs");
        }
        for(int j=0;j<n;j++) for(int c=0;c<(up ? M : H);c+=37) {
            int i=(29*j+3)%N;
            float ref,got;
            if(up) {
                float a=dot(i,2*c),b=dot(i,2*c+1);
                ref=float(BF(4*tanhf(a/4)*(1.f/(1.f+expf(-a)))*(25*tanhf(b*(1.f/25)))));
                got=s->rows[i].hidden[i%K][c];
            } else {
                ref=dot(i,c);
                got=s->rows[i].down[i%K][c];
            }
            if(!(fabsf(got-ref)<=.01f*fabsf(ref)+1e-5f)) {
                printf("row %d col %d expected %g got %g\n",i,c,ref,got);
                throw std::runtime_error("MMA result");
            }
            checked++;
        }
    }
    printf("width %d: %d exact activation rows, %d output checks\n",W,N,checked);
    check(cudaFree(packed)); check(cudaFree(packed_sf));
    check(cudaFree(input)); check(cudaFree(w)); check(cudaFree(sf)); check(cudaFree(outer));
}
}
int main() {
    std::mt19937 rng(1059);
    auto s=shared<WideBlock>();
    check(cudaMemset(s,0,sizeof(WideBlock)));
    auto q=shared<QuantStorage>();
    test<H>(rng,s,&q->input);
    test<M>(rng,s,&q->hidden);
    check(cudaFree(s)); check(cudaFree(q));
}
