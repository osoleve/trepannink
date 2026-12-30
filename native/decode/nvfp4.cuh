// SM121 block-scaled prefill. Each activation row has an outer scale
// and one E4M3 scale per sixteen E2M1 values. Share the first projection's
// quantized row across all eight routes. Reuse storage for the second.
template<int Width>
struct QuantRows {
    static constexpr int Rows=InkWideRows*(Width==H ? 1 : K);
    unsigned bits[Rows][Width/8];
    unsigned scale[Rows][Width/64];
    float outer[Rows];
};
union QuantStorage { QuantRows<H> input; QuantRows<M> hidden; };
static_assert(sizeof(WideBlock)+sizeof(QuantStorage)<=InkWideScratch);

struct Candidate4 {
    unsigned code;
    Byte scale;
    float error;
};

__device__ __forceinline__ Candidate4 candidate4(const float (&x)[8], float scale,
                                                float decoder, float outer) {
    Byte sf=__nv_cvt_float_to_fp8(scale,__NV_SATFINITE,__NV_E4M3);
    float block=float(__half(__nv_cvt_fp8_to_halfraw(sf,__NV_E4M3)));
    float inv=fminf(__fdiv_rn(1.f,block*decoder),FLT_MAX);
    unsigned bits=0;
    float err[4];
    #pragma unroll
    for(int i=0;i<4;++i) {
        unsigned byte;
        unsigned raw;
        asm volatile("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b,%3,%2;"
                     "cvt.u32.u8 %0,b; cvt.rn.f16x2.e2m1x2 %1,b; }"
                     : "=r"(byte),"=r"(raw) : "f"(x[2*i]*inv),"f"(x[2*i+1]*inv));
        bits|=byte<<(8*i);
        __half2 pair;
        memcpy(&pair,&raw,sizeof(raw));
        float2 y=__half22float2(pair);
        err[i]=fabsf(fmaf(y.x*block,outer,-x[2*i]))+fabsf(fmaf(y.y*block,outer,-x[2*i+1]));
    }
    float e=(err[0]+err[1])+(err[2]+err[3]);
    return {bits,sf,e+__shfl_xor_sync(mask,e,1)};
}

template<int Width>
__global__ void quantize4(const BF *x, const WideBlock* w, QuantRows<Width>* dst) {
    constexpr int Warps=(Width/8+31)/32;
    int row=blockIdx.x, lane=threadIdx.x%32, j=threadIdx.x;
    const BF* src=Width==H ? x+row*Width : w->rows[row/K].hidden[row%K];
    float v[8], peak=0;
    uint4 data={};
    if(j<Width/8) data=reinterpret_cast<const uint4*>(src)[j];
    #pragma unroll
    for(int i=0;i<8;++i) {
        v[i]=float(reinterpret_cast<BF*>(&data)[i]);
        peak=fmaxf(peak,fabsf(v[i]));
    }
    peak=fmaxf(peak,__shfl_xor_sync(mask,peak,1));
    float top=peak;
    #pragma unroll
    for(int i=2;i<=16;i*=2) top=fmaxf(top,__shfl_xor_sync(mask,top,i));
    __shared__ float partial[Warps];
    if(!lane) partial[j/32]=top;
    __syncthreads();
    #pragma unroll
    for(int i=0;i<Warps;++i) top=fmaxf(top,partial[i]);
    float outer=top*(1.f/1536.f);
    if(!j) dst->outer[row]=outer;
    float enc=fminf(__fdiv_rn(1536.f,top),FLT_MAX), dec=__fdiv_rn(1.f,enc);
    Candidate4 a=candidate4(v,peak*(enc*(1.f/6.f)),dec,outer);
    Candidate4 b=candidate4(v,peak*(enc*.25f),dec,outer);
    auto best=b.error<a.error ? b : a;
    if(j<Width/8) {
        dst->bits[row][j]=best.code;
        if(!(j%2)) reinterpret_cast<Byte*>(dst->scale[row])[j/2]=best.scale;
    }
}

__device__ __forceinline__ void mma4(float* d, uint4 a, uint2 b, unsigned sa, unsigned sb) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                 : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
                 : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y),"r"(sa),"r"(sb));
}

// A quad contributes two row scales from lanes 0 and 1, and the
// column scale from lane 0. Each scale word covers four K blocks.
template<int Width,int Strips,bool Packed>
__device__ __forceinline__ void product4(Matrix mat,const QuantRows<Width>* src,WideBlock* s,
                                         const TileJobs& g,int n) {
    constexpr bool first=Width==H;
    int lane=threadIdx.x%4, group=threadIdx.x%32/4;
    int col=(blockIdx.y*WideWarps+threadIdx.x/32)*16;
    int weight=g.expert*H+col+group;
    // Row-major weights give decode warps contiguous 128-byte loads.
    // Keep the same MMA fragments and reduction order in both layouts.
    auto bits=reinterpret_cast<const unsigned*>(mat.weight)+lane+
              (Packed ? (weight-group)*(Width/8)+group*8 : weight*(Width/8));
    auto scale=reinterpret_cast<const unsigned*>(mat.scale)+
               (Packed ? (weight-group)*(Width/64)+group : weight*(Width/64));
    float outer=mat.amax[g.expert]/mat.denominator[0];
    int row[2*Strips];
    #pragma unroll
    for(int i=0;i<2*Strips;++i) {
        int slot=g.slot[min(n-1,group+8*i)];
        row[i]=first ? slot/K : slot;
    }
    float f[Strips][2][4]={};
    #pragma unroll 2
    for(int k=0;k<Width/64;k++) {
        auto w=bits+(Packed ? 128 : 8)*k;
        auto sf=scale+(Packed ? 16 : 1)*k;
        constexpr int next=Packed ? 64 : Width;
        uint2 b[2]={{w[0],w[4]},{w[next],w[next+4]}};
        unsigned sb[2]={sf[0],sf[Packed ? 8 : Width/8]};
        #pragma unroll
        for(int i=0;i<Strips;i++) {
            auto lo=src->bits[row[2*i]]+8*k+lane, hi=src->bits[row[2*i+1]]+8*k+lane;
            uint4 a={lo[0],hi[0],lo[4],hi[4]};
            unsigned sa=src->scale[(lane&1) ? row[2*i+1] : row[2*i]][k];
            #pragma unroll
            for(int j=0;j<2;j++) mma4(f[i][j],a,b[j],sa,sb[j]);
        }
    }
    #pragma unroll
    for(int i=0;i<2*Strips;i++) {
        if(group+8*i>=n) continue;
        int slot=g.slot[group+8*i];
        auto& w=s->rows[slot/K];
        float mul=outer*src->outer[row[i]];
        #pragma unroll
        for(int j=0;j<2;j++) {
            float* a=f[i/2][j]+2*(i%2);
            auto pair=__floats2bfloat162_rn(a[0]*mul,a[1]*mul);
            if constexpr (first) w.hidden[slot%K][col/2+4*j+lane]=gated(pair.x,pair.y);
            else reinterpret_cast<__nv_bfloat162*>(w.down[slot%K])[col/2+4*j+lane]=pair;
        }
    }
}

template<int Width,bool Packed=true>
__global__ __launch_bounds__(WideWarps*32,2) void scaled4(Matrix mat,const QuantRows<Width>* src,
                                                          WideBlock* s,unsigned count) {
    unsigned job=blockIdx.z*Sweep+blockIdx.x;
    if(job>=count) return;
    const auto& g=s->tiles[job];
    int n=g.count;
    if(!n) return;
    if(n<=16) product4<Width,1,Packed>(mat,src,s,g,n);
    else if(n<=32) product4<Width,2,Packed>(mat,src,s,g,n);
    else product4<Width,4,Packed>(mat,src,s,g,n);
}
