// Diagnostic translation unit. Reuse the actual projection kernels and their
// inputs in place. Link this instead of moe.o in a disposable benchmark build.
#define ink_moe_block original_block
#define ink_moe_wide original_wide
#define ink_moe original_decode
#include "../../native/decode/moe.cu"
#undef ink_moe
#undef ink_moe_block
#undef ink_moe_wide

#include <ctime>
#include <unistd.h>
#include <vector>
#include <cstdio>

namespace {
using Weights = std::unordered_map<std::string,void*>;
int visit = -1;
enum Mode { Routed, Control, Decode };
int mode = Routed;
int target_ms = 65;
void check(cudaError_t e) {
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
long long wall() {
    timespec t;
    clock_gettime(CLOCK_REALTIME,&t);
    return t.tv_sec*1000000000LL+t.tv_nsec;
}

// CUDA events bracket only the repeated projections. Idle margins let a PM
// sample straddle a boundary without counting the preceding router or activation.
template<class F>
void measure(const char* name, int layer, int n, int experts, int groups, int padded,
             int chain, cudaStream_t st, F launch) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cudaEvent_t a,b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    check(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
    for(int i=0;i<chain;i++) launch(i);
    check(cudaStreamEndCapture(st,&graph));
    check(cudaGraphInstantiate(&exec,graph,0));
    check(cudaGraphLaunch(exec,st));
    check(cudaEventRecord(a,st));
    check(cudaGraphLaunch(exec,st));
    check(cudaEventRecord(b,st));
    check(cudaEventSynchronize(b));
    float ms;
    check(cudaEventElapsedTime(&ms,a,b));
    int repeats=std::max(1,std::min(2048,int(target_ms/ms+.5f)));
    usleep(10000);
    auto start=wall();
    check(cudaEventRecord(a,st));
    for(int i=0;i<repeats;i++) check(cudaGraphLaunch(exec,st));
    check(cudaEventRecord(b,st));
    check(cudaEventSynchronize(b));
    auto stop=wall();
    check(cudaEventElapsedTime(&ms,a,b));
    usleep(10000);
    printf("%s %d %lld %lld %.6f %d %d %d %d %d %d\n",
        name,repeats*chain,start,stop,ms,visit,layer,n,experts,groups,padded);
    fflush(stdout);
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
}

#ifdef ROOF_LEGACY_GRID
constexpr int HotWarps=WideWarps;
#endif

template<bool nv4, bool first>
void wide(Matrix mat,const BF* x,WideBlock* s,cudaStream_t st,unsigned count) {
#ifdef ROOF_LEGACY_GRID
    // The previous grid at 015644c used one y block per expert tile.
    tiled<nv4,first><<<dim3(H/(WideWarps*16),count),WideWarps*32,0,st>>>(mat,x,s);
#else
    tiled<nv4,first><<<projection_grid(count),WideWarps*32,0,st>>>(mat,x,s,count);
#endif
}

template<bool nv4, bool first>
void launch(Matrix mat, const BF* x, void* scratch, cudaStream_t st, int n) {
    if(n>InkPromptRows) {
        wide<nv4,first>(mat,x,static_cast<WideBlock*>(scratch),st,n*K/Tile+E);
    } else {
        Block* b=static_cast<Block*>(scratch);
        grouped<nv4,first><<<dim3(32,H/GroupWarps),GroupWarps*32,0,st>>>(mat,x,b);
        hot_tiles<nv4,first><<<dim3(H/(HotWarps*16),n),HotWarps*32,0,st>>>(mat,x,b);
    }
}

template<bool first>
void locality(Matrix mat, const BF* x, WideBlock* s, cudaStream_t st, bool rotate) {
    // Same 512 slots, eight tiles and activation addresses in either case.
    constexpr int jobs=8;
    TileJobs g[jobs]{};
    for(int j=0;j<jobs;j++) {
        g[j].count=Tile;
        for(int i=0;i<Tile;i++) g[j].slot[i]=(j*Tile+i)*K;
    }
    check(cudaMemcpyAsync(s->tiles,g,sizeof(g),cudaMemcpyHostToDevice,st));
    check(cudaStreamSynchronize(st));
    measure(rotate ? (first?"rotate-up":"rotate-down") : (first?"hot-up":"hot-down"),
            0,jobs*Tile,1,jobs,jobs*Tile,64,st,[&](int i) {
        Matrix m=mat;
        int offset=rotate?i:0;
        m.weight+=offset*H*(first?H:M)/2;
        m.scale+=offset*H*(first?H:M)/16;
        m.amax+=offset;
        wide<true,first>(m,x,s,st,jobs);
    });
}

Matrix matrix(const Weights& weights,int layer,int i) {
    const auto &key=keys.at(layer);
    bool nv=layer<nv4_layers;
    return Matrix{static_cast<Byte*>(weights.at(key[i])),static_cast<Byte*>(weights.at(key[i+1])),
        nv?static_cast<float*>(weights.at(key[i+2])):nullptr,
        nv?static_cast<float*>(weights.at(key[i+3])):nullptr};
}

void replay(const Weights& weights,int layer,const void *input,void *y,void *scratch,
            cudaStream_t st,int n) {
    if(visit<0) return;
    auto a=matrix(weights,layer,2),b=matrix(weights,layer,6);
    bool nv=layer<nv4_layers;
    auto x=static_cast<const BF*>(input);
    auto work=static_cast<Work*>(scratch);
    if(mode==Control) {
        if(!visit && n>=512 && layer==0) {
            auto s=static_cast<WideBlock*>(scratch);
            for(bool rotate:{false,true,true,false}) {
                locality<true>(a,x,s,st,rotate);
                locality<false>(b,x,s,st,rotate);
            }
        }
        ++visit;
        return;
    }
    std::vector<int> ids(n*K);
    std::vector<BF> before(n*H), after(n*H);
    check(cudaMemcpy2DAsync(ids.data(),K*sizeof(int),work->id,sizeof(Work),
                            K*sizeof(int),n,cudaMemcpyDeviceToHost,st));
    check(cudaMemcpyAsync(before.data(),y,n*H*sizeof(BF),cudaMemcpyDeviceToHost,st));
    check(cudaStreamSynchronize(st));
    int hist[E]{}, experts=0, groups=0, padded=0;
    for(int id:ids) {
        if(id<0 || id>=E) throw std::runtime_error("bad expert");
        hist[id]++;
    }
    for(int count:hist) if(count) {
        experts++;
        if(n<=InkPromptRows) {
            groups+=count<8 ? (count+4)/5 : (count+15)/16;
            padded+=count<8 ? count : 16*((count+15)/16);
        } else {
            groups+=(count+Tile-1)/Tile;
            int tail=count%Tile;
            padded+=count-tail+(tail==0?0:tail<=16?16:tail<=32?32:Tile);
        }
    }
    measure("up",layer,n,experts,groups,padded,1,st,[&](int) {
        if(nv) launch<true,true>(a,x,scratch,st,n);
        else launch<false,true>(a,x,scratch,st,n);
    });
    // Current wide up also computes the activation in the tile epilogue.
#ifdef ROOF_LEGACY_GRID
    constexpr int separate=InkWideRows;
#else
    constexpr int separate=InkPromptRows;
#endif
    if(n<=separate) activate<true><<<dim3(M/128,K,n),128,0,st>>>(work);
    measure("down",layer,n,experts,groups,padded,1,st,[&](int) {
        if(nv) launch<true,false>(b,x,scratch,st,n);
        else launch<false,false>(b,x,scratch,st,n);
    });
    combine<false,true><<<dim3(H/128,n),128,0,st>>>(work,static_cast<BF*>(y),nullptr);
    check(cudaMemcpyAsync(after.data(),y,n*H*sizeof(BF),cudaMemcpyDeviceToHost,st));
    check(cudaStreamSynchronize(st));
    if(memcmp(before.data(),after.data(),n*H*sizeof(BF))) throw std::runtime_error("replay mismatch");
    ++visit;
}
}

// A single token's down projection can fit in L2. Replay all 48
// visits in order per timed graph, using each visit's own operands.
void ink_moe(const Weights& w,int layer,const void* x,void* y,void* scratch,cudaStream_t st,void* route) {
    original_decode(w,layer,x,y,scratch,st,route);
    if(visit<0 || mode!=Decode) return;
    struct Saved {
        Work work;
        BF input[H], before[H], after[H];
    };
    static Saved* saved=nullptr;
    static int layers[48];
    if(visit>=48) throw std::runtime_error("unexpected visit");
    if(!visit) check(cudaMalloc(&saved,sizeof(Saved)*48));
    auto* p=saved+visit;
    layers[visit++]=layer;
    check(cudaMemcpyAsync(&p->work,scratch,sizeof(Work),cudaMemcpyDeviceToDevice,st));
    check(cudaMemcpyAsync(p->input,x,H*sizeof(BF),cudaMemcpyDeviceToDevice,st));
    check(cudaMemcpyAsync(p->before,y,H*sizeof(BF),cudaMemcpyDeviceToDevice,st));
    if(visit!=48) return;
    check(cudaStreamSynchronize(st));
    for(int trial=0;trial<5;trial++) {
        for(int part=0;part<2;part++) {
            bool first=part==0;
            measure(first?"decode-up":"decode-down",-1,1,48*K,48*K,48*K,1,st,[&](int) {
                for(int i=0;i<48;i++) {
                    auto m=matrix(w,layers[i],first?2:6);
                    auto input=saved[i].input;
                    auto s=&saved[i].work;
                    dim3 grid(H/8,K);
                    if(first) {
                        if(layers[i]<nv4_layers) project<true,true,false><<<grid,256,0,st>>>(m,input,nullptr,s);
                        else project<false,true,false><<<grid,256,0,st>>>(m,input,nullptr,s);
                    } else {
                        if(layers[i]<nv4_layers) project<true,false,false><<<grid,256,0,st>>>(m,input,nullptr,s);
                        else project<false,false,false><<<grid,256,0,st>>>(m,input,nullptr,s);
                    }
                }
            });
            if(first) for(int i=0;i<48;i++)
                activate<false><<<dim3(M/128,K),128,0,st>>>(&saved[i].work);
        }
    }
    for(int i=0;i<48;i++)
        combine<false><<<H/128,128,0,st>>>(&saved[i].work,saved[i].after,nullptr);
    std::vector<BF> results(48*2*H);
    check(cudaMemcpy2DAsync(results.data(),2*H*sizeof(BF),saved->before,sizeof(Saved),
                            2*H*sizeof(BF),48,cudaMemcpyDeviceToHost,st));
    check(cudaStreamSynchronize(st));
    check(cudaFree(saved));
    saved=nullptr;
    for(int i=0;i<48;i++)
        if(memcmp(results.data()+i*2*H,results.data()+(i*2+1)*H,H*sizeof(BF)))
            throw std::runtime_error("decode replay mismatch");
}

extern "C" void roof_start(int selected, int duration) {
    visit=0;
    mode=selected;
    target_ms=duration;
}
extern "C" int roof_stop() {int count=visit; visit=-1; return count;}

void ink_moe_block(const Weights& w,int layer,const void* x,void* y,void* s,cudaStream_t st,
                   unsigned n,bool adaptive) {
    original_block(w,layer,x,y,s,st,n,adaptive);
    if(adaptive) replay(w,layer,x,y,s,st,n);
}
#ifdef ROOF_LEGACY_GRID
void ink_moe_wide(const Weights& w,int layer,const void* x,void* y,void* s,cudaStream_t st,unsigned n) {
#else
void ink_moe_wide(const Weights& w,int layer,const void* x,void* y,void* s,cudaStream_t st,unsigned n,bool nvfp4) {
    if(nvfp4) throw std::invalid_argument("roof replay measures BF16 activations");
#endif
    original_wide(w,layer,x,y,s,st,n);
    replay(w,layer,x,y,s,st,n);
}
