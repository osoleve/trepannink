// Compare router tile sizes without the expert projections. Only the
// router runs, so all 24 weight banks can stay hot across replays.
#include "../../native/decode/moe.cu"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
void check(cudaError_t err) {
    if(err!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

BF* inputs(int size, std::mt19937& gen, float scale) {
    BF* device;
    std::vector<BF> data(size);
    std::normal_distribution<float> sample(0.f,scale);
    for(auto& v:data) v=BF(sample(gen));
    check(cudaMalloc(&device,size*sizeof(BF)));
    check(cudaMemcpy(device,data.data(),size*sizeof(BF),cudaMemcpyHostToDevice));
    return device;
}

constexpr int Visits=48, Replays=32;
template<int Rows>
void compare(const BF* x,const BF* w,Work* work,cudaStream_t st) {
    constexpr int sizes[]={0,1,2,4,8};
    cudaGraphExec_t graphs[5];
    std::vector<Work> reference(Visits*4), actual(Visits*4);
    for(int mode=0;mode<5;++mode) {
        check(cudaStreamBeginCapture(st,cudaStreamCaptureModeGlobal));
        for(int visit=0;visit<Visits;++visit) {
            int layer=visit<6 ? visit : visit<42 ? 6+(visit-6)%12 : visit-24;
            auto a=x+visit*4*H, b=w+layer*E*H;
            auto dst=work+visit*4;
            switch(sizes[mode]) {
                case 0: router<false,true><<<dim3(E,Rows),256,0,st>>>(a,nullptr,b,dst); break;
                case 1: route_rows<Rows,1><<<E,256,0,st>>>(a,b,dst); break;
                case 2: route_rows<Rows,2><<<E/2,256,0,st>>>(a,b,dst); break;
                case 4: route_rows<Rows,4><<<E/4,256,0,st>>>(a,b,dst); break;
                case 8: route_rows<Rows,8><<<E/8,256,0,st>>>(a,b,dst); break;
            }
        }
        cudaGraph_t g;
        check(cudaStreamEndCapture(st,&g));
        check(cudaGraphInstantiate(&graphs[mode],g,0));
        check(cudaGraphDestroy(g));
        auto& rows=mode ? actual : reference;
        size_t bytes=rows.size()*sizeof(Work);
        check(cudaMemsetAsync(work,0xff,bytes,st));
        check(cudaGraphLaunch(graphs[mode],st));
        check(cudaStreamSynchronize(st));
        check(cudaMemcpy(rows.data(),work,bytes,cudaMemcpyDeviceToHost));
        for(int j=0;j<Visits*4;++j) if(j%4<Rows)
            for(float v:rows[j].score)
                if(!(v>=0 && v<=1)) throw std::runtime_error("missing score");
        if(mode && std::memcmp(reference.data(),actual.data(),bytes))
            throw std::runtime_error("score or guard mismatch");
    }
    cudaEvent_t a,b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    for(int pass=0;pass<20;++pass) for(int j=0;j<5;++j) {
        int mode=(pass/2+(pass%2 ? 4-j : j))%5;
        check(cudaGraphLaunch(graphs[mode],st));
        check(cudaEventRecord(a,st));
        for(int rep=0;rep<Replays;++rep) check(cudaGraphLaunch(graphs[mode],st));
        check(cudaEventRecord(b,st));
        check(cudaEventSynchronize(b));
        float ms;
        check(cudaEventElapsedTime(&ms,a,b));
        std::printf("%d %d %d %.6f\n",Rows,pass,sizes[mode],ms*1000/Replays);
    }
    for(auto g:graphs) check(cudaGraphExecDestroy(g));
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
}
} // namespace

int main() {
    std::mt19937 gen(142);
    auto x=inputs(Visits*4*H,gen,1.f), w=inputs(24*E*H,gen,1.f/48);
    Work* work;
    cudaStream_t st;
    check(cudaStreamCreate(&st));
    check(cudaMalloc(&work,Visits*4*sizeof(Work)));
    compare<2>(x,w,work,st);
    compare<3>(x,w,work,st);
    compare<4>(x,w,work,st);
    check(cudaStreamDestroy(st));
    check(cudaFree(work));
    check(cudaFree(w));
    check(cudaFree(x));
}
