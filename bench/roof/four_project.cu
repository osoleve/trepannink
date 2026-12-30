// Link to a variant of moe.o. Replay real four-token MoE inputs in layer
// order, with the same scratch reuse and CUDA graphs as the lane decoder.
#include "../../native/decode/moe.h"
#include <cstdio>
#include <stdexcept>
#include <vector>
#include <cstring>
#include <ctime>
#include <unistd.h>

using Weights = std::unordered_map<std::string,void*>;
namespace {
void check(cudaError_t status) {
    if(status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
long long wall() {
    timespec t;
    clock_gettime(CLOCK_REALTIME,&t);
    return t.tv_sec*1000000000LL+t.tv_nsec;
}
}

extern "C" int bench_four(const Weights* weights, const unsigned short* xy,
                           int steps, int rounds, float* times, long long* window) {
    // Standalone probe. An error terminates the caller, never resume a failed run.
    try {
        constexpr int width=4*2304, stride=2*width;
        const int rows=steps*48;
        cudaStream_t st;
        cudaEvent_t start, end;
        unsigned short *data, *output;
        void* scratch;
        check(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
        check(cudaMalloc(&scratch,8<<20));
        check(cudaMalloc(&data,rows*stride*sizeof(*data)));
        check(cudaMalloc(&output,rows*width*sizeof(*output)));
        check(cudaMemcpyAsync(data,xy,rows*stride*sizeof(*data),cudaMemcpyHostToDevice,st));
        check(cudaStreamSynchronize(st));
#ifdef INK_REPLAY_SCALES
        Weights local=*weights;
        void* scales;
        check(cudaMalloc(&scales,ink_scale_bytes()));
        ink_scales(local,scales,st);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(st));
        weights=&local;
#endif
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
        for(int i=0;i<rows;++i) {
            int v=i%48;
            int layer=v<6 ? v : v<42 ? 6+(v-6)%12 : v-24;
            ink_moe_block(*weights,layer,data+i*stride,output+i*width,scratch,st,4,false);
        }
        check(cudaStreamEndCapture(st,&graph));
        check(cudaGraphInstantiate(&exec,graph,0));
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&end));
        std::vector<unsigned short> host(rows*width);
        for(int t=-1;t<rounds;++t) {
            if(window && t==0) {
                usleep(10000);
                window[0]=wall();
            }
            check(cudaEventRecord(start,st));
            check(cudaGraphLaunch(exec,st));
            check(cudaEventRecord(end,st));
            check(cudaEventSynchronize(end));
            if(window && t==rounds-1) {
                window[1]=wall();
                usleep(10000);
            }
            if(t>=0) {
                check(cudaEventElapsedTime(times+t,start,end));
                times[t]/=steps;
            }
            if(t==-1 || t==rounds-1) {
                check(cudaMemcpy(host.data(),output,host.size()*sizeof(*output),cudaMemcpyDeviceToHost));
                for(int i=0;i<rows;i++) {
                    if(memcmp(host.data()+i*width,xy+i*stride+width,width*sizeof(*output))) {
                        fprintf(stderr,"MoE mismatch at step %d visit %d\n",i/48,i%48);
                        return 1;
                    }
                }
            }
        }
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(end));
        check(cudaStreamDestroy(st));
        check(cudaFree(scratch));
        check(cudaFree(data));
        check(cudaFree(output));
#ifdef INK_REPLAY_SCALES
        check(cudaFree(scales));
#endif
        return 0;
    } catch(const std::exception& e) {
        fprintf(stderr,"MoE replay failed: %s\n",e.what());
        return 1;
    }
}
