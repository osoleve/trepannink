// CUDA graph harness for attention_test.py. All data comes from the synthetic fixture.
#include "attention.h"
#include <cstdio>
#include <cstdlib>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}
cudaGraphExec_t graph;
cudaStream_t stream;
}

extern "C" void capture(int layer, int capacity, char** names, void** addresses, int n,
                        char* inputs, void* output, void* cache, int* position, void* scratch) {
    std::unordered_map<std::string, void*> weights;
    for (int i = 0; i < n; ++i)
        weights["model.llm.layers." + std::to_string(layer) + ".attn." + names[i]] = addresses[i];
    check(cudaStreamCreate(&stream));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    ink_attention(weights, layer, inputs, inputs + 4608, inputs + 9216, output, cache,
                  capacity, position, scratch, stream);
    cudaGraph_t captured;
    check(cudaStreamEndCapture(stream, &captured));
    check(cudaGraphInstantiate(&graph, captured, 0));
    check(cudaGraphDestroy(captured));
}

extern "C" void replay() {
    check(cudaGraphLaunch(graph, stream));
    check(cudaStreamSynchronize(stream));
}

extern "C" void release() {
    check(cudaGraphExecDestroy(graph));
    check(cudaStreamDestroy(stream));
}
