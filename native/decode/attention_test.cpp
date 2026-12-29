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
                        char* inputs, char* output, char* cache, int* position, void* scratch,
                        char* histories) {
    std::unordered_map<std::string, void*> weights;
    for (int i = 0; i < n; ++i)
        weights["model.llm.layers." + std::to_string(layer) + ".attn." + names[i]] = addresses[i];
    check(cudaStreamCreate(&stream));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    ink_attention(weights, layer, inputs, inputs + 4608, inputs + 9216, output, cache,
                  capacity, position, scratch, stream);
    if (histories) {
        constexpr int bytes = 2304 * 2;
        constexpr int history_bytes = 6 * 1024 * 2;
        check(cudaMemcpyAsync(histories, cache, history_bytes, cudaMemcpyDeviceToDevice, stream));
        auto second = inputs + 3 * bytes;
        ink_attention(weights, layer, second, second + bytes, second + 2 * bytes, output + bytes,
                      cache, capacity, position + 1, scratch, stream);
        auto paired_cache = cache + ink_attention_bytes(capacity, layer);
        ink_attention_pair(weights, layer, inputs, inputs + bytes, inputs + 2 * bytes,
                           second, second + bytes, second + 2 * bytes,
                           output + 2 * bytes, output + 3 * bytes, paired_cache, capacity,
                           position, position + 1, scratch, stream, histories + history_bytes);
    }
    cudaGraph_t captured;
    check(cudaStreamEndCapture(stream, &captured));
    check(cudaGraphInstantiate(&graph, captured, 0));
    check(cudaGraphDestroy(captured));
}

extern "C" void capture_block(int layer, int capacity, char** names, void** addresses, int n,
                              char* inputs, char* output, char* cache, int* position, void* scratch) {
    std::unordered_map<std::string, void*> weights;
    for (int i = 0; i < n; ++i)
        weights["model.llm.layers." + std::to_string(layer) + ".attn." + names[i]] = addresses[i];
    constexpr int row = 4608, slab = InkAttentionRows*row;
    check(cudaStreamCreate(&stream));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i=0; i<InkAttentionRows; ++i) {
        auto q = inputs + i*row;
        ink_attention(weights, layer, q, q+slab, q+2*slab, output+i*row, cache,
                      capacity, position+i, scratch, stream);
    }
    ink_attention_block(weights, layer, inputs, inputs+slab, inputs+2*slab, output+slab,
                        cache+ink_attention_bytes(capacity, layer), capacity, position, scratch, stream);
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
