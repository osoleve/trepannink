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
cublasHandle_t handle{};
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

extern "C" size_t packed_bytes() { return ink_attention_pack_bytes(); }

// Reuse one synthetic layer's matrices to exercise the production packer.
// Only the tested layer is read back. The other layers need valid inputs
// during packing, including the two extra 32-row projections of full layers.
extern "C" void* pack(int layer, char** names, void** addresses, int n, void* storage) {
    std::unordered_map<std::string, void*> weights;
    for (int i = 0; i < 24; ++i) {
        auto p = "model.llm.layers." + std::to_string(i) + ".attn.";
        for (int j = 0; j < n; ++j) weights[p + names[j]] = addresses[j];
        if (i % 6 == 5 && layer % 6 != 5) {
            weights[p+"k_sconv.weight_proj"] = weights.at(p+"wq_du.weight");
            weights[p+"v_sconv.weight_proj"] = weights.at(p+"wq_du.weight");
        }
    }
    ink_prepare_attention(weights, storage, nullptr);
    check(cudaDeviceSynchronize());
    return weights.at("model.llm.layers." + std::to_string(layer) + ".attn._packed12");
}

extern "C" void capture_block(int layer, int capacity, char** names, void** addresses, int n,
                              char* inputs, char* output, char* cache, int* position, void* scratch,
                              int rows, char* histories, void* extra, void* packed, int fast, int live_end) {
    std::unordered_map<std::string, void*> weights;
    for (int i = 0; i < n; ++i)
        weights["model.llm.layers." + std::to_string(layer) + ".attn." + names[i]] = addresses[i];
    constexpr int row = 4608, history = 12288;
    const int slab = rows*row;
    check(cudaStreamCreate(&stream));
    if (fast >= 2 && (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS ||
                      cublasSetMathMode(handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION) != CUBLAS_STATUS_SUCCESS ||
                      cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS))
        std::abort();
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    // Mode 4 isolates continuation attention from projection rounding.
    // Run the ordinary tiled wide path and the contiguous one on the
    // same absolute positions, independent caches and identical weights.
    if (fast == 4) {
        ink_attention_wide(weights, layer, inputs, inputs+slab, inputs+2*slab, output,
                           cache, capacity, position, scratch, stream, rows, histories, extra,
                           handle, nullptr, 0, false, live_end);
    } else for (int i=0; i<rows; ++i) {
        if (i == rows-1)
            check(cudaMemcpyAsync(histories, cache, history, cudaMemcpyDeviceToDevice, stream));
        auto q = inputs + i*row;
        ink_attention(weights, layer, q, q+slab, q+2*slab, output+i*row, cache,
                      capacity, position+i, scratch, stream);
    }
    if (packed) weights["model.llm.layers." + std::to_string(layer) + ".attn._packed12"] = packed;
    auto target = cache + ink_attention_bytes(capacity, layer);
    if (fast >= 2)
        ink_attention_wide(weights, layer, inputs, inputs+slab, inputs+2*slab, output+slab,
                           target, capacity, position, scratch, stream, rows, histories+history, extra,
                           handle, nullptr, 0, fast == 3, live_end, fast == 4);
    else
        ink_attention_block(weights, layer, inputs, inputs+slab, inputs+2*slab, output+slab,
                            target, capacity, position, scratch, stream, rows, histories+history, extra, fast != 0);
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
    if (handle) {
        cublasDestroy(handle);
        handle = nullptr;
    }
    check(cudaStreamDestroy(stream));
}
