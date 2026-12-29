// Optional diagnostic build only. Compile this IN PLACE OF decoder.cu in
// a disposable build tree so the replay and decoder share one definition.
#include "../native/decode/decoder.cu"

namespace {
struct Replay {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    cudaEvent_t start{}, stop{};
    ~Replay() {
        if (stop) cudaEventDestroy(stop);
        if (start) cudaEventDestroy(start);
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
    }
};
}

// Run on an idle decoder after synchronous debug steps. On failure the
// diagnostic must close the decoder. No positions or KV state are updated.
extern "C" int bench_experts(ink_decoder *d, int n, int repeats, const void *input,
                             void *output, float *milliseconds) {
    try {
        require(d && n > 0 && n <= InkPromptRows && repeats > 0 &&
                input && output && milliseconds, "invalid expert replay");
        const size_t bytes = n * Row;
        Memory x, y, scratch;
        x.reserve(48 * bytes);
        y.reserve(48 * bytes);
        scratch.reserve(8 * MiB);
        Replay r;
        auto stream = d->st;
        gpu(cudaMemcpyAsync(x.p, input, 48 * bytes, cudaMemcpyHostToDevice, stream));
        gpu(cudaStreamSynchronize(stream));
        gpu(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        try {
            for (int i = 0; i < 48; ++i)
                ink_moe_block(d->weights, logical(i), x.p+i*bytes, y.p+i*bytes, scratch.p, stream, n);
            gpu(cudaGetLastError());
        } catch (...) {
            cudaStreamEndCapture(stream, &r.graph);
            throw;
        }
        gpu(cudaStreamEndCapture(stream, &r.graph));
        gpu(cudaGraphInstantiate(&r.exec, r.graph, 0));
        gpu(cudaEventCreate(&r.start));
        gpu(cudaEventCreate(&r.stop));
        for (int i = -2; i < repeats; ++i) {
            gpu(cudaEventRecord(r.start, stream));
            gpu(cudaGraphLaunch(r.exec, stream));
            gpu(cudaEventRecord(r.stop, stream));
            gpu(cudaEventSynchronize(r.stop));
            if (i >= 0) gpu(cudaEventElapsedTime(milliseconds+i, r.start, r.stop));
        }
        gpu(cudaMemcpy(output, y.p, 48 * bytes, cudaMemcpyDeviceToHost));
        return 0;
    } catch (const std::exception &e) {
        failure = e.what();
        return -1;
    }
}
