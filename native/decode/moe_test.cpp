// Standalone synthetic one-token graph and numerical test. No model files.
#include "moe.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using BF = uint16_t;
using Byte = uint8_t;
constexpr int H = 2304, M = 1152, K = 8, E = 128;

void gpu(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

struct Storage {
    std::vector<void*> buffers;
    void* alloc(size_t bytes) {
        void *ptr;
        gpu(cudaMalloc(&ptr, bytes));
        buffers.push_back(ptr);
        return ptr;
    }
    template<class T> void *copy(const std::vector<T>& v) {
        auto ptr = alloc(v.size() * sizeof(T));
        gpu(cudaMemcpy(ptr, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice));
        return ptr;
    }
    ~Storage() { for (auto p : buffers) cudaFree(p); }
};

BF bf(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    return BF((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
float fp(BF v) {
    uint32_t bits = uint32_t(v) << 16;
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}
float roundbf(float v) { return fp(bf(v)); }
float sigmoid(float v) { return 1.f / (1.f + std::exp(-v)); }

void test(bool nv4) {
    unsigned seed = 2497;
    auto random = [&] { seed = seed*1664525u + 1013904223u; return Byte(seed>>24); };
    int layer = nv4 ? 6 : 21;
    std::string p = "model.llm.layers." + std::to_string(layer) + ".mlp.";
    Storage storage;
    std::unordered_map<std::string,void*> weights;
    std::vector<BF> x(H), gate(E*H);
    for (auto &v : x) v = bf((int(random() % 17)-8) / 16.f);
    x[0] = bf(1);
    std::vector<float> scores(E), bias(E);
    std::vector<int> ids(E);
    std::iota(ids.begin(), ids.end(), 0);
    for (int i = 0; i < E; ++i) {
        gate[i*H] = bf((i%19-9)*.25f);
        scores[i] = sigmoid(fp(gate[i*H]));
        bias[i] = ((i*37)%131) / 128.f;
    }
    weights[p+"gate.weight"] = storage.copy(gate);
    weights[p+"gate.bias"] = storage.copy(bias);
    std::sort(ids.begin(), ids.end(), [&](int a, int b) {
        return scores[a]+bias[a] > scores[b]+bias[b];
    });
    ids.resize(K);
    float total = 0;
    for (int i : ids) total += scores[i];
    std::sort(ids.begin(), ids.end());

    // Materialize only the active rows in full-sized allocations. Generate
    // scales and weights independently and decode with scalar arithmetic.
    float fp8[256];
    for (int i=0; i<256; ++i) {
        int e = (i>>3)&15;
        fp8[i] = (i&128 ? -1.f : 1.f) * std::ldexp((e?8:0)+(i&7), (e?e:1)-10);
    }
    auto matvec = [&](bool first, const std::vector<float> &in) {
        int n = first ? H : M, row_bytes = nv4 ? n/2 : n, groups = n/(nv4 ? 16 : 32);
        std::string key = p + "experts." + (first ? "w13_weight" : "w2_weight");
        auto *w = static_cast<Byte*>(weights[key] = storage.alloc(E*H*row_bytes));
        auto *sc = static_cast<Byte*>(weights[key+"_scale"] = storage.alloc(E*H*groups));
        gpu(cudaMemset(w, 0, E*H*row_bytes));
        gpu(cudaMemset(sc, 0, E*H*groups));
        std::vector<Byte> data(H*row_bytes), scale(H*groups);
        std::vector<float> out(K*H), amax(E);
        float denom = first ? 203.f : 331.f;
        for (int k = 0; k < K; ++k) {
            int e = ids[k];
            amax[e] = 6.127f + (e%17)*.531f;
            for (auto &v : data) {
                Byte r = random();
                v = nv4 ? r : (r&128) | (0x20 + (r&31));
            }
            for (auto &v : scale) v = (nv4 ? 0x20 : 122) + (random() % (nv4?24:3));
            gpu(cudaMemcpy(w+e*data.size(), data.data(), data.size(), cudaMemcpyHostToDevice));
            gpu(cudaMemcpy(sc+e*scale.size(), scale.data(), scale.size(), cudaMemcpyHostToDevice));
            constexpr float code[] = {0,.5,1,1.5,2,3,4,6};
            for (int r = 0; r < H; ++r) {
                double sum = 0;
                for (int g = 0; g < groups; ++g) {
                    int z = scale[r*groups+g];
                    float sf = nv4 ? fp8[z] : std::ldexp(1.f, z-127);
                    int block = n/groups;
                    for (int j = g*block; j < (g+1)*block; ++j) {
                        float val;
                        if (nv4) {
                            int b = data[r*row_bytes+j/2] >> (4*(j%2));
                            val = roundbf((b&8 ? -1.f : 1.f) * code[b&7] * sf * (amax[e]/denom));
                        } else {
                            val = roundbf(fp8[data[r*n+j]] * sf);
                        }
                        sum += val * in[(first ? 0 : k*n) + j];
                    }
                }
                out[k*H+r] = roundbf(float(sum));
            }
        }
        if (nv4) {
            weights[key+"_amax"] = storage.copy(amax);
            weights[key+"_outer_scale_denominator"] = storage.copy(std::vector<float>{denom});
        }
        return out;
    };
    std::vector<float> input(H);
    std::transform(x.begin(), x.end(), input.begin(), fp);
    auto gu = matvec(true, input);
    std::vector<float> hidden(K*M);
    for (int i = 0; i < K*M; ++i) {
        float g = gu[2*i], u = gu[2*i+1];
        hidden[i] = roundbf((4.f*std::tanh(g/4.f))*sigmoid(g)*(25.f*std::tanh(u/25.f)));
    }
    auto down = matvec(false, hidden);
    std::vector<BF> ref(H), got(H);
    for (int i = 0; i < H; ++i) {
        float v = 0;
        for (int k = 0; k < K; ++k)
            v += (scores[ids[k]] / total * 8.f) * down[k*H+i];
        ref[i] = bf(v);
    }

    auto dx = storage.copy(x), dy = storage.alloc(H*2), scratch = storage.alloc(2u<<20);
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    // Finish setup copies on the default stream. A nonblocking stream
    // has no implicit dependency on that stream.
    gpu(cudaStreamSynchronize(nullptr));
    gpu(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    gpu(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    ink_moe(weights, layer, dx, dy, scratch, stream);
    gpu(cudaGetLastError());
    gpu(cudaStreamEndCapture(stream, &graph));
    gpu(cudaGraphInstantiate(&exec, graph, 0));
    gpu(cudaGraphLaunch(exec, stream));
    gpu(cudaStreamSynchronize(stream));
    gpu(cudaMemcpy(got.data(), dy, H*2, cudaMemcpyDeviceToHost));
    double err = 0, norm = 0;
    int exact = 0;
    for (int i = 0; i < H; ++i) {
        exact += got[i] == ref[i];
        double d = fp(got[i]) - fp(ref[i]);
        err += d*d;
        norm += fp(ref[i])*fp(ref[i]);
    }
    double rel = std::sqrt(err/norm);
    std::printf("%s matched=%d/%d relative_l2=%.9g", nv4?"NVFP4":"MXFP8", exact, H, rel);
    if (!(rel < 0.002)) throw std::runtime_error("MoE reference mismatch");
    cudaEvent_t start, end;
    gpu(cudaEventCreate(&start));
    gpu(cudaEventCreate(&end));
    constexpr int repeats = 32;
    gpu(cudaEventRecord(start, stream));
    for (int i = 0; i < repeats; ++i) gpu(cudaGraphLaunch(exec, stream));
    gpu(cudaEventRecord(end, stream));
    gpu(cudaEventSynchronize(end));
    float ms;
    gpu(cudaEventElapsedTime(&ms, start, end));
    std::printf(" graph_replays=%d mean_us=%.2f\n", repeats, 1000*ms/repeats);
    gpu(cudaEventDestroy(start));
    gpu(cudaEventDestroy(end));
    gpu(cudaGraphExecDestroy(exec));
    gpu(cudaGraphDestroy(graph));

    // Only component zero feeds the router. Fix it at one to select all
    // eight populated experts on every token. The other components vary,
    // so swapped, missing and duplicate writes have observable effects.
    constexpr int N = InkPromptRows;
    std::vector<BF> batch(N*H), serial(N*H), grouped(N*H);
    for (auto &v : batch) v = bf((int(random() % 17)-8) / 16.f);
    auto bx = static_cast<BF*>(storage.alloc(batch.size()*2));
    auto by = static_cast<BF*>(storage.alloc(batch.size()*2));
    auto work = storage.alloc(8u<<20);
    for (int n : {N, 1, 7, 4, 3, 2, 5, 31, 14}) {
        gpu(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        ink_moe_block(weights, layer, bx, by, work, stream, n);
        gpu(cudaGetLastError());
        gpu(cudaStreamEndCapture(stream, &graph));
        gpu(cudaGraphInstantiate(&exec, graph, 0));
        for (bool shared : {true, false, true}) {
            // Alternate full overlap and mixed ranks on the very same graph.
            for (int i = 0; i < n; ++i) batch[i*H] = bf(shared ? 1.f : (i-6)*.125f);
            gpu(cudaMemcpyAsync(bx, batch.data(), n*H*2, cudaMemcpyHostToDevice, stream));
            for (int i = 0; i < n; ++i)
                ink_moe(weights, layer, bx+i*H, by+i*H, work, stream);
            gpu(cudaStreamSynchronize(stream));
            gpu(cudaMemcpy(serial.data(), by, n*H*2, cudaMemcpyDeviceToHost));
            gpu(cudaMemsetAsync(by, 0xff, batch.size()*2, stream));
            gpu(cudaGraphLaunch(exec, stream));
            gpu(cudaStreamSynchronize(stream));
            gpu(cudaMemcpy(grouped.data(), by, batch.size()*2, cudaMemcpyDeviceToHost));
            auto mismatch=std::mismatch(serial.begin(),serial.begin()+n*H,grouped.begin());
            if (mismatch.first != serial.begin()+n*H) {
                int j=int(mismatch.first-serial.begin());
                std::fprintf(stderr,"layer %d width %d shared %d token %d channel %d: %g vs %g\n",
                             layer,n,int(shared),j/H,j%H,fp(serial[j]),fp(grouped[j]));
                throw std::runtime_error("grouped MoE mismatch");
            }
            if (!std::all_of(grouped.begin()+n*H, grouped.end(), [](BF x) {return x == 0xffff;}))
                throw std::runtime_error("grouped MoE wrote inactive rows");
        }
        gpu(cudaGraphExecDestroy(exec));
        gpu(cudaGraphDestroy(graph));
    }
    std::printf("Shared and mixed expert groups match serial, inactive rows intact\n");

    // Change group occupancy under a captured graph. Reference each
    // consecutive 32-row slice with the bitwise-checked block above.
    const int capacity = InkWideRows + 1;
    batch.resize(capacity*H);
    serial.resize(capacity*H);
    grouped.resize(capacity*H);
    for (auto &v : batch) v = bf((int(random() % 17)-8) / 16.f);
    bx = static_cast<BF*>(storage.alloc(batch.size()*2));
    by = static_cast<BF*>(storage.alloc(batch.size()*2));
    auto wide = storage.alloc(InkWideScratch);
    double worst = 0;
    for (int n : {8, 9, 14, 16, 17, 31, 32, 64, 128, 256, 512, 992, 1024, 2016, 2048}) {
        gpu(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        if (n<N) ink_moe_block(weights, layer, bx, by, wide, stream, n, true);
        else ink_moe_wide(weights, layer, bx, by, wide, stream, n);
        gpu(cudaGetLastError());
        gpu(cudaStreamEndCapture(stream, &graph));
        gpu(cudaGraphInstantiate(&exec, graph, 0));
        for (int mode : {0, 1, 2}) {
            for (int i = 0; i < n; ++i)
                batch[i*H] = bf(mode == 0 ? 1.f : mode == 1 ? ((i*13)%31-13)*.125f : i%67 ? 1.f : -1.f);
            gpu(cudaMemcpyAsync(bx, batch.data(), n*H*2, cudaMemcpyHostToDevice, stream));
            for (int i = 0; i < n; i += N)
                ink_moe_block(weights, layer, bx+i*H, by+i*H, work, stream, std::min(int(N),n-i));
            gpu(cudaStreamSynchronize(stream));
            gpu(cudaMemcpy(serial.data(), by, n*H*2, cudaMemcpyDeviceToHost));
            gpu(cudaMemsetAsync(by, 0xff, batch.size()*2, stream));
            gpu(cudaGraphLaunch(exec, stream));
            gpu(cudaStreamSynchronize(stream));
            gpu(cudaMemcpy(grouped.data(), by, batch.size()*2, cudaMemcpyDeviceToHost));
            for (int i = 0; i < n; ++i) {
                double error = 0, scale = 0;
                for (int j = i*H; j < (i+1)*H; ++j) {
                    double a = fp(serial[j]), b = fp(grouped[j]);
                    error += (a-b)*(a-b);
                    scale += a*a;
                }
                double rel = std::sqrt(error/std::max(scale,1e-20));
                if (!(rel < .005)) throw std::runtime_error("tensor MoE reference mismatch");
                worst = std::max(worst,rel);
            }
            if (!std::all_of(grouped.begin()+n*H, grouped.end(), [](BF x) {return x == 0xffff;}))
                throw std::runtime_error("wide MoE wrote inactive rows");
        }
        gpu(cudaGraphExecDestroy(exec));
        gpu(cudaGraphDestroy(graph));
    }
    std::printf("Wide MoE worst per-row relative L2 %.9g\n", worst);
    if (ink_has_nvfp4()) {
        // Token-independent products must agree with the same rows of
        // the complete tile. The first unused output is a canary.
        for (int n : {33, 39, 40, 41, 47, 48, 49, 63, 127, 129, 255, 1023, 2047}) {
            int full=(n+31)/32*32;
            gpu(cudaMemcpyAsync(bx,batch.data(),full*H*2,cudaMemcpyHostToDevice,stream));
            ink_moe_wide(weights,layer,bx,by,wide,stream,full,true);
            gpu(cudaStreamSynchronize(stream));
            gpu(cudaMemcpy(serial.data(),by,n*H*2,cudaMemcpyDeviceToHost));
            gpu(cudaMemsetAsync(by,0xff,full*H*2,stream));
            ink_moe_wide(weights,layer,bx,by,wide,stream,n,true);
            gpu(cudaStreamSynchronize(stream));
            gpu(cudaMemcpy(grouped.data(),by,full*H*2,cudaMemcpyDeviceToHost));
            if (!std::equal(serial.begin(),serial.begin()+n*H,grouped.begin()) ||
                !std::all_of(grouped.begin()+n*H,grouped.begin()+full*H,[](BF x){return x==0xffff;}))
                throw std::runtime_error("partial wide MoE differs or writes inactive rows");
        }
        std::puts("Partial router tiles match active rows and preserve canaries");
    }
    gpu(cudaStreamDestroy(stream));
}
}

int main() {
    test(true);
    test(false);
}
