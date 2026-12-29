#include "inkhead.h"
#include "../inktrace.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {
constexpr unsigned width = INK_HEAD_WIDTH;
constexpr unsigned vocab = INK_HEAD_VOCAB;

void check(bool ok, const char *msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", msg);
        std::exit(1);
    }
}

void gpu(int rc) {
    if (rc) check(false, rc < 0 ? "invalid arguments" :
                  cudaGetErrorString(static_cast<cudaError_t>(rc)));
}

void trace(int rc) { check(rc == INK_OK, ink_error(rc)); }

uint16_t bf16(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    return (bits + 0x7fffu + ((bits >> 16) & 1)) >> 16;
}

float rounded(float x) {
    uint32_t bits = uint32_t(bf16(x)) << 16;
    std::memcpy(&x, &bits, 4);
    return x;
}
}

int main() {
    // Exact dyadic values. Even a sum of 2304 maximum absolute products
    // fits in 24 bits, so reduction order cannot explain any large errors.
    uint32_t seed = 0x9ab5;
    auto next = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return int(seed >> 26) - 32;
    };
    uint16_t lut[64];
    for (int j = -32; j < 32; ++j) lut[j + 32] = bf16(j / 64.f);
    int raw[width];
    uint16_t input[width];
    for (unsigned j = 0; j < width; ++j) {
        raw[j] = next();
        input[j] = bf16(raw[j] / 32.f);
    }
    std::vector<uint16_t> matrix(size_t(width)*vocab);
    std::vector<float> expected(vocab), got(vocab);
    unsigned nontrivial = 0;
    for (unsigned i = 0; i < vocab; ++i) {
        int sum = 0;
        for (unsigned j = 0; j < width; ++j) {
            int w = i == vocab - 1 ? raw[j] / 4 : next();
            matrix[i * width + j] = lut[w+32];
            sum += raw[j] * w;
        }
        float dot = sum / 2048.f;
        float r = rounded(dot);
        nontrivial += r != dot;
        expected[i] = std::tanh(r / 30.f) * 30.f;
    }
    check(nontrivial > vocab/2, "rounding coverage");
    check(std::max_element(expected.begin(), expected.end()) == expected.end()-1,
          "sentinel must win");

    uint16_t *x, *w;
    float *y;
    uint32_t *token;
    cudaStream_t stream;
    gpu(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    gpu(cudaMalloc(&x, sizeof(input)));
    gpu(cudaMalloc(&w, matrix.size()*2));
    gpu(cudaMalloc(&y, vocab*4));
    gpu(cudaMalloc(&token, 4));
    gpu(cudaMemcpyAsync(x, input, sizeof(input), cudaMemcpyHostToDevice, stream));
    gpu(cudaMemcpyAsync(w, matrix.data(), matrix.size()*2, cudaMemcpyHostToDevice, stream));
    check(ink_head(x+1, w, y, token, stream) == -1, "misaligned pointer");

    auto run = [&] { gpu(ink_head(x, w, y, token, stream)); };
    auto verify = [&](unsigned winner) {
        run();
        uint32_t id;
        gpu(cudaMemcpyAsync(got.data(), y, vocab*4, cudaMemcpyDeviceToHost, stream));
        gpu(cudaMemcpyAsync(&id, token, 4, cudaMemcpyDeviceToHost, stream));
        gpu(cudaStreamSynchronize(stream));
        float maxerr = 0;
        for (unsigned i = 0; i < vocab; ++i) {
            float err = std::abs(expected[i] - got[i]);
            check(err <= 0.000006f, "logit differs from rounded CPU reference");
            maxerr = std::max(maxerr, err);
        }
        check(id == winner, "greedy ID");
        std::printf("PASS logits=%u rounded=%u max_abs=%.9g argmax=%u\n",
                    vocab, nontrivial, maxerr, id);
    };
    verify(vocab-1);
    gpu(cudaMemcpyAsync(w + 37*width, w + (vocab-1)*width, width*2,
                        cudaMemcpyDeviceToDevice, stream));
    expected[37] = expected.back();
    verify(37);

    cudaEvent_t start, end;
    gpu(cudaEventCreate(&start));
    gpu(cudaEventCreate(&end));
    constexpr int repeats = 8;
    gpu(cudaEventRecord(start, stream));
    for (int i = 0; i < repeats; ++i) run();
    gpu(cudaEventRecord(end, stream));
    gpu(cudaEventSynchronize(end));
    float ms;
    gpu(cudaEventElapsedTime(&ms, start, end));
    std::printf("synthetic projection+softcap+greedy repeats=%d mean_ms=%.4f\n",
                repeats, ms/repeats);
    gpu(cudaEventDestroy(end));
    gpu(cudaEventDestroy(start));

    // Use the verified logits as the byte reference, including any last-bit
    // differences between CUDA tanhf and the independent CPU reference.
    const auto positive = got;
    const unsigned negative_id = std::min_element(expected.begin(), expected.end())
                                 - expected.begin();
    for (auto &value : expected) value = -value;
    uint16_t states[2][3][width];
    for (unsigned k = 0; k < 2; ++k) {
        for (unsigned j = 0; j < width; ++j) {
            states[k][0][j] = input[(j + 11 + k) % width];
            states[k][1][j] = input[(j + 71 + k) % width];
            states[k][2][j] = input[j] ^ (k ? 0x8000u : 0u);
        }
    }
    gpu(cudaMemcpyAsync(x, states[1][2], sizeof(input), cudaMemcpyHostToDevice, stream));
    verify(negative_id);
    uint16_t *device_states;
    gpu(cudaMalloc(&device_states, sizeof(states)));
    gpu(cudaMemcpyAsync(device_states, states, sizeof(states), cudaMemcpyHostToDevice, stream));
    gpu(cudaStreamSynchronize(stream));
    ink_ring *ring = nullptr;
    trace(ink_create(&ring, 1, vocab));
    constexpr uint64_t request = (1ull << 34) + 17;
    constexpr unsigned bytes = sizeof(states[0]) + vocab * sizeof(float);
    using Clock = std::chrono::steady_clock;
    auto begin = Clock::now();
    for (unsigned step = 0; step < repeats; ++step) {
        unsigned k = step % 2;
        auto *s = device_states + k * 3 * width;
        gpu(ink_head(s + 2*width, w, y, token, stream));
        trace(ink_submit(ring, request, step, INK_ALL, vocab,
                         s, s + width, s + 2*width, y, token, stream));
        ink_view view{};
        int rc;
        while ((rc = ink_peek(ring, &view)) == INK_AGAIN) {
            check(Clock::now() - begin < std::chrono::seconds(10), "trace timeout");
            std::this_thread::yield();
        }
        trace(rc);
        check(view.sequence == step && view.request_id == request && view.step == step &&
              view.mask == INK_ALL && view.vocab == vocab && view.bytes == bytes &&
              view.sampled_id == (k ? negative_id : 37), "trace metadata or sampled ID");
        auto *data = static_cast<const unsigned char *>(view.payload);
        check(!std::memcmp(data, states[k], sizeof(states[k])), "trace state bytes");
        check(!std::memcmp(data + sizeof(states[k]), k ? got.data() : positive.data(),
                           vocab * sizeof(float)), "trace logit bytes");
        trace(ink_release(ring, view.sequence));
    }
    ink_view empty{};
    check(ink_peek(ring, &empty) == INK_AGAIN, "trace drain");
    double wall_ms = std::chrono::duration<double, std::milli>(Clock::now()-begin).count();
    std::printf("PASS projection+trace+verify+release repeats=%d slots=1 bytes_per_record=%u "
                "total_ms=%.6f mean_ms=%.6f\n", repeats, bytes + 4, wall_ms, wall_ms/repeats);
    trace(ink_destroy(ring));
    gpu(cudaFree(device_states));
    gpu(cudaStreamDestroy(stream));
    gpu(cudaFree(token));
    gpu(cudaFree(y));
    gpu(cudaFree(w));
    gpu(cudaFree(x));
}
