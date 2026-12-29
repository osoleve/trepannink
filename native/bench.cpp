#include "inktrace.h"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {
constexpr uint32_t vocab = 200058, state_bytes = INK_WIDTH * 2;
constexpr uint32_t payload = 3 * state_bytes + vocab * 4;
constexpr uint32_t frame = payload + 4;
constexpr unsigned patterns = 17, slots = 8;
using Clock = std::chrono::steady_clock;

void check(bool ok, const char *why) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", why);
        std::exit(1);
    }
}

void require(int rc) { check(rc == INK_OK, ink_error(rc)); }
void gpu(cudaError_t rc) { check(rc == cudaSuccess, cudaGetErrorString(rc)); }

// Rotate through more distinct inputs than there are slots. Each field has
// arbitrary bits (including NaNs), so arithmetic on the values would be a bug.
struct Fixture {
    std::vector<unsigned char> host;
    unsigned char *device;
    cudaStream_t streams[2];

    Fixture() : host(patterns * frame) {
        uint32_t bits = 1;
        for (auto &byte : host) {
            bits = bits * 1664525u + 1013904223u;
            byte = bits >> 24;
        }
        for (unsigned p = 0; p < patterns; ++p)
            std::memcpy(host.data() + p*frame + payload, &p, 4);
        gpu(cudaMalloc(&device, host.size()));
        gpu(cudaMemcpy(device, host.data(), host.size(), cudaMemcpyHostToDevice));
        for (auto &s : streams) gpu(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    }

    ~Fixture() {
        for (auto s : streams) gpu(cudaStreamDestroy(s));
        gpu(cudaFree(device));
    }
};

struct Record {
    uint64_t seq;
    bool mixed;

    unsigned mask() const { return mixed ? seq % 16 : INK_ALL; }
    unsigned size() const { return mixed ? 17 + ((seq * 3571) % (vocab - 16)) : vocab; }
    unsigned pattern() const { return seq % patterns; }
    uint64_t request() const { return (1ull << 47) + seq % 7; }
    uint64_t step() const { return (1ull << 40) + seq / 7; }

    int put(ink_ring *ring, const Fixture &f) const {
        auto *p = f.device + pattern()*frame;
        return ink_submit(ring, request(), step(), mask(), size(),
                          (mask() & 1) ? p : nullptr,
                          (mask() & 2) ? p + state_bytes : nullptr,
                          (mask() & 4) ? p + 2*state_bytes : nullptr,
                          (mask() & 8) ? p + 3*state_bytes : nullptr,
                          p + payload, f.streams[seq % 2]);
    }

    void verify(const ink_view &v, const Fixture &f) const {
        check(v.sequence == seq && v.request_id == request() && v.step == step() &&
              v.mask == mask() && v.vocab == size() && v.sampled_id == pattern(),
              "record metadata or sampled ID");
        auto *p = f.host.data() + pattern()*frame;
        auto *out = static_cast<const unsigned char *>(v.payload);
        unsigned used = 0;
        for (unsigned i = 0; i < 4; ++i) {
            if (mask() & (1u << i)) {
                unsigned n = i == 3 ? size()*4 : state_bytes;
                check(used + n <= v.bytes, "short record");
                check(std::memcmp(out + used, p + i*state_bytes, n) == 0, "payload");
                used += n;
            }
        }
        check(v.bytes == used, "long record");
    }
};

ink_view wait_ready(ink_ring *ring) {
    ink_view view{};
    int rc;
    unsigned polls = 0;
    while ((rc = ink_peek(ring, &view)) == INK_AGAIN) {
        check(++polls < 10000000u, "stalled consumer");
        std::this_thread::yield();
    }
    require(rc);
    return view;
}

void exercise(const Fixture &f) {
    ink_ring *r = nullptr;
    check(ink_create(&r, 0, vocab) == INK_INVALID, "zero slots");
    require(ink_create(&r, 3, vocab));
    ink_view v{};
    check(ink_peek(r, &v) == INK_AGAIN, "empty");
    check(ink_release(r, 0) == INK_ORDER, "release before peek");
    check(ink_submit(r, 0, 0, 16, vocab, nullptr, nullptr, nullptr, nullptr,
                     f.device, nullptr) == INK_INVALID, "mask");
    check(ink_submit(r, 0, 0, 1, vocab, nullptr, nullptr, nullptr, nullptr,
                     f.device, nullptr) == INK_INVALID, "missing selected input");
    check(ink_submit(r, 0, 0, 0, vocab + 1, nullptr, nullptr, nullptr, nullptr,
                     f.device, nullptr) == INK_INVALID, "capacity");
    for (unsigned i = 0; i < 3; ++i) require(Record{i, true}.put(r, f));
    check(ink_destroy(r) == INK_AGAIN, "destroy unread");
    check(Record{3, true}.put(r, f) == INK_AGAIN, "overfill");
    for (unsigned i = 0; i < 1024; ++i) {
        Record rec{i, true};
        v = wait_ready(r);
        rec.verify(v, f);
        check(ink_release(r, i + 1) == INK_ORDER, "wrong release");
        if (i + 3 < 1024)
            check(Record{i + 3, true}.put(r, f) == INK_AGAIN, "reuse while borrowed");
        rec.verify(wait_ready(r), f);
        require(ink_release(r, i));
        check(ink_release(r, i) == INK_ORDER, "double release");
        if (i + 3 < 1024) require(Record{i + 3, true}.put(r, f));
    }
    check(ink_peek(r, &v) == INK_AGAIN, "drained");
    require(ink_destroy(r));
    std::puts("PASS mixed=1024 masks=16 slots=3 two_streams overfill order wrap full_byte_compare");
}

void benchmark(const Fixture &f, unsigned records, unsigned depth) {
    ink_ring *r = nullptr;
    require(ink_create(&r, depth, vocab));
    uint64_t retries = 0;
    auto start = Clock::now();
    std::thread producer([&] {
        for (unsigned i = 0; i < records; ++i) {
            int rc;
            while ((rc = Record{i, false}.put(r, f)) == INK_AGAIN) {
                ++retries;
                std::this_thread::yield();
            }
            require(rc);
        }
    });
    for (unsigned i = 0; i < records; ++i) {
        Record{i, false}.verify(wait_ready(r), f);
        require(ink_release(r, i));
    }
    producer.join();
    double seconds = std::chrono::duration<double>(Clock::now() - start).count();
    require(ink_destroy(r));
    std::printf("PASS full=%u slots=%u bytes_per_record=%u seconds=%.6f records_s=%.1f "
                "GB_s=%.3f full_retries=%llu\n", records, depth, frame, seconds,
                records / seconds, double(frame) * records / seconds / 1e9,
                static_cast<unsigned long long>(retries));
}
}

int main() {
    cudaDeviceProp p{};
    gpu(cudaGetDeviceProperties(&p, 0));
    std::printf("%s sm_%d%d integrated=%d mapped=%d native_atomics=%d\n",
                p.name, p.major, p.minor, p.integrated, p.canMapHostMemory,
                p.hostNativeAtomicSupported);
    Fixture f;
    exercise(f);
    benchmark(f, 2048, 1);
    for (int i = 0; i < 3; ++i) benchmark(f, 32768, slots);
}
