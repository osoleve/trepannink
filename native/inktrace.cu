#include "inktrace.h"
#include <cuda_runtime.h>
#include <atomic>
#include <cstring>
#include <memory>
#include <new>

namespace {
constexpr unsigned threads = 256;
constexpr unsigned state_bytes = INK_WIDTH * sizeof(uint16_t);
constexpr unsigned state_blocks = INK_WIDTH / threads;
static_assert(INK_WIDTH % threads == 0);

// Each block writes a disjoint contiguous slice. The final word carries the
// sampled ID, including for a metadata-only record.
__global__ void publish(unsigned char *dst, uint32_t mask, uint32_t vocab,
                        const uint16_t *s0, const uint16_t *s1, const uint16_t *s2,
                        const float *logits, const uint32_t *sample, unsigned bytes) {
    if (!blockIdx.x && !threadIdx.x)
        *reinterpret_cast<uint32_t *>(dst + bytes) = *sample;

    unsigned block = blockIdx.x;
    const uint16_t *states[] = {s0, s1, s2};
    #pragma unroll
    for (unsigned i = 0; i < 3; ++i) {
        if (mask & (1u << i)) {
            if (block < state_blocks) {
                unsigned j = block * threads + threadIdx.x;
                reinterpret_cast<uint16_t *>(dst)[j] = states[i][j];
                return;
            }
            block -= state_blocks;
            dst += state_bytes;
        }
    }
    unsigned j = block * threads + threadIdx.x;
    if ((mask & INK_LOGITS) && j < vocab)
        reinterpret_cast<float *>(dst)[j] = logits[j];
}

struct Slot {
    cudaEvent_t ready{};
    ink_view view{};
};

int cuda_status(cudaError_t e) {
    return e == cudaSuccess ? INK_OK : INK_CUDA_BASE - static_cast<int>(e);
}
}

struct ink_ring {
    std::unique_ptr<Slot[]> slots;
    uint32_t count{}, max_vocab{};
    size_t stride{};
    unsigned char *host{}, *device{};
    std::atomic<int> failure{INK_OK};
    alignas(128) std::atomic<uint64_t> submitted{0};
    alignas(128) std::atomic<uint64_t> consumed{0};
    bool borrowed = false;  // consumer only

    int fail(cudaError_t e) {
        failure.store(cuda_status(e));
        return failure.load();
    }

    ~ink_ring() {
        for (uint32_t i = 0; i < count; ++i)
            if (slots[i].ready) cudaEventDestroy(slots[i].ready);
        if (host) cudaFreeHost(host);
    }
};

extern "C" int ink_create(ink_ring **out, uint32_t slots, uint32_t max_vocab) {
    if (!out) return INK_INVALID;
    *out = nullptr;
    if (!slots || !max_vocab || max_vocab > (UINT32_MAX - 3*state_bytes - 4)/4)
        return INK_INVALID;
    const size_t stride = (3*state_bytes + size_t(max_vocab)*4 + 4 + 127) & ~size_t(127);
    if (stride > SIZE_MAX / slots) return INK_INVALID;
    std::unique_ptr<ink_ring> r(new (std::nothrow) ink_ring);
    if (!r) return INK_NOMEM;
    r->stride = stride;
    r->max_vocab = max_vocab;
    auto e = cudaHostAlloc(&r->host, slots * stride, cudaHostAllocMapped);
    if (e != cudaSuccess) return cuda_status(e);
    e = cudaHostGetDevicePointer(&r->device, r->host, 0);
    if (e != cudaSuccess) return cuda_status(e);
    r->slots.reset(new (std::nothrow) Slot[slots]);
    if (!r->slots) return INK_NOMEM;
    for (; r->count < slots; ++r->count) {
        e = cudaEventCreateWithFlags(&r->slots[r->count].ready, cudaEventDisableTiming);
        if (e != cudaSuccess) return cuda_status(e);
    }
    *out = r.release();
    return INK_OK;
}

extern "C" int ink_submit(ink_ring *r, uint64_t request_id, uint64_t step,
                          uint32_t mask, uint32_t vocab, const void *s0,
                          const void *s1, const void *s2, const void *logits,
                          const void *sample, void *stream) {
    if (!r || mask > INK_ALL || !vocab || vocab > r->max_vocab || !sample ||
        ((mask & INK_STATE0) && !s0) || ((mask & INK_STATE1) && !s1) ||
        ((mask & INK_STATE2) && !s2) || ((mask & INK_LOGITS) && !logits))
        return INK_INVALID;
    if (auto err = r->failure.load()) return err;
    const auto seq = r->submitted.load(std::memory_order_relaxed);
    if (seq - r->consumed.load(std::memory_order_acquire) == r->count)
        return INK_AGAIN;
    const auto index = seq % r->count;
    auto &slot = r->slots[index];
    const unsigned n = __builtin_popcount(mask & 7);
    const unsigned scores = (mask & INK_LOGITS) ? vocab : 0;
    const unsigned bytes = n * state_bytes + scores * 4;
    const unsigned blocks = n * state_blocks + (scores + threads - 1) / threads;
    const size_t offset = index * r->stride;
    const auto st = static_cast<cudaStream_t>(stream);
    publish<<<blocks ? blocks : 1, threads, 0, st>>>(
        r->device + offset, mask, vocab, static_cast<const uint16_t *>(s0),
        static_cast<const uint16_t *>(s1), static_cast<const uint16_t *>(s2),
        static_cast<const float *>(logits), static_cast<const uint32_t *>(sample), bytes);
    auto e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaEventRecord(slot.ready, st);
    if (e != cudaSuccess) {
        cudaStreamSynchronize(st);  // No usable completion event for this launch.
        return r->fail(e);
    }
    slot.view = {seq, request_id, step, mask, vocab, bytes, 0, r->host + offset};
    // This publishes host metadata and the recorded event, not GPU readiness.
    r->submitted.store(seq + 1, std::memory_order_release);
    return INK_OK;
}

extern "C" int ink_peek(ink_ring *r, ink_view *out) {
    if (!r || !out) return INK_INVALID;
    if (auto err = r->failure.load()) return err;
    const auto seq = r->consumed.load(std::memory_order_relaxed);
    if (seq == r->submitted.load(std::memory_order_acquire)) return INK_AGAIN;
    auto &slot = r->slots[seq % r->count];
    auto e = cudaEventQuery(slot.ready);
    if (e == cudaErrorNotReady) return INK_AGAIN;
    if (e != cudaSuccess) return r->fail(e);
    *out = slot.view;
    std::memcpy(&out->sampled_id, static_cast<const unsigned char *>(out->payload)
                + out->bytes, sizeof(out->sampled_id));
    r->borrowed = true;
    return INK_OK;
}

extern "C" int ink_release(ink_ring *r, uint64_t sequence) {
    if (!r) return INK_INVALID;
    if (!r->borrowed || r->consumed.load(std::memory_order_relaxed) != sequence)
        return INK_ORDER;
    r->borrowed = false;
    r->consumed.store(sequence + 1, std::memory_order_release);
    return INK_OK;
}

extern "C" int ink_destroy(ink_ring *r) {
    if (!r) return INK_INVALID;
    if (r->submitted.load() != r->consumed.load()) {
        if (!r->failure.load()) return INK_AGAIN;
        for (uint32_t i = 0; i < r->count; ++i)
            cudaEventSynchronize(r->slots[i].ready);
    }
    delete r;
    return INK_OK;
}

extern "C" const char *ink_error(int status) {
    switch (status) {
        case INK_OK: return "success";
        case INK_AGAIN: return "retry after progress";
        case INK_INVALID: return "invalid argument";
        case INK_ORDER: return "release requires the currently borrowed sequence";
        case INK_NOMEM: return "host allocation failed";
        default: return status < INK_CUDA_BASE
            ? cudaGetErrorString(static_cast<cudaError_t>(INK_CUDA_BASE - status))
            : "unknown status";
    }
}
