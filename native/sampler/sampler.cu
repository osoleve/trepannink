#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <new>

namespace ink_sampling {
constexpr int tile = 256;
constexpr int max_tokens = 200058;
constexpr int max_tiles = (max_tokens + tile - 1) / tile;
static_assert(max_tiles <= 1024);

struct Decision { int token, retained; };

struct Buffers {
    float logits[max_tokens], sorted[max_tokens];
    int ids[max_tokens], order[max_tokens];
    double partial[max_tokens], totals[max_tiles];
    Decision result;
};

struct Sampler {
    cudaStream_t stream = nullptr;
    Buffers *b = nullptr;
    void *scratch = nullptr;
    size_t bytes = 0;

    ~Sampler() {
        if (stream) cudaStreamSynchronize(stream);
        if (scratch) cudaFree(scratch);
        if (b) cudaFree(b);
        if (stream) cudaStreamDestroy(stream);
    }

    cudaError_t sort(int count) {
        size_t space = bytes;
        auto status = cub::DeviceRadixSort::SortPairsDescending(
            scratch, space, b->logits, b->sorted, b->ids, b->order, count, 0, 32, stream);
        if (!scratch) bytes = space;
        return status;
    }
};

__global__ void init_ids(Buffers *b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < max_tokens) b->ids[i] = i;
}

// Use fixed trees for both scans. A device-wide scan with schedule-dependent
// grouping of floating-point additions could change a repeated decision.
__global__ void local_cdf(Buffers *b, int n, double temperature) {
    using Scan = cub::BlockScan<double, tile>;
    __shared__ Scan::TempStorage temp;
    int i = blockIdx.x * tile + threadIdx.x;
    double mass = i < n ? exp((double(b->sorted[i]) - b->sorted[0]) / temperature) : 0.;
    double sum;
    Scan(temp).InclusiveSum(mass, sum);
    if (i < n) b->partial[i] = sum;
    if (i == min(n, int(blockIdx.x + 1) * tile) - 1) b->totals[blockIdx.x] = sum;
}

__global__ void __launch_bounds__(1024) global_cdf(Buffers *b, int count) {
    using Scan = cub::BlockScan<double, 1024>;
    __shared__ Scan::TempStorage temp;
    int i = threadIdx.x;
    double sum;
    Scan(temp).InclusiveSum(i < count ? b->totals[i] : 0., sum);
    if (i < count) b->totals[i] = sum;
}

__device__ double prefix(const Buffers *b, int i, int n) {
    int block = i / tile;
    if ((i+1) % tile == 0 || i == n-1) return b->totals[block];
    return (block ? b->totals[block-1] : 0.) + b->partial[i];
}

__global__ void decide(Buffers *b, int n, double p, double u) {
    const double total = prefix(b, n-1, n);
    int left = 0, right = n-1;
    if (p < 1.) {
        while (left < right) {
            int mid = (left + right) / 2;
            if (prefix(b, mid, n) / total < p) left = mid + 1;
            else right = mid;
        }
    }
    int retained = right + 1;
    double cutoff = prefix(b, right, n) / total;
    left = 0;
    while (left < right) {
        int mid = (left + right) / 2;
        if ((prefix(b, mid, n) / total) / cutoff <= u) left = mid + 1;
        else right = mid;
    }
    b->result = {b->order[left], retained};
}
} // namespace ink_sampling
using namespace ink_sampling;

#define CHECK(call) do { cudaError_t status = (call); if (status != cudaSuccess) \
    return cudaGetErrorString(status); } while (0)

extern "C" void ink_sampler_close(Sampler *s) { delete s; }

// Caller owns *out, including on partial initialization.
extern "C" const char *ink_sampler_open(Sampler **out) {
    Sampler *s = *out = new(std::nothrow) Sampler;
    if (!s) return "cannot allocate sampler";
    CHECK(cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking));
    CHECK(cudaMalloc(&s->b, sizeof(Buffers)));
    CHECK(s->sort(max_tokens));
    CHECK(cudaMalloc(&s->scratch, s->bytes));
    init_ids<<<max_tiles, tile, 0, s->stream>>>(s->b);
    CHECK(cudaGetLastError());
    CHECK(cudaStreamSynchronize(s->stream));
    return nullptr;
}

// Python validates finiteness and handles greedy draws before this call.
extern "C" const char *ink_sample(Sampler *s, const float *scores, int n,
                                  double temperature, double p, double u, Decision *out) {
    if (!s || !scores || !out || n < 1 || n > max_tokens) return "invalid sampler input";
    auto stream = s->stream;
    auto b = s->b;
    CHECK(cudaMemcpyAsync(b->logits, scores, n*sizeof(float), cudaMemcpyHostToDevice, stream));
    CHECK(s->sort(n));
    int tiles = (n + tile - 1) / tile;
    local_cdf<<<tiles, tile, 0, stream>>>(b, n, temperature);
    global_cdf<<<1, 1024, 0, stream>>>(b, tiles);
    decide<<<1, 1, 0, stream>>>(b, n, p, u);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpyAsync(out, &b->result, sizeof(Decision), cudaMemcpyDeviceToHost, stream));
    CHECK(cudaStreamSynchronize(stream));
    return nullptr;
}
