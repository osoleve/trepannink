#include <cuda_runtime.h>
#include <cuda/functional>
#include <cfloat>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <new>

namespace ink_sampling {
constexpr int tile = 256;
constexpr int max_tokens = 200058;
constexpr int max_tiles = (max_tokens + tile - 1) / tile;
constexpr int shortlist = 64;
static_assert(max_tiles <= 1024);

struct Decision { int token, retained; };

struct Buffers {
    float logits[max_tokens], sorted[max_tokens];
    int ids[max_tokens], order[max_tokens];
    double partial[max_tokens], totals[max_tiles];
    Decision result;
    float maxima[max_tiles], peak;
    int count, near_ids[shortlist];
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

// Optional preflight. A score outside the shortlist still contributes to
// the denominator. Fall through to the original sort if either choice is
// close to a boundary, the list overflows, or it doesn't cover the nucleus.
template<bool Final>
__global__ void maximum(Buffers *b, int n) {
    using Reduce = cub::BlockReduce<float, tile>;
    __shared__ Reduce::TempStorage temp;
    float x = -FLT_MAX;
    for (int i = blockIdx.x*tile + threadIdx.x; i < n; i += gridDim.x*tile)
        x = fmaxf(x, Final ? b->maxima[i] : b->logits[i]);
    x = Reduce(temp).Reduce(x, cuda::maximum<float>());
    if (!threadIdx.x) {
        if constexpr (Final) {
            b->peak = x;
            b->count = 0;
            b->result = {-1, 0};
        } else b->maxima[blockIdx.x] = x;
    }
}

__global__ void collect(Buffers *b, int n, double temperature) {
    using Reduce = cub::BlockReduce<double, tile>;
    __shared__ Reduce::TempStorage temp;
    int i = blockIdx.x*tile + threadIdx.x;
    double mass = 0.;
    if (i < n) {
        double x = (double(b->logits[i]) - b->peak) / temperature;
        mass = exp(x);
        b->partial[i] = mass;
        if (x >= -7.) {
            int slot = atomicAdd(&b->count, 1);
            if (slot < shortlist) b->near_ids[slot] = i;
        }
    }
    double sum = Reduce(temp).Sum(mass);
    if (!threadIdx.x) b->totals[blockIdx.x] = sum;
}

__global__ void try_nucleus(Buffers *b, int tiles, double p, double u) {
    using Reduce = cub::BlockReduce<double, tile>;
    __shared__ Reduce::TempStorage temp;
    __shared__ int ordered[shortlist];
    int k = threadIdx.x, count = b->count;
    if (count > shortlist || !count) return;
    // Atomic insertion order is irrelevant. Give every candidate a unique
    // rank using the full FP32 score and the stable token-ID tiebreak.
    if (k < count) {
        int id = b->near_ids[k], rank = 0;
        float v = b->logits[id];
        for (int j = 0; j < count; ++j) {
            int other = b->near_ids[j];
            float w = b->logits[other];
            rank += w > v || (w == v && other < id);
        }
        ordered[rank] = id;
    }
    __syncthreads();
    double x = 0.;
    for (int i = k; i < tiles; i += tile) x += b->totals[i];
    double total = Reduce(temp).Sum(x);
    if (k) return;
    // Conservative absolute probability slack for different positive
    // FP64 reduction trees. Reuse the sort path at equality, too.
    constexpr double guard = 1.e-8;
    double sum = 0.;
    for (int j = 0; j < count; ++j) {
        sum += b->partial[ordered[j]];
        double gap = sum/total - p;
        if (fabs(gap) <= guard) return;
        if (gap < 0.) continue;
        double prefix = 0.;
        for (int i = 0; i < j; ++i) {
            prefix += b->partial[ordered[i]];
            double diff = prefix/sum - u;
            if (fabs(diff) <= guard) return;
            if (diff > 0.) {
                b->result = {ordered[i], j+1};
                return;
            }
        }
        b->result = {ordered[j], j+1};
        return;
    }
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
static const char *sample(Sampler *s, const float *scores, int n, double temperature,
                          double p, double u, Decision *out, int *hit) {
    if (!s || !scores || !out || n < 1 || n > max_tokens) return "invalid sampler input";
    auto stream = s->stream;
    auto b = s->b;
    CHECK(cudaMemcpyAsync(b->logits, scores, n*sizeof(float), cudaMemcpyHostToDevice, stream));
    int tiles = (n + tile - 1) / tile;
    if (hit) {
        *hit = 0;
        if (p < 1. && temperature >= 1.e-6) {
            maximum<false><<<tiles, tile, 0, stream>>>(b, n);
            maximum<true><<<1, tile, 0, stream>>>(b, tiles);
            collect<<<tiles, tile, 0, stream>>>(b, n, temperature);
            try_nucleus<<<1, tile, 0, stream>>>(b, tiles, p, u);
            CHECK(cudaGetLastError());
            CHECK(cudaMemcpyAsync(out, &b->result, sizeof(Decision), cudaMemcpyDeviceToHost, stream));
            CHECK(cudaStreamSynchronize(stream));
            if (out->retained) {
                *hit = 1;
                return nullptr;
            }
        }
    }
    CHECK(s->sort(n));
    local_cdf<<<tiles, tile, 0, stream>>>(b, n, temperature);
    global_cdf<<<1, 1024, 0, stream>>>(b, tiles);
    decide<<<1, 1, 0, stream>>>(b, n, p, u);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpyAsync(out, &b->result, sizeof(Decision), cudaMemcpyDeviceToHost, stream));
    CHECK(cudaStreamSynchronize(stream));
    return nullptr;
}

extern "C" const char *ink_sample(Sampler *s, const float *scores, int n,
                                  double temperature, double p, double u, Decision *out) {
    return sample(s, scores, n, temperature, p, u, out, nullptr);
}

extern "C" const char *ink_sample_small(Sampler *s, const float *scores, int n, double temperature,
                                        double p, double u, Decision *out, int *hit) {
    return sample(s, scores, n, temperature, p, u, out, hit);
}
