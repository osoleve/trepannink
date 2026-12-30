// Build only in the diagnostic directory. Keep the release decoder ABI unchanged.
#include "../../native/decode/decoder.cu"

extern "C" const void* bench_four_weights(ink_decoder* d) {
    return &d->weights;
}

// The four-lane model records the head inside the final interval.
// Read markers only after four_step has retired the entire batch.
extern "C" int bench_four_times(ink_decoder* d, uint64_t* out) {
    if (!d || d->failed || d->lanes!=4 || !d->timer || !out || d->submitted!=d->consumed)
        return -1;
    return cudaMemcpy(out,d->timer,243*sizeof(*out),cudaMemcpyDeviceToHost)==cudaSuccess ? 0 : -1;
}
