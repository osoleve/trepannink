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

// Diagnostic only. Reject packed slots and never expose unused capacity.
extern "C" int bench_four_kv(ink_decoder* d, int slot, int visit, int live, unsigned short* out) {
    if (!d || d->failed || d->lanes!=4 || !out || d->submitted!=d->consumed ||
        slot<0 || slot>=4 || visit<0 || visit>=48 || d->encoded[slot]) return -1;
    int rows=d->layout.rows[visit];
    if (live<=0 || live!=std::min(rows,d->lane_pos[slot])) return -1;
    auto base=d->lane_cache(slot)+d->layout.offset[visit]+Post+KVHistory;
    constexpr size_t row=KVHistory/6;
    for (int plane=0;plane<2;plane++) {
        auto dst=reinterpret_cast<Byte*>(out)+plane*live*row;
        if (cudaMemcpy(dst,base+plane*rows*row,live*row,cudaMemcpyDeviceToHost)!=cudaSuccess) return -1;
    }
    return 0;
}

// Report actual layout and escape count without exporting vocabulary data.
extern "C" int bench_four_storage(ink_decoder* d, uint64_t* out) {
    if (!d || d->failed || !out || d->lanes!=4 || !d->compact || !d->packed_head.p ||
        d->submitted!=d->consumed) return -1;
    const size_t tiles=V*(H/256);
    std::vector<Byte> tags(tiles);
    auto src=d->packed_head.p+ink_head_pack_bytes()-tiles;
    if (cudaMemcpy(tags.data(),src,tiles,cudaMemcpyDeviceToHost)!=cudaSuccess) return -1;
    out[0]=d->head_bytes;
    out[1]=tiles;
    out[2]=0;
    for (auto v : tags) out[2]+=v==255;
    out[3]=ink_scale_bytes();
    out[4]=d->exceptions!=nullptr;
    return 0;
}
