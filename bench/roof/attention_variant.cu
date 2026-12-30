// Adapter for the pre-compact attention baseline from 7c19efc.
// Its lane entry point lacks the packed_keys parameter.
#include "../../native/decode/attention.h"
#include <stdexcept>

using Weights = const std::unordered_map<std::string, void*>&;
using Previous = void(Weights, int, const void*, const void*, const void*, void*, void* const*,
                      int, const int*, void*, cudaStream_t, int);
using Current = decltype(&ink_attention_lanes);
extern Previous ink_attention_lanes;

static void previous(Weights weights, int layer, const void* q, const void* k, const void* v,
                     void* out, void* const* caches, int capacity, const int* positions, void* scratch,
                     cudaStream_t stream, int rows, bool packed_keys) {
    if (packed_keys) throw std::invalid_argument("baseline requires BF16 keys");
    auto run = static_cast<Previous*>(&ink_attention_lanes);
    run(weights,layer,q,k,v,out,caches,capacity,positions,scratch,stream,rows);
}

extern "C" Current bench_previous_attention() { return previous; }
