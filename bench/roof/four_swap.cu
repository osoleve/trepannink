// Diagnostic only. Change the attention launch function during graph
// capture. This benchmark has one decoder and only ever submits mask 15.
#include "../../native/decode/attention.h"
using Launch = decltype(&ink_attention_lanes);
static thread_local Launch current = &ink_attention_lanes;
#define ink_attention_lanes current
#include "four_decoder.cu"
#undef ink_attention_lanes

extern "C" int bench_choose_attention(ink_decoder* d, Launch variant) {
    if (!d || d->lanes!=4 || d->failed || d->submitted!=d->consumed) return -1;
    auto& graph=d->graphs[d->LaneGraph+15];
    if (graph && cudaGraphExecDestroy(graph)!=cudaSuccess) return -1;
    graph=nullptr;
    current=variant ? variant : &ink_attention_lanes;
    return 0;
}
