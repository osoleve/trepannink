// Linked only into the local baseline library for four_attention.py.
#include "../../native/decode/attention.h"

extern "C" auto bench_previous_attention() -> decltype(&ink_attention_lanes) {
    return &ink_attention_lanes;
}
