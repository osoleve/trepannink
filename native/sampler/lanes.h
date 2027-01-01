#pragma once
#include <stdint.h>

/* Internal bridge between the separately loaded sampler and decoder.
 * Rows are compacted in increasing physical slot order. All device
 * pointers belong to the decoder. No sampler state survives the call
 * in the decoder, including when a sampler is closed between steps. */
typedef struct { double temperature, top_p, uniform; } ink_draw;
typedef struct { int token, retained; } ink_choice;
typedef struct ink_sampling_batch ink_sampling_batch;
struct ink_sampling_batch {
    void *handle;
    const char *(*sample)(ink_sampling_batch *, void *stream, int rows, int vocab,
                          const float *logits, const uint32_t *greedy, ink_choice *device);
    int small, hits;
    ink_draw draws[4];
    ink_choice choices[4];
};
