#ifndef TREPANNINK_INKHEAD_H
#define TREPANNINK_INKHEAD_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum { INK_HEAD_WIDTH = 2304, INK_HEAD_VOCAB = 200058 };

/* All data pointers are contiguous, disjoint, caller-owned CUDA buffers.
 * hidden and weight are 16-byte aligned BF16 [2304] and [200058,2304].
 * logits is FP32 [200058]. sampled_id is a 32-bit device scalar.
 * 0 = enqueued on stream, -1 = invalid argument, positive = CUDA error. */
int ink_head(const void *hidden, const void *weight, float *logits,
             uint32_t *sampled_id, void *stream);
/* Use the same selector on a frozen 200058-element FP32 score vector. */
int ink_greedy(const float *logits, uint32_t *sampled_id, void *stream);

#ifdef __cplusplus
}
#endif
#endif
