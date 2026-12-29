#ifndef TREPANNINK_INKTRACE_H
#define TREPANNINK_INKTRACE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ink_ring ink_ring;
enum { INK_STATE0 = 1, INK_STATE1 = 2, INK_STATE2 = 4, INK_LOGITS = 8,
       INK_ALL = 15, INK_WIDTH = 2304 };
enum { INK_OK = 0, INK_AGAIN = 1, INK_INVALID = -1, INK_ORDER = -2,
       INK_NOMEM = -3, INK_CUDA_BASE = -1000 };

typedef struct {
    uint64_t sequence, request_id, step;
    uint32_t mask, vocab, bytes, sampled_id;
    const void *payload;  /* Selected BF16 states in order, then FP32 logits. */
} ink_view;

/* Single producer, single consumer. Both threads use the creating CUDA device.
 * A failed CUDA operation is terminal. All other errors are recoverable. */
int ink_create(ink_ring **out, uint32_t slots, uint32_t max_vocab);

/* Inputs are device addresses. Each retained state has INK_WIDTH elements.
 * sampled_id is one uint32_t, always retained. Unselected fields may be NULL.
 * Keep inputs alive and unchanged until stream passes this submission.
 * INK_AGAIN means full. Retry the same record before advancing the producer. */
int ink_submit(ink_ring *ring, uint64_t request_id, uint64_t step,
               uint32_t mask, uint32_t vocab, const void *state0,
               const void *state1, const void *state2, const void *logits,
               const void *sampled_id, void *stream);

/* INK_AGAIN means empty or pending. A successful peek borrows a host pointer
 * until release. Read only [payload, payload + bytes). Sequence starts at 0. */
int ink_peek(ink_ring *ring, ink_view *out);
int ink_release(ink_ring *ring, uint64_t sequence);

/* Call after joining both threads. Returns INK_AGAIN without destroying if
 * unread records remain. A terminal CUDA error permits discarding the ring. */
int ink_destroy(ink_ring *ring);
const char *ink_error(int status);

#ifdef __cplusplus
}
#endif
#endif
