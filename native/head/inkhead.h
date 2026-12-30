#ifndef TREPANNINK_INKHEAD_H
#define TREPANNINK_INKHEAD_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum { INK_HEAD_WIDTH = 2304, INK_HEAD_INPUT_VOCAB = 200058 };
#ifdef INK_8859_1
enum { INK_HEAD_VOCAB = 104530 };
#else
enum { INK_HEAD_VOCAB = INK_HEAD_INPUT_VOCAB };
#endif

/* All data pointers are contiguous, disjoint, caller-owned CUDA buffers.
 * hidden and weight are 16-byte aligned BF16 [2304] and [INK_HEAD_VOCAB,2304].
 * logits is FP32 [INK_HEAD_VOCAB]. sampled_id is a 32-bit device scalar.
 * 0 = enqueued on stream, -1 = invalid argument, positive = CUDA error. */
int ink_head(const void *hidden, const void *weight, float *logits,
             uint32_t *sampled_id, void *stream);
/* Two independent hidden vectors share one read of each weight. */
int ink_head_pair(const void *h0, const void *h1, const void *weight,
                  float *logits0, float *logits1, uint32_t *id0, uint32_t *id1,
                  void *stream);
/* Optional lossless 12-bit cache. Allocate ink_head_pack_bytes() at 256-byte
 * alignment and pack once. Keep the original BF16 weights for exception
 * tiles. Rebuild the cache if the weights change. All calls are asynchronous. */
size_t ink_head_pack_bytes(void);
int ink_head_pack(const void *weight, void *packed, void *stream);
int ink_head_packed(const void *hidden, const void *weight, const void *packed,
                    float *logits, uint32_t *sampled_id, void *stream);
int ink_head_pair_packed(const void *h0, const void *h1, const void *weight,
                         const void *packed, float *logits0, float *logits1,
                         uint32_t *id0, uint32_t *id1, void *stream);
/* Same buffers and selection rule. The default exports round the completed
 * dot product to BF16 before softcapping. These variants retain FP32 through
 * softcapping. Accumulation and reduction order are unchanged. */
int ink_head_fp32(const void *hidden, const void *weight, float *logits,
             uint32_t *sampled_id, void *stream);
int ink_head_pair_fp32(const void *h0, const void *h1, const void *weight,
                  float *logits0, float *logits1, uint32_t *id0, uint32_t *id1,
                  void *stream);
int ink_head_packed_fp32(const void *hidden, const void *weight, const void *packed,
                    float *logits, uint32_t *sampled_id, void *stream);
int ink_head_pair_packed_fp32(const void *h0, const void *h1, const void *weight,
                         const void *packed, float *logits0, float *logits1,
                         uint32_t *id0, uint32_t *id1, void *stream);
/* One to four independent contiguous rows. Optional compressed cache. */
int ink_head_lanes(int n, const void *hidden, const void *weight, const void *packed,
                   float *logits, uint32_t *ids, int fp32, void *stream);
/* Only for the exclusive four-lane decoder. Index the packed head's
 * escapes in dst, then read with ink_head_sparse_lanes when total*512
 * fits bytes. On overflow keep using the original raw matrix. Counter
 * is one device word, total is host memory. This call synchronizes. */
int ink_head_exceptions(void *packed, const void *raw, void *dst, size_t bytes,
                        unsigned *counter, unsigned *total, void *stream);
int ink_head_sparse_lanes(int n, const void *hidden, const void *exceptions, const void *packed,
                          float *logits, uint32_t *ids, int fp32, void *stream);
/* Use the same selector on a frozen INK_HEAD_VOCAB-element FP32 score vector. */
int ink_greedy(const float *logits, uint32_t *sampled_id, void *stream);

#ifdef __cplusplus
}
#endif
#endif
