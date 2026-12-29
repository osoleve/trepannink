#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Internal ABI for the pinned local-only loader. All pointers here are host
 * pointers. The loader authenticates the exact shard before passing the fd. */
typedef struct { const char *key; uint64_t offset, bytes; } ink_tensor;
typedef struct ink_decoder ink_decoder;
const char *ink_failure(void);
ink_decoder *ink_open(int fd, const ink_tensor *tensors, size_t n, int capacity, int graph);
void ink_close(ink_decoder *);
/* With option bit 2 set, return the last step's 244 GPU timestamps in ns. */
int ink_profile(ink_decoder *, uint64_t *out);
int ink_reset(ink_decoder *);
/* One immutable warm prefix per decoder. Replaced only on explicit save. */
int ink_save_prefix(ink_decoder *);
int ink_restore_prefix(ink_decoder *);
/* Pass=0 clears a previous edit. Otherwise add a 2304-float vector to the
 * requested pass endpoint on the next step only. */
int ink_edit(ink_decoder *, int pass, const float *delta);
/* Prefix-only steps use null record & token. Otherwise provide 814056 bytes
 * and a separate uint32 for the greedy token. Optional diagnostic buffers
 * contain 338 x 2304 BF16 values, embedding, 7/layer visit, final state.
 * If reference is present, every component consumes its reference inputs. */
int ink_step(ink_decoder *, int token, uint64_t request, uint64_t step,
             void *record, uint32_t *selected, void *debug, const void *reference);
/* Optional 48 x 576 bytes on the host. Each row is 128 corrected FP32
 * scores, eight selected int32 expert IDs in ascending order and their
 * eight FP32 mixing weights. Requests with this diagnostic bypass graphs. */
int ink_step_routes(ink_decoder *, int token, uint64_t request, uint64_t step,
             void *record, uint32_t *selected, void *debug, const void *reference, void *routes);
/* Serialize host calls per decoder. After optional serial prefill, queue one
 * explicit token, then -1 for greedy GPU feedback on consecutive steps of
 * the same request. No pending edits. Up to three outstanding decisions.
 * Returns 0 on success, 1 when full (read one before retry), -1 on failure.
 * Read blocks for the oldest record only. Provide 814056 bytes and a uint32.
 * Discard waits for outstanding work, releases unread records and ends the
 * chain, without rewinding the cache. Reset before starting a new request.
 * Reset and close also drain automatically. */
int ink_queue(ink_decoder *, int token, uint64_t request, uint64_t step);
int ink_read(ink_decoder *, uint64_t request, uint64_t step,
             void *record, uint32_t *selected);
int ink_discard(ink_decoder *);
/* Consecutive positions. Both outputs null consumes two prompt IDs.
 * Otherwise provide 2*814056 bytes and two uint32s. The second ID is
 * speculative. Return the number of valid decisions (1 or 2), -1 on error. */
int ink_pair(ink_decoder *, int a, int b, uint64_t request, uint64_t step,
             void *records, uint32_t *tokens);
#ifdef __cplusplus
}
#endif
