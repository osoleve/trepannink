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
/* Initialize the primary CUDA context before hashing a large shard. */
int ink_prepare_device(void);
#ifndef INK_8859_1
ink_decoder *ink_open(int fd, const ink_tensor *tensors, size_t n, int capacity, int graph);
#else
/* Only the experimental build exports this entry. ids maps each compact
 * output row to an original ID. Inputs and returned tokens always use the
 * original namespace. Payloads are 3 BF16 vectors plus count FP32 scores. */
ink_decoder *ink_open_8859_1(int fd, const ink_tensor *tensors, size_t n, int capacity,
                             int graph, const uint32_t *ids, size_t count);
#endif
void ink_close(ink_decoder *);
/* ink_open option 128 preserves FP32 head dots before softcapping. */
int ink_fp32_head(const ink_decoder *);
/* Option 256 enables tensor experts up to 2048 >> ((options>>10)&7)
 * rows (minimum 32). Option 512 enables tensor attention. Returns
 * expert window (zero if off) plus one if tensor attention is enabled. */
int ink_tensor_prefill(const ink_decoder *);
/* Option 8192 packs private expert weights and enables block-scaled
 * products for wide NVFP4 layers. Requires tensor experts. Add 16384
 * for row-major storage. Returns 0 for off, 1 tiled, 2 row-major. */
int ink_nvfp4_prefill(const ink_decoder *);
/* Option 32768 enables lossless key and scale packing for four lanes.
 * Requires row-major NVFP4 and capacity <= 16384. */
int ink_compact_decode(const ink_decoder *);
/* Option 65536 allows a partial last tile in wide NVFP4 prefill.
 * Changes prefill arithmetic. No padding is committed to the cache. */
int ink_partial_tiles(const ink_decoder *);
/* Option 131072 uses contiguous attention for continuations with at
 * least 256 new rows. Requires partial tiles and a window >= 256. */
int ink_linear_continuations(const ink_decoder *);
/* Exclusive mode for two or four independent causal streams. Enable on an idle,
 * reset decoder without a saved prefix. Once enabled use only these lane
 * calls and ink_close. Each array index denotes a fixed physical slot.
 * token=-1 means inactive. A null record consumes a prompt token only.
 * Otherwise provide one host output buffer per prediction (814056 bytes
 * normally, 431944 with INK-8859-1).
 * Serialize calls, reset before changing slot ownership. */
typedef struct {
    int32_t token;
    uint32_t selected;
    uint64_t request, step;
    void *record;
} ink_lane;
int ink_lanes_enable(ink_decoder *);
/* Four-slot ABI uses its own step call. Each slot can hold a prompt and
 * a fork checkpoint. Restoring either invalidates any longer checkpoint. */
int ink_four_enable(ink_decoder *);
int ink_four_step(ink_decoder *, ink_lane slots[4]);
/* Single-copy variant. Non-null record requests a prediction. In slot
 * order, peek each requested record, copy its read-only payload into
 * owned storage and release it before the next peek or any other call. */
int ink_four_begin(ink_decoder *, ink_lane slots[4]);
struct ink_sampling_batch;
int ink_four_sample(ink_decoder *, ink_lane slots[4], struct ink_sampling_batch *);
/* After ink_four_sample, before peeking, optionally queue one forward
 * using the sampled tokens. There must be room for another step on all
 * active lanes. It has no trace or position until a matching call
 * commits it. Other lane work rolls it back first. Cancel explicitly
 * when leaving lanes idle. */
int ink_four_ahead(ink_decoder *);
int ink_four_cancel(ink_decoder *);
/* Cumulative speculative forwards launched, committed and rolled back. */
int ink_four_feedback_counts(const ink_decoder *, uint64_t counts[3]);
int ink_four_peek(ink_decoder *, ink_lane *slot);
int ink_four_release(ink_decoder *);
int ink_lane_snapshot(ink_decoder *, int slot, int save);
int ink_lane_fork(ink_decoder *, int slot, int save);
int ink_lane_reset(ink_decoder *, int slot);
int ink_lane_prefill(ink_decoder *, int slot, const int32_t *ids, int count);
int ink_lanes_step(ink_decoder *, ink_lane slots[2]);
/* With option bit 2 set, return the last step's 244 GPU timestamps in ns. */
int ink_profile(ink_decoder *, uint64_t *out);
int ink_reset(ink_decoder *);
/* One immutable warm prefix per decoder. Replaced only on explicit save. */
int ink_save_prefix(ink_decoder *);
int ink_restore_prefix(ink_decoder *);
/* Prefix only. Consume count consecutive IDs from host memory synchronously.
 * Leave the final prompt ID to a prediction call. No queued chain or edit.
 * Returns 0 on success, -1 on error. */
int ink_prefill(ink_decoder *, const int32_t *ids, int count);
/* Start an unedited request with 2..32 consecutive host IDs or a multiple
 * of 32 up to the configured tensor prefill window, including the
 * final prompt token. Queues step zero for ink_read, like ink_queue.
 * snapshot replaces the saved prefix up to but excluding that last token. */
int ink_queue_prompt(ink_decoder *, const int32_t *ids, int count, uint64_t request, int snapshot);
// Predict once from a fresh wide prompt, saving its prefix up to count-64.
int ink_queue_aligned(ink_decoder *, const int32_t *ids, int count, uint64_t request);
/* Replace lookup and embed_norm for one serial step. Host BF16[2304]
 * copied immediately. Pass NULL to clear a pending replacement. */
int ink_input_embedding(ink_decoder *, const void *row);
/* Pass=0 clears a previous edit. Otherwise add a 2304-float vector to the
 * requested pass endpoint on the next step only. */
int ink_edit(ink_decoder *, int pass, const float *delta);
/* Prefix-only steps use null record & token. Otherwise provide one payload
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
/* Diagnostic only. mask selects rows of a host 48 x 2304 BF16 matrix.
 * Replace selected MLP outputs before post-convolution, retaining routes. */
int ink_step_patched(ink_decoder *, int token, uint64_t request, uint64_t step,
             void *record, uint32_t *selected, void *debug, void *routes,
             const void *patches, uint64_t mask);
/* Serialize host calls per decoder. After optional serial prefill, queue one
 * explicit token, then -1 for greedy GPU feedback on consecutive steps of
 * the same request. No pending edits. Up to three outstanding decisions.
 * Returns 0 on success, 1 when full (read one before retry), -1 on failure.
 * Read blocks for the oldest record only. Provide one payload and a uint32.
 * Discard waits for outstanding work, releases unread records and ends the
 * chain, without rewinding the cache. Reset before starting a new request.
 * Reset and close also drain automatically. */
int ink_queue(ink_decoder *, int token, uint64_t request, uint64_t step);
int ink_read(ink_decoder *, uint64_t request, uint64_t step,
             void *record, uint32_t *selected);
int ink_discard(ink_decoder *);
/* Fetch [count,4,2304] host BF16 taps immediately after a completed
 * single step or speculative pair. count includes committed inputs only. */
int ink_last_taps(ink_decoder *, int count, void *out);
/* Consecutive positions. Both outputs null consumes two prompt IDs.
 * Otherwise provide two consecutive payloads and two uint32s. The second ID is
 * speculative. Return the number of valid decisions (1 or 2), -1 on error. */
int ink_pair(ink_decoder *, int a, int b, uint64_t request, uint64_t step,
             void *records, uint32_t *tokens);
#ifdef __cplusplus
}
#endif
