# Trepannink trace transport for GB10

This is a single-process queue from a CUDA stream to a CPU reader. One kernel
copies the selected device data straight into a mapped, pinned host slot.
There is no intermediate device staging buffer. The transport does no sampling,
inference, disk I/O, or cross-process sharing.

## Build and verify

On the Spark with CUDA 13 and Python 3, from this directory, run

```sh
make test
```

The Makefile defaults to `/usr/local/cuda/bin/nvcc`, C++17 and `sm_121`.
It builds `libinktrace.so` and `bench`. The Python test uses standard-library
`ctypes` and needs `libcudart.so` on the runtime search path. It submits a copy
and publication on the same non-default stream. See [test_transport.py](test_transport.py)
for a small working example.

## Record layout

[inktrace.h](inktrace.h) defines the C ABI. [transport.py](transport.py) exposes
`Ring` and `View`. The host supplies 64-bit request and step IDs and a 32-bit
field mask and vocabulary length. The ring assigns a FIFO sequence starting at
zero. Mask bits select contiguous arrays in this order, with no padding
between retained fields.

| Bit value | Field | Source type | Bytes |
| ---: | --- | --- | ---: |
| 1 | First recurrent state | 2,304 BF16 | 4,608 |
| 2 | Second recurrent state | 2,304 BF16 | 4,608 |
| 4 | Third recurrent state | 2,304 BF16 | 4,608 |
| 8 | Logits | `vocab` FP32 | 4 × `vocab` |

The GPU also writes a 32-bit sampled ID after the selected data. The reader
receives this in `view.sampled_id`. At mask 15 and vocabulary 200,058,
`view.bytes` is 814,056 and total GPU writes are 814,060 bytes. Mask 0 keeps
only metadata and sampled ID. The mask describes retained fields, independent
of token filtering. Vocabulary length must be in `[1, max_vocab]`.

Records vary in logical length. Slot addresses have a fixed stride rounded up
to 128 bytes for the largest record. Eight default slots pin 6,512,640 bytes.
Only `view.bytes` bytes are valid at `view.payload`. Unused tails can contain
prior data. The view is process-local and contains a pointer, so it cannot be
stored as a portable record.

## Calling contract

- Use one producer and one consumer on the creating CUDA device. They may be
  the same thread. Submit on a regular stream after the inputs are ready.
  CUDA graph capture is unsupported. With PyTorch, pass `tensor.data_ptr()`
  for each contiguous, naturally aligned CUDA input, `None` for omitted fields,
  and the producing stream's `.cuda_stream`. Supply a 32-bit sampled ID even
  when the sampler normally returns an int64. The ABI cannot check source
  dtype, device, or length.
- Retain input storage until the stream completes the capture, or ensure reuse
  is ordered after publication on that stream. The Python wrapper holds no
  tensor references. If using a different stream, order dependencies and
  protect allocator lifetimes explicitly.
- On `ink_submit`, `INK_AGAIN` (Python `False`) means full. Drain or wait for
  the reader and retry the same record. The producer never overwrites unread
  data. A single-threaded caller must drain before retrying a full queue.
- The producer records a CUDA event after the kernel, then publishes host
  metadata and the event with a C++ release store. The reader acquires that
  publication and checks the event. `ink_peek` returns `INK_AGAIN` (Python
  `None`) until the oldest record is complete. This preserves submission
  order even if a later stream finishes first.
- Read or copy the borrowed data before `ink_release` or `Ring.release` with
  the corresponding sequence. Repeated peeks borrow the same record.
  Release makes the slot reusable. Stop both threads and close explicitly
  after draining. `ink_destroy` returns `INK_AGAIN` on a healthy unread ring.
  CUDA errors are terminal. Stop both threads, report the failure and destroy
  the failed ring, which can discard unread records. Negative C errors have
  descriptions via `ink_error` and become Python exceptions.

## Synthetic measurements

On 2026-12-29 the Spark reported NVIDIA GB10, compute capability 12.1, aarch64,
driver 580.196.07 and CUDA toolkit 13.0.88. The CPU reader compared every
retained byte against a precomputed reference, plus sampled ID and metadata.
The untimed mixed test passed 1,024 records through three slots on two streams
with all 16 masks, varying vocabulary lengths, forced full queues, invalid
releases, and repeated wraparound.

The timed producer alternated between two nonblocking streams and rotated
through 17 preallocated source buffers. The reader ran concurrently. Elapsed
wall time includes thread creation, enqueue, GPU publication, event polling,
retry, CPU verification, release and final join. Setup and input generation
are excluded. The throughput numerator counts GPU output bytes, including
sampled IDs. Host metadata, reference reads and memory traffic are excluded.

| CPU placement | Slots | Records per run | Verified records/s, in run order | Decimal GB/s |
| --- | ---: | ---: | --- | --- |
| Scheduler, initial build | 1 | 2,048 | 21,121 | 17.193 |
| Scheduler, initial build | 8 | 32,768 | 28,865 / 29,411 / 29,509 | 23.498 / 23.942 / 24.022 |
| Scheduler, clean rebuild | 1 | 2,048 | 16,655 | 13.558 |
| Scheduler, clean rebuild | 8 | 32,768 | 20,688 / 21,282 / 21,197 | 16.841 / 17.325 / 17.255 |
| `taskset -c 5,6 ./bench` | 8 | 32,768 | 20,414 / 20,963 / 20,927 | 16.618 / 17.065 / 17.035 |
| `taskset -c 0,1 ./bench` | 8 | 32,768 | 17,306 / 17,348 / 17,284 | 14.088 / 14.122 / 14.070 |

The clean rebuild added a timeout guard to the consumer polling loop.
Transport code was unchanged. The machine was shared, CPU and GPU clocks
were uncontrolled, and the test deliberately saturated the ring. Millions of
full retries per run consumed CPU time. These figures describe this synthetic
workload. Real decode overhead, inference throughput, persistence costs,
tail latency and performance relative to vLLM remain unmeasured here.
