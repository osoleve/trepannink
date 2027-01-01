"""Standalone GB10 test. Run python3 attention_test.py with NumPy and CUDA 13.

Tests CUDA graph replay with synthetic BF16 matrices. First five steps are
sequential. Later positions probe boundaries using a dense synthetic KV cache,
including future slots that must remain masked. No checkpoint or service I/O.
"""

import ctypes as c
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


CUDA = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
HERE = Path(__file__).resolve().parent
CAPACITY = 65536
STEPS = (0, 1, 2, 3, 4, 510, 511, 512, 1023, 1024, 1025, 8192, 16384, 32767, 32768, 65534, 65535)


def bits(a):
    x = np.asarray(a, dtype=np.float32).view(np.uint32)
    return ((x + 32767 + ((x >> 16) & 1)) >> 16).astype(np.uint16)


def fp(a):
    return (a.astype(np.uint32) << 16).view(np.float32)


def bf(a):
    return fp(bits(a))


def clip(a, threshold):
    norm = np.linalg.norm(a, axis=-1, keepdims=True)
    return bf(a * np.minimum(1, np.float32(threshold) / (norm + 1e-6)))


def reference(w, full, inputs, step, state, cache):
    keys, values = cache
    slots = len(keys)
    tau = 1 + .1 * np.log(np.float32(max(1, (step + 1) / 8192))) if full else 1
    q = bf(w["wq_du.weight"] @ inputs[0]).reshape(24, 128) * w["q_l2_clip.scale"]
    r = bf(w["wr_du.weight"] @ inputs[0]).reshape(24, 16) * w["rel_l2_clip.scale"]
    q, r = bf(clip(q, 22.627416997969522) * tau), bf(clip(r, 8) * tau)
    gate = bf(w["gate_attn.weight"] @ inputs[0])
    sink = bf(w["attn_sink_proj.weight"] @ inputs[0])
    for i, tag in enumerate(["k", "v"]):
        x = bf(w[f"w{tag}_dv.weight"] @ inputs[1 + i])
        if full:
            dynamic = bf(w[f"{tag}_sconv.weight_proj"] @ inputs[1 + i]).reshape(8, 4)
            taps = w[f"{tag}_sconv.static_w"] + np.repeat(dynamic, 128, axis=0).T
        else:
            taps = w[f"{tag}_sconv.weight"][:, ::-1].T
        hist = np.vstack((x, state[i]))
        state[i] = hist[:3]
        scale = np.float32(1 / np.sqrt(9 if full else 5))
        conv = bf((x + (hist * taps).sum(0)) * scale).reshape(8, 128)
        if i == 0:
            keys[step % slots] = clip(conv, 22.627416997969522)
        else:
            values[step % slots] = bf(conv / np.sqrt(np.mean(conv**2, axis=-1, keepdims=True) + 1e-6))

    ix = np.arange(max(step + 1 - slots, 0), step + 1) % slots
    dot = np.einsum("ihd,hgd->hgi", keys[ix], q.reshape(8, 3, 128)).reshape(24, -1)
    a = bf(bf(dot) * np.float32(1 / np.sqrt(128)))
    bias = bf(r @ w["rel_logits_proj.proj"])[:, :len(ix)]
    a[:, -bias.shape[1]:] = bf(a[:, -bias.shape[1]:] + bias[:, ::-1])
    scores = np.column_stack((a, sink))
    p = np.exp(scores - scores.max(axis=-1, keepdims=True))
    p = bf(p / p.sum(-1, keepdims=True))[:, :-1]
    # Accumulate the long CPU reference in double to limit summation drift.
    mixed = bf(np.einsum("hgi,ihd->hgd", p.reshape(8, 3, -1), values[ix], dtype=np.float64))
    return bf(w["wo_ud.weight"] @ bf(mixed.ravel() * (1 / (1 + np.exp(-gate)))))


def check(status):
    if status:
        raise RuntimeError(f"CUDA runtime error {status}")


def exercise(cuda, lib, rng, full):
    buffers = []

    def allocate(n):
        p = c.c_void_p()
        check(cuda.cudaMalloc(c.byref(p), n))
        buffers.append(p)
        check(cuda.cudaMemset(p, 0, n))
        return p

    def upload(p, data):
        check(cuda.cudaMemcpy(p, c.c_void_p(data.ctypes.data), data.nbytes, 1))
        return p

    def rand(*shape):
        return rng.integers(-4, 5, size=shape, dtype=np.int8).astype(np.float32)

    # Dyadic inputs keep projection sums close across GPU and CPU reduction orders.
    widths = {"wq_du": 3072, "wk_dv": 1024, "wv_dv": 1024, "gate_attn": 3072,
              "wr_du": 384, "attn_sink_proj": 24}
    w = {key + ".weight": rand(n, 2304) / 128 for key, n in widths.items()}
    w["wo_ud.weight"] = rand(2304, 3072) / 128
    w["q_l2_clip.scale"] = 1 + rand(24, 128)
    w["rel_l2_clip.scale"] = 1 + rand(24, 16)
    w["rel_logits_proj.proj"] = rand(16, 1024) / 16
    for tag in ["k_sconv.", "v_sconv."]:
        if full:
            w[tag + "static_w"] = rand(4, 1024) / 4
            w[tag + "weight_proj"] = rand(32, 2304) / 128
        else:
            w[tag + "weight"] = rand(1024, 4) / 4

    names = (c.c_char_p * len(w))(*[k.encode() for k in w])
    addrs = (c.c_void_p * len(w))(*[upload(allocate(a.size * 2), bits(a)) for a in w.values()])
    slots = CAPACITY if full else 1024
    x, y, pos = allocate(3 * 4608), allocate(4608), allocate(4)
    cache, scratch = allocate(12288 + slots * 4096), allocate(8 << 20)
    layer = 5 if full else 6
    lib.capture(layer, CAPACITY, names, addrs, len(w), x, y, cache, pos, scratch, None)
    state = np.zeros((2, 3, 1024), np.float32)
    kv = np.zeros((2, slots, 8, 128), np.float32)
    got = np.empty(2304, np.uint16)
    for step in STEPS:
        if step == 510:
            for start in range(0, slots, 128):
                for j, tensor in enumerate(kv):
                    tensor[start:start+128] = rand(128, 8, 128) / 2
                    dst = c.c_void_p(cache.value + 12288 + (slots*j + start)*2048)
                    upload(dst, bits(tensor[start:start+128]))
        inputs = rand(3, 2304) / 2
        upload(x, bits(inputs))
        upload(pos, np.array([step], np.int32))
        lib.replay()
        check(cuda.cudaMemcpy(c.c_void_p(got.ctypes.data), y, got.nbytes, 2))
        expected = reference(w, full, inputs, step, state, kv)
        error = np.linalg.norm(fp(got) - expected) / np.linalg.norm(expected)
        print("full" if full else "slide", step, "relative L2", float(error))
        if not error < .01:
            raise AssertionError("attention exceeds synthetic tolerance")
    lib.release()

    # Compare both outputs, the first history snapshot, and the complete final
    # cache against two serial calls using the exact same synthetic inputs.
    capacity = CAPACITY
    cache_bytes = 12288 + (capacity if full else 1024) * 4096
    x, y, pos = allocate(6 * 4608), allocate(4 * 4608), allocate(8)
    history, caches = allocate(2 * 12288), allocate(2 * cache_bytes)
    lib.capture(layer, capacity, names, addrs, len(w), x, y, caches, pos, scratch, history)
    pair_rng = np.random.default_rng(849)
    for step in [0, 2, 511, 1023] + ([8191, 32767, 65534] if full else [65534]):
        if step == 511:
            # Identical nonzero histories and dense rows across the wrap point.
            upload(caches, bits(pair_rng.standard_normal(cache_bytes // 2, dtype=np.float32)))
            check(cuda.cudaMemcpy(c.c_void_p(caches.value + cache_bytes), caches, cache_bytes, 3))
        upload(x, bits(pair_rng.standard_normal((6, 2304), dtype=np.float32)))
        upload(pos, np.array([step, step + 1], np.int32))
        lib.replay()
        for name, ptr, n in [("output", y, 2 * 4608), ("history", history, 12288),
                             ("cache", caches, cache_bytes)]:
            raw = np.empty((2, n), np.uint8)
            check(cuda.cudaMemcpy(c.c_void_p(raw.ctypes.data), ptr, raw.nbytes, 2))
            if not np.array_equal(raw[0], raw[1]):
                raise AssertionError(f"layer {layer} pair {step}: nonidentical {name}")
        print("layer", layer, "pair", step, "matches serial output, history and cache")
    lib.release()
    # Compare all rows and both sides of the undo point. The dense old
    # slots distinguish a valid wrapped read from a newly overwritten one.
    x, y, pos = allocate(3 * 2048 * 4608), allocate(2 * 2048 * 4608), allocate(2048 * 4)
    extra = allocate(96 << 20)
    packed = c.c_void_p(lib.pack(layer, names, addrs, len(w), allocate(lib.packed_bytes())))
    for packing in (None, packed):
        for capacity, lengths in [(2048, (1, 2, 3, 7, 8, 9, 14, 15, 16, 17, 18, 19, 31, 32)),
                                  (4097, (15, 29, 32)), (8193, (17, 32)), (CAPACITY, (8, 17, 32))]:
            size = 12288 + (capacity if full else 1024)*4096
            # Keep duplicate cache copies adjacent for this capacity.
            upload(caches, bits(pair_rng.standard_normal(size // 2, dtype=np.float32)))
            check(cuda.cudaMemcpy(c.c_void_p(caches.value+size), caches, size, 3))
            for rows in lengths:
                lib.capture_block(layer, capacity, names, addrs, len(w), x, y, caches, pos, scratch,
                                  rows, history, extra if rows > 16 else None, packing, 0, 0)
                for step in (0, 1021, capacity - rows):
                    upload(x, bits(pair_rng.standard_normal((3, rows, 2304), dtype=np.float32)))
                    upload(pos, np.arange(step, step + rows, dtype=np.int32))
                    lib.replay()
                    for name, ptr, n in [("output", y, rows * 4608), ("history", history, 12288),
                                         ("cache", caches, size)]:
                        raw = np.empty((2, n), np.uint8)
                        check(cuda.cudaMemcpy(c.c_void_p(raw.ctypes.data), ptr, raw.nbytes, 2))
                        if not np.array_equal(raw[0], raw[1]):
                            raise AssertionError(f"layer {layer} cap {capacity} block {rows} at {step}: {name}")
                print("packed" if packing else "raw", "layer", layer, "capacity", capacity, "rows", rows, "matches serial, history and cache")
                lib.release()

    # Fast prefill changes accumulation order. Compare outputs and history
    # separately from newly published K/V, so an unchanged long prefix
    # cannot dilute errors. Reset the second cache before every replay.
    def compare_fast(name, data):
        ref, got = fp(data)
        error = np.linalg.norm(got - ref) / np.linalg.norm(ref)
        if not error < .01:
            raise AssertionError(f"layer {layer} cap {capacity} fast {rows} at {step}: {name} {error}")
        return float(error)

    for capacity, rows, packing in [(2048, 9, None), (2048, 14, packed), (2048, 16, None),
                                    (2048, 17, None), (2048, 32, packed), (8193, 31, packed),
                                    (2048, 512, packed), (8193, 65, None),
                                    (2049, 288, packed), (2049, 1024, packed), (2049, 2048, packed),
                                    (8448, 33, packed), (8448, 97, None), (8448, 511, packed)]:
        slots = capacity if full else 1024
        size = 12288 + slots*4096
        upload(caches, bits(pair_rng.standard_normal(size // 2, dtype=np.float32)))
        # A smaller scratch pitch is valid only up to the end position
        # used to capture this graph. Straddle the 32 and 16 query limits.
        limited = capacity == 8448
        steps = (0,) if capacity == 2049 else (0, 510, 1021, capacity - rows)
        if limited:
            steps = tuple(end-rows for end in (1025, 2048, 2049, 4096, 4097, 8447))
        for step in steps:
            if limited or step == steps[0]:
                lib.capture_block(layer, capacity, names, addrs, len(w), x, y, caches, pos, scratch,
                                  rows, history, extra, packing, 3 if capacity == 2049 else 2 if rows > 32 else 1,
                                  step+rows if limited else 0)
            check(cuda.cudaMemcpy(c.c_void_p(caches.value+size), caches, size, 3))
            upload(x, bits(pair_rng.standard_normal((3, rows, 2304), dtype=np.float32)))
            upload(pos, np.arange(step, step + rows, dtype=np.int32))
            lib.replay()
            for name, ptr, n in [("output", y, rows * 4608), ("undo", history, 12288),
                                 ("cache", caches, size)]:
                raw = np.empty((2, n//2), np.uint16)
                check(cuda.cudaMemcpy(c.c_void_p(raw.ctypes.data), ptr, raw.nbytes, 2))
                if name != "cache":
                    compare_fast(name, raw)
                    continue
                compare_fast("final history", raw[:, :6144])
                kv = raw[:, 6144:].reshape(2, 2, slots, 1024)
                touched = np.zeros(slots, dtype=bool)
                touched[np.arange(step, step + rows) % slots] = True
                compare_fast("K/V", kv[:, :, touched])
                if not np.array_equal(kv[0, :, ~touched], kv[1, :, ~touched]):
                    raise AssertionError("fast prefill changed unrelated cache slots")
            if limited or step == steps[-1]:
                lib.release()
        print("fast layer", layer, "capacity", capacity, "rows", rows, "within tolerance")

    # Compare the two wide paths directly. Include a short history, the
    # dispatch boundary, partial stripes, a ring overwritten twice, and
    # a full layer at the largest supported position.
    for capacity, step, rows in [(2048, 1, 256), (2048, 1023, 257), (4096, 1031, 511),
                                 (4096, 1793, 256), (8448, 4077, 2048), (8448, 7903, 545),
                                 (CAPACITY, CAPACITY-256, 256)]:
        slots = capacity if full else 1024
        size = 12288 + slots*4096
        upload(caches, bits(pair_rng.standard_normal(size // 2, dtype=np.float32)))
        check(cuda.cudaMemcpy(c.c_void_p(caches.value+size), caches, size, 3))
        upload(x, bits(pair_rng.standard_normal((3, rows, 2304), dtype=np.float32)))
        upload(pos, np.arange(step, step + rows, dtype=np.int32))
        lib.capture_block(layer, capacity, names, addrs, len(w), x, y, caches, pos, scratch,
                          rows, history, extra, packed, 4, step+rows)
        lib.replay()
        lib.release()
        output = np.empty((2, rows, 2304), np.uint16)
        check(cuda.cudaMemcpy(c.c_void_p(output.ctypes.data), y, output.nbytes, 2))
        error = compare_fast("linear output", output)
        # Projection inputs and order are identical, including the final
        # raw taps. Require byte equality even for untouched cache slots.
        for name, ptr, n in [("undo", history, 12288), ("KV and history", caches, size)]:
            raw = np.empty((2, n), np.uint8)
            check(cuda.cudaMemcpy(c.c_void_p(raw.ctypes.data), ptr, raw.nbytes, 2))
            if not np.array_equal(raw[0], raw[1]):
                raise AssertionError(f"layer {layer} at {step} + {rows}: changed {name}")
        print("linear layer", layer, "at", step, "rows", rows, "relative L2", error)
    for ptr in buffers:
        check(cuda.cudaFree(ptr))


def main():
    cuda = c.CDLL(str(CUDA / "lib64/libcudart.so"))
    rng = np.random.default_rng(481)
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "attention_test.so"
        subprocess.run([CUDA / "bin/nvcc", "-std=c++17", "-O3", "-arch=sm_121", "--shared",
                        "--compiler-options=-fPIC", "attention.cu", "attention_test.cpp",
                        "-lcublas", f"-Xlinker=-rpath,{CUDA / 'lib64'}", "-o", target], check=True, cwd=HERE)
        lib = c.CDLL(str(target))
        lib.packed_bytes.restype = c.c_size_t
        lib.pack.restype = c.c_void_p
        lib.capture.restype = lib.capture_block.restype = lib.replay.restype = lib.release.restype = None
        for full in (False, True):
            exercise(cuda, lib, rng, full)


if __name__ == "__main__":
    main()
