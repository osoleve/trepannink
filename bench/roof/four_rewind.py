"""Replay the two replies preceding a changed cache boundary in opposite orders.

Use audited fixed captures only. Compare whole payloads including each pass
endpoint. Never print the forced continuations or the fixture.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from bench.four_boundaries import segments
from bench.last_note import check, digest
from bench.report_four import matched, read_run
from trepannink.engine import ROW_BYTES
from trepannink.lanes import Lanes
from trepannink.native import Decoder


def tape(path, row, limit=None):
    key = row["receipt"]["request"]
    folder = path.with_suffix(".captures")
    with (folder/f"{key:04d}.bin").open("rb") as f:
        for _ in range(limit or row["generated"]):
            block = f.read(ROW_BYTES+4)
            check(len(block) == ROW_BYTES+4, "short record")
            yield int.from_bytes(block[-4:], "little"), sha256(block[:-4]).digest()


def prepare(lanes, slots, rows, row, calls, request):
    pieces = segments(rows, row, calls)
    ids = calls[row["call"]]["ids"]
    for s in slots:
        lanes.reset(s)
        for mode, a, b in pieces:
            if mode == "decode":
                for token in ids[a:b]:
                    lanes.step({s: (token, request+s, 0, False)})
            else:
                lanes.prefill(s, ids[a:b], request+s)
        check(lanes.prefix(s) == tuple(ids[:-1]), "wrong reconstructed input")


def replay(lanes, paths, arms, calls, prior, follow, mode):
    rows = arms[mode]
    previous, following = rows[prior], rows[follow]
    prompt = calls[previous["call"]]["ids"]
    target = calls[following["call"]]["ids"]
    branches = [list(tape(path, arm[prior])) for path, arm in zip(paths, arms)]
    check(len(branches[0]) == len(branches[1]) and branches[0], "unequal replay lengths")
    outputs = [[t for t, _ in branch] for branch in branches]
    split = next(i for i, (x, y) in enumerate(zip(*outputs)) if x != y)
    slots = (0, 1)
    prepare(lanes, slots, rows, previous, calls, 10)
    for s in slots:
        lanes.checkpoint(s)

    # Each lane consumes both recorded continuations, in opposite orders.
    seen = {}
    for turn in (0, 1):
        request = 10+turn*10
        if turn:
            for s in slots:
                lanes.restore(s, request+s)
        for i in range(len(outputs[0])):
            batch = {s: (outputs[s ^ turn][i-1] if i else prompt[-1], request+s, i, True) for s in slots}
            for s, (_, payload) in lanes.step(batch).items():
                branch = s ^ turn
                h = sha256(payload).digest()
                if branch == mode or i <= split:
                    check(h == branches[mode][i][1], "prior capture mismatch")
                if turn:
                    check(h == seen[branch, i], "order or restore changed a prediction")
                seen[branch, i] = h

    # The final sampled token has not been ingested. A cache hit requires
    # the entire consumed history, or a full saved prompt checkpoint.
    slot = mode ^ 1
    consumed = lanes.prefix(slot)
    saved = lanes.saved(slot)
    check(consumed == tuple(prompt+outputs[mode][:-1]) and saved == tuple(prompt[:-1]), "bad lane history")
    cached = len(consumed) if tuple(target[:len(consumed)]) == consumed else len(saved)
    check(tuple(target[:len(saved)]) == saved and cached == following["receipt"]["cached"],
          "unexpected cache hit or miss")
    if cached == len(consumed):
        lanes.rebind(slot, consumed, 30)
    else:
        lanes.restore(slot, 30)
    if cached < len(target)-1:
        lanes.prefill(slot, target[cached:-1], 30)
    prepare(lanes, (2,), rows, following, calls, 40)
    check(lanes.prefix(slot) == lanes.prefix(2), "different cold and warm prefixes")
    token = target[-1]
    count = min(8, following["generated"])
    for i, (chosen, expected) in enumerate(tape(paths[mode], following, count)):
        pair = lanes.step({slot: (token, 30, i, True), 2: (token, 42, i, True)})
        check(all(sha256(payload).digest() == expected for _, payload in pair.values()),
              "follow-up differs from original capture")
        token = chosen
    return dict(shared_tokens=split, decisions_per_branch=len(outputs[0]), orders=2,
                cached=cached, consumed=len(consumed), saved=len(saved), followup_steps=count)


def run(model, fixture, paths, mode):
    from trepannink.loop import _digest
    from trepannink.serve import RELEASE
    check(_digest(model/"config.json") == RELEASE, "release checkpoint only")
    binary = _digest(Path(__file__).resolve().parents[2]/"native/decode/libtrepannink.so")
    plan = json.loads(fixture.read_bytes())
    meta, arms, _ = zip(*(read_run(p) for p in paths))
    check(meta[0]["fixture"] == meta[1]["fixture"] == digest(plan), "different fixture")
    check(all(m["arm"] == "candidate" and m["compact_decode"] and m["row_major"]
              and m.get("partial_tiles", False) == bool(i) for i, m in enumerate(meta)), "wrong modes")
    matched(*arms)
    follow, = [i for i, (x, y) in enumerate(zip(*arms)) if x["receipt"]["cached"] != y["receipt"]["cached"]]
    row = arms[mode][follow]
    check(row["call"] > 0, "no parent to replay")
    with Decoder(model, 8448, block_prefill=True, release_file_cache=True, head_dtype="float32",
                 prefill_window=2048, mma_attention=True, nvfp4_prefill=True, row_major_experts=True,
                 compact_decode=True, partial_tiles=bool(mode)) as d:
        result = replay(Lanes(d, 4), paths, arms, plan[row["case"]]["calls"], follow-1, follow, mode)
    return dict(fixture=meta[mode]["fixture"], capture_build=meta[mode]["build"], binary=binary,
                case=row["case"], call=row["call"], partial_tiles=bool(mode), **result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("model", "fixture", "control", "bounded"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--partial-tiles", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.model, args.fixture, [args.control, args.bounded],
                         int(args.partial_tiles)), indent=2))
