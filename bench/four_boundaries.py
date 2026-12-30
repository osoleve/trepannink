"""Rebuild each changed follow-up from scratch, without ever restoring a cache."""
from argparse import ArgumentParser
import json
from pathlib import Path

from bench.last_note import check, digest
from bench.report_four import compare_builds, read_run
from trepannink.engine import ROW_BYTES


def segments(rows, row, calls):
    """Recover the prefill and token-by-token history leading to this prompt."""
    ids = calls[row["call"]]["ids"]
    end = len(ids)-1
    pieces = []
    while True:
        start = row["receipt"]["cached"]
        check(start <= end and calls[row["call"]]["ids"][:-1] == ids[:end], "prefix mismatch")
        if start < end:
            pieces.append(("prefill", start, end))
        if not start:
            return pieces[::-1]
        # In this replay only the immediately preceding call can supply
        # a consumed reply. A saved prompt can survive multiple siblings.
        parents = [r for r in rows if r["case"] == row["case"] and r["call"] < row["call"]
                   and (start == r["prompt"]-1 or
                        (r["call"]+1 == row["call"] and start == r["prompt"]-1+r["generated"]))
                   and calls[r["call"]]["ids"][:-1] == ids[:r["prompt"]-1]]
        check(len(parents) == 1, "ambiguous prefix history")
        row, = parents
        end = row["prompt"]-1
        if start > end:
            pieces.append(("decode", end, start))


def fresh(decoder, ids, pieces):
    decoder.reset()
    for mode, a, b in pieces:
        if mode == "decode":
            for token in ids[a:b]:
                decoder.step(token, predict=False)
        else:
            for i in range(a, b, 2048):
                decoder._prefill(ids[i:min(i+2048, b)])
    return decoder.step(ids[-1])[1]


def verify(model, fixture, previous, candidate):
    from trepannink.loop import _digest
    from trepannink.native import Decoder
    from trepannink.serve import RELEASE
    check(_digest(model/"config.json") == RELEASE, "release checkpoint only")
    plan = json.loads(fixture.read_bytes())
    report = compare_builds(previous, candidate)
    meta, left, _ = read_run(previous)
    _, right, _ = read_run(candidate)
    check(meta["fixture"] == digest(plan), "different fixture")
    matched = different = 0
    with Decoder(model, 8448, block_prefill=True, release_file_cache=True, head_dtype="float32",
                 prefill_window=2048, mma_attention=True, nvfp4_prefill=True,
                 row_major_experts=True) as d:
        for x, y in zip(left, right, strict=True):
            if x["receipt"]["cached"] == y["receipt"]["cached"]:
                continue
            calls = plan[x["case"]]["calls"]
            ids = calls[x["call"]]["ids"]
            pair = []
            for path, row, rows in ((previous, x, left), (candidate, y, right)):
                capture = path.with_suffix(".captures")/f"{row['receipt']['request']:04d}.bin"
                with capture.open("rb") as f:
                    reference = f.read(ROW_BYTES)
                states = fresh(d, ids, segments(rows, row, calls))
                check(len(reference) == ROW_BYTES and states == reference,
                      f"first prediction differs at case {x['case']} call {x['call']} in {path.name}")
                pair.append(states)
            matched += 1
            different += pair[0] != pair[1]
            print(matched, "pairs reconstructed", flush=True)
    check(matched == report["changed_prefix_length"]["requests"] > 0, "missing comparisons")
    return dict(fixture=meta["fixture"], pairs=matched, different_first_payloads=different,
                matched_first_payloads=2*matched, bytes_per_payload=ROW_BYTES)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("model", "fixture", "previous", "candidate", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = verify(args.model, args.fixture, args.previous, args.candidate)
    with args.out.open("x") as f:
        print(json.dumps(result, indent=2), file=f)
