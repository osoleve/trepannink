"""Verify an INK-8859-1 replay against saved full-head scores on the same requests.

Run report_four --fixture on each capture first to replay the actual sampler.
A changed draw can be legitimate. Stop at the first difference because scores
after different feedback are no longer directly comparable.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from bench.last_note import check
from bench.report_four import matched, read_run
from trepannink.engine import ROW_BYTES, VOCAB, WIDTH
from trepannink.output import Ink88591, ROWS, SIDECAR, metadata


def projected(block, ids):
    check(len(block) == ROW_BYTES + 4, "truncated full record")
    scores = np.frombuffer(block, "<f4", count=VOCAB, offset=6*WIDTH)
    return block[:6*WIDTH] + scores[ids].tobytes() + block[-4:]


def verify(full, ink):
    a, left, _ = read_run(full)
    b, right, _ = read_run(ink)
    check(a["arm"] == b["arm"] == "candidate" and a["fixture"] == b["fixture"],
          "need matched Trepannink replays")
    check(metadata().keys().isdisjoint(a) and all(b.get(k) == v for k, v in metadata().items()),
          "expected full then INK-8859-1")
    matched(left, right)
    src, dst = (p.with_suffix(".captures") for p in (full, ink))
    table = Ink88591((dst/SIDECAR).read_bytes())
    n = 0
    for x, y in zip(left, right, strict=True):
        p, q = x["receipt"], y["receipt"]
        check(p["cached"] == q["cached"], "different cache boundary")
        ha, hb = sha256(), sha256()
        with (src/f"{p['request']:04d}.bin").open("rb") as first, (
                dst/f"{q['request']:04d}.bin").open("rb") as second:
            for step in range(x["generated"]):
                raw = first.read(ROW_BYTES + 4)
                expected = projected(raw, table.ids)
                actual = second.read(len(expected))
                if expected != actual:
                    kind = ("truncated record" if len(expected) != len(actual) else
                            "loop states" if expected[:6*WIDTH] != actual[:6*WIDTH] else
                            "retained scores" if expected[:-4] != actual[:-4] else "chosen token")
                    raise ValueError(f"case {x['case']}, call {x['call']}, step {step} differs in {kind}")
                ha.update(raw)
                hb.update(actual)
                n += 1
            check(not first.read(1) and not second.read(1), "extra data")
        check(ha.hexdigest() == p["sha256"] and hb.hexdigest() == q["sha256"],
              "capture digest mismatch")
    return dict(fixture=a["fixture"], requests=len(left), decisions=n,
                shared_scores=n*ROWS, shared_loop_vectors=n*3)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("full", type=Path)
    cli.add_argument("ink", type=Path)
    args = cli.parse_args()
    print(json.dumps(verify(args.full, args.ink), indent=2))
