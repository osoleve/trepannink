"""Write the actual 48 routing decisions per input to a new private JSONL file."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import struct

import numpy as np

from trepannink.engine import VOCAB
from trepannink.native import Decoder, ROUTE, route_margins


def frame(routes, request, position, prefix):
    margins = route_margins(routes)
    return dict(request=str(request), position=position, prefix_sha256=prefix, visits=[
        dict(experts=row["id"].tolist(), weights=row["weight"].tolist(), margin=float(gap))
        for row, gap in zip(routes, margins, strict=True)
    ])


def capture(decoder, ids, n, file):
    request = secrets.randbits(63)
    prefix = hashlib.sha256()
    decoder.reset()
    routing = np.empty(48, dtype=ROUTE)
    seq = list(ids)
    for pos in range(len(ids) + n):
        token = seq[pos]
        prefix.update(struct.pack("<I", token))
        predict = pos >= len(ids)-1 and pos < len(ids)+n-1
        winner, _, _ = decoder.step(token, request=request, step=pos, routes=routing, predict=predict)
        if predict:
            seq.append(winner)
        data = frame(routing, request, pos, prefix.hexdigest())
        file.write(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
        file.flush()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--ids", type=int, nargs="+", required=True)
    p.add_argument("--continue-for", type=int, default=0,
                   help="also route this many extra greedy IDs, ignoring stop markers")
    args = p.parse_args()
    size = len(args.ids)+args.continue_for
    if args.continue_for < 0 or size > 65536 or not all(0 <= t < VOCAB for t in args.ids):
        p.error("invalid token sequence or length")
    with Decoder(args.model, size) as d:
        fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf8") as stream:
            capture(d, args.ids, args.continue_for, stream)


if __name__ == "__main__":
    main()
