"""Check the paired long cold sweep. Optionally reread the local binary captures."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from bench.matched import need
from bench.prefill import prompt
from bench.token_stream import digest
from trepannink.engine import ROW_BYTES


def audit(path, captures=None, model=None):
    with path.open() as f:
        plan = json.loads(next(f))
        records = list(map(json.loads, f))
    n = plan["repeats"]
    need(plan["schema"] == "cold-first-id-v1" and n > 0 and n % 2 == 0, "invalid sweep")
    lengths = (1024, 2048)
    if model:
        from bench.cold_sweep import notes
        from tokenizers import Tokenizer
        tokenizer = model/"tokenizer.json"
        need(sha256(tokenizer.read_bytes()).hexdigest() == plan["tokenizer"], "unexpected tokenizer")
        tok = Tokenizer.from_file(str(tokenizer))
        tok.encode_special_tokens = True
        prompts = list(notes(tok))
    else:
        prompts = [("prefill", prompt()[:m]) for m in lengths]
    need(plan["prompts"] == [dict(source=k, length=len(ids), sha256=digest(ids))
                             for k, ids in prompts], "unexpected prompts")
    need(len(records) == n*len(prompts), "incomplete pairs")
    by_case = {(k, len(ids)): ids for k, ids in prompts}
    for i, (source, ids) in enumerate(prompts):
        rows = [r for r in records if r["length"] == len(ids) and r["source"] == source]
        need([r["repeat"] for r in rows] == list(range(n)), "missing or reordered trial")
        for r in rows:
            arm = "candidate" if (r["repeat"]+i) % 2 else "vllm"
            need(r["first"] == arm, "unexpected arm order")
            for a in ("candidate", "vllm"):
                need(type(r[a]["ns"]) is int and r[a]["ns"] > 0, "invalid timing")
        need(len({(r["trace_sha256"], r["candidate"]["token"]) for r in rows}) == 1,
             "unstable trace")
    out = dict(binary=plan["candidate_build"], pairs=len(records))
    for length in lengths:
        rows = [r for r in records if r["length"] == length]
        a = [r["candidate"]["ns"]/1e6 for r in rows]
        b = [r["vllm"]["ns"]/1e6 for r in rows]
        out[str(length)] = dict(candidate_ms=median(a), vllm_ms=median(b),
                                paired_gain_ms=median(y-x for x, y in zip(a, b)),
                                wins=sum(x < y for x, y in zip(a, b)),
                                matches=sum(r["candidate"]["token"] == r["vllm"]["token"] for r in rows))
    if captures is not None:
        from bench.audit_pairs import raw
        # The excluded warmups precede one candidate request per pair.
        for request, r in enumerate(records, len(prompts)+1):
            receipt = dict(request=request, records=1, bytes=ROW_BYTES+4, sha256=r["trace_sha256"])
            raw(captures, receipt, by_case[r["source"], r["length"]], [r["candidate"]["token"]])
        out["verified_bytes"] = (ROW_BYTES+4)*len(records)
    out["input_sha256"] = sha256(path.read_bytes()).hexdigest()
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sweep", type=Path)
    p.add_argument("--captures", type=Path)
    p.add_argument("--notes-model", type=Path, help="tokenizer directory for notebook sweeps")
    args = p.parse_args()
    print(json.dumps(audit(args.sweep, args.captures, args.notes_model), indent=2))
