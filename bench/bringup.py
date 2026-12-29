"""Private-room checks. Only synthetic IDs and aggregate measurements leave the GPU room."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch

from native.transport import Ring
from trepannink import loop
from trepannink.engine import ROW_BYTES, VOCAB, capture, generate
from trepannink.sampling import Settings, distribution


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def hash_ids(ids):
    return hashlib.sha256(np.asarray(ids,dtype="<u4").tobytes()).hexdigest()


def untraced(model, ids, count):
    from transformers.cache_utils import DynamicCache
    net = model.model.language_model
    cache = DynamicCache(config=net.config)
    current = torch.tensor([ids], device="cuda")
    scores = []
    for _ in range(count):
        h = net(input_ids=current, cache=cache, use_cache=True).last_hidden_state
        logits = model.logit_softcap(model.lm_head(h[0,-1:]).float())
        current = logits.argmax(dim=1, keepdim=True)
        scores.append(logits)
    return torch.cat(scores).cpu().numpy()


def verify(rows, ids, expected):
    check(len(rows)==len(expected), "missing rows")
    prefix = list(ids)
    for i,r in enumerate(rows):
        passes,scores=r.arrays()
        check((r.step,r.position,r.prefix_sha256)==(i,len(prefix)-1,hash_ids(prefix)), "wrong prefix")
        check(np.isfinite(scores).all() and np.isfinite((passes.astype(np.uint32)<<16).view(np.float32)).all(), "nonfinite")
        check(np.array_equal(scores,expected[i]), "logits changed")
        check(int(np.argmax(scores))==r.token, "greedy decision changed")
        prefix.append(r.token)
    return hash_ids(prefix[len(ids):])


def run(model,ring):
    A=[11,22,33]
    B=[11,22,34]
    # Slots intentionally wrap. Both A records must agree with an independent,
    # fresh-cache forward without capture hooks, even across unrelated traffic.
    def stream(ids,rid,steps):
        return list(generate(model,ids,request=rid,steps=steps,seed=77,ring=ring,
                             settings=Settings(temperature=0),stop_ids=()))

    references={tuple(x):untraced(model,x,1) for x in (A,B)}
    old=None
    for rid,ids in enumerate((A,B,A)):
        rows=stream(ids,rid,1)
        verify(rows,ids,references[tuple(ids)])
        check(rows[0].request==rid,"request ID")
        if rid==0:
            old=rows[0].payload
        if rid==2:
            check(old==rows[0].payload,"slot reuse changed A")
    pending=generate(model,B,request=12,steps=3,seed=11,ring=ring,stop_ids=())
    first=next(pending)
    pending.close()
    check(distribution(torch.from_numpy(first.arrays()[1].copy()),first.settings).sample([first.uniform]).item()==first.token,
          "CPU replay of original sample failed")
    check(stream(A,13,1)[0].payload==old,"cancel changed A")
    print("A/B/A, cancel and CPU stochastic replay verified",flush=True)
    # Archive the full tensor bytes, then compare to an independent capture path.
    x=torch.tensor(A,device="cuda")
    tr=loop.forward(model,x)
    check(tuple(tr.logits.shape)==(1,VOCAB),"vocabulary size")
    tok,raw=capture(ring,tr,tr.logits.argmax(-1).int(),14,0)
    check(raw == tr.passes.view(torch.int16).cpu().numpy().tobytes()+tr.logits.cpu().numpy().tobytes(),
          "state or logit bit mismatch")
    check(tok==int(tr.logits.argmax()),"token mismatch")
    again=loop.forward(model,x,intervene=lambda k,h:h)
    check(torch.equal(tr.passes,again.passes) and torch.equal(tr.logits,again.logits), "identity edit")
    longer=loop.forward(model,x,depth=4)
    check(torch.equal(tr.passes,longer.passes[:3]),"depth changed earlier passes")
    check(torch.equal(tr.logits,loop.forward(model,x).logits),"did not return to native depth")
    # These are independent selections from one state, not whole generated trajectories.
    uniforms=torch.arange(16,device="cuda",dtype=torch.float64).add_(0.5).div_(16)
    gated=distribution(tr.logits[0],Settings())
    branches=gated.sample(uniforms)
    check(len(branches)==16 and bool(torch.isin(branches.long(),gated.ids).all()), "fork")
    print("Byte comparison, identity edit, depth and 16 one-token branches verified",flush=True)
    ref=untraced(model,A,8)
    check(verify(stream(A,20,8),A,ref)==hash_ids(ref.argmax(1)), "warmup")
    times=[]
    for j in range(3):
        torch.cuda.synchronize()
        start=time.perf_counter_ns()
        rows=stream(A,21+j,8)
        digest=verify(rows,A,ref)
        torch.cuda.synchronize()
        times.append((time.perf_counter_ns()-start)/1e9)
        print("Observed 8-token request",j, round(times[-1],4),"s",flush=True)
    return dict(kind="bringup",prompt_sha256=hash_ids(A),output_sha256=digest,observed_seconds=times,
                greedy_tokens_per_second=8/median(times),rows=24,dropped=0,logical_bytes=24*(ROW_BYTES+4),
                pass_count=3,verified_logits=True,verified_ring=True,slot_reuse=True,identity_edit=True,
                cancelled=True,depth_four=True,fork_count=16,peak_gib=torch.cuda.max_memory_allocated()/2**30)


@torch.inference_mode()
def main():
    model=loop.load_model("/model")
    print("Model loaded",flush=True)
    ring=Ring(slots=2)
    try:
        result=run(model,ring)
    finally:
        ring.close()
    Path("bringup.json").write_text(json.dumps(result,indent=2)+"\n")
    print("Verified",result,flush=True)


if __name__=="__main__":
    main()
