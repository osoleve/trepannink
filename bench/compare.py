"""Compare two finished greedy archives offline and create a private HTML report."""

import json
import os
from pathlib import Path
import sys
import zipfile

import numpy as np

if __package__:
    from . import audit_capture as audit
else:
    import audit_capture as audit


def read_step(folder, step):
    with zipfile.ZipFile(folder / f"{step:05d}.npz") as z:
        words = audit.array(z, "passes_bf16", (3, 2304), "<u2")
        states = (words.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        scores = audit.array(z, "logits", (audit.VOCAB,), "<f4").astype(np.float64)
    return states, scores


def geometry(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    cosine = float(np.clip(np.dot(a, b) / denom, -1, 1)) if denom else None
    return [cosine, float(np.sqrt(np.mean((a - b) ** 2)))]


def ranking(scores):
    winner = int(scores.argmax())
    peak = scores[winner]
    tied = int(np.count_nonzero(scores == peak))
    other = scores.copy()
    other[winner] = -np.inf
    second = int(other.argmax())
    return winner, tied, float(peak - scores[second]), second


def distribution(scores):
    p = np.exp(scores - scores.max())
    return p / p.sum()


def compare_step(a, b):
    sa, la = a
    sb, lb = b
    left, right = ranking(la), ranking(lb)
    first, second = left[0], right[0]
    if first == second:
        # Prefer the runner-up with the narrower gap, then the lower token ID.
        second = min(left[2:], right[2:])[1]
    ids = [first, second]
    tv = 0.5 * np.abs(distribution(la) - distribution(lb)).sum()
    return dict(ids=ids, winners=[first, right[0]], ties=[left[1], right[1]],
                gaps=[left[2], right[2]], scores=[la[ids].tolist(), lb[ids].tolist()],
                passes=[geometry(x, y) for x, y in zip(sa, sb)], tv=float(tv))


def compare(a, b, ids):
    # Check the entire archives, even the portions past the last shared prefix.
    receipts = [audit.audit(folder, ids) for folder in (a, b)]
    counts = [r["steps"] for r in receipts]
    head_dtypes = [r.get("head_dtype") for r in receipts]
    sources = [json.loads((folder / "complete.json").read_bytes()).get("source", {})
               for folder in (a, b)]
    names = [{"native": "native", "reference": "reference"}.get(s.get("backend"), "")
             for s in sources]
    checkpoint = "Checkpoint match unknown"
    if all(sources):
        checkpoint = ("Same recorded checkpoint" if sources[0]["checkpoint"] == sources[1]["checkpoint"]
                      else "Different recorded checkpoints")
    rows = []
    split = None
    for i in range(min(counts)):
        row = compare_step(read_step(a, i), read_step(b, i))
        rows.append(row)
        if row["winners"][0] != row["winners"][1]:
            split = i
            break
    return dict(prompt=len(ids), counts=counts, names=names, head_dtypes=head_dtypes, checkpoint=checkpoint,
                split=split, rows=rows)


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Trepannink · Greedy decisions</title>
<style>
:root{--paper:#faf7ef;--ink:#242821;--muted:#555b52;--rule:#cecabe;--accent:#8c361d;
--mono:ui-monospace,'Cascadia Mono','SFMono-Regular',Consolas,monospace}
*{box-sizing:border-box}
body{margin:auto;max-width:51rem;padding:clamp(1rem,4vw,2.4rem);background:var(--paper);
color:var(--ink);font:1.03rem/1.45 Georgia,'Times New Roman',serif}
header,nav,.line{display:flex;justify-content:space-between;align-items:baseline;gap:.65rem;flex-wrap:wrap}
header{border-top:3px solid;padding-top:.65rem;text-transform:uppercase;letter-spacing:.11em}
header,nav,button,output,table,small{font: .84rem/1.55 var(--mono)}
h1,h2,p{margin:0}
h1{font-size:clamp(2rem,6vw,3.25rem);font-weight:normal;line-height:1.08;margin:.68em 0 .25em;letter-spacing:-.035em}
h2{font-size:1.3rem;font-weight:normal}
small,p,th{color:var(--muted)}
nav{padding:.75rem 0;border-block:1px solid var(--rule);align-items:center;margin:1.3rem 0 .55rem}
button{color:inherit;background:none;border:1px solid var(--rule);padding:.3rem .65rem;cursor:pointer}
button:hover:enabled,button:focus-visible{border-color:var(--accent);color:var(--accent)}
button:disabled{opacity:.4;cursor:default}
input{accent-color:var(--accent);min-width:5rem;width:20%;flex:1}
.line{margin:1.3rem 0 .45rem}
table{width:100%;border-collapse:collapse;table-layout:fixed;font-variant-numeric:tabular-nums}
td,th{text-align:right;border-bottom:1px solid var(--rule);padding:.4rem 0;overflow-wrap:anywhere}
th{font-weight:normal}th:first-child,td:first-child{text-align:left;width:29%}
.chosen,#gap td{color:var(--accent);font-weight:bold}
footer{margin-top:1.4rem;font-size:.93rem}
#map{display:grid;grid-template-columns:4.7rem 1fr;align-items:center;margin:.6rem 0}
#map small{display:block;line-height:27px}
canvas{width:100%;min-width:0;height:81px;cursor:crosshair}
#intro{font-size:1.14rem;max-width:40rem;color:var(--ink);margin:.45rem 0}
#intro:empty{display:none}
#summary,#prefix{font-size:.95rem}
nav{margin-top:.7rem}
@media(max-width:520px){nav input{order:4;flex-basis:100%}table,header,button,nav,output,small{font-size:.72rem}}
@media print{button,input{display:none}body{padding:0}}
</style></head><body>
<header><span>Trepannink / Greedy decisions</span><span>Private · A / B</span></header>
<h1 id="headline"></h1><p id="intro"></p><p id="summary"></p>
<div class="line"><h2>Where the states changed</h2><small id="range"></small></div>
<div id="map">
<div><small>Pass 1</small><small>Pass 2</small><small>Pass 3</small></div>
<canvas id="heat" role="img" aria-label="RMS differences by pass and decision. Use the slider for exact values."></canvas>
</div>
<nav aria-label="Shared decisions">
<button id="prev">← Prev</button><output id="step" aria-live="polite"></output>
<input id="slider" aria-label="Decision number" type="range" min="1">
<button id="next">Next →</button></nav>
<p id="prefix"></p>
<div class="line"><h2>Candidate scores</h2><small>Softcapped logits · FP32</small></div>
<table aria-label="Candidate scores and margins">
<thead><tr><th>Token ID</th><th id="a"></th><th id="b"></th></tr></thead>
<tbody id="candidates"></tbody></table>
<div class="line"><h2>Pass endpoints</h2><small id="tv"></small></div>
<table aria-label="Layer 17 endpoints"><thead><tr><th>Pass</th><th>Cosine</th><th>RMS difference</th></tr></thead>
<tbody id="passes"></tbody></table>
<footer><p id="legend"></p>
<p>Signed margin subtracts row 2 from row 1. Winning gap uses each run’s own runner-up.
Exact ties select the lowest ID. TV compares full softmax distributions.
A dash marks an undefined cosine for a zero vector.</p></footer>
<noscript>Enable JavaScript to navigate this offline comparison.</noscript>
<script>
const d=__DATA__, el=id=>document.getElementById(id), count=d.rows.length;
const split=d.split!==null, equal=d.counts[0]===d.counts[1];
const changed=d.rows.findIndex(r=>r.tv>0 || r.passes.some(v=>v[1]>0));
el('headline').textContent=split ? 'First different choice at decision '+count :
  equal ? (changed<0?'All choices agree':'Same choices, different traces') : 'Agreement until one run ends';
if(d.demo) el('intro').textContent='A is untouched. In B we added 1 to every coordinate after pass 2 on decision 4. Follow the change into pass 3 and the decisions that came after it.';
el('summary').textContent='Archived decisions · A '+d.counts[0]+' / B '+d.counts[1]+
  ' · '+d.checkpoint+'. '+(split ? 'Later choices would have different prefixes.' :
  equal ? 'Both archives passed the greedy audit.' : 'The remaining decisions have no counterpart.');
for(let j=0;j<2;j++){
  const head=d.names[j]==='native'?' · head '+(d.head_dtypes[j]||'unknown'):'';
  el(j?'b':'a').textContent=(j?'B':'A')+(d.names[j]?' · '+d.names[j]:'')+head;
}
const slider=el('slider'); slider.max=count; slider.disabled=count===1;
const fmt=x=>x===null?'—':x===0?'0':Number(x.toPrecision(9)).toString();
const heat=el('heat'), peak=d.rows.reduce((m,r)=>Math.max(m,...r.passes.map(v=>v[1])),0);
el('range').textContent=peak?'RMS · 0 to '+Number(peak.toPrecision(4))+' · darker is larger':'No endpoint differences';
function draw(i){
  const w=heat.clientWidth, scale=window.devicePixelRatio||1;
  heat.width=w*scale; heat.height=81*scale;
  const ctx=heat.getContext('2d'), n=Math.min(w,count);
  if(!n) return;
  ctx.scale(scale,scale);
  const step=w/n;
  for(let k=0;k<n;k++){
    const left=Math.floor(k*count/n), right=Math.floor((k+1)*count/n);
    for(let pass=0;pass<3;pass++){
      let v=0;
      for(let j=left;j<right;j++) v=Math.max(v,d.rows[j].passes[pass][1]);
      ctx.fillStyle=v?'rgba(25,83,69,'+(.14+.86*v/peak)+')':'#e9e6db';
      ctx.fillRect(k*step,pass*27+2,step>6?step-2:Math.ceil(step),22);
    }
  }
  ctx.strokeStyle='#9d3a1c'; ctx.lineWidth=2;
  ctx.strokeRect(Math.min(w-2,Math.floor(i*w/count)+1),1,Math.max(1,step-3),78);
}
heat.onclick=e=>show(Math.min(count-1,Math.floor(e.offsetX/heat.clientWidth*count)));
window.addEventListener('resize',()=>draw(Number(slider.value)-1));
function row(table,label,values){
  const tr=el(table).insertRow(), head=document.createElement('th');
  head.scope='row'; head.textContent=label; tr.append(head);
  for(const v of values) tr.insertCell().textContent=v;
  return tr;
}
function show(i){
  draw(i);
  slider.value=i+1; const r=d.rows[i], same=r.winners[0]===r.winners[1];
  el('step').textContent='Decision '+(i+1)+' / '+count;
  el('prev').disabled=i===0; el('next').disabled=i===count-1;
  el('prefix').textContent='Shared prefix · '+d.prompt+' prompt ID'+(d.prompt===1?'':'s')+
    ' + '+i+' agreed choice'+(i===1?'':'s');
  el('candidates').replaceChildren(); el('passes').replaceChildren();
  r.ids.forEach((id,k)=>{
    const tr=row('candidates',id,r.scores.map(s=>fmt(s[k])));
    r.winners.forEach((w,j)=>{if(id===w) tr.cells[j+1].className='chosen'});
  });
  row('candidates','Winner',r.winners.map((id,j)=>id+(r.ties[j]>1?' ('+r.ties[j]+' tied)':'')));
  row('candidates','Signed margin',r.scores.map(s=>(s[0]>s[1]?'+':'')+fmt(s[0]-s[1]))).id='gap';
  row('candidates','Winning gap',r.gaps.map(fmt));
  r.passes.forEach((pair,j)=>row('passes',j+1,pair.map(fmt)));
  el('tv').textContent='Total variation · '+fmt(r.tv);
  el('legend').textContent=same?'Row 2 shows the closer of the two runners-up.':'The rows show A’s and B’s choices in that order.';
}
slider.oninput=()=>show(Number(slider.value)-1);
el('prev').onclick=()=>show(Number(slider.value)-2);
el('next').onclick=()=>show(Number(slider.value));
show(split ? d.split : Math.max(0,changed));
</script></body></html>"""


def write_report(a, b, ids, output, *, demo=False):
    if output.suffix.lower() != ".html" or output.parent.resolve() in (a.resolve(), b.resolve()):
        raise ValueError("Choose a new HTML file outside the archives")
    result = compare(a, b, ids)
    if demo:
        result["demo"] = True
    render(result, output)
    return result


def render(result, output):
    data = json.dumps(result, allow_nan=False, separators=(",", ":"))
    page = PAGE.replace("__DATA__", data.replace("<", "\\u003c"))
    with open(output, "x", encoding="utf-8", opener=lambda path, flags: os.open(path, flags, 0o600)) as f:
        f.write(page)


def main(argv=None):
    parser = audit.Parser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--ids", nargs="+", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        write_report(args.a, args.b, args.ids, args.output)
    except audit.Invalid as exc:
        print("Comparison failed audit —", exc, file=sys.stderr)
    except FileExistsError:
        print("Choose a new report filename.", file=sys.stderr)
    except Exception:
        print("Check both archives and choose a new .html file outside them.", file=sys.stderr)
    else:
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
