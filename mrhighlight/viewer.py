"""Static HTML viewer: every method's outline for the same object, side by side.

Writes results/viewer/index.html plus cropped panel images. Open index.html in a browser.
Each object shows: raw crop | ground truth | one panel per method (prediction in red,
ground-truth outline in green for reference) with IoU / boundary-F1 / runtime captions.
Keys: left/right arrows = previous/next. Sort by frame order or by a method's worst IoU.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import evaluate
from .dataset import Scene
from .geometry import mask_to_contours

PANEL_SIDE = 460


def _outline(img, mask, color, thickness, tint=0.0):
    vis = img.copy()
    if tint:
        vis[mask > 0] = ((1 - tint) * vis[mask > 0] + tint * np.array(color)).astype(np.uint8)
    cv2.drawContours(vis, [c.reshape(-1, 1, 2) for c in mask_to_contours(mask, min_area=1)], -1, color, thickness)
    return vis


def build_viewer(scene_dirs: list[str], methods: list[str], out_dir: str = "results/viewer", tol: float = 3.0) -> Path:
    out = Path(out_dir)
    items = []
    for sd in scene_dirs:
        scene = Scene(sd)
        sname, cond = scene.meta.get("name", scene.root.name), scene.meta.get("condition", "?")
        (out / sname).mkdir(parents=True, exist_ok=True)
        for a in scene.load_annotations():
            gt = scene.load_gt(a)
            preds = {m: cv2.imread(str(scene.root / "runs" / m / f"{a.key}.png"), cv2.IMREAD_GRAYSCALE) for m in methods}
            if gt is None or any(p is None for p in preds.values()):
                continue
            img = scene.load_frame(a.frame)
            h, w = img.shape[:2]
            cb = a.box.pad(0.25, w, h)
            s = PANEL_SIDE / max(cb.w, cb.h)

            def crop(im):
                c = im[cb.y0:cb.y1, cb.x0:cb.x1]
                return cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)

            def crop_mask(m):
                c = m[cb.y0:cb.y1, cb.x0:cb.x1]
                return cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)

            base, gt_c = crop(img), crop_mask(gt)
            panels = [("frame", base, None), ("ground truth", _outline(base, gt_c, (0, 200, 0), 2, 0.25), None)]
            for m in methods:
                sc = evaluate.score(preds[m], gt, tol)
                ms_file = scene.root / "runs" / m / f"{a.key}.ms"
                sc["runtime_ms"] = float(ms_file.read_text()) if ms_file.exists() else float("nan")
                vis = _outline(base, crop_mask(preds[m]), (0, 0, 255), 2, 0.25)
                vis = _outline(vis, gt_c, (0, 200, 0), 1)
                panels.append((m, vis, sc))
            entry = {"scene": sname, "condition": cond, "key": a.key, "frame": a.frame, "panels": []}
            for name, im, sc in panels:
                fn = f"{sname}/{a.key}__{name.replace(' ', '_')}.jpg"
                cv2.imwrite(str(out / fn), im, [cv2.IMWRITE_JPEG_QUALITY, 88])
                entry["panels"].append({"name": name, "img": fn, "score": sc})
            items.append(entry)
    page = out / "index.html"
    page.write_text(_HTML.replace("__DATA__", json.dumps({"items": items, "methods": methods, "tol": tol})), encoding="utf-8")
    print(f"viewer: {len(items)} objects -> {page}")
    return page


_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Outline Viewer</title>
<style>
:root{--bg:#f6f5f2;--card:#fff;--ink:#1d1d1b;--mute:#6b6a64;--line:#dddbd3;--good:#1a7f4b;--mid:#a86a00;--bad:#b3261e;--acc:#2b5fd9}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#16161a;--card:#202026;--ink:#ececf0;--mute:#9a9aa6;--line:#34343c;--good:#4cc38a;--mid:#e0a43a;--bad:#ff7b72;--acc:#7da2ff}}
*{box-sizing:border-box}body{margin:0;padding:16px;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,sans-serif}
header{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:14px}
select,button{font:inherit;color:var(--ink);background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 10px}
button{cursor:pointer}button:hover{border-color:var(--acc)}button.on{border-color:var(--acc);outline:1px solid var(--acc)}
h1{font-size:16px;margin:0 8px 0 0}.mute{color:var(--mute)}
#row{display:flex;gap:12px;overflow-x:auto;padding-bottom:8px}
.card{flex:0 0 auto;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px}
.card.picked{border-color:var(--acc);outline:2px solid var(--acc)}
.card img{display:block;height:min(70vh,520px);width:auto;max-width:none;border-radius:6px}
.cap{margin-top:6px;font-size:13px}.cap b{display:block;font-size:14px}
.pick{display:flex;gap:6px;align-items:center;margin-bottom:6px;cursor:pointer;font-size:13px}.pick input{width:16px;height:16px}
.m{font-variant-numeric:tabular-nums}.good{color:var(--good)}.mid{color:var(--mid)}.bad{color:var(--bad)}
.legend{font-size:12px;margin-top:8px}.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 10px;vertical-align:-1px}
#gridview{display:none}
.gtools{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:12px}
#grid{display:grid;gap:8px;align-items:start;overflow-x:auto;padding-bottom:8px}
.gh{font-weight:600;font-size:14px;text-align:center;display:flex;gap:4px;justify-content:center;align-items:center}
.rl{font-size:13px;display:flex;flex-direction:column;gap:4px;justify-content:center;padding-right:6px}
.gc img{display:block;width:100%;height:auto;border-radius:6px}
.gc .m{display:block;font-size:12px;text-align:center;margin-top:2px}
.empty{border:1px dashed var(--line);border-radius:6px;min-height:80px;display:flex;align-items:center;justify-content:center;color:var(--mute);font-size:12px}
.mini{padding:0 6px;font-size:12px;border-radius:6px}
body.clean header,body.clean .gtools,body.clean .legend,body.clean .mini{display:none}
body.clean #hint{display:block}#hint{display:none;position:fixed;right:8px;bottom:6px;font-size:11px;color:var(--mute)}
</style></head><body>
<header><h1>Outline Viewer</h1>
<select id="scene" aria-label="Scene"></select>
<select id="sort" aria-label="Sort"></select>
<button id="prev" aria-label="Previous">&larr;</button><button id="next" aria-label="Next">&rarr;</button>
<span id="pos" class="mute"></span>
<button id="pickobj" title="Tick every panel of this object">Pick all of this object</button>
<button id="gridbtn">Grid (<span id="npick">0</span>)</button></header>
<div id="single"><div id="row"></div>
<div class="legend mute"><span class="sw" style="background:#00c800"></span>ground truth<span class="sw" style="background:#f00"></span>prediction (boundary-F1 tolerance <span id="tol"></span> px). Arrow keys navigate. Tick "Pick" on panels to compare them in the Grid.</div></div>
<div id="gridview">
<div class="gtools">
 <button id="back">&larr; Back to browsing</button>
 <label>Cell width <input id="cw" type="range" min="140" max="700" value="320"></label>
 <label><input id="scores" type="checkbox" checked> IoU under cells</label>
 <label><input id="rlab" type="checkbox" checked> Row labels</label>
 <button id="clean">Clean view (for screenshots)</button>
 <button id="clear">Clear all picks</button>
 <span class="mute">Rows = objects, columns = panels (ground truth, methods). &uarr;&darr;&larr;&rarr; reorder.</span>
</div>
<div id="grid"></div></div>
<div id="hint">Esc: exit clean view</div>
<script>
const D=__DATA__;let list=[],i=0;
const $=id=>document.getElementById(id);
const scenes=['all scenes',...new Set(D.items.map(x=>x.scene))];
$('scene').innerHTML=scenes.map(s=>`<option>${s}</option>`).join('');
$('sort').innerHTML='<option value="frame">frame order</option>'+D.methods.map(m=>`<option value="${m}">worst IoU: ${m}</option>`).join('');
$('tol').textContent=D.tol;
const rid=it=>it.scene+'|'+it.key, byId=new Map(D.items.map(x=>[rid(x),x]));
const canon=['frame','ground truth',...D.methods];
const LS='outline-viewer-picks:'+D.items.map(rid).length+':'+D.methods.join(',');
let picks=new Set(),rows=[],cols=[];
try{const s=JSON.parse(localStorage.getItem(LS)||'null');if(s){picks=new Set(s.picks.filter(k=>byId.has(k.split('||')[0])));rows=s.rows.filter(r=>byId.has(r));cols=s.cols}}catch(e){}
const pk=(it,n)=>rid(it)+'||'+n;
function save(){try{localStorage.setItem(LS,JSON.stringify({picks:[...picks],rows,cols}))}catch(e){}$('npick').textContent=picks.size}
function sync(){const ids=new Set(),names=new Set();picks.forEach(k=>{const[a,b]=k.split('||');ids.add(a);names.add(b)});
 rows=rows.filter(r=>ids.has(r));ids.forEach(r=>{if(!rows.includes(r))rows.push(r)});
 cols=cols.filter(c=>names.has(c));[...names].sort((a,b)=>canon.indexOf(a)-canon.indexOf(b)).forEach(n=>{if(!cols.includes(n)){let at=cols.findIndex(c=>canon.indexOf(c)>canon.indexOf(n));at<0?cols.push(n):cols.splice(at,0,n)}});save()}
function togglePick(it,n,on){const k=pk(it,n);on?picks.add(k):picks.delete(k);sync()}
function cls(v){return v>=.8?'good':v>=.5?'mid':'bad'}
function rebuild(){const sc=$('scene').value,so=$('sort').value;
 list=D.items.filter(x=>sc==='all scenes'||x.scene===sc);
 if(so!=='frame')list.sort((a,b)=>score(a,so)-score(b,so));i=0;draw()}
function score(it,m){return it.panels.find(p=>p.name===m).score.iou}
function draw(){const it=list[i];if(!it){$('row').innerHTML='<p>No objects.</p>';return}
 $('pos').textContent=`${it.scene} (${it.condition}) · ${it.key} · ${i+1}/${list.length}`;
 $('row').innerHTML=it.panels.map(p=>{const s=p.score,on=picks.has(pk(it,p.name));
  const cap=s?`<span class="m"><span class="${cls(s.iou)}">IoU ${s.iou.toFixed(2)}</span> · bF1 ${s.boundary_f1.toFixed(2)}<br>P ${s.precision.toFixed(2)} · R ${s.recall.toFixed(2)} · ${s.runtime_ms.toFixed(0)} ms${s.empty?' · <span class="bad">empty</span>':''}</span>`:'';
  return `<div class="card${on?' picked':''}"><label class="pick"><input type="checkbox" data-n="${p.name}"${on?' checked':''}>Pick</label><img src="${p.img}" alt="${p.name}"><div class="cap"><b>${p.name}</b>${cap}</div></div>`}).join('');
 $('row').querySelectorAll('input[data-n]').forEach(c=>c.onchange=()=>{togglePick(it,c.dataset.n,c.checked);c.closest('.card').classList.toggle('picked',c.checked)})}
function drawGrid(){const g=$('grid'),w=+$('cw').value,sc=$('scores').checked,rl=$('rlab').checked;
 if(!rows.length){g.style.display='block';g.innerHTML='<p class="mute">Nothing picked yet. Go back and tick "Pick" on the panels you want.</p>';return}
 g.style.display='grid';g.style.gridTemplateColumns=(rl?'auto ':'')+cols.map(()=>w+'px').join(' ');
 let h=rl?'<div></div>':'';
 cols.forEach((c,ci)=>{h+=`<div class="gh">${ci>0?`<button class="mini" data-c="${ci}" data-d="-1">&larr;</button>`:''}${c}${ci<cols.length-1?`<button class="mini" data-c="${ci}" data-d="1">&rarr;</button>`:''}</div>`});
 rows.forEach((r,ri)=>{const it=byId.get(r);
  if(rl)h+=`<div class="rl"><b>${it.scene}</b><span class="mute">${it.key}</span><span>${ri>0?`<button class="mini" data-r="${ri}" data-d="-1">&uarr;</button>`:''}${ri<rows.length-1?`<button class="mini" data-r="${ri}" data-d="1">&darr;</button>`:''}</span></div>`;
  cols.forEach(c=>{const p=it.panels.find(x=>x.name===c);
   if(p&&picks.has(pk(it,c))){const s=p.score;h+=`<div class="gc"><img src="${p.img}" alt="${it.key} ${c}">${sc&&s?`<span class="m"><span class="${cls(s.iou)}">IoU ${s.iou.toFixed(2)}</span></span>`:''}</div>`}
   else h+=`<div class="empty">&ndash;</div>`})});
 g.innerHTML=h;
 g.querySelectorAll('[data-c]').forEach(b=>b.onclick=()=>{const a=+b.dataset.c,d=+b.dataset.d;[cols[a],cols[a+d]]=[cols[a+d],cols[a]];save();drawGrid()});
 g.querySelectorAll('[data-r]').forEach(b=>b.onclick=()=>{const a=+b.dataset.r,d=+b.dataset.d;[rows[a],rows[a+d]]=[rows[a+d],rows[a]];save();drawGrid()})}
function show(gridOn){$('single').style.display=gridOn?'none':'block';$('gridview').style.display=gridOn?'block':'none';
 $('gridbtn').classList.toggle('on',gridOn);if(gridOn)drawGrid();else draw()}
$('scene').onchange=$('sort').onchange=rebuild;
$('prev').onclick=()=>{if(i>0){i--;draw()}};$('next').onclick=()=>{if(i<list.length-1){i++;draw()}};
$('pickobj').onclick=()=>{const it=list[i];if(!it)return;it.panels.forEach(p=>picks.add(pk(it,p.name)));sync();draw()};
$('gridbtn').onclick=()=>show(true);$('back').onclick=()=>show(false);
$('cw').oninput=$('scores').onchange=$('rlab').onchange=drawGrid;
$('clear').onclick=()=>{picks.clear();sync();drawGrid()};
$('clean').onclick=()=>document.body.classList.add('clean');
addEventListener('keydown',e=>{if(e.key==='Escape')document.body.classList.remove('clean');
 if($('gridview').style.display==='block')return;
 if(e.key==='ArrowLeft')$('prev').click();if(e.key==='ArrowRight')$('next').click()});
sync();rebuild();
</script></body></html>
"""
