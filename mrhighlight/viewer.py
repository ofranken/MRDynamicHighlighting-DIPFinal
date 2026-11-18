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
button{cursor:pointer}button:hover{border-color:var(--acc)}
h1{font-size:16px;margin:0 8px 0 0}.mute{color:var(--mute)}
#row{display:flex;gap:12px;overflow-x:auto;padding-bottom:8px}
.card{flex:0 0 auto;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px}
.card img{display:block;height:min(70vh,520px);width:auto;max-width:none;border-radius:6px}
.cap{margin-top:6px;font-size:13px}.cap b{display:block;font-size:14px}
.m{font-variant-numeric:tabular-nums}.good{color:var(--good)}.mid{color:var(--mid)}.bad{color:var(--bad)}
.legend{font-size:12px;margin-top:8px}.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 10px;vertical-align:-1px}
</style></head><body>
<header><h1>Outline Viewer</h1>
<select id="scene" aria-label="Scene"></select>
<select id="sort" aria-label="Sort"></select>
<button id="prev" aria-label="Previous">&larr;</button><button id="next" aria-label="Next">&rarr;</button>
<span id="pos" class="mute"></span></header>
<div id="row"></div>
<div class="legend mute"><span class="sw" style="background:#00c800"></span>ground truth<span class="sw" style="background:#f00"></span>prediction (boundary-F1 tolerance <span id="tol"></span> px). Arrow keys navigate.</div>
<script>
const D=__DATA__;let list=[],i=0;
const $=id=>document.getElementById(id);
const scenes=['all scenes',...new Set(D.items.map(x=>x.scene))];
$('scene').innerHTML=scenes.map(s=>`<option>${s}</option>`).join('');
$('sort').innerHTML='<option value="frame">frame order</option>'+D.methods.map(m=>`<option value="${m}">worst IoU: ${m}</option>`).join('');
$('tol').textContent=D.tol;
function cls(v){return v>=.8?'good':v>=.5?'mid':'bad'}
function rebuild(){const sc=$('scene').value,so=$('sort').value;
 list=D.items.filter(x=>sc==='all scenes'||x.scene===sc);
 if(so!=='frame')list.sort((a,b)=>score(a,so)-score(b,so));i=0;draw()}
function score(it,m){return it.panels.find(p=>p.name===m).score.iou}
function draw(){const it=list[i];if(!it){$('row').innerHTML='<p>No objects.</p>';return}
 $('pos').textContent=`${it.scene} (${it.condition}) · ${it.key} · ${i+1}/${list.length}`;
 $('row').innerHTML=it.panels.map(p=>{const s=p.score;
  const cap=s?`<span class="m"><span class="${cls(s.iou)}">IoU ${s.iou.toFixed(2)}</span> · bF1 ${s.boundary_f1.toFixed(2)}<br>P ${s.precision.toFixed(2)} · R ${s.recall.toFixed(2)} · ${s.runtime_ms.toFixed(0)} ms${s.empty?' · <span class="bad">empty</span>':''}</span>`:'';
  return `<div class="card"><img src="${p.img}" alt="${p.name}"><div class="cap"><b>${p.name}</b>${cap}</div></div>`}).join('')}
$('scene').onchange=$('sort').onchange=rebuild;
$('prev').onclick=()=>{if(i>0){i--;draw()}};$('next').onclick=()=>{if(i<list.length-1){i++;draw()}};
addEventListener('keydown',e=>{if(e.key==='ArrowLeft')$('prev').click();if(e.key==='ArrowRight')$('next').click()});
rebuild();
</script></body></html>
"""
