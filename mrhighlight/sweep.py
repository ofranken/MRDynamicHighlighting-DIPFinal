"""Box-slop sweep: how much does each method depend on how well the box fits?

For every ground-truth mask we take its tight bounding box, then move each of the four
edges independently by a random amount up to `slop` * (box width or height), inward or
outward, and re-run each method. This simulates detector error with a number we control,
instead of relying on how loosely the hand-drawn boxes happened to be drawn.
Slop 0 is the oracle (perfectly tight) box.
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import evaluate
from .dataset import Scene
from .geometry import BBox
from .segmenters import make

DEFAULT_SLOPS = (0.0, 0.05, 0.10, 0.20)


def tight_box(mask: np.ndarray) -> BBox | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return BBox(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def perturb(box: BBox, slop: float, rng: np.random.Generator, width: int, height: int) -> BBox:
    """Move each edge by U(-slop, +slop) of the box's own width/height (x edges by w, y edges by h)."""
    if slop == 0:
        return box
    dx0, dx1 = rng.uniform(-slop, slop, 2) * box.w
    dy0, dy1 = rng.uniform(-slop, slop, 2) * box.h
    b = BBox(round(box.x0 + dx0), round(box.y0 + dy0), round(box.x1 + dx1), round(box.y1 + dy1)).clip(width, height)
    return b if b.w >= 8 and b.h >= 8 else box


def _sweep_scene(args) -> list[dict]:
    scene_dir, methods, slops, repeats, seed, tol = args
    scene = Scene(scene_dir)
    cond = scene.meta.get("condition", "unknown")
    segs = {m: make(m) for m in methods}
    rows, cache = [], {}
    for ai, a in enumerate(scene.load_annotations()):
        gt = scene.load_gt(a)
        tb = None if gt is None else tight_box(gt)
        if tb is None:
            continue
        if a.frame not in cache:
            cache[a.frame] = scene.load_frame(a.frame)
        img = cache[a.frame]
        h, w = img.shape[:2]
        for slop in slops:
            for r in range(1 if slop == 0 else repeats):
                rng = np.random.default_rng([seed, ai, int(slop * 1000), r])  # same boxes for every method
                box = perturb(tb, slop, rng, w, h)
                for m, seg in segs.items():
                    t0 = time.perf_counter()
                    pred = seg.segment(img, box)
                    ms = (time.perf_counter() - t0) * 1000
                    rows.append({"scene": scene.root.name, "condition": cond, "method": m, "object": a.key,
                                 "slop": slop, "repeat": r, **evaluate.score(pred, gt, tol), "runtime_ms": ms})
    return rows


def run_sweep(scene_dirs, methods, slops=DEFAULT_SLOPS, repeats: int = 3, seed: int = 0, tol: float = 3.0,
              workers: int | None = None) -> list[dict]:
    jobs = [(d, tuple(methods), tuple(slops), repeats, seed, tol) for d in scene_dirs]
    with ProcessPoolExecutor(workers) as ex:
        return [r for rows in ex.map(_sweep_scene, jobs) for r in rows]


def summarize(rows: list[dict], by=("condition", "method", "slop")) -> list[dict]:
    """Mean IoU/boundary-F1 per group. Repeats are averaged per object first, so each object counts once."""
    per_obj: dict[tuple, list[dict]] = {}
    for r in rows:
        per_obj.setdefault((r["scene"], r["object"], r["method"], r["slop"], r["condition"]), []).append(r)
    objs = [{"scene": k[0], "object": k[1], "method": k[2], "slop": k[3], "condition": k[4],
             "iou": float(np.mean([x["iou"] for x in v])), "boundary_f1": float(np.mean([x["boundary_f1"] for x in v])),
             "runtime_ms": float(np.mean([x["runtime_ms"] for x in v]))} for k, v in per_obj.items()]
    groups: dict[tuple, list[dict]] = {}
    for o in objs:
        groups.setdefault(tuple(o[k] for k in by), []).append(o)
    out = []
    for key, rs in sorted(groups.items()):
        d = dict(zip(by, key))
        d.update(n=len(rs), iou=float(np.mean([r["iou"] for r in rs])),
                 boundary_f1=float(np.mean([r["boundary_f1"] for r in rs])),
                 runtime_ms=float(np.mean([r["runtime_ms"] for r in rs])))
        out.append(d)
    return out


def format_table(summary: list[dict], methods, slops) -> str:
    """One block per condition: rows = method, columns = slop, cells = mean IoU."""
    lines = []
    for cond in sorted({s["condition"] for s in summary}):
        lines.append(f"\n[{cond}] mean IoU by box slop")
        lines.append(f"{'method':>14}  " + "  ".join(f"{int(s * 100):>5}%" for s in slops))
        for m in methods:
            cells = []
            for s in slops:
                hit = [x for x in summary if x["condition"] == cond and x["method"] == m and x["slop"] == s]
                cells.append(f"{hit[0]['iou']:>6.3f}" if hit else f"{'-':>6}")
            lines.append(f"{m:>14}  " + "  ".join(cells))
    return "\n".join(lines)


def write_outputs(rows: list[dict], out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    evaluate.write_csv(rows, out / "slop_sweep_raw.csv")
    evaluate.write_csv(summarize(rows), out / "slop_sweep_summary.csv")
