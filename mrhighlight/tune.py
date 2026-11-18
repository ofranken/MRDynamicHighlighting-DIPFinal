"""Grid-search the Canny method's parameters, with honest generalization estimates.

Tuning and reporting on the same objects inflates scores. Frames within one video are
near-duplicates, so splitting by frame would leak. Instead we split by *object*
(the scene-name prefix: "bottle_*" vs "pencil_*") and do 2-fold cross-validation:
tune on the bottle scenes -> score on the pencil scenes, and vice versa. The params
shipped as `canny_tuned` are fit on everything, so their in-sample score is optimistic;
quote the cross-fold numbers as the generalization estimate.
"""
from __future__ import annotations

import itertools
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .dataset import Scene
from .evaluate import iou
from .segmenters.canny import CannyMorphSegmenter

GRID = {
    "edge_percentile": [70, 80, 90, 95],
    "min_high": [8, 15, 30],
    "colorspace": ["bgr", "lab"],
    "min_fill": [0.08, 0.2, 0.35],
    "fallback": ["none", "hull"],
    "close_sizes": [(3, 5, 7, 9, 13, 17), (3, 5, 7, 9, 13, 17, 25, 35)],
}
TUNED_PATH = Path(__file__).parent / "segmenters" / "tuned_canny.json"

_DATA: list = []


def _load(scene_dirs):
    global _DATA
    _DATA = []
    for d in scene_dirs:
        s = Scene(d)
        cache = {}
        for a in s.load_annotations():
            gt = s.load_gt(a)
            if gt is None:
                continue
            if a.frame not in cache:
                cache[a.frame] = s.load_frame(a.frame)
            _DATA.append((Path(d).name.split("_")[0], Path(d).name, cache[a.frame], a.box, gt))


def _score_combo(params: dict) -> list[float]:
    seg = CannyMorphSegmenter(**params)
    return [iou(seg.segment(img, box), gt) for _, _, img, box, gt in _DATA]


def run_tuning(scene_dirs: list[str], out_dir: str = "results", workers: int | None = None) -> dict:
    _load(scene_dirs)
    groups = np.array([g for g, *_ in _DATA])
    names = sorted(set(groups))
    keys = list(GRID)
    combos = [dict(zip(keys, v)) for v in itertools.product(*GRID.values())]
    baseline = CannyMorphSegmenter().params()
    all_params = [baseline] + combos
    print(f"{len(_DATA)} objects, groups {names}, {len(combos)} combos (+ baseline)")

    with ProcessPoolExecutor(workers, initializer=_load, initargs=(scene_dirs,)) as ex:
        scores = np.array(list(ex.map(_score_combo, all_params, chunksize=4)))  # (combos, objects)
    base, grid = scores[0], scores[1:]

    def mean(arr, mask):  # per-combo mean over the selected objects
        return arr[:, mask].mean(axis=1)

    report = {"n_objects": int(len(groups)), "groups": names, "baseline": {}, "cross_fold": {}, "all_data": {}}
    for g in names:
        report["baseline"][g] = float(base[groups == g].mean())
    for train in names:
        for test in (n for n in names if n != train):
            best = int(np.argmax(mean(grid, groups == train)))
            report["cross_fold"][f"tune_on_{train}__test_on_{test}"] = {
                "params": _jsonable(combos[best]),
                "train_iou": float(grid[best, groups == train].mean()),
                "test_iou": float(grid[best, groups == test].mean()),
                "baseline_test_iou": float(base[groups == test].mean()),
            }
    best = int(np.argmax(grid.mean(axis=1)))
    final = {**baseline, **_jsonable(combos[best])}
    report["all_data"] = {"params": final, "in_sample_iou": float(grid[best].mean()),
                          "baseline_iou": float(base.mean())}
    Path(out_dir).mkdir(exist_ok=True, parents=True)
    (Path(out_dir) / "tuning.json").write_text(json.dumps(report, indent=2))
    TUNED_PATH.write_text(json.dumps(final, indent=2))
    return report


def _jsonable(p: dict) -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()}


def format_report(r: dict) -> str:
    lines = ["baseline mean IoU: " + ", ".join(f"{g}={v:.3f}" for g, v in r["baseline"].items()), ""]
    for k, v in r["cross_fold"].items():
        lines.append(f"{k}: train IoU {v['train_iou']:.3f} | held-out IoU {v['test_iou']:.3f} "
                     f"(baseline on held-out {v['baseline_test_iou']:.3f})")
        lines.append(f"    params: { {a: b for a, b in v['params'].items()} }")
    a = r["all_data"]
    lines += ["", f"fit on all data: IoU {a['in_sample_iou']:.3f} (in-sample, optimistic) vs baseline {a['baseline_iou']:.3f}",
              f"    params: {a['params']}", f"saved to {TUNED_PATH.name} (method 'canny_tuned')"]
    return "\n".join(lines)
