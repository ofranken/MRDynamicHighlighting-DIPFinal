"""Run segmenters over a scene and score them against the hand labels."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from . import evaluate, export
from .dataset import Scene
from .geometry import mask_to_contours
from .segmenters import make


def draw_overlay(img: np.ndarray, box, mask: np.ndarray, color=(0, 0, 255), thickness: int = 3) -> np.ndarray:
    """MR-style highlight: red outline (and a faint tint) following the object's shape."""
    vis = img.copy()
    tint = vis.copy()
    tint[mask > 0] = (0.7 * tint[mask > 0] + 0.3 * np.array(color)).astype(np.uint8)
    vis = tint
    cv2.drawContours(vis, [c.reshape(-1, 1, 2) for c in mask_to_contours(mask)], -1, color, thickness)
    cv2.rectangle(vis, (box.x0, box.y0), (box.x1, box.y1), (0, 255, 0), 1)
    return vis


def run_scene(scene: Scene, methods: list[str], overlays: bool = True, packets: bool = True) -> None:
    anns = scene.load_annotations()
    if not anns:
        raise SystemExit(f"no boxes in {scene.boxes_path}; run annotate-boxes first")
    by_frame: dict[str, list] = {}
    for a in anns:
        by_frame.setdefault(a.frame, []).append(a)

    for method in methods:
        seg = make(method)
        out_dir = scene.run_dir(method)
        (out_dir / "packets").mkdir(exist_ok=True)
        timings = []
        for fi, (name, items) in enumerate(sorted(by_frame.items())):
            img = scene.load_frame(name)
            h, w = img.shape[:2]
            vis, objs = img, []
            for a in items:
                t0 = time.perf_counter()
                mask = seg.segment(img, a.box)
                ms = (time.perf_counter() - t0) * 1000
                timings.append(ms)
                cv2.imwrite(str(out_dir / f"{a.key}.png"), mask)
                (out_dir / f"{a.key}.ms").write_text(f"{ms:.3f}")
                objs.append(export.object_packet(a.id, a.label, method, a.box, mask, ms))
                vis = draw_overlay(vis, a.box, mask)
            if overlays:
                cv2.imwrite(str(out_dir / "overlays" / name), vis)
            if packets:
                export.write_packet(export.frame_packet(name, fi, 0.0, w, h, objs),
                                    out_dir / "packets" / f"{Path(name).stem}.json")
        print(f"{method}: {len(timings)} objects, mean {np.mean(timings):.1f} ms/object")


def evaluate_scene(scene: Scene, methods: list[str], tol_px: float = 3.0) -> list[dict]:
    rows = []
    cond = scene.meta.get("condition", "unknown")
    for method in methods:
        d = scene.root / "runs" / method
        for a in scene.load_annotations():
            gt, pred_path = scene.load_gt(a), d / f"{a.key}.png"
            if gt is None or not pred_path.exists():
                continue
            pred = cv2.imread(str(pred_path), cv2.IMREAD_GRAYSCALE)
            ms_file = d / f"{a.key}.ms"
            row = {"scene": scene.meta.get("name", scene.root.name), "condition": cond, "method": method,
                   "frame": a.frame, "object": a.id,
                   **evaluate.score(pred, gt, tol_px),
                   "runtime_ms": float(ms_file.read_text()) if ms_file.exists() else float("nan")}
            rows.append(row)
    return rows
