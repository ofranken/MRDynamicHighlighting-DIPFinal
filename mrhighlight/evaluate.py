"""Metrics comparing predicted masks to hand-labeled ground truth."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = pred > 0, gt > 0
    union = np.count_nonzero(p | g)
    return 1.0 if union == 0 else np.count_nonzero(p & g) / union


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = pred > 0, gt > 0
    s = np.count_nonzero(p) + np.count_nonzero(g)
    return 1.0 if s == 0 else 2 * np.count_nonzero(p & g) / s


def precision_recall(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    p, g = pred > 0, gt > 0
    inter = np.count_nonzero(p & g)
    return (inter / max(1, np.count_nonzero(p)), inter / max(1, np.count_nonzero(g)))


def _boundary(mask: np.ndarray) -> np.ndarray:
    m = (mask > 0).astype(np.uint8)
    # borderValue=0: a mask touching the frame edge still has a boundary there
    return m - cv2.erode(m, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)


def boundary_f1(pred: np.ndarray, gt: np.ndarray, tol_px: float = 3.0) -> float:
    """F-score of outline pixels matched within `tol_px`. Matters more than IoU
    for an *outline* highlight: a mask can have good IoU but a wobbly edge."""
    bp, bg = _boundary(pred) > 0, _boundary(gt) > 0
    if not bp.any() and not bg.any():
        return 1.0
    if not bp.any() or not bg.any():
        return 0.0
    dist_to_gt = cv2.distanceTransform((~bg).astype(np.uint8), cv2.DIST_L2, 3)
    dist_to_pred = cv2.distanceTransform((~bp).astype(np.uint8), cv2.DIST_L2, 3)
    prec = np.mean(dist_to_gt[bp] <= tol_px)
    rec = np.mean(dist_to_pred[bg] <= tol_px)
    return 0.0 if prec + rec == 0 else float(2 * prec * rec / (prec + rec))


def score(pred: np.ndarray, gt: np.ndarray, tol_px: float = 3.0) -> dict:
    p, r = precision_recall(pred, gt)
    return {"iou": iou(pred, gt), "dice": dice(pred, gt), "precision": p, "recall": r,
            "boundary_f1": boundary_f1(pred, gt, tol_px), "empty": float(not (pred > 0).any())}


METRICS = ["iou", "dice", "precision", "recall", "boundary_f1", "empty", "runtime_ms"]


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def summarize(rows: list[dict], group_keys=("condition", "method")) -> list[dict]:
    """Mean of each metric per (condition, method), plus count."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in group_keys)].append(r)
    out = []
    for key, rs in sorted(groups.items()):
        d = dict(zip(group_keys, key))
        d["n"] = len(rs)
        for m in METRICS:
            d[m] = float(np.mean([r[m] for r in rs]))
        out.append(d)
    return out


def format_table(summary: list[dict]) -> str:
    cols = ["condition", "method", "n", "iou", "boundary_f1", "precision", "recall", "empty", "runtime_ms"]
    lines = ["  ".join(f"{c:>11}" for c in cols)]
    for s in summary:
        lines.append("  ".join(f"{s[c]:>11.3f}" if isinstance(s[c], float) else f"{s[c]:>11}" for c in cols))
    return "\n".join(lines)
