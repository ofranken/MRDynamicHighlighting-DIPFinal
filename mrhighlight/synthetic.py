"""Synthetic scenes with perfect ground truth, to smoke-test the pipeline with no footage.

"simple": a few objects on a smooth, low-texture background.
"cluttered": the same kind of objects over a busy textured background with overlapping distractors.
"""
from __future__ import annotations

import cv2
import numpy as np

from .dataset import Annotation, Scene
from .geometry import BBox


def _background(rng, w, h, cluttered: bool) -> np.ndarray:
    base = np.tile(np.linspace(90, 150, w, dtype=np.float32), (h, 1))
    bg = np.stack([base, base * 0.9, base * 0.8], -1)
    if cluttered:
        noise = rng.normal(0, 40, (h // 8, w // 8, 3)).astype(np.float32)
        bg += cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(bg, 0, 255).astype(np.uint8)


def _shape_mask(rng, w, h, cx, cy, rw, rh) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    if rng.random() < 0.5:
        cv2.ellipse(m, (cx, cy), (rw, rh), rng.uniform(0, 180), 0, 360, 255, -1)
    else:
        pts = []
        for a in np.sort(rng.uniform(0, 2 * np.pi, 7)):
            r = rng.uniform(0.7, 1.0)
            pts.append((cx + r * rw * np.cos(a), cy + r * rh * np.sin(a)))
        cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 255)
    return m


def make_scene(root, condition: str = "simple", n_frames: int = 4, size=(640, 480), seed: int = 0,
               box_jitter: float = 0.04) -> Scene:
    rng = np.random.default_rng(seed)
    w, h = size
    scene = Scene(root)
    scene.init(condition=condition, source="synthetic")
    cluttered = condition == "cluttered"
    anns = []
    for f in range(n_frames):
        name = f"{f:06d}.png"
        img = _background(rng, w, h, cluttered)
        if cluttered:  # distractors drawn first, so targets may be partially overlapped by later ones
            for _ in range(10):
                m = _shape_mask(rng, w, h, int(rng.integers(0, w)), int(rng.integers(0, h)),
                                int(rng.integers(25, 60)), int(rng.integers(25, 60)))
                img[m > 0] = rng.integers(40, 220, 3)
        targets = []
        for i in range(2):
            cx = int(w * (0.28 + 0.44 * i) + rng.integers(-15, 15))
            cy = int(h * 0.5 + rng.integers(-40, 40))
            m = _shape_mask(rng, w, h, cx, cy, int(rng.integers(50, 80)), int(rng.integers(50, 90)))
            color = np.array([30, 40, 230]) if i == 0 else np.array([230, 190, 40])
            img[m > 0] = np.clip(color + rng.integers(-15, 15, 3), 0, 255)
            targets.append(m)
        if cluttered:  # a partial occluder in front of the first target
            ys, xs = np.nonzero(targets[0])
            occ = _shape_mask(rng, w, h, int(xs.min() + 20), int(ys.mean()), 18, 45)
            img[occ > 0] = rng.integers(40, 220, 3)
            targets[0] = np.where(occ > 0, 0, targets[0]).astype(np.uint8)
        cv2.imwrite(str(scene.frames_dir / name), img)
        for i, m in enumerate(targets):
            ys, xs = np.nonzero(m)
            b = BBox(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            j = lambda s: int(rng.uniform(-box_jitter, box_jitter) * s)  # noqa: E731  detector-like slop
            b = BBox(b.x0 + j(b.w), b.y0 + j(b.h), b.x1 + j(b.w), b.y1 + j(b.h)).clip(w, h)
            ann = Annotation(name, f"obj{i}", f"object{i}", b)
            anns.append(ann)
            scene.save_gt(ann, m)
    scene.save_annotations(anns)
    return scene
