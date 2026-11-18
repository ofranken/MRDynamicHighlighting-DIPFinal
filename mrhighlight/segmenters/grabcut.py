from __future__ import annotations

import cv2
import numpy as np

from ..geometry import BBox, largest_component
from .base import Segmenter


class GrabCutSegmenter(Segmenter):
    """GrabCut initialised from the box (everything outside is sure background)."""

    name = "grabcut"

    def __init__(self, iterations: int = 5, margin: float = 0.10, work_side: int = 400):
        self.iterations, self.margin, self.work_side = iterations, margin, work_side

    def segment(self, image: np.ndarray, box: BBox) -> np.ndarray:
        h, w = image.shape[:2]
        box = box.clip(w, h)
        out = np.zeros((h, w), np.uint8)
        if box.w < 8 or box.h < 8:
            return out
        cb = box.pad(self.margin, w, h)
        crop = image[cb.y0:cb.y1, cb.x0:cb.x1]
        s = min(1.0, self.work_side / max(crop.shape[:2]))  # speed: work at reduced size
        if s < 1.0:
            crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        rect = (round((box.x0 - cb.x0) * s), round((box.y0 - cb.y0) * s),
                max(2, round(box.w * s)), max(2, round(box.h * s)))
        mask = np.zeros(crop.shape[:2], np.uint8)
        bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
        try:
            cv2.grabCut(crop, mask, rect, bgd, fgd, self.iterations, cv2.GC_INIT_WITH_RECT)
        except cv2.error:
            return out
        fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        if s < 1.0:
            fg = cv2.resize(fg, (cb.w, cb.h), interpolation=cv2.INTER_NEAREST)
        full = np.zeros((h, w), np.uint8)
        full[cb.y0:cb.y1, cb.x0:cb.x1] = fg
        out[box.y0:box.y1, box.x0:box.x1] = full[box.y0:box.y1, box.x0:box.x1]
        return largest_component(out)
