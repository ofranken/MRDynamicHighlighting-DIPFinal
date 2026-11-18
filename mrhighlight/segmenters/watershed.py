from __future__ import annotations

import cv2
import numpy as np

from ..geometry import BBox, largest_component
from .base import Segmenter


class WatershedSegmenter(Segmenter):
    """Marker-controlled watershed seeded from the box.

    Markers: everything outside the box is sure background; a small ellipse at the box
    center is sure object; the rest is unknown and gets flooded from whichever marker
    reaches it first across the smallest image-gradient ridges. The boundary therefore
    settles on the strongest edge between the center and the box border.

    Weak spots (expected): if the object does not cover the box center (thin diagonal
    objects, hollow shapes) the object marker sits on background; if there is a stronger
    edge inside the object than at its true boundary, the flood stops there.
    """

    name = "watershed"

    def __init__(self, fg_frac: float = 0.25, margin: float = 0.15, blur: int = 5, colorspace: str = "lab"):
        self.fg_frac, self.margin, self.blur, self.colorspace = fg_frac, margin, blur, colorspace

    def segment(self, image: np.ndarray, box: BBox) -> np.ndarray:
        h, w = image.shape[:2]
        box = box.clip(w, h)
        out = np.zeros((h, w), np.uint8)
        if box.w < 8 or box.h < 8:
            return out
        cb = box.pad(self.margin, w, h)
        crop = cv2.GaussianBlur(image[cb.y0:cb.y1, cb.x0:cb.x1], (self.blur | 1, self.blur | 1), 0)
        if self.colorspace == "lab":
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        bx0, by0, bx1, by1 = box.x0 - cb.x0, box.y0 - cb.y0, box.x1 - cb.x0, box.y1 - cb.y0

        markers = np.zeros(crop.shape[:2], np.int32)
        markers[:] = 0
        markers[:by0] = 1
        markers[by1:] = 1
        markers[:, :bx0] = 1
        markers[:, bx1:] = 1
        c = ((bx0 + bx1) // 2, (by0 + by1) // 2)
        axes = (max(2, int(self.fg_frac * box.w / 2)), max(2, int(self.fg_frac * box.h / 2)))
        cv2.ellipse(markers, c, axes, 0, 0, 360, 2, -1)

        cv2.watershed(crop, markers)
        obj = np.where(markers == 2, 255, 0).astype(np.uint8)
        obj[:by0] = 0
        obj[by1:] = 0
        obj[:, :bx0] = 0
        obj[:, bx1:] = 0
        obj = largest_component(obj, near=c) if obj.any() else obj
        out[cb.y0:cb.y1, cb.x0:cb.x1] = obj
        return out
