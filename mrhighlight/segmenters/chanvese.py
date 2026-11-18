from __future__ import annotations

import cv2
import numpy as np

from ..geometry import BBox, largest_component
from .base import Segmenter


class ChanVeseSegmenter(Segmenter):
    """Region-based active contour (morphological Chan-Vese) started from an ellipse in the box.

    Chan-Vese needs no edges: it evolves a contour so that the pixels inside and outside
    are each as uniform as possible. That targets the failure that breaks Canny, an object
    whose boundary is faint but whose overall color differs from its surroundings.

    Color handling: the crop is projected onto the single axis that best separates the
    box-center color from the margin-ring color (a two-class linear discriminant), so
    color-only contrast survives the reduction to one channel.

    Weak spots (expected): the two-region model fails when the object or background is
    multi-modal (patterned background, object with two very different parts), and a
    contour can stall before reaching a thin part.
    """

    name = "chanvese"

    def __init__(self, iterations: int = 120, smoothing: int = 2, margin: float = 0.15,
                 init_frac: float = 0.8, work_side: int = 220, min_fill: float = 0.05, max_fill: float = 0.97):
        self.iterations, self.smoothing, self.margin = iterations, smoothing, margin
        self.init_frac, self.work_side = init_frac, work_side
        self.min_fill, self.max_fill = min_fill, max_fill

    def _project(self, crop_lab: np.ndarray, inner: np.ndarray, ring: np.ndarray) -> np.ndarray:
        px = crop_lab.reshape(-1, 3).astype(np.float32)
        mu_in, mu_ring = px[inner.ravel()].mean(0), px[ring.ravel()].mean(0)
        d = mu_in - mu_ring
        n = np.linalg.norm(d)
        d = d / n if n > 1e-3 else np.array([1.0, 0.0, 0.0], np.float32)
        proj = (px @ d).reshape(crop_lab.shape[:2])
        lo, hi = np.percentile(proj, [1, 99])
        return np.clip((proj - lo) / max(hi - lo, 1e-3), 0, 1).astype(np.float64)

    def segment(self, image: np.ndarray, box: BBox) -> np.ndarray:
        from skimage.segmentation import morphological_chan_vese

        h, w = image.shape[:2]
        box = box.clip(w, h)
        out = np.zeros((h, w), np.uint8)
        if box.w < 8 or box.h < 8:
            return out
        cb = box.pad(self.margin, w, h)
        crop = cv2.GaussianBlur(image[cb.y0:cb.y1, cb.x0:cb.x1], (5, 5), 0)
        s = min(1.0, self.work_side / max(crop.shape[:2]))  # work small: this method is iterative
        if s < 1.0:
            crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        ch, cw = lab.shape[:2]
        bx0, by0 = round((box.x0 - cb.x0) * s), round((box.y0 - cb.y0) * s)
        bx1, by1 = round((box.x1 - cb.x0) * s), round((box.y1 - cb.y0) * s)
        bx1, by1 = max(bx1, bx0 + 2), max(by1, by0 + 2)

        yy, xx = np.mgrid[:ch, :cw]
        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
        rx, ry = max(1.0, (bx1 - bx0) / 2), max(1.0, (by1 - by0) / 2)
        in_box = (xx >= bx0) & (xx < bx1) & (yy >= by0) & (yy < by1)
        center = ((xx - cx) / (0.3 * rx)) ** 2 + ((yy - cy) / (0.3 * ry)) ** 2 <= 1
        ring = ~in_box
        if not ring.any() or not center.any():
            return out
        img1 = self._project(lab, center, ring)

        init = ((xx - cx) / (self.init_frac * rx)) ** 2 + ((yy - cy) / (self.init_frac * ry)) ** 2 <= 1
        ls = morphological_chan_vese(img1, num_iter=self.iterations, init_level_set=init.astype(np.int8),
                                     smoothing=self.smoothing)
        obj = (ls > 0).astype(np.uint8) * 255
        # the object is the side that contains the box center
        if obj[int(cy), int(cx)] == 0:
            obj = 255 - obj
        obj[~in_box] = 0
        frac = np.count_nonzero(obj) / max(1, in_box.sum())
        if not self.min_fill <= frac <= self.max_fill:
            return out  # honest failure
        obj = largest_component(obj, near=(int(cx), int(cy)))
        if s < 1.0:
            obj = cv2.resize(obj, (cb.w, cb.h), interpolation=cv2.INTER_NEAREST)
        full = np.zeros((h, w), np.uint8)
        full[cb.y0:cb.y1, cb.x0:cb.x1] = obj
        out[box.y0:box.y1, box.x0:box.x1] = full[box.y0:box.y1, box.x0:box.x1]
        return out
