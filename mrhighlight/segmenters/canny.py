from __future__ import annotations

import cv2
import numpy as np

from ..geometry import BBox, largest_component
from .base import Segmenter


class CannyMorphSegmenter(Segmenter):
    """Canny edges -> morphological closing -> fill the enclosed region.

    1. Crop the box plus a margin (so an object touching its box still has
       background around it to flood from).
    2. Per-channel Canny (BGR or Lab) with thresholds from the crop's own gradient
       statistics.
    3. Close the edge map with a growing kernel until the edges form a closed
       boundary. "Closed" means flood-filling from the crop border leaves a
       plausibly sized region inside (between `min_fill` and `max_fill` of the box).
    4. Everything not reachable from the crop border is object; keep the piece
       that contains the box center (else the largest), clipped to the box.
    5. Optional `fallback="hull"`: if no closed boundary is found, use the convex
       hull of the edge pixels inside the box instead of giving up.

    Classic failure modes (worth reporting in the evaluation): gaps in the edge
    map leak the fill (low recall), clutter edges inside/around the object merge
    neighbours in (over-segmentation), low-contrast boundaries vanish.
    """

    name = "canny"

    def __init__(self, blur: int = 5, edge_percentile: float = 90.0, low_ratio: float = 0.4,
                 min_high: float = 30.0, margin: float = 0.15,
                 close_sizes=(3, 5, 7, 9, 13, 17), min_fill: float = 0.08, max_fill: float = 0.97,
                 open_size: int = 3, colorspace: str = "bgr", fallback: str = "none"):
        self.blur, self.margin = blur, margin
        self.edge_percentile, self.low_ratio, self.min_high = edge_percentile, low_ratio, min_high
        self.close_sizes, self.min_fill, self.max_fill = tuple(close_sizes), min_fill, max_fill
        self.open_size, self.colorspace, self.fallback = open_size, colorspace, fallback

    def params(self) -> dict:
        return {"blur": self.blur, "edge_percentile": self.edge_percentile, "low_ratio": self.low_ratio,
                "min_high": self.min_high, "margin": self.margin, "close_sizes": list(self.close_sizes),
                "min_fill": self.min_fill, "max_fill": self.max_fill, "open_size": self.open_size,
                "colorspace": self.colorspace, "fallback": self.fallback}

    def _edges(self, crop: np.ndarray) -> np.ndarray:
        crop = cv2.GaussianBlur(crop, (self.blur | 1, self.blur | 1), 0)
        if self.colorspace == "lab":
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        chans = cv2.split(crop)
        mags = [cv2.magnitude(cv2.Sobel(c, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(c, cv2.CV_32F, 0, 1, ksize=3))
                for c in chans]
        hi = float(np.clip(np.percentile(np.maximum.reduce(mags), self.edge_percentile), self.min_high, 500))
        return np.maximum.reduce([cv2.Canny(c, self.low_ratio * hi, hi, L2gradient=True) for c in chans])

    def segment(self, image: np.ndarray, box: BBox) -> np.ndarray:
        h, w = image.shape[:2]
        box = box.clip(w, h)
        out = np.zeros((h, w), np.uint8)
        if box.w < 4 or box.h < 4:
            return out
        crop_box = box.pad(self.margin, w, h)
        edges = self._edges(image[crop_box.y0:crop_box.y1, crop_box.x0:crop_box.x1])

        # box in crop coordinates
        bx0, by0 = box.x0 - crop_box.x0, box.y0 - crop_box.y0
        bx1, by1 = box.x1 - crop_box.x0, box.y1 - crop_box.y0
        box_area = box.w * box.h

        best, closed = None, edges
        for k in self.close_sizes:
            kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kern)
            obj = self._enclosed(closed)
            obj[:by0] = 0
            obj[by1:] = 0
            obj[:, :bx0] = 0
            obj[:, bx1:] = 0
            frac = np.count_nonzero(obj) / box_area
            if self.min_fill <= frac <= self.max_fill:
                best = obj
                break
        if best is None:
            if self.fallback != "hull":
                return out  # honest failure: no closed boundary found
            best = self._edge_hull(closed, (bx0, by0, bx1, by1))
            if not self.min_fill <= np.count_nonzero(best) / box_area <= self.max_fill:
                return out

        if self.open_size > 1:
            kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.open_size, self.open_size))
            best = cv2.morphologyEx(best, cv2.MORPH_OPEN, kern)
        center = ((bx0 + bx1) // 2, (by0 + by1) // 2)
        best = largest_component(best, near=center)
        out[crop_box.y0:crop_box.y1, crop_box.x0:crop_box.x1] = best
        return out

    @staticmethod
    def _edge_hull(closed: np.ndarray, inner_box) -> np.ndarray:
        """Convex hull of the edge pixels inside the box (ignoring a thin ring at the box border)."""
        x0, y0, x1, y1 = inner_box
        px, py = max(1, round(0.03 * (x1 - x0))), max(1, round(0.03 * (y1 - y0)))
        sel = np.zeros_like(closed)
        sel[y0 + py:y1 - py, x0 + px:x1 - px] = closed[y0 + py:y1 - py, x0 + px:x1 - px]
        pts = cv2.findNonZero(sel)
        out = np.zeros_like(closed)
        if pts is not None and len(pts) >= 3:
            cv2.fillConvexPoly(out, cv2.convexHull(pts), 255)
        return out

    @staticmethod
    def _enclosed(closed_edges: np.ndarray) -> np.ndarray:
        """Pixels (edges included) NOT connected to the crop border through non-edge pixels."""
        free = (closed_edges == 0).astype(np.uint8)
        _, labels = cv2.connectedComponents(free, connectivity=4)
        border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
        background = np.isin(labels, border[border > 0])
        return np.where(background, 0, 255).astype(np.uint8)
