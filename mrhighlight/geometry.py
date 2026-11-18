"""Box and mask/contour helpers.

All public coordinates leaving this package (see export.py) are *normalized*
to [0, 1] with the origin at the top-left of the image, so they do not depend on
the capture resolution. A Unity client can map them onto any camera image.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class BBox:
    """Axis-aligned box in pixel coordinates, (x0, y0) inclusive, (x1, y1) exclusive."""

    x0: int
    y0: int
    x1: int
    y1: int

    @classmethod
    def from_xywh(cls, x, y, w, h) -> "BBox":
        return cls(int(x), int(y), int(x + w), int(y + h))

    @classmethod
    def from_list(cls, v) -> "BBox":
        return cls(*[int(round(t)) for t in v])

    def to_list(self) -> list[int]:
        return [self.x0, self.y0, self.x1, self.y1]

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0

    def clip(self, width: int, height: int) -> "BBox":
        return BBox(max(0, self.x0), max(0, self.y0), min(width, self.x1), min(height, self.y1))

    def pad(self, frac: float, width: int, height: int) -> "BBox":
        """Grow by `frac` of each side's length (clipped to the image)."""
        px, py = int(round(self.w * frac)), int(round(self.h * frac))
        return BBox(self.x0 - px, self.y0 - py, self.x1 + px, self.y1 + py).clip(width, height)

    def mask(self, width: int, height: int) -> np.ndarray:
        m = np.zeros((height, width), np.uint8)
        b = self.clip(width, height)
        m[b.y0:b.y1, b.x0:b.x1] = 255
        return m


def mask_to_contours(mask: np.ndarray, epsilon_frac: float = 0.0, min_area: int = 16):
    """Outer contours of a binary mask as a list of (N, 2) int arrays (x, y).

    epsilon_frac > 0 simplifies each contour with Douglas-Peucker, epsilon being
    that fraction of the contour perimeter (useful to keep MR payloads small).
    """
    found, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in found:
        if cv2.contourArea(c) < min_area:
            continue
        if epsilon_frac > 0:
            c = cv2.approxPolyDP(c, epsilon_frac * cv2.arcLength(c, True), True)
        out.append(c.reshape(-1, 2))
    return out


def polygon_to_mask(points, width: int, height: int) -> np.ndarray:
    m = np.zeros((height, width), np.uint8)
    if len(points) >= 3:
        cv2.fillPoly(m, [np.asarray(points, np.int32).reshape(-1, 1, 2)], 255)
    return m


def largest_component(mask: np.ndarray, near: tuple[int, int] | None = None) -> np.ndarray:
    """Keep one connected component: the one containing `near`, else the largest."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask)
    pick = 0
    if near is not None and labels[near[1], near[0]] > 0:
        pick = int(labels[near[1], near[0]])
    else:
        pick = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == pick, 255, 0).astype(np.uint8)
