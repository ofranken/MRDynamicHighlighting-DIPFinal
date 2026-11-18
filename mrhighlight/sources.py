"""Frame sources.

Everything downstream consumes `Frame` objects, so the origin of the pixels is
irrelevant: a phone video, a folder of PNGs, or (later) frames streamed from a
Quest 3 / Unity client all look the same. To plug in the headset, implement
`FrameSource` (e.g. a socket receiver that decodes JPEGs from Unity) and, if
available, fill `Frame.camera` with intrinsics + pose.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Protocol

import cv2
import numpy as np

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass
class Frame:
    image: np.ndarray            # BGR uint8, (H, W, 3)
    index: int                   # frame number within the source
    timestamp: float = 0.0       # seconds
    name: str = ""               # stable key, e.g. "000042.png"
    camera: dict = field(default_factory=dict)  # optional: intrinsics, pose (unused for 2D MVP)


class FrameSource(Protocol):
    def __iter__(self) -> Iterator[Frame]: ...


class VideoSource:
    """Frames from a video file or webcam index, optionally subsampled."""

    def __init__(self, path: str | int, every: int = 1, max_frames: int | None = None):
        self.path, self.every, self.max_frames = path, max(1, every), max_frames

    def __iter__(self) -> Iterator[Frame]:
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise IOError(f"cannot open video source: {self.path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        i = kept = 0
        try:
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                if i % self.every == 0:
                    yield Frame(img, i, i / fps, f"{i:06d}.png")
                    kept += 1
                    if self.max_frames and kept >= self.max_frames:
                        break
                i += 1
        finally:
            cap.release()


class ImageFolderSource:
    def __init__(self, folder: str | Path):
        self.files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTS)

    def __iter__(self) -> Iterator[Frame]:
        for i, p in enumerate(self.files):
            img = cv2.imread(str(p))
            if img is not None:
                yield Frame(img, i, float(i), p.name)


def resize_max_side(img: np.ndarray, max_side: int | None) -> np.ndarray:
    if not max_side:
        return img
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    return img if s >= 1 else cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
