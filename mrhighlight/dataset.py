"""On-disk layout for one captured scene.

data/<scene>/
    scene.json          {"name", "condition": "simple" | "cluttered", "source": ...}
    frames/000010.png   extracted frames
    boxes.json          stand-in detector output (hand-drawn): {frame: [{id,label,box}]}
    gt/000010__<id>.png hand-labeled binary masks (255 = object)
    runs/<method>/000010__<id>.png   predicted masks
    runs/<method>/overlays/...       visual overlays
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .geometry import BBox


@dataclass
class Annotation:
    frame: str
    id: str
    label: str
    box: BBox

    @property
    def key(self) -> str:
        return f"{Path(self.frame).stem}__{self.id}"


class Scene:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.frames_dir = self.root / "frames"
        self.gt_dir = self.root / "gt"
        self.boxes_path = self.root / "boxes.json"
        self.meta_path = self.root / "scene.json"

    # --- metadata -------------------------------------------------------
    def init(self, name: str | None = None, condition: str = "simple", source: str = "") -> None:
        for d in (self.frames_dir, self.gt_dir):
            d.mkdir(parents=True, exist_ok=True)
        meta = {"name": name or self.root.name, "condition": condition, "source": source}
        self.meta_path.write_text(json.dumps(meta, indent=2))

    @property
    def meta(self) -> dict:
        if self.meta_path.exists():
            return json.loads(self.meta_path.read_text())
        return {"name": self.root.name, "condition": "unknown"}

    # --- frames ---------------------------------------------------------
    def frame_names(self) -> list[str]:
        return sorted(p.name for p in self.frames_dir.glob("*.png"))

    def load_frame(self, name: str) -> np.ndarray:
        img = cv2.imread(str(self.frames_dir / name))
        if img is None:
            raise FileNotFoundError(self.frames_dir / name)
        return img

    # --- boxes ----------------------------------------------------------
    def load_annotations(self) -> list[Annotation]:
        if not self.boxes_path.exists():
            return []
        data = json.loads(self.boxes_path.read_text())
        return [
            Annotation(f, o["id"], o.get("label", o["id"]), BBox.from_list(o["box"]))
            for f, objs in data.get("frames", {}).items()
            for o in objs
        ]

    def save_annotations(self, anns: list[Annotation]) -> None:
        frames: dict[str, list] = {}
        for a in anns:
            frames.setdefault(a.frame, []).append({"id": a.id, "label": a.label, "box": a.box.to_list()})
        self.boxes_path.write_text(json.dumps({"frames": frames}, indent=2))

    # --- masks ----------------------------------------------------------
    def gt_path(self, ann: Annotation) -> Path:
        return self.gt_dir / f"{ann.key}.png"

    def load_gt(self, ann: Annotation) -> np.ndarray | None:
        m = cv2.imread(str(self.gt_path(ann)), cv2.IMREAD_GRAYSCALE)
        return None if m is None else (m > 127).astype(np.uint8) * 255

    def save_gt(self, ann: Annotation, mask: np.ndarray) -> None:
        self.gt_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self.gt_path(ann)), mask)

    def run_dir(self, method: str) -> Path:
        d = self.root / "runs" / method
        (d / "overlays").mkdir(parents=True, exist_ok=True)
        return d
