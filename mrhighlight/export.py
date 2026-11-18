"""Engine-neutral interchange format ("highlight packet") for a future Unity client.

One JSON document per frame. Everything is expressed in *normalized image
coordinates* (x, y in [0, 1], origin top-left, y down), so it is independent of
the camera resolution. Unity must flip y (Unity's texture/UV origin is
bottom-left) when mapping to a RawImage / quad -- do that on the client.

{
  "version": 1,
  "frame": {"name": "000042.png", "index": 42, "timestamp": 1.4,
            "width": 1280, "height": 960},
  "camera": {},                      # reserved: intrinsics + pose for the 3D step
  "objects": [
    {"id": "bottle1", "label": "bottle", "method": "grabcut",
     "box": [x0, y0, x1, y1],        # normalized
     "contours": [[[x, y], ...]],    # normalized, outer contours, simplified
     "area_frac": 0.031, "runtime_ms": 12.4, "ok": true}
  ]
}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .geometry import BBox, mask_to_contours

SCHEMA_VERSION = 1


def object_packet(obj_id: str, label: str, method: str, box: BBox, mask: np.ndarray,
                  runtime_ms: float, simplify: float = 0.004) -> dict:
    h, w = mask.shape[:2]
    norm = np.array([w, h], np.float64)
    contours = [(c / norm).round(5).tolist() for c in mask_to_contours(mask, epsilon_frac=simplify)]
    return {
        "id": obj_id, "label": label, "method": method,
        "box": [round(box.x0 / w, 5), round(box.y0 / h, 5), round(box.x1 / w, 5), round(box.y1 / h, 5)],
        "contours": contours,
        "area_frac": round(float(np.count_nonzero(mask)) / (w * h), 6),
        "runtime_ms": round(runtime_ms, 2),
        "ok": bool(contours),
    }


def frame_packet(name: str, index: int, timestamp: float, width: int, height: int,
                 objects: list[dict], camera: dict | None = None) -> dict:
    return {"version": SCHEMA_VERSION,
            "frame": {"name": name, "index": index, "timestamp": timestamp, "width": width, "height": height},
            "camera": camera or {}, "objects": objects}


def write_packet(packet: dict, path: Path) -> None:
    path.write_text(json.dumps(packet, separators=(",", ":")))
