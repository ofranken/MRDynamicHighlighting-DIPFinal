import json
from pathlib import Path

from .base import Segmenter
from .canny import CannyMorphSegmenter
from .chanvese import ChanVeseSegmenter
from .grabcut import GrabCutSegmenter
from .watershed import WatershedSegmenter

TUNED_PATH = Path(__file__).parent / "tuned_canny.json"


def _sam2():
    from .sam2 import SAM2Segmenter
    return SAM2Segmenter()


def _canny_tuned():
    """Canny with parameters from `mrhighlight tune` (kept separate so the untuned baseline stays reproducible)."""
    if not TUNED_PATH.exists():
        raise FileNotFoundError("run `python -m mrhighlight tune <scenes...>` first to create tuned_canny.json")
    seg = CannyMorphSegmenter(**json.loads(TUNED_PATH.read_text()))
    seg.name = "canny_tuned"
    return seg


REGISTRY = {
    "canny": CannyMorphSegmenter,
    "canny_tuned": _canny_tuned,
    "grabcut": GrabCutSegmenter,
    "watershed": WatershedSegmenter,
    "chanvese": ChanVeseSegmenter,
    "sam2": _sam2,
}


def make(name: str) -> Segmenter:
    if name not in REGISTRY:
        raise KeyError(f"unknown method {name!r}; choose from {sorted(REGISTRY)}")
    return REGISTRY[name]()


__all__ = ["Segmenter", "CannyMorphSegmenter", "GrabCutSegmenter", "REGISTRY", "make"]
