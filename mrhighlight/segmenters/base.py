from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..geometry import BBox


class Segmenter(ABC):
    """Box-prompted segmenter: (BGR image, box) -> full-frame binary mask.

    Contract (kept simple so it ports cleanly to C#/OpenCVForUnity or to a Python
    sidecar service called from Unity):
      * input image is BGR uint8 (H, W, 3); box is in pixel coordinates
      * output is uint8 (H, W) with 255 = object, 0 = background, and is
        contained within `box`
      * an empty mask is a legitimate failure answer; never fake a result
    """

    name: str = "base"

    @abstractmethod
    def segment(self, image: np.ndarray, box: BBox) -> np.ndarray: ...
