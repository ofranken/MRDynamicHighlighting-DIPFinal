from __future__ import annotations

import cv2
import numpy as np

from ..geometry import BBox
from .base import Segmenter


class SAM2Segmenter(Segmenter):
    """Optional learned baseline (box-prompted SAM 2). UNTESTED scaffold.

    Needs `pip install torch sam2` and a checkpoint (downloaded from the
    Hugging Face hub by `from_pretrained`). Not required for the classical MVP.
    """

    name = "sam2"

    def __init__(self, model_id: str = "facebook/sam2-hiera-small"):
        try:
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as e:  # pragma: no cover
            raise ImportError("SAM 2 not installed: pip install torch sam2") from e
        self.predictor = SAM2ImagePredictor.from_pretrained(model_id)

    def segment(self, image: np.ndarray, box: BBox) -> np.ndarray:  # pragma: no cover
        self.predictor.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        masks, _, _ = self.predictor.predict(box=np.array(box.to_list(), np.float32), multimask_output=False)
        return (masks[0] > 0).astype(np.uint8) * 255
