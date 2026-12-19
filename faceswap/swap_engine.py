"""inswapper_128 face-swap engine (CPU ONNX Runtime via InsightFace)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import Config, ensure_inswapper
from .face_detect import DetectedFace


class SwapEngine:
    """Wraps insightface.model_zoo.inswapper.INSwapper with integrity check."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self._swapper = None

    def _load(self):
        if self._swapper is None:
            from insightface.model_zoo import get_model

            path: Path = ensure_inswapper(self.config)
            self._swapper = get_model(str(path), providers=list(self.config.providers))
        return self._swapper

    def swap(
        self,
        frame_bgr: np.ndarray,
        target_face: DetectedFace,
        source_face: DetectedFace,
    ) -> np.ndarray:
        swapper = self._load()
        result = swapper.get(frame_bgr, target_face.raw, source_face.raw, paste_back=True)
        return np.asarray(result, dtype=np.uint8)