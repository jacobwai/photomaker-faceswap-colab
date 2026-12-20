"""ONNX / InsightFace swap engine wrapper with single-point source presence gate."""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import Config, FaceSwapError, VALID_BACKENDS, VALID_ENGINES, ensure_inswapper
from .face_detect import DetectedFace


def _gate_engine_supported(engine: str) -> None:
    if engine not in VALID_ENGINES:
        raise FaceSwapError(f"Unsupported swap engine: {engine!r}")


def _gate_backend_supported(backend: str) -> None:
    if backend not in VALID_BACKENDS:
        raise FaceSwapError(f"Unsupported swap backend: {backend!r}")


def _gate_source_face_present(source_face: DetectedFace | None) -> None:
    if source_face is None:
        raise FaceSwapError("Swap engine requires a valid source_face.")


class SwapEngine:
    """Lazy-initialized swapper wrapper preserving video frame fallback behavior."""

    def __init__(self, config: Config) -> None:
        self.config = config
        _gate_engine_supported(config.engine)  # GATE: engine_supported
        _gate_backend_supported(config.backend)  # GATE: backend_supported
        self._swapper: Any = None
        self._weights_path = ensure_inswapper(config)

    def _get_swapper(self) -> Any:
        if self._swapper is None:
            import insightface  # type: ignore[import-not-found]

            self._swapper = insightface.model_zoo.get_model(
                str(self._weights_path),
                providers=list(self.config.providers),
            )
        return self._swapper

    def swap(
        self,
        frame_bgr: np.ndarray,
        target_face: DetectedFace,
        source_face: DetectedFace | None,
    ) -> np.ndarray:
        _gate_source_face_present(source_face)  # GATE: source_face_present
        swapper = self._get_swapper()
        src_raw = source_face.raw if source_face is not None else None
        dst_raw = target_face.raw
        if src_raw is None or dst_raw is None:
            return frame_bgr.copy()
        out = swapper.get(frame_bgr, dst_raw, src_raw, paste_back=True)
        return out if out is not None else frame_bgr.copy()