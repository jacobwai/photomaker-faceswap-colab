"""Package exports for faceswap.

Optional/legacy submodules referenced by older callers (such as ``face_embed``,
``blend``, and ``device``) are not required for video fast-path imports.
"""

from __future__ import annotations

from . import config, face_detect, labelling, swap_engine, video
from .config import (
    Asset,
    BUFFALO_L,
    BUFFALO_L_NAME,
    Config,
    DEFAULT_NEGATIVE,
    DEFAULT_PROMPT,
    FaceSwapError,
    INSWAPPER,
    INSWAPPER_NAME,
    MIN_EST_AGE,
    MIN_FACE_PX,
    ensure_inswapper,
    fetch_asset,
    load_config,
    sha256_file,
)
from .face_detect import DetectedFace, FaceDetector, detect_faces, ensure_models, get_app
from .labelling import label_frame
from .video import VideoResult, swap_video

__all__ = [
    "Asset",
    "BUFFALO_L",
    "BUFFALO_L_NAME",
    "Config",
    "DEFAULT_NEGATIVE",
    "DEFAULT_PROMPT",
    "DetectedFace",
    "FaceDetector",
    "FaceSwapError",
    "INSWAPPER",
    "INSWAPPER_NAME",
    "MIN_EST_AGE",
    "MIN_FACE_PX",
    "VideoResult",
    "config",
    "detect_faces",
    "ensure_inswapper",
    "ensure_models",
    "face_detect",
    "fetch_asset",
    "get_app",
    "label_frame",
    "labelling",
    "load_config",
    "sha256_file",
    "swap_engine",
    "swap_video",
    "video",
]