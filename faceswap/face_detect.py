"""Face detection, embedding, age estimation, and tracking helpers."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .config import (
    Config,
    FaceSwapError,
    MIN_EST_AGE,
    MIN_FACE_PX,
    _resolve_buffalo_asset,
    extract_zip_verified,
    fetch_asset,
    load_config,
    resolve_model_layout,
    verify_sha256,
)


@dataclass
class DetectedFace:
    bbox: tuple[float, float, float, float]
    kps: np.ndarray
    embedding: np.ndarray
    normed_embedding: np.ndarray
    age: int
    gender: int
    det_score: float
    raw: Any

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0)


class _FaceShim:
    def __init__(
        self,
        bbox: np.ndarray,
        kps: np.ndarray,
        embedding: np.ndarray,
        normed_embedding: np.ndarray,
        age: int,
        gender: int,
        det_score: float,
    ) -> None:
        self.bbox = bbox
        self.kps = kps
        self.embedding = embedding
        self.normed_embedding = normed_embedding
        self.age = age
        self.gender = gender
        self.det_score = det_score


_APPS: dict[tuple[str, str, tuple[str, ...], int, tuple[int, int]], Any] = {}


def _cache_key(
    app_root: Path,
    config: Config,
    allowed_modules: tuple[str, ...] | None,
    det_size: tuple[int, int],
) -> tuple[str, str, tuple[str, ...], int, tuple[int, int]]:
    mods = allowed_modules if allowed_modules is not None else ("__ALL__",)
    return (
        str(app_root.resolve()),
        config.model_name,
        mods,
        config.ctx_id,
        det_size,
    )


def get_app(
    config: Config | None = None,
    allowed_modules: Sequence[str] | None = None,
    det_size: tuple[int, int] | None = None,
) -> Any:
    cfg = config or load_config()
    mods = tuple(allowed_modules) if allowed_modules is not None else None
    size = det_size or cfg.det_size
    layout = resolve_model_layout(cfg.effective_model_root(), model_name=cfg.model_name)
    key = _cache_key(layout.app_root, cfg, mods, size)
    app = _APPS.get(key)
    if app is None:
        from insightface.app import FaceAnalysis

        layout.app_root.mkdir(parents=True, exist_ok=True)
        kwargs: dict[str, Any] = {
            "name": cfg.model_name,
            "root": str(layout.app_root),
            "providers": list(cfg.providers),
        }
        if mods is not None:
            kwargs["allowed_modules"] = list(mods)
        app = FaceAnalysis(**kwargs)
        app.prepare(ctx_id=cfg.ctx_id, det_size=size)
        _APPS[key] = app
    return app


def _to_detected(face: Any) -> DetectedFace:
    bbox = tuple(float(v) for v in face.bbox)
    emb = getattr(face, "embedding", None)
    norm_emb = getattr(face, "normed_embedding", None)
    emb_arr = (
        np.asarray(emb, dtype=np.float32)
        if emb is not None
        else np.zeros((512,), dtype=np.float32)
    )
    if norm_emb is not None:
        norm_arr = np.asarray(norm_emb, dtype=np.float32)
    else:
        norm = float(np.linalg.norm(emb_arr))
        norm_arr = emb_arr / norm if norm > 0 else emb_arr
    age_val = getattr(face, "age", None)
    gender_val = getattr(face, "gender", None)
    return DetectedFace(
        bbox=bbox,  # type: ignore[arg-type]
        kps=np.asarray(face.kps, dtype=np.float32),
        embedding=emb_arr,
        normed_embedding=norm_arr,
        age=int(age_val) if age_val is not None else -1,
        gender=int(gender_val) if gender_val is not None else -1,
        det_score=float(getattr(face, "det_score", 0.0)),
        raw=face,
    )


def detect_faces(
    image_bgr: np.ndarray,
    config: Config | None = None,
    allowed_modules: Sequence[str] | None = None,
    det_size: tuple[int, int] | None = None,
) -> list[DetectedFace]:
    if image_bgr is None or image_bgr.size == 0:
        return []
    app = get_app(config=config, allowed_modules=allowed_modules, det_size=det_size)
    faces = app.get(image_bgr)
    detected = [_to_detected(f) for f in faces]
    detected.sort(key=lambda f: f.area, reverse=True)
    return detected


def estimate_age(
    image_bgr: np.ndarray,
    face: DetectedFace,
    config: Config | None = None,
) -> int:
    if face.age >= 0:
        return face.age
    cfg = config or load_config()
    app = get_app(config=cfg, allowed_modules=None, det_size=cfg.det_size)
    genderage = app.models.get("genderage")
    if genderage is None:
        return face.age
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = face.bbox
    pad_x = (x2 - x1) * 0.25
    pad_y = (y2 - y1) * 0.25
    cx1 = max(0, int(x1 - pad_x))
    cy1 = max(0, int(y1 - pad_y))
    cx2 = min(w, int(x2 + pad_x))
    cy2 = min(h, int(y2 + pad_y))
    if cx2 <= cx1 or cy2 <= cy1:
        return face.age
    crop = image_bgr[cy1:cy2, cx1:cx2]
    shim = _FaceShim(
        bbox=np.array([0.0, 0.0, float(cx2 - cx1), float(cy2 - cy1)], dtype=np.float32),
        kps=face.kps - np.array([cx1, cy1], dtype=np.float32),
        embedding=face.embedding,
        normed_embedding=face.normed_embedding,
        age=-1,
        gender=-1,
        det_score=face.det_score,
    )
    genderage.get(crop, shim)
    face.age = int(getattr(shim, "age", -1))
    face.gender = int(getattr(shim, "gender", -1))
    return face.age


def propagate_face(
    prev_face: DetectedFace,
    dx: float,
    dy: float,
    frame_shape: tuple[int, int],
) -> DetectedFace:
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = prev_face.bbox
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    nx1 = max(0.0, min(float(w) - bw, x1 + dx))
    ny1 = max(0.0, min(float(h) - bh, y1 + dy))
    nx2 = min(float(w), nx1 + bw)
    ny2 = min(float(h), ny1 + bh)
    shift_x = nx1 - x1
    shift_y = ny1 - y1
    new_kps = prev_face.kps + np.array([shift_x, shift_y], dtype=np.float32)
    new_kps[:, 0] = np.clip(new_kps[:, 0], 0.0, max(0.0, float(w) - 1.0))
    new_kps[:, 1] = np.clip(new_kps[:, 1], 0.0, max(0.0, float(h) - 1.0))
    bbox_arr = np.array([nx1, ny1, nx2, ny2], dtype=np.float32)
    shim = _FaceShim(
        bbox=bbox_arr,
        kps=new_kps,
        embedding=prev_face.embedding,
        normed_embedding=prev_face.normed_embedding,
        age=prev_face.age,
        gender=prev_face.gender,
        det_score=prev_face.det_score,
    )
    return DetectedFace(
        bbox=(nx1, ny1, nx2, ny2),
        kps=new_kps,
        embedding=prev_face.embedding,
        normed_embedding=prev_face.normed_embedding,
        age=prev_face.age,
        gender=prev_face.gender,
        det_score=prev_face.det_score,
        raw=shim,
    )


class FaceDetector:
    """Still-image compatibility wrapper enforcing 640+genderage, size, and age gates."""

    def __init__(self, model_dir: Path | None = None, config: Config | None = None) -> None:
        self.config = config or load_config()
        if model_dir is not None:
            self.config.model_dir = model_dir

    def detect(self, image: Any) -> list[DetectedFace]:
        if hasattr(image, "convert"):
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        else:
            bgr = np.asarray(image, dtype=np.uint8)
        faces = detect_faces(bgr, config=self.config, allowed_modules=None, det_size=(640, 640))
        return [f for f in faces if f.width >= MIN_FACE_PX and f.height >= MIN_FACE_PX]

    def single_face(self, image: Any, label: str = "image") -> DetectedFace:
        faces = self.detect(image)
        if len(faces) != 1:
            raise FaceSwapError(f"{label}: expected 1 face, found {len(faces)}")
        face = faces[0]
        min_age = max(MIN_EST_AGE, self.config.min_age)
        if face.age < min_age:
            raise FaceSwapError(f"{label}: estimated age {face.age} below {min_age}")
        return face


def models_present(config: Config | None = None) -> bool:
    cfg = config or load_config()
    layout = resolve_model_layout(cfg.effective_model_root(), model_name=cfg.model_name)
    return layout.model_dir is not None


def ensure_models(config: Config | None = None) -> Path:
    """Verify/fetch buffalo_l without re-downloading when det_10g.onnx already exists."""
    cfg = config or load_config()
    root = cfg.effective_model_root()
    asset = _resolve_buffalo_asset()
    layout = resolve_model_layout(root, model_name=cfg.model_name, archive_name=asset.effective_name())

    if layout.model_dir is not None:
        if layout.archive_path is not None and not verify_sha256(layout.archive_path, asset.sha256):
            warnings.warn(
                f"Extracted {cfg.model_name} found at {layout.model_dir}, but co-located archive "
                f"{layout.archive_path} failed SHA-256 provenance check.",
                RuntimeWarning,
                stacklevel=2,
            )
        get_app(config=cfg, allowed_modules=None, det_size=cfg.det_size)
        return layout.model_dir

    archive_dest = layout.archive_path or (
        layout.requested_root / "models" / asset.effective_name()
        if layout.requested_root.name == "models"
        else layout.requested_root / asset.effective_dest_rel()
    )
    verified_archive = fetch_asset(
        asset,
        archive_dest,
        allow_download=cfg.allow_asset_download,
    )
    extract_target = (
        layout.requested_root / cfg.model_name
        if layout.requested_root.name == "models"
        else layout.requested_root / "models" / cfg.model_name
    )
    extract_zip_verified(verified_archive, extract_target)

    refreshed = resolve_model_layout(root, model_name=cfg.model_name, archive_name=asset.effective_name())
    if refreshed.model_dir is None:
        raise FaceSwapError(
            f"Missing required detector det_10g.onnx under {root} for {cfg.model_name}"
        )
    get_app(config=cfg, allowed_modules=None, det_size=cfg.det_size)
    return refreshed.model_dir