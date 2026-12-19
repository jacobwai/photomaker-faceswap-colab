"""ArcFace identity from reference photos (CPU)."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from config import FaceSwapError
from drive_io import list_images, load_image
from face_detect import FaceDetector

log = logging.getLogger("faceswap")
SAME_PERSON_MIN = 0.25   # cosine floor between any two references


@dataclass
class Identity:
    normed_embedding: np.ndarray
    crops: list[Image.Image]     # square face crops for IP-Adapter
    sources: list[str]           # references selected for the adapter
    all_sources: list[str] = None  # every accepted reference


def checked_embedding(face) -> np.ndarray:
    x = np.asarray(face.normed_embedding, dtype=np.float32)
    if x.shape != (512,) or not np.isfinite(x).all():
        raise FaceSwapError("Invalid buffalo_l recognition embedding.")
    norm = float(np.linalg.norm(x))
    if not np.isfinite(norm) or norm <= 1e-8:
        raise FaceSwapError("Degenerate recognition embedding.")
    return x / norm


def square_crop(image: Image.Image, bbox, scale: float = 1.6, size: int = 512) -> Image.Image:
    x1, y1, x2, y2 = (float(v) for v in bbox)
    side = min(max(x2 - x1, y2 - y1) * scale, min(image.size))
    left = min(max((x1 + x2 - side) / 2, 0), image.width - side)
    top = min(max((y1 + y2 - side) / 2, 0), image.height - side)
    box = (round(left), round(top), round(left + side), round(top + side))
    return image.crop(box).resize((size, size), Image.LANCZOS)


def similarity(face, identity: Identity) -> float:
    return float(np.dot(checked_embedding(face), identity.normed_embedding))


def build_identity(detector: FaceDetector, reference_dir: Path, max_refs: int) -> Identity:
    found = []
    for path in list_images(reference_dir):
        try:
            image = load_image(path)
            face = detector.single_face(image, path.name)
        except FaceSwapError as exc:
            log.warning("Skipping reference: %s", exc)
            continue
        found.append((face, square_crop(image, face.bbox), path.name))
    if not found:
        raise FaceSwapError(f"No usable reference (exactly one adult face) in {reference_dir}")
    embeddings = np.stack([checked_embedding(f) for f, _, _ in found])
    if (embeddings @ embeddings.T).min() < SAME_PERSON_MIN:
        raise FaceSwapError("References look like different people; keep one identity per folder")
    mean = embeddings.mean(axis=0)
    norm = float(np.linalg.norm(mean))
    if not np.isfinite(norm) or norm <= 1e-8:
        raise FaceSwapError("Reference centroid is degenerate.")
    mean /= norm
    best = np.argsort(-(embeddings @ mean), kind="stable")[:max_refs]
    return Identity(mean.astype(np.float32),
                    [found[i][1] for i in best], [found[i][2] for i in best],
                    [name for _, _, name in found])
