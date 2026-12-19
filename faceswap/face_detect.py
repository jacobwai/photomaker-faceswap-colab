"""SCRFD detection (InsightFace/ONNX). Always CPU: onnxruntime has no Colab TPU provider."""
from __future__ import annotations

import hashlib
import logging
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from insightface.app import FaceAnalysis
from PIL import Image

from config import BUFFALO_L, Asset, FaceSwapError

log = logging.getLogger("faceswap")
MIN_EST_AGE = 20      # margin above 18; the age estimate is noisy and is not verification
MIN_FACE_PX = 64


def fetch_asset(asset: Asset, dest: Path) -> Path:
    """Download once and verify SHA-256."""
    dest = Path(dest)
    if not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        log.info("Downloading %s", asset.url)
        urllib.request.urlretrieve(asset.url, part)
        part.rename(dest)
    digest = hashlib.sha256()
    with open(dest, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != asset.sha256:
        dest.unlink()
        raise FaceSwapError(f"Checksum mismatch for {dest.name}; deleted it, run again")
    return dest


class FaceDetector:
    def __init__(self, model_dir: Path):
        pack = Path(model_dir) / "models" / "buffalo_l"
        if not (pack / "det_10g.onnx").is_file():
            archive = fetch_asset(BUFFALO_L, Path(model_dir) / "buffalo_l.zip")
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(pack)
        self.app = FaceAnalysis(name="buffalo_l", root=str(model_dir),
                                allowed_modules=["detection", "recognition", "genderage"],
                                providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=-1, det_size=(640, 640))

    def detect(self, image: Image.Image) -> list:
        bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
        faces = self.app.get(bgr)
        if not faces:  # very tight close-ups need a border before SCRFD sees them
            pad = max(image.size) // 2
            faces = self.app.get(np.pad(bgr, ((pad, pad), (pad, pad), (0, 0))))
            for f in faces:
                f.bbox -= pad
                f.kps -= pad
        return [f for f in faces if f.det_score >= 0.5]

    def single_face(self, image: Image.Image, label: str):
        faces = self.detect(image)
        if len(faces) != 1:
            raise FaceSwapError(f"{label}: need exactly 1 face, found {len(faces)}")
        face = faces[0]
        x1, y1, x2, y2 = face.bbox
        if min(x2 - x1, y2 - y1) < MIN_FACE_PX:
            raise FaceSwapError(f"{label}: face is smaller than {MIN_FACE_PX}px")
        if face.age < MIN_EST_AGE:
            raise FaceSwapError(
                f"{label}: estimated age {face.age} is under {MIN_EST_AGE}; refusing")
        return face
