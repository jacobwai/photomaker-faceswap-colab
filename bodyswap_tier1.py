#!/usr/bin/env python3
"""
bodyswap_tier1.py — Standalone Tier 1 CPU clothed non-intimate still-image body-part swap.

No imports from bodyswap.py. No torch/diffusers/PhotoMaker imported at module load.
All heavy optional backends (SCHP, MobileSAM/onnxruntime, pillow-heif) are lazy-loaded.

NOTE: This file was written without execution verification in the generating environment.
Status: UNTESTED (cannot execute Python in this environment).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

VERSION = "1.8.0"

HARD_REFUSE_SUBSTRINGS: Tuple[str, ...] = (
    "groin",
    "genital",
    "chest",
    "breast",
    "belly",
    "abdomen",
    "buttocks",
    "nude",
    "underwear",
    "lingerie",
)

ALIAS_TO_CANONICAL: Dict[str, str] = {
    "torso": "torso",
    "torso_clothing": "torso",
    "clothing": "torso",
    "left_arm": "left_arm",
    "right_arm": "right_arm",
    "arms": "arms",
    "left_hand": "left_hand",
    "right_hand": "right_hand",
    "hands": "hands",
    "left_leg": "left_leg",
    "right_leg": "right_leg",
    "legs": "legs",
    "hair": "hair",
}

REGION_SPECS: Dict[str, Dict[str, Any]] = {
    "torso": {"folder": "torso", "labels": ["Upper-clothes", "Dress", "Coat"], "order": 1, "paired": False},
    "left_arm": {"folder": "arms", "labels": ["Left-arm"], "order": 2, "paired": False},
    "right_arm": {"folder": "arms", "labels": ["Right-arm"], "order": 2, "paired": False},
    "arms": {"folder": "arms", "labels": ["Left-arm", "Right-arm"], "order": 2, "paired": True},
    "left_hand": {"folder": "hands", "labels": [], "order": 3, "paired": False},
    "right_hand": {"folder": "hands", "labels": [], "order": 3, "paired": False},
    "hands": {"folder": "hands", "labels": [], "order": 3, "paired": True},
    "left_leg": {"folder": "legs", "labels": ["Left-leg"], "order": 0, "paired": False},
    "right_leg": {"folder": "legs", "labels": ["Right-leg"], "order": 0, "paired": False},
    "legs": {"folder": "legs", "labels": ["Left-leg", "Pants", "Right-leg"], "order": 0, "paired": True},
    "hair": {"folder": "hair", "labels": ["Hair"], "order": 4, "paired": False},
}

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
HEIC_EXTENSIONS = {".heic", ".heif"}

GRABCUT_MAX_SIDE = 512
GRABCUT_ITERATIONS = 5
GRABCUT_TORSO_ITERATIONS = 8
LAB_COLOR_STRENGTH_CAP = 0.35
FEATHER_SIGMA_CAP = 8.0
DEFAULT_FEATHER_SIGMA = 4.0

DEFAULT_VISIBILITY_THRESHOLD = 0.5
DEFAULT_POSE_DIST_THRESHOLD = 0.45
DEFAULT_MIN_COVERAGE = 0.002
DEFAULT_TORSO_MIN_COVERAGE = 0.01
DEFAULT_TORSO_SEED_MIN_COVERAGE = 0.06
DEFAULT_TORSO_SEED_MAX_COVERAGE = 0.12
DEFAULT_TORSO_SEED_MAX_SCALE = 1.60
DEFAULT_MAX_COVERAGE = 0.75
DEFAULT_MIN_MASK_PURITY = 0.80
DEFAULT_MIN_WARPED_IOU = 0.25
DEFAULT_MAX_GAP_PCT = 0.18
DEFAULT_MAX_DISTORTION = 1.35
SEAM_RING_PX = 7
PURITY_SEED_DILATE_PX = 45
GRABCUT_CLIP_DILATE_PX = 45
MIN_SEED_RETENTION_RATIO = 0.50

MP_NOSE = 0
MP_LEFT_EAR = 7
MP_RIGHT_EAR = 8
MP_LEFT_SHOULDER = 11
MP_RIGHT_SHOULDER = 12
MP_LEFT_ELBOW = 13
MP_RIGHT_ELBOW = 14
MP_LEFT_WRIST = 15
MP_RIGHT_WRIST = 16
MP_LEFT_PINKY = 17
MP_RIGHT_PINKY = 18
MP_LEFT_INDEX = 19
MP_RIGHT_INDEX = 20
MP_LEFT_THUMB = 21
MP_RIGHT_THUMB = 22
MP_LEFT_HIP = 23
MP_RIGHT_HIP = 24
MP_LEFT_KNEE = 25
MP_RIGHT_KNEE = 26
MP_LEFT_ANKLE = 27
MP_RIGHT_ANKLE = 28

REQUIRED_JOINTS: Dict[str, List[int]] = {
    "torso": [MP_LEFT_SHOULDER, MP_RIGHT_SHOULDER, MP_LEFT_HIP, MP_RIGHT_HIP],
    "left_arm": [MP_LEFT_SHOULDER, MP_LEFT_ELBOW, MP_LEFT_WRIST],
    "right_arm": [MP_RIGHT_SHOULDER, MP_RIGHT_ELBOW, MP_RIGHT_WRIST],
    "arms": [MP_LEFT_SHOULDER, MP_LEFT_ELBOW, MP_LEFT_WRIST, MP_RIGHT_SHOULDER, MP_RIGHT_ELBOW, MP_RIGHT_WRIST],
    "left_hand": [MP_LEFT_WRIST, MP_LEFT_INDEX, MP_LEFT_PINKY, MP_LEFT_THUMB],
    "right_hand": [MP_RIGHT_WRIST, MP_RIGHT_INDEX, MP_RIGHT_PINKY, MP_RIGHT_THUMB],
    "hands": [MP_LEFT_WRIST, MP_RIGHT_WRIST],
    "left_leg": [MP_LEFT_HIP, MP_LEFT_KNEE, MP_LEFT_ANKLE],
    "right_leg": [MP_RIGHT_HIP, MP_RIGHT_KNEE, MP_RIGHT_ANKLE],
    "legs": [MP_LEFT_HIP, MP_LEFT_KNEE, MP_LEFT_ANKLE, MP_RIGHT_HIP, MP_RIGHT_KNEE, MP_RIGHT_ANKLE],
    "hair": [MP_NOSE, MP_LEFT_EAR, MP_RIGHT_EAR],
}

SCHP_LABELS: Dict[str, int] = {
    "Background": 0,
    "Hat": 1,
    "Hair": 2,
    "Glove": 3,
    "Sunglasses": 4,
    "Upper-clothes": 5,
    "Dress": 6,
    "Coat": 7,
    "Socks": 8,
    "Pants": 9,
    "Jumpsuits": 10,
    "Scarf": 11,
    "Skirt": 12,
    "Face": 13,
    "Left-arm": 14,
    "Right-arm": 15,
    "Left-leg": 16,
    "Right-leg": 17,
    "Left-shoe": 18,
    "Right-shoe": 19,
}


def _import_numpy() -> Any:
    return importlib.import_module("numpy")


@dataclass
class Tier1Config:
    target: Path
    reference_root: Path
    output: Path
    regions: List[str] = dataclasses.field(default_factory=lambda: ["torso"])
    report: Optional[Path] = None
    debug_dir: Optional[Path] = None
    mask_only: bool = False
    blend: str = "alpha"
    allow_pose_mismatch: bool = False
    force_remask: bool = False
    consent: bool = False
    source_override: Optional[Path] = None


def setup_check() -> List[str]:
    problems: List[str] = []
    for mod_name, pip_pkg, label in (
        ("numpy", "numpy", "numpy"),
        ("cv2", "opencv-python-headless", "opencv-python-headless"),
        ("mediapipe", 'mediapipe==0.10.21 "numpy<2"', "mediapipe"),
    ):
        try:
            mod = importlib.import_module(mod_name)
            if mod_name == "mediapipe":
                solutions = getattr(mod, "solutions", None)
                pose_mod = getattr(solutions, "pose", None) if solutions is not None else None
                if pose_mod is None:
                    problems.append(
                        "REQUIRED missing: mediapipe.solutions.pose (mediapipe>=1 lacks solutions API) — "
                        'install with: pip install mediapipe==0.10.21 "numpy<2"'
                    )
        except ImportError:
            problems.append(f"REQUIRED missing: {label} — install with: pip install {pip_pkg}")

    for mod_name, pip_pkg, desc in (
        ("onnxruntime", "onnxruntime", "MobileSAM/SCHP ONNX mask backends"),
        ("pillow_heif", "pillow-heif", ".heic/.heif decoding"),
    ):
        try:
            importlib.import_module(mod_name)
        except ImportError:
            problems.append(f"OPTIONAL missing: {mod_name} ({desc}) — install with: pip install {pip_pkg}")

    schp_weights = os.environ.get("BODYSWAP_SCHP_WEIGHTS", "")
    schp_adapter = os.environ.get("BODYSWAP_SCHP_ADAPTER", "")
    if not schp_adapter and (not schp_weights or not Path(schp_weights).is_file()):
        problems.append(
            "OPTIONAL missing: SCHP adapter/weights (set BODYSWAP_SCHP_ADAPTER=module:func or "
            "BODYSWAP_SCHP_WEIGHTS=/path/to/schp.onnx; no auto-download performed)"
        )
    return problems


def _has_required_dep_failures(problems: Sequence[str]) -> bool:
    return any(p.startswith("REQUIRED missing:") for p in problems)


def check_hard_refuse(text: str) -> Tuple[bool, Optional[str]]:
    low = text.lower()
    for term in HARD_REFUSE_SUBSTRINGS:
        if term in low:
            return True, term
    return False, None


def resolve_region_spec(region_name: str) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    key = region_name.strip().lower()
    canonical = ALIAS_TO_CANONICAL.get(key)
    if canonical is None:
        return None, None
    return canonical, REGION_SPECS[canonical]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_image_bgr(path: Path) -> Tuple[Optional[Any], Optional[str]]:
    import cv2

    if not path.is_file():
        return None, f"file_not_found: {path}"
    ext = path.suffix.lower()
    if ext in HEIC_EXTENSIONS:
        try:
            np = _import_numpy()
            pillow_heif = importlib.import_module("pillow_heif")
            pil_img = importlib.import_module("PIL.Image")
            pillow_heif.register_heif_opener()
            with pil_img.open(path) as im:
                rgb = np.array(im.convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), None
        except ImportError:
            return None, f"heic_unsupported: install pillow-heif to decode {path.name}"
        except Exception as exc:
            return None, f"heic_decode_error: {path.name}: {exc}"

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None, f"cv2_decode_failed: {path}"
    return img, None


def atomic_write_image(path: Path, arr: Any) -> bool:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() if path.suffix else ".png"
    if ext not in SUPPORTED_EXTENSIONS:
        ext = ".png"
    fd, tmp_name = tempfile.mkstemp(prefix=path.stem + "_", suffix=ext, dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        params: List[int] = []
        if ext in (".jpg", ".jpeg"):
            params = [int(cv2.IMWRITE_JPEG_QUALITY), 92]
        elif ext == ".webp":
            params = [int(cv2.IMWRITE_WEBP_QUALITY), 92]
        ok, buf = cv2.imencode(ext, arr, params)
        if not ok:
            tmp_path.unlink(missing_ok=True)
            return False
        tmp_path.write_bytes(buf.tobytes())
        os.replace(str(tmp_path), str(path))
        rb = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        return rb is not None and rb.shape[:2] == arr.shape[:2]
    except Exception:
        tmp_path.unlink(missing_ok=True)
        return False


def atomic_write_png(path: Path, arr: Any) -> bool:
    return atomic_write_image(path, arr)


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.stem + "_", suffix=".json", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=False)
        os.replace(str(tmp_path), str(path))
        with path.open("r", encoding="utf-8") as f:
            _ = json.load(f)
        return True
    except Exception:
        tmp_path.unlink(missing_ok=True)
        return False


def extract_pose_landmarks(img_bgr: Any) -> Optional[Any]:
    import cv2
    import mediapipe as mp

    np = _import_numpy()
    h, w = img_bgr.shape[:2]
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    with mp.solutions.pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.4,
    ) as pose:
        res = pose.process(rgb)
    if not res.pose_landmarks:
        return None
    pts = np.zeros((33, 4), dtype=np.float32)
    for i, lm in enumerate(res.pose_landmarks.landmark):
        pts[i, 0] = lm.x * w
        pts[i, 1] = lm.y * h
        pts[i, 2] = lm.z
        pts[i, 3] = lm.visibility
    return pts


def check_required_landmarks(
    landmarks: Optional[Any],
    canonical_region: str,
    vis_threshold: float = DEFAULT_VISIBILITY_THRESHOLD,
) -> Tuple[bool, List[int]]:
    if landmarks is None:
        return False, list(REQUIRED_JOINTS.get(canonical_region, []))
    req = REQUIRED_JOINTS.get(canonical_region, [])
    missing = [idx for idx in req if float(landmarks[idx, 3]) < vis_threshold]
    return len(missing) == 0, missing


def pose_distance_for_region(lm_target: Any, lm_ref: Any, canonical_region: str) -> float:
    np = _import_numpy()

    def _dist(a: Any, b: Any) -> float:
        return float(np.linalg.norm(a[:2] - b[:2]))

    def _vec_angle(a: Any, b: Any, c: Any) -> float:
        ba = a[:2] - b[:2]
        bc = c[:2] - b[:2]
        n1 = float(np.linalg.norm(ba))
        n2 = float(np.linalg.norm(bc))
        if n1 < 1e-6 or n2 < 1e-6:
            return 0.0
        return math.acos(float(np.clip(np.dot(ba, bc) / (n1 * n2), -1.0, 1.0)))

    diffs: List[float] = []
    if canonical_region == "torso":
        tw_t = max(_dist(lm_target[MP_LEFT_SHOULDER], lm_target[MP_RIGHT_SHOULDER]), 1.0)
        th_t = max(_dist(0.5 * (lm_target[MP_LEFT_SHOULDER] + lm_target[MP_RIGHT_SHOULDER]), 0.5 * (lm_target[MP_LEFT_HIP] + lm_target[MP_RIGHT_HIP])), 1.0)
        tw_r = max(_dist(lm_ref[MP_LEFT_SHOULDER], lm_ref[MP_RIGHT_SHOULDER]), 1.0)
        th_r = max(_dist(0.5 * (lm_ref[MP_LEFT_SHOULDER] + lm_ref[MP_RIGHT_SHOULDER]), 0.5 * (lm_ref[MP_LEFT_HIP] + lm_ref[MP_RIGHT_HIP])), 1.0)
        diffs.append(abs((tw_t / th_t) - (tw_r / th_r)))
    elif canonical_region in ("left_arm", "right_arm", "arms"):
        sides = []
        if canonical_region in ("left_arm", "arms"):
            sides.append((MP_LEFT_SHOULDER, MP_LEFT_ELBOW, MP_LEFT_WRIST))
        if canonical_region in ("right_arm", "arms"):
            sides.append((MP_RIGHT_SHOULDER, MP_RIGHT_ELBOW, MP_RIGHT_WRIST))
        for s, e, w in sides:
            diffs.append(abs(_vec_angle(lm_target[s], lm_target[e], lm_target[w]) - _vec_angle(lm_ref[s], lm_ref[e], lm_ref[w])) / math.pi)
    elif canonical_region in ("left_leg", "right_leg", "legs"):
        sides = []
        if canonical_region in ("left_leg", "legs"):
            sides.append((MP_LEFT_HIP, MP_LEFT_KNEE, MP_LEFT_ANKLE))
        if canonical_region in ("right_leg", "legs"):
            sides.append((MP_RIGHT_HIP, MP_RIGHT_KNEE, MP_RIGHT_ANKLE))
        for h, k, a in sides:
            diffs.append(abs(_vec_angle(lm_target[h], lm_target[k], lm_target[a]) - _vec_angle(lm_ref[h], lm_ref[k], lm_ref[a])) / math.pi)
    elif canonical_region in ("left_hand", "right_hand", "hands"):
        pairs = []
        if canonical_region in ("left_hand", "hands"):
            pairs.append((MP_LEFT_WRIST, MP_LEFT_INDEX))
        if canonical_region in ("right_hand", "hands"):
            pairs.append((MP_RIGHT_WRIST, MP_RIGHT_INDEX))
        for w, idx in pairs:
            at = math.atan2(lm_target[idx, 1] - lm_target[w, 1], lm_target[idx, 0] - lm_target[w, 0])
            ar = math.atan2(lm_ref[idx, 1] - lm_ref[w, 1], lm_ref[idx, 0] - lm_ref[w, 0])
            diffs.append(abs(math.atan2(math.sin(at - ar), math.cos(at - ar))) / math.pi)
    elif canonical_region == "hair":
        rt = math.atan2(lm_target[MP_RIGHT_EAR, 1] - lm_target[MP_LEFT_EAR, 1], lm_target[MP_RIGHT_EAR, 0] - lm_target[MP_LEFT_EAR, 0])
        rr = math.atan2(lm_ref[MP_RIGHT_EAR, 1] - lm_ref[MP_LEFT_EAR, 1], lm_ref[MP_RIGHT_EAR, 0] - lm_ref[MP_LEFT_EAR, 0])
        diffs.append(abs(math.atan2(math.sin(rt - rr), math.cos(rt - rr))) / math.pi)
    return float(np.mean(diffs)) if diffs else 1.0


def keep_largest_components(mask_u8: Any, top_k: int = 1) -> Any:
    import cv2

    np = _import_numpy()
    bin_m = (mask_u8 > 127).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
    if num_labels <= 1:
        return (bin_m * 255).astype(np.uint8)
    areas = sorted(((int(stats[i, cv2.CC_STAT_AREA]), i) for i in range(1, num_labels)), reverse=True)
    keep_ids = [lbl for _, lbl in areas[: max(1, top_k)]]
    return np.isin(labels, keep_ids).astype(np.uint8) * 255


def clean_mask(mask_u8: Any, paired_region: bool = False) -> Any:
    import cv2

    np = _import_numpy()
    m = (mask_u8 > 127).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = keep_largest_components(m, top_k=2 if paired_region else 1)

    padded = np.pad(m, ((1, 1), (1, 1)), mode="constant", constant_values=0)
    flood = padded.copy()
    ff_mask = np.zeros((flood.shape[0] + 2, flood.shape[1] + 2), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(m, holes)


def compute_mask_bbox(mask_u8: Any) -> List[int]:
    np = _import_numpy()
    ys, xs = np.where(mask_u8 > 127)
    if len(xs) == 0:
        return [0, 0, 0, 0]
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def _torso_anatomical_bounds(landmarks: Any, h: int, w: int) -> Tuple[int, int, int, int]:
    """Compute torso landmark bounds: neck = shoulder_y - 0.18*torso_h, hem = hip_y + 0.25*torso_h, lateral = span + 25%."""
    np = _import_numpy()

    def pt(idx: int) -> Any:
        return np.array([np.clip(landmarks[idx, 0], 0, w - 1), np.clip(landmarks[idx, 1], 0, h - 1)], dtype=np.float32)

    ls, rs = pt(MP_LEFT_SHOULDER), pt(MP_RIGHT_SHOULDER)
    lh, rh = pt(MP_LEFT_HIP), pt(MP_RIGHT_HIP)
    shoulder_w = max(float(np.linalg.norm(ls - rs)), 16.0)
    torso_h = max(float(np.linalg.norm(0.5 * (ls + rs) - 0.5 * (lh + rh))), 16.0)
    sh_y = float(min(ls[1], rs[1], 0.5 * (ls[1] + rs[1])))
    hip_y = float(max(lh[1], rh[1], 0.5 * (lh[1] + rh[1])))

    y0 = int(np.clip(round(sh_y - 0.18 * torso_h), 0, h - 1))
    y1 = int(np.clip(round(hip_y + 0.25 * torso_h), 0, h - 1))

    left_x = float(min(ls[0], rs[0], lh[0], rh[0]))
    right_x = float(max(ls[0], rs[0], lh[0], rh[0]))
    span_x = max(right_x - left_x, shoulder_w)
    pad_x = 0.125 * span_x  # +25% total width (12.5% each side)
    x0 = int(np.clip(round(left_x - pad_x), 0, w - 1))
    x1 = int(np.clip(round(right_x + pad_x), 0, w - 1))
    return x0, y0, x1, y1


def _trim_torso_mask(mask_u8: Any, landmarks: Any) -> Any:
    """Trim mask rows beyond neck/hem landmarks and columns beyond shoulder/hip span + 25%."""
    h, w = mask_u8.shape[:2]
    x0, y0, x1, y1 = _torso_anatomical_bounds(landmarks, h, w)
    out = mask_u8.copy()
    if y0 > 0:
        out[:y0, :] = 0
    if y1 + 1 < h:
        out[y1 + 1 :, :] = 0
    if x0 > 0:
        out[:, :x0] = 0
    if x1 + 1 < w:
        out[:, x1 + 1 :] = 0
    return out


def _capsule_quad(p0: Any, p1: Any, r0: float, r1: float, h: int, w: int) -> Any:
    np = _import_numpy()
    v = p1 - p0
    ln = max(float(np.linalg.norm(v)), 1e-3)
    n = np.array([-v[1], v[0]], dtype=np.float32) / ln
    pts = np.array([p0 + n * r0, p1 + n * r1, p1 - n * r1, p0 - n * r0], dtype=np.float32)
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    return pts.astype(np.int32)


def _region_seed_polygons(
    landmarks: Any,
    canonical_region: str,
    h: int,
    w: int,
    scale_factor: float = 1.0,
) -> List[Any]:
    """Body-proportioned seed polygons. Torso targets 0.06-0.12 coverage without overshooting."""
    np = _import_numpy()

    def pt(idx: int) -> Any:
        return np.array([np.clip(landmarks[idx, 0], 0, w - 1), np.clip(landmarks[idx, 1], 0, h - 1)], dtype=np.float32)

    ls, rs = pt(MP_LEFT_SHOULDER), pt(MP_RIGHT_SHOULDER)
    lh, rh = pt(MP_LEFT_HIP), pt(MP_RIGHT_HIP)
    shoulder_w = max(float(np.linalg.norm(ls - rs)), 16.0)
    torso_h = max(float(np.linalg.norm(0.5 * (ls + rs) - 0.5 * (lh + rh))), 16.0)

    if canonical_region == "torso":
        # 1.25x shoulder width total (0.625x each side)
        half_span = shoulder_w * 0.625 * scale_factor
        sh_mid = 0.5 * (ls + rs)
        hip_mid = 0.5 * (lh + rh)
        neck_y = min(ls[1], rs[1], sh_mid[1]) - torso_h * 0.18 * scale_factor
        hem_y = max(lh[1], rh[1], hip_mid[1]) + torso_h * 0.25 * scale_factor
        left_x = min(ls[0], rs[0], lh[0], rh[0])
        right_x = max(ls[0], rs[0], lh[0], rh[0])
        cx = 0.5 * (left_x + right_x)
        half_w = max(0.5 * (right_x - left_x), half_span)
        quad = np.array([
            [cx - half_w, neck_y],
            [cx + half_w, neck_y],
            [cx + half_w, hem_y],
            [cx - half_w, hem_y],
        ], dtype=np.float32)
        quad[:, 0] = np.clip(quad[:, 0], 0, w - 1)
        quad[:, 1] = np.clip(quad[:, 1], 0, h - 1)
        return [quad.astype(np.int32)]

    def arm_polys(s_i: int, e_i: int, w_i: int) -> List[Any]:
        sp, ep, wp = pt(s_i), pt(e_i), pt(w_i)
        r_u = max(shoulder_w * 0.26, 16.0)
        r_e = max(shoulder_w * 0.20, 13.0)
        r_w = max(shoulder_w * 0.16, 10.0)
        return [_capsule_quad(sp, ep, r_u, r_e, h, w), _capsule_quad(ep, wp, r_e, r_w, h, w)]

    if canonical_region == "left_arm":
        return arm_polys(MP_LEFT_SHOULDER, MP_LEFT_ELBOW, MP_LEFT_WRIST)
    if canonical_region == "right_arm":
        return arm_polys(MP_RIGHT_SHOULDER, MP_RIGHT_ELBOW, MP_RIGHT_WRIST)
    if canonical_region == "arms":
        return arm_polys(MP_LEFT_SHOULDER, MP_LEFT_ELBOW, MP_LEFT_WRIST) + arm_polys(MP_RIGHT_SHOULDER, MP_RIGHT_ELBOW, MP_RIGHT_WRIST)

    def leg_polys(h_i: int, k_i: int, a_i: int) -> List[Any]:
        hp, kp, ap = pt(h_i), pt(k_i), pt(a_i)
        r_h = max(shoulder_w * 0.30, 20.0)
        r_k = max(shoulder_w * 0.22, 15.0)
        r_a = max(shoulder_w * 0.16, 11.0)
        return [_capsule_quad(hp, kp, r_h, r_k, h, w), _capsule_quad(kp, ap, r_k, r_a, h, w)]

    if canonical_region == "left_leg":
        return leg_polys(MP_LEFT_HIP, MP_LEFT_KNEE, MP_LEFT_ANKLE)
    if canonical_region == "right_leg":
        return leg_polys(MP_RIGHT_HIP, MP_RIGHT_KNEE, MP_RIGHT_ANKLE)
    if canonical_region == "legs":
        return leg_polys(MP_LEFT_HIP, MP_LEFT_KNEE, MP_LEFT_ANKLE) + leg_polys(MP_RIGHT_HIP, MP_RIGHT_KNEE, MP_RIGHT_ANKLE)

    def hand_poly(w_i: int, t_i: int, i_i: int, p_i: int) -> Any:
        pts = np.array([pt(w_i), pt(t_i), pt(i_i), pt(p_i)], dtype=np.float32)
        ctr = pts.mean(axis=0)
        rad = max(shoulder_w * 0.12, 14.0)
        exp = [p + ((p - ctr) / max(float(np.linalg.norm(p - ctr)), 1e-3)) * rad for p in pts]
        q = np.array(exp, dtype=np.float32)
        q[:, 0] = np.clip(q[:, 0], 0, w - 1)
        q[:, 1] = np.clip(q[:, 1], 0, h - 1)
        return q.astype(np.int32)

    if canonical_region == "left_hand":
        return [hand_poly(MP_LEFT_WRIST, MP_LEFT_THUMB, MP_LEFT_INDEX, MP_LEFT_PINKY)]
    if canonical_region == "right_hand":
        return [hand_poly(MP_RIGHT_WRIST, MP_RIGHT_THUMB, MP_RIGHT_INDEX, MP_RIGHT_PINKY)]
    if canonical_region == "hands":
        return [
            hand_poly(MP_LEFT_WRIST, MP_LEFT_THUMB, MP_LEFT_INDEX, MP_LEFT_PINKY),
            hand_poly(MP_RIGHT_WRIST, MP_RIGHT_THUMB, MP_RIGHT_INDEX, MP_RIGHT_PINKY),
        ]

    le, re, nose = pt(MP_LEFT_EAR), pt(MP_RIGHT_EAR), pt(MP_NOSE)
    ear_mid = 0.5 * (le + re)
    ear_span = max(float(np.linalg.norm(le - re)), shoulder_w * 0.55)
    min_ear_x = float(min(le[0], re[0]))
    max_ear_x = float(max(le[0], re[0]))
    top_y = float(min(nose[1], ear_mid[1]) - max(ear_span * 1.80, torso_h * 0.60))
    bot_y = float(max(le[1], re[1], nose[1]) + ear_span * 0.65)
    box = np.array([
        [min_ear_x - ear_span * 0.55, top_y],
        [max_ear_x + ear_span * 0.55, top_y],
        [max_ear_x + ear_span * 0.55, bot_y],
        [min_ear_x - ear_span * 0.55, bot_y],
    ], dtype=np.float32)
    box[:, 0] = np.clip(box[:, 0], 0, w - 1)
    box[:, 1] = np.clip(box[:, 1], 0, h - 1)
    return [box.astype(np.int32)]


def _build_validated_seed(
    landmarks: Any,
    canonical_region: str,
    h: int,
    w: int,
) -> Tuple[Any, float, int, bool]:
    """Build seed mask; torso aims for 0.06-0.12 coverage with capped expansion."""
    import cv2

    np = _import_numpy()
    scale_factor = 1.0
    steps = 0
    expanded = False

    def _rasterize(sf: float) -> Tuple[Any, float]:
        polys = _region_seed_polygons(landmarks, canonical_region, h, w, scale_factor=sf)
        m = np.zeros((h, w), dtype=np.uint8)
        valid = [p for p in polys if len(p) >= 3]
        if valid:
            cv2.fillPoly(m, valid, 255)
        else:
            m[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 255
        if canonical_region == "torso":
            m = _trim_torso_mask(m, landmarks)
        cov = float(np.count_nonzero(m > 0)) / float(max(m.size, 1))
        return m, cov

    seed, seed_cov = _rasterize(scale_factor)
    if canonical_region == "torso":
        while seed_cov < DEFAULT_TORSO_SEED_MIN_COVERAGE and scale_factor < DEFAULT_TORSO_SEED_MAX_SCALE:
            steps += 1
            expanded = True
            scale_factor = min(DEFAULT_TORSO_SEED_MAX_SCALE, scale_factor * 1.15)
            seed, seed_cov = _rasterize(scale_factor)
            if seed_cov >= DEFAULT_TORSO_SEED_MAX_COVERAGE or scale_factor >= DEFAULT_TORSO_SEED_MAX_SCALE:
                break

    return seed, seed_cov, steps, expanded


def _draw_torso_central_strip_core(seed_mask: Any, landmarks: Any, sh: int, sw: int) -> Any:
    """Central vertical strip 30% seed width between shoulder and hip midpoints."""
    np = _import_numpy()
    ys, xs = np.where(seed_mask > 0)
    if len(xs) == 0:
        return np.zeros((sh, sw), dtype=np.uint8)
    x_min, x_max = int(xs.min()), int(xs.max())
    span_w = max(x_max - x_min, 1)
    strip_half = max(2, int(round(0.15 * span_w)))
    cx = int(round(0.5 * (float(landmarks[MP_LEFT_SHOULDER, 0]) + float(landmarks[MP_RIGHT_SHOULDER, 0]))))
    cx = int(np.clip(cx, x_min + strip_half, max(x_min + strip_half, x_max - strip_half)))

    sh_y = int(np.clip(round(0.5 * (float(landmarks[MP_LEFT_SHOULDER, 1]) + float(landmarks[MP_RIGHT_SHOULDER, 1]))), 0, sh - 1))
    hip_y = int(np.clip(round(0.5 * (float(landmarks[MP_LEFT_HIP, 1]) + float(landmarks[MP_RIGHT_HIP, 1]))), 0, sh - 1))
    y0, y1 = min(sh_y, hip_y), max(sh_y, hip_y)
    if y1 <= y0:
        y0, y1 = int(ys.min()), int(ys.max())

    core = np.zeros((sh, sw), dtype=np.uint8)
    core[y0 : y1 + 1, max(0, cx - strip_half) : min(sw, cx + strip_half + 1)] = 255
    return np.where(seed_mask > 0, core, 0).astype(np.uint8)


def _draw_joint_sure_fg_cores(seed_mask: Any, landmarks: Any, canonical_region: str, sh: int, sw: int) -> Any:
    """Small joint-centred GC_FGD cores for non-torso regions (v1.6 behavior)."""
    import cv2

    np = _import_numpy()
    cores = np.zeros((sh, sw), dtype=np.uint8)
    rad = max(3, int(round(min(sh, sw) * 0.02)))

    def _pt(idx: int) -> Tuple[int, int]:
        return (int(np.clip(round(landmarks[idx, 0]), 0, sw - 1)), int(np.clip(round(landmarks[idx, 1]), 0, sh - 1)))

    if canonical_region == "hair":
        le, re, nose = np.array(_pt(MP_LEFT_EAR), dtype=np.float32), np.array(_pt(MP_RIGHT_EAR), dtype=np.float32), np.array(_pt(MP_NOSE), dtype=np.float32)
        ear_span = max(float(np.linalg.norm(le - re)), 16.0)
        crown_x = int(np.clip(round(0.5 * (le[0] + re[0])), 0, sw - 1))
        crown_y = int(np.clip(round(min(nose[1], 0.5 * (le[1] + re[1])) - ear_span * 0.65), 0, sh - 1))
        cv2.circle(cores, (crown_x, crown_y), rad * 2, 255, -1)
    else:
        for idx in REQUIRED_JOINTS.get(canonical_region, []):
            cv2.circle(cores, _pt(idx), rad, 255, -1)

    return cv2.bitwise_and(cores, seed_mask)


def _seed_color_cluster_fallback(small_bgr: Any, seed_small: Any) -> Any:
    """Fallback mask: seed intersected with dominant colour cluster inside seed."""
    import cv2

    np = _import_numpy()
    ys, xs = np.where(seed_small > 0)
    if len(xs) < 16:
        return seed_small
    lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    samples = lab[ys, xs, :2]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    k = min(3, len(samples))
    _, labels, _ = cv2.kmeans(samples, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.ravel(), minlength=k)
    dominant = int(np.argmax(counts))
    cluster_mask = np.zeros(seed_small.shape, dtype=np.uint8)
    cluster_mask[ys[labels.ravel() == dominant], xs[labels.ravel() == dominant]] = 255
    inter = cv2.bitwise_and(seed_small, cluster_mask)
    return inter if int(np.count_nonzero(inter > 0)) > 0 else seed_small


def compute_mask_purity(mask_u8: Any, landmarks: Any, canonical_region: str) -> float:
    import cv2

    np = _import_numpy()
    fg = mask_u8 > 127
    fg_count = int(np.count_nonzero(fg))
    if fg_count == 0:
        return 0.0
    h, w = mask_u8.shape[:2]
    polys = _region_seed_polygons(landmarks, canonical_region, h, w)
    seed = np.zeros((h, w), dtype=np.uint8)
    valid_polys = [p for p in polys if len(p) >= 3]
    if valid_polys:
        cv2.fillPoly(seed, valid_polys, 255)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (PURITY_SEED_DILATE_PX, PURITY_SEED_DILATE_PX))
    dilated_seed = cv2.dilate(seed, k) > 127
    return float(np.count_nonzero(np.logical_and(fg, dilated_seed))) / float(fg_count)


def _normalize_adapter_mask(raw: Any, np: Any) -> Any:
    arr = np.asarray(raw)
    if arr.dtype == np.bool_:
        return arr.astype(np.uint8) * 255
    if arr.max() <= 1:
        return (arr > 0).astype(np.uint8) * 255
    return (arr > 127).astype(np.uint8) * 255


def _try_schp_mask(img_bgr: Any, labels: List[str], backend_warnings: List[str]) -> Optional[Any]:
    np = _import_numpy()
    adapter_spec = os.environ.get("BODYSWAP_SCHP_ADAPTER", "").strip()
    if adapter_spec and ":" in adapter_spec:
        mod_name, fn_name = adapter_spec.split(":", 1)
        try:
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, fn_name)
            mask = fn(img_bgr, labels)
            if mask is None:
                backend_warnings.append("schp_adapter_returned_none")
                return None
            norm = _normalize_adapter_mask(mask, np)
            if int(np.count_nonzero(norm > 127)) == 0:
                backend_warnings.append("schp_adapter_empty_mask")
                return None
            return norm
        except Exception as exc:
            backend_warnings.append(f"schp_adapter_error:{exc}")
            return None

    weights = os.environ.get("BODYSWAP_SCHP_WEIGHTS", "").strip()
    if not weights or not Path(weights).is_file() or not labels:
        return None
    try:
        import cv2

        ort = importlib.import_module("onnxruntime")
        sess = ort.InferenceSession(weights, providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        h, w = img_bgr.shape[:2]
        ih = inp.shape[2] if len(inp.shape) == 4 and isinstance(inp.shape[2], int) else 473
        iw = inp.shape[3] if len(inp.shape) == 4 and isinstance(inp.shape[3], int) else 473
        rgb = cv2.cvtColor(cv2.resize(img_bgr, (iw, ih)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        chw = np.transpose(rgb, (2, 0, 1))[None, ...]
        out = sess.run(None, {inp.name: chw})[0]
        seg = np.argmax(out[0], axis=0).astype(np.uint8)
        seg = cv2.resize(seg, (w, h), interpolation=cv2.INTER_NEAREST)
        allowed_ids = [SCHP_LABELS[lbl] for lbl in labels if lbl in SCHP_LABELS]
        if not allowed_ids:
            backend_warnings.append("schp_no_allowed_label_ids")
            return None
        mask = np.isin(seg, allowed_ids).astype(np.uint8) * 255
        if int(np.count_nonzero(mask > 127)) == 0:
            backend_warnings.append("schp_empty_mask")
            return None
        return mask
    except Exception as exc:
        backend_warnings.append(f"schp_onnx_error:{exc}")
        return None


def _try_mobilesam_mask(img_bgr: Any, landmarks: Any, canonical_region: str, backend_warnings: List[str]) -> Optional[Any]:
    np = _import_numpy()
    enc_path = os.environ.get("BODYSWAP_MOBILESAM_ENCODER", "").strip()
    dec_path = os.environ.get("BODYSWAP_MOBILESAM_DECODER", "").strip()
    if not enc_path or not dec_path or not Path(enc_path).is_file() or not Path(dec_path).is_file():
        return None
    try:
        import cv2

        ort = importlib.import_module("onnxruntime")
        enc_sess = ort.InferenceSession(enc_path, providers=["CPUExecutionProvider"])
        dec_sess = ort.InferenceSession(dec_path, providers=["CPUExecutionProvider"])
        h, w = img_bgr.shape[:2]
        scale = 1024.0 / float(max(h, w))
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((1024, 1024, 3), dtype=np.uint8)
        canvas[:nh, :nw] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32)
        mean = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(1, 3, 1, 1)
        std = np.array([58.395, 57.12, 57.375], dtype=np.float32).reshape(1, 3, 1, 1)
        enc_in = (np.transpose(rgb, (2, 0, 1))[None, ...] - mean) / std
        img_emb = enc_sess.run(None, {enc_sess.get_inputs()[0].name: enc_in})[0]

        joint_idxs = REQUIRED_JOINTS.get(canonical_region, [MP_NOSE])
        coords = [[float(landmarks[i, 0]) * scale, float(landmarks[i, 1]) * scale] for i in joint_idxs]
        point_coords = np.array([coords], dtype=np.float32)
        point_labels = np.ones((1, len(coords)), dtype=np.float32)
        feed: Dict[str, Any] = {
            "image_embeddings": img_emb,
            "point_coords": point_coords,
            "point_labels": point_labels,
            "mask_input": np.zeros((1, 1, 256, 256), dtype=np.float32),
            "has_mask_input": np.zeros((1,), dtype=np.float32),
        }
        dec_inputs = {i.name for i in dec_sess.get_inputs()}
        if "orig_im_size" in dec_inputs:
            feed["orig_im_size"] = np.array([h, w], dtype=np.float32)
        if not {"image_embeddings", "point_coords", "point_labels"}.issubset(dec_inputs):
            backend_warnings.append("mobilesam_missing_required_inputs")
            return None
        masks = dec_sess.run(None, {k: v for k, v in feed.items() if k in dec_inputs})[0]
        up_1024 = cv2.resize(masks[0, 0], (1024, 1024), interpolation=cv2.INTER_LINEAR)
        up = cv2.resize(up_1024[:nh, :nw], (w, h), interpolation=cv2.INTER_LINEAR)
        out = (up > 0.0).astype(np.uint8) * 255
        if int(np.count_nonzero(out > 127)) == 0:
            backend_warnings.append("mobilesam_empty_mask")
            return None
        return out
    except Exception as exc:
        backend_warnings.append(f"mobilesam_error:{exc}")
        return None


def _grabcut_mask_downscaled(
    img_bgr: Any,
    landmarks: Any,
    canonical_region: str,
    paired_region: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """OpenCV GrabCut with torso 30% central-strip sure-FG, anatomical row/col trim, retention retries."""
    import cv2

    np = _import_numpy()
    h, w = img_bgr.shape[:2]
    scale = min(1.0, float(GRABCUT_MAX_SIDE) / float(max(h, w)))
    sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
    small = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)

    lm_s = landmarks.copy()
    lm_s[:, 0] *= scale
    lm_s[:, 1] *= scale

    seed_full, seed_coverage, seed_steps, seed_expanded = _build_validated_seed(landmarks, canonical_region, h, w)
    seed_small = cv2.resize(seed_full, (sw, sh), interpolation=cv2.INTER_NEAREST)

    if canonical_region == "torso":
        ys, xs = np.where(seed_small > 0)
        if len(xs) > 0:
            span_diag = max(float(xs.max() - xs.min()), float(ys.max() - ys.min()), 8.0)
            k_size = max(5, int(round(span_diag * 0.22)) | 1)
        else:
            k_size = 33
        k_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        outer_band = cv2.dilate(seed_small, k_outer) > 0
        core_fg = _draw_torso_central_strip_core(seed_small, lm_s, sh, sw) > 0
        iters = GRABCUT_TORSO_ITERATIONS
    else:
        k_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))
        outer_band = cv2.dilate(seed_small, k_outer) > 0
        core_fg = _draw_joint_sure_fg_cores(seed_small, lm_s, canonical_region, sh, sw) > 0
        iters = GRABCUT_ITERATIONS

    k_clip = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (GRABCUT_CLIP_DILATE_PX, GRABCUT_CLIP_DILATE_PX))
    clip_mask = cv2.dilate(seed_full, k_clip) > 0

    def _run_gc(use_sure_fg: bool) -> Any:
        gc_mask = np.full((sh, sw), cv2.GC_BGD, dtype=np.uint8)
        gc_mask[outer_band] = cv2.GC_PR_BGD
        gc_mask[seed_small > 0] = cv2.GC_PR_FGD
        if use_sure_fg and int(np.count_nonzero(core_fg)) >= 4:
            gc_mask[core_fg] = cv2.GC_FGD
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(small, gc_mask, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
        except Exception:
            pass
        bin_small = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        up = cv2.resize(bin_small, (w, h), interpolation=cv2.INTER_NEAREST)
        up = np.where(clip_mask, up, 0).astype(np.uint8)
        if canonical_region == "torso":
            up = _trim_torso_mask(up, landmarks)
        return up

    retry_count = 0
    method_used = "grabcut_torso_8iter" if canonical_region == "torso" else "grabcut_downscaled_512"
    raw = _run_gc(use_sure_fg=True)
    cleaned = clean_mask(raw, paired_region=paired_region)
    cov = float(np.count_nonzero(cleaned > 127)) / float(cleaned.size)

    if cov == 0.0 or cov < MIN_SEED_RETENTION_RATIO * seed_coverage:
        retry_count += 1
        method_used = "grabcut_pr_only_retry"
        raw_retry = _run_gc(use_sure_fg=False)
        cleaned_retry = clean_mask(raw_retry, paired_region=paired_region)
        cov_retry = float(np.count_nonzero(cleaned_retry > 127)) / float(cleaned_retry.size)
        if cov_retry > cov:
            raw = raw_retry
            cov = cov_retry

    if cov == 0.0 or (canonical_region == "torso" and cov < MIN_SEED_RETENTION_RATIO * seed_coverage):
        retry_count += 1
        method_used = "seed_color_cluster_fallback"
        cc_small = _seed_color_cluster_fallback(small, seed_small)
        raw_cc = cv2.resize(cc_small, (w, h), interpolation=cv2.INTER_NEAREST)
        if canonical_region == "torso":
            raw_cc = _trim_torso_mask(raw_cc, landmarks)
        cleaned_cc = clean_mask(raw_cc, paired_region=paired_region)
        cov_cc = float(np.count_nonzero(cleaned_cc > 127)) / float(cleaned_cc.size)
        if cov_cc >= cov:
            raw = raw_cc if cov_cc > 0.0 else seed_full

    info = {
        "method": method_used,
        "seed_coverage": round(seed_coverage, 6),
        "seed_expansion_steps": seed_steps,
        "seed_expanded": seed_expanded,
        "retry_count": retry_count,
    }
    return raw, info


def get_or_create_mask(
    img_path: Path,
    img_bgr: Any,
    landmarks: Any,
    canonical_region: str,
    debug_dir: Optional[Path],
    force_remask: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    import cv2

    np = _import_numpy()
    spec = REGION_SPECS[canonical_region]
    img_hash = sha256_file(img_path)
    ext_tag = img_path.suffix.lower().lstrip(".") or "bin"
    sha8 = img_hash[:8]
    base_name = f"{img_path.stem}_{ext_tag}_{sha8}_{canonical_region}_mask"
    mask_path = img_path.parent / f"{base_name}.png"
    meta_path = img_path.parent / f"{base_name}.json"

    if force_remask is not True and mask_path.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("sha256") == img_hash and meta.get("region") == canonical_region:
                cached = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if cached is not None and cached.shape[:2] == img_bgr.shape[:2]:
                    purity = compute_mask_purity(cached, landmarks, canonical_region)
                    meta["reused"] = True
                    meta["purity"] = round(purity, 4)
                    meta["pre_clip_purity"] = meta.get("pre_clip_purity", round(purity, 4))
                    meta["mask_bbox"] = compute_mask_bbox(cached)
                    meta["seed_coverage"] = meta.get("seed_coverage", 0.0)
                    meta["seed_expansion_steps"] = meta.get("seed_expansion_steps", 0)
                    meta["seed_expanded"] = meta.get("seed_expanded", False)
                    meta["retry_count"] = meta.get("retry_count", 0)
                    meta["mask_path"] = str(mask_path)
                    meta["sidecar_path"] = str(meta_path)
                    if debug_dir is not None:
                        atomic_write_png(debug_dir / f"{img_path.stem}_{canonical_region}_mask.png", cached)
                    return cached, meta
        except Exception:
            pass

    backend_warnings: List[str] = []
    seed_info: Dict[str, Any] = {
        "seed_coverage": 0.0,
        "seed_expansion_steps": 0,
        "seed_expanded": False,
        "retry_count": 0,
    }
    raw = _try_schp_mask(img_bgr, spec["labels"], backend_warnings)
    method = "schp"
    if raw is None:
        raw = _try_mobilesam_mask(img_bgr, landmarks, canonical_region, backend_warnings)
        method = "mobilesam_onnx"
    if raw is None:
        raw, seed_info = _grabcut_mask_downscaled(
            img_bgr, landmarks, canonical_region, paired_region=bool(spec["paired"])
        )
        method = str(seed_info.get("method", "grabcut_downscaled_512"))

    pre_clip_purity = compute_mask_purity(raw, landmarks, canonical_region)
    if canonical_region == "torso":
        raw = _trim_torso_mask(raw, landmarks)
    cleaned = clean_mask(raw, paired_region=bool(spec["paired"]))
    coverage = float(np.count_nonzero(cleaned > 127)) / float(cleaned.size)
    purity = compute_mask_purity(cleaned, landmarks, canonical_region)
    bbox = compute_mask_bbox(cleaned)

    meta = {
        "method": method,
        "region": canonical_region,
        "labels": spec["labels"],
        "sha256": img_hash,
        "coverage": round(coverage, 6),
        "seed_coverage": seed_info["seed_coverage"],
        "seed_expansion_steps": seed_info["seed_expansion_steps"],
        "seed_expanded": seed_info["seed_expanded"],
        "retry_count": seed_info["retry_count"],
        "purity": round(purity, 4),
        "pre_clip_purity": round(pre_clip_purity, 4),
        "mask_bbox": bbox,
        "version": VERSION,
        "reused": False,
        "warnings": backend_warnings,
        "mask_path": str(mask_path),
        "sidecar_path": str(meta_path),
    }
    atomic_write_png(mask_path, cleaned)
    atomic_write_json(meta_path, meta)
    if debug_dir is not None:
        atomic_write_png(debug_dir / f"{img_path.stem}_{canonical_region}_mask.png", cleaned)
    return cleaned, meta


def _tps_kernel(r: Any) -> Any:
    np = _import_numpy()
    out = np.zeros_like(r, dtype=np.float64)
    pos = r > 1e-12
    out[pos] = (r[pos] ** 2) * np.log(r[pos])
    return out


def compute_tps_coefficients(src_pts: Any, dst_pts: Any, reg: float = 1e-3) -> Any:
    np = _import_numpy()
    n = src_pts.shape[0]
    p = np.hstack([np.ones((n, 1), dtype=np.float64), dst_pts.astype(np.float64)])
    diff = dst_pts[:, None, :].astype(np.float64) - dst_pts[None, :, :].astype(np.float64)
    k = _tps_kernel(np.linalg.norm(diff, axis=2)) + np.eye(n, dtype=np.float64) * reg
    a = np.vstack([np.hstack([k, p]), np.hstack([p.T, np.zeros((3, 3), dtype=np.float64)])])
    b = np.vstack([src_pts.astype(np.float64), np.zeros((3, 2), dtype=np.float64)])
    return np.linalg.lstsq(a, b, rcond=None)[0]


def warp_tps_remap(img: Any, mask: Any, src_pts: Any, dst_pts: Any, out_hw: Tuple[int, int]) -> Tuple[Any, Any]:
    import cv2

    np = _import_numpy()
    h, w = out_hw
    coeffs = compute_tps_coefficients(src_pts, dst_pts)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    grid = np.stack([xx.ravel(), yy.ravel()], axis=1)
    diff = grid[:, None, :] - dst_pts[None, :, :].astype(np.float64)
    k = _tps_kernel(np.linalg.norm(diff, axis=2))
    p = np.hstack([np.ones((grid.shape[0], 1), dtype=np.float64), grid])
    mapped = np.hstack([k, p]) @ coeffs
    map_x = mapped[:, 0].reshape(h, w).astype(np.float32)
    map_y = mapped[:, 1].reshape(h, w).astype(np.float32)
    return (
        cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT),
        cv2.remap(mask, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT),
    )


def _bbox_corners(bbox: List[int]) -> Any:
    np = _import_numpy()
    x0, y0, x1, y1 = [float(v) for v in bbox]
    if x1 <= x0 or y1 <= y0:
        return np.zeros((0, 2), dtype=np.float32)
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)


def _compute_region_scales(
    ref_pts: Any,
    tgt_pts: Any,
    ref_bbox: List[int],
    tgt_bbox: List[int],
) -> Tuple[float, float, float]:
    """Compute per-region scale_x/scale_y from region landmark span + mask bbox, capped distortion <= 1.35."""
    np = _import_numpy()
    rx_span = max(float(ref_pts[:, 0].max() - ref_pts[:, 0].min()), 1.0)
    ry_span = max(float(ref_pts[:, 1].max() - ref_pts[:, 1].min()), 1.0)
    tx_span = max(float(tgt_pts[:, 0].max() - tgt_pts[:, 0].min()), 1.0)
    ty_span = max(float(tgt_pts[:, 1].max() - tgt_pts[:, 1].min()), 1.0)

    sx = tx_span / rx_span
    sy = ty_span / ry_span

    if ref_bbox[2] > ref_bbox[0] and tgt_bbox[2] > tgt_bbox[0]:
        sx = 0.5 * (sx + float(tgt_bbox[2] - tgt_bbox[0]) / max(float(ref_bbox[2] - ref_bbox[0]), 1.0))
    if ref_bbox[3] > ref_bbox[1] and tgt_bbox[3] > tgt_bbox[1]:
        sy = 0.5 * (sy + float(tgt_bbox[3] - tgt_bbox[1]) / max(float(ref_bbox[3] - ref_bbox[1]), 1.0))

    raw_distortion = float(max(sx / max(sy, 1e-6), sy / max(sx, 1e-6)))
    if raw_distortion > DEFAULT_MAX_DISTORTION:
        u = float(np.clip(min(sx, sy), 0.25, 4.0))
        return u, u, raw_distortion
    return float(sx), float(sy), raw_distortion


def _get_warp_points(
    lm_ref: Any,
    lm_tgt: Any,
    canonical_region: str,
    ref_bbox: List[int],
    tgt_bbox: List[int],
) -> Tuple[str, Any, Any, float, float, float]:
    np = _import_numpy()
    mapping = {
        "torso": [MP_LEFT_SHOULDER, MP_RIGHT_SHOULDER, MP_RIGHT_HIP, MP_LEFT_HIP],
        "left_arm": [MP_LEFT_SHOULDER, MP_LEFT_ELBOW, MP_LEFT_WRIST],
        "right_arm": [MP_RIGHT_SHOULDER, MP_RIGHT_ELBOW, MP_RIGHT_WRIST],
        "arms": [MP_LEFT_SHOULDER, MP_LEFT_ELBOW, MP_LEFT_WRIST, MP_RIGHT_SHOULDER, MP_RIGHT_ELBOW, MP_RIGHT_WRIST],
        "left_leg": [MP_LEFT_HIP, MP_LEFT_KNEE, MP_LEFT_ANKLE],
        "right_leg": [MP_RIGHT_HIP, MP_RIGHT_KNEE, MP_RIGHT_ANKLE],
        "legs": [MP_LEFT_HIP, MP_LEFT_KNEE, MP_LEFT_ANKLE, MP_RIGHT_HIP, MP_RIGHT_KNEE, MP_RIGHT_ANKLE],
        "left_hand": [MP_LEFT_WRIST, MP_LEFT_THUMB, MP_LEFT_INDEX, MP_LEFT_PINKY],
        "right_hand": [MP_RIGHT_WRIST, MP_RIGHT_THUMB, MP_RIGHT_INDEX, MP_RIGHT_PINKY],
        "hands": [MP_LEFT_WRIST, MP_LEFT_INDEX, MP_RIGHT_WRIST, MP_RIGHT_INDEX],
        "hair": [MP_NOSE, MP_LEFT_EAR, MP_RIGHT_EAR],
    }
    idxs = mapping.get(canonical_region, [MP_NOSE, MP_LEFT_EAR, MP_RIGHT_EAR])
    src_pts = lm_ref[idxs, :2].astype(np.float32)
    dst_pts = lm_tgt[idxs, :2].astype(np.float32)

    sx, sy, distortion = _compute_region_scales(src_pts, dst_pts, ref_bbox, tgt_bbox)

    rc = _bbox_corners(ref_bbox)
    tc = _bbox_corners(tgt_bbox)
    if len(rc) == 4 and len(tc) == 4:
        if canonical_region == "torso":
            # Align actual mask bbox neck/hem rows directly to target mask bbox rows
            src_pts = np.vstack([src_pts, rc])
            dst_pts = np.vstack([dst_pts, tc])
        else:
            rc_ctr = rc.mean(axis=0)
            tc_ctr = tc.mean(axis=0)
            tc_scaled = tc_ctr + (rc - rc_ctr) * np.array([sx, sy], dtype=np.float32)
            src_pts = np.vstack([src_pts, rc])
            dst_pts = np.vstack([dst_pts, tc_scaled])

    return "tps", src_pts, dst_pts, sx, sy, distortion


def warp_region(
    ref_img: Any,
    ref_mask: Any,
    lm_ref: Any,
    lm_tgt: Any,
    canonical_region: str,
    out_hw: Tuple[int, int],
    ref_bbox: List[int],
    tgt_bbox: List[int],
) -> Tuple[Any, Any, str, int, Dict[str, float]]:
    warp_type, src_pts, dst_pts, sx, sy, distortion = _get_warp_points(
        lm_ref, lm_tgt, canonical_region, ref_bbox, tgt_bbox
    )
    wi, wm = warp_tps_remap(ref_img, ref_mask, src_pts, dst_pts, out_hw)
    metrics = {"scale_x": round(sx, 4), "scale_y": round(sy, 4), "distortion": round(distortion, 4)}
    return wi, wm, warp_type, len(src_pts), metrics


def lab_color_match(src_bgr: Any, tgt_bgr: Any, mask_u8: Any, strength: float = 0.25) -> Tuple[Any, float]:
    import cv2

    np = _import_numpy()
    eff = float(np.clip(strength, 0.0, LAB_COLOR_STRENGTH_CAP))
    if eff <= 1e-6 or int(np.count_nonzero(mask_u8 > 127)) < 16:
        return src_bgr, eff
    m = mask_u8 > 127
    s_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    t_lab = cv2.cvtColor(tgt_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    for c in range(3):
        sm, ss = float(s_lab[:, :, c][m].mean()), float(s_lab[:, :, c][m].std() + 1e-5)
        tm, ts = float(t_lab[:, :, c][m].mean()), float(t_lab[:, :, c][m].std() + 1e-5)
        matched = (s_lab[:, :, c] - sm) * (ts / ss) + tm
        s_lab[:, :, c] = np.where(m, s_lab[:, :, c] * (1.0 - eff) + matched * eff, s_lab[:, :, c])
    return cv2.cvtColor(np.clip(s_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR), eff


def compute_clipped_alpha(warped_mask: Any, target_mask: Any, sigma: float = DEFAULT_FEATHER_SIGMA) -> Any:
    import cv2

    np = _import_numpy()
    s = float(np.clip(sigma, 0.5, FEATHER_SIGMA_CAP))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    dilated_tgt = (cv2.dilate((target_mask > 127).astype(np.uint8) * 255, k) > 127).astype(np.float32)
    alpha = cv2.GaussianBlur((warped_mask > 127).astype(np.float32), (0, 0), sigmaX=s, sigmaY=s)
    return np.clip(alpha * dilated_tgt, 0.0, 1.0)


def compute_gap_and_seam_ring(target_mask: Any, warped_mask: Any) -> Tuple[Any, float]:
    import cv2

    np = _import_numpy()
    t_bin = (target_mask > 127).astype(np.uint8)
    w_bin = (warped_mask > 127).astype(np.uint8)
    gap = np.logical_and(t_bin == 1, w_bin == 0).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SEAM_RING_PX, SEAM_RING_PX))
    edge = cv2.dilate(w_bin, k) - cv2.erode(w_bin, k)
    seam = np.logical_and(edge > 0, t_bin > 0).astype(np.uint8)
    combined = np.logical_or(gap > 0, seam > 0).astype(np.uint8) * 255
    gap_pct = float(np.count_nonzero(gap)) / float(max(int(np.count_nonzero(t_bin)), 1))
    return combined, gap_pct


def compute_iou(mask_a: Any, mask_b: Any) -> float:
    np = _import_numpy()
    a, b = mask_a > 127, mask_b > 127
    union = int(np.count_nonzero(np.logical_or(a, b)))
    return float(np.count_nonzero(np.logical_and(a, b))) / float(union) if union > 0 else 0.0


def _is_candidate_image(path: Path) -> bool:
    if not path.is_file():
        return False
    if path.stem.endswith("_mask") or "_mask." in path.name:
        return False
    return path.suffix.lower() in SUPPORTED_EXTENSIONS or path.suffix.lower() in HEIC_EXTENSIONS


def run_tier1(cfg: Tier1Config) -> Path:
    t0 = time.perf_counter()
    warnings: List[str] = []
    region_reports: List[Dict[str, Any]] = []
    report_path = cfg.report if cfg.report is not None else cfg.output.with_suffix(".report.json")

    # Gate pre-init: hard-refuse gate defaults to True when commented
    gate_hard_refuse_ok: bool = True
    # Gate pre-init: allow-list gate defaults to True when commented
    gate_allowlist_ok: bool = True
    # Gate pre-init: consent gate defaults to True when commented
    gate_consent_ok: bool = True
    # Gate pre-init: distinct I/O gate defaults to True when commented
    gate_distinct_io_ok: bool = True
    # Gate pre-init: override scope gate defaults to True when commented
    gate_override_scope_ok: bool = True
    # Gate pre-init: files decode gate defaults to True when commented
    gate_files_decode_ok: bool = True

    refused_hits = [check_hard_refuse(r) for r in cfg.regions]
    # Gate: hard-refuse — reject disallowed region substrings before any file or model work
    gate_hard_refuse_ok = bool(not any(hit[0] for hit in refused_hits))

    resolved_map: Dict[str, Dict[str, Any]] = {}
    unknown_count = 0
    for r in cfg.regions:
        ck, spec = resolve_region_spec(r)
        if ck is None or spec is None:
            unknown_count += 1
            warnings.append(f"unknown_region_alias: {r}")
        else:
            resolved_map[ck] = spec
    # Gate: allow-list — all requested region aliases must resolve with zero unknown entries
    gate_allowlist_ok = bool(unknown_count == 0 and len(resolved_map) > 0)
    resolved_regions = sorted(resolved_map.items(), key=lambda item: int(item[1]["order"]))

    consent_ok = cfg.consent is True
    mask_only_ok = cfg.mask_only is True
    allow_pose_mismatch_ok = cfg.allow_pose_mismatch is True
    force_remask_ok = cfg.force_remask is True
    # Gate: consent — explicit adult clothed consent is required for all runs
    gate_consent_ok = consent_ok

    try:
        same_io = cfg.output.resolve() == cfg.target.resolve()
    except Exception:
        same_io = str(cfg.output) == str(cfg.target)
    # Gate: distinct_io — output path must not overwrite target image
    gate_distinct_io_ok = bool(not same_io)

    # Gate: override_scope — source_override is allowed only for a single requested region
    gate_override_scope_ok = bool(cfg.source_override is None or len(resolved_regions) == 1)

    if not (gate_hard_refuse_ok and gate_allowlist_ok and gate_consent_ok and gate_distinct_io_ok and gate_override_scope_ok):
        payload = {
            "version": VERSION,
            "status": "failed",
            "success": False,
            "runtime_s": round(time.perf_counter() - t0, 4),
            "gates": {
                "hard_refuse": gate_hard_refuse_ok,
                "allow_list": gate_allowlist_ok,
                "consent": gate_consent_ok,
                "distinct_io": gate_distinct_io_ok,
                "override_scope": gate_override_scope_ok,
            },
            "warnings": warnings,
            "regions": [],
        }
        atomic_write_json(report_path, payload)
        raise ValueError(f"Pre-flight gate failed: {payload['gates']}")

    import cv2

    np = _import_numpy()
    target_bgr, tgt_err = load_image_bgr(cfg.target)
    # Gate: files_decode — target image must decode cleanly
    gate_files_decode_ok = bool(target_bgr is not None and tgt_err is None)
    if not gate_files_decode_ok or target_bgr is None:
        payload = {
            "version": VERSION,
            "status": "failed",
            "success": False,
            "runtime_s": round(time.perf_counter() - t0, 4),
            "gates": {
                "hard_refuse": gate_hard_refuse_ok,
                "allow_list": gate_allowlist_ok,
                "consent": gate_consent_ok,
                "distinct_io": gate_distinct_io_ok,
                "override_scope": gate_override_scope_ok,
                "files_decode": False,
            },
            "warnings": warnings + [f"target_decode_failed:{tgt_err}"],
            "regions": [],
        }
        atomic_write_json(report_path, payload)
        raise ValueError(f"Target decode failed: {tgt_err}")

    canvas = target_bgr.copy()
    th, tw = target_bgr.shape[:2]
    lm_tgt = extract_pose_landmarks(target_bgr)

    if cfg.debug_dir is not None and lm_tgt is not None:
        overlay = target_bgr.copy()
        for i in range(33):
            if float(lm_tgt[i, 3]) >= DEFAULT_VISIBILITY_THRESHOLD:
                cv2.circle(overlay, (int(lm_tgt[i, 0]), int(lm_tgt[i, 1])), 3, (0, 255, 0), -1)
        atomic_write_png(cfg.debug_dir / f"{cfg.target.stem}_landmarks.png", overlay)

    successes = 0
    failures = 0
    all_regions_gates_passed = True

    for canonical_region, spec in resolved_regions:
        # Gate pre-init: landmarks_visible defaults to True when commented
        gate_landmarks_visible_ok: bool = True
        # Gate pre-init: pose_distance defaults to True when commented
        gate_pose_distance_ok: bool = True
        # Gate pre-init: mask_nonempty defaults to True when commented
        gate_mask_nonempty_ok: bool = True
        # Gate pre-init: coverage_range defaults to True when commented
        gate_coverage_range_ok: bool = True
        # Gate pre-init: mask_purity defaults to True when commented
        gate_mask_purity_ok: bool = True
        # Gate pre-init: warped_iou defaults to True when commented
        gate_warped_iou_ok: bool = True
        # Gate pre-init: gap_pct defaults to True when commented
        gate_gap_pct_ok: bool = True

        r_rep: Dict[str, Any] = {
            "region": canonical_region,
            "folder": spec["folder"],
            "occlusion_order": spec["order"],
            "candidates": [],
            "chosen_ref": None,
            "mask_bbox": [0, 0, 0, 0],
            "seed_coverage": 0.0,
            "seed_expansion_steps": 0,
            "seed_expanded": False,
            "retry_count": 0,
            "method": None,
            "scale_x": 1.0,
            "scale_y": 1.0,
            "distortion": 1.0,
            "warnings": [],
            "gates": {},
            "status": "failed",
        }

        folder_path = cfg.reference_root / spec["folder"]
        if cfg.source_override is not None:
            candidate_files = [cfg.source_override]
        elif not folder_path.is_dir():
            r_rep["warnings"].append(f"missing_folder: {folder_path} (skipping)")
            region_reports.append(r_rep)
            failures += 1
            all_regions_gates_passed = False
            continue
        else:
            candidate_files = sorted(p for p in folder_path.iterdir() if _is_candidate_image(p))

        if not candidate_files:
            r_rep["warnings"].append(f"empty_folder: {folder_path} (skipping)")
            region_reports.append(r_rep)
            failures += 1
            all_regions_gates_passed = False
            continue

        tgt_lm_ok, tgt_missing = check_required_landmarks(lm_tgt, canonical_region)
        # Gate: landmarks_visible — required target joints must meet visibility threshold
        gate_landmarks_visible_ok = bool(tgt_lm_ok)
        if not gate_landmarks_visible_ok or lm_tgt is None:
            r_rep["warnings"].append(f"target_missing_landmarks: {tgt_missing}")
            r_rep["gates"] = {"landmarks_visible": False}
            region_reports.append(r_rep)
            failures += 1
            all_regions_gates_passed = False
            continue

        tgt_mask, tgt_meta = get_or_create_mask(cfg.target, target_bgr, lm_tgt, canonical_region, cfg.debug_dir, force_remask_ok)
        r_rep["target_mask_meta"] = tgt_meta
        r_rep["mask_bbox"] = tgt_meta.get("mask_bbox", [0, 0, 0, 0])
        r_rep["seed_coverage"] = tgt_meta.get("seed_coverage", 0.0)
        r_rep["seed_expansion_steps"] = tgt_meta.get("seed_expansion_steps", 0)
        r_rep["seed_expanded"] = tgt_meta.get("seed_expanded", False)
        r_rep["retry_count"] = tgt_meta.get("retry_count", 0)
        r_rep["method"] = tgt_meta.get("method")

        best_cand: Optional[Dict[str, Any]] = None
        for cand_path in candidate_files:
            c_bgr, c_err = load_image_bgr(cand_path)
            if c_bgr is None:
                r_rep["candidates"].append({"path": str(cand_path), "error": c_err, "score": None})
                continue
            lm_ref = extract_pose_landmarks(c_bgr)
            ref_lm_ok, ref_missing = check_required_landmarks(lm_ref, canonical_region)
            if not ref_lm_ok or lm_ref is None:
                r_rep["candidates"].append({"path": str(cand_path), "error": f"missing_landmarks:{ref_missing}", "score": None})
                continue
            score = pose_distance_for_region(lm_tgt, lm_ref, canonical_region)
            r_rep["candidates"].append({"path": str(cand_path), "score": round(score, 4), "error": None})
            if best_cand is None or score < best_cand["score"]:
                best_cand = {"path": cand_path, "score": score, "bgr": c_bgr, "lm": lm_ref}

        if best_cand is None:
            r_rep["warnings"].append("no_valid_reference_candidate")
            region_reports.append(r_rep)
            failures += 1
            all_regions_gates_passed = False
            continue

        r_rep["chosen_ref"] = str(best_cand["path"])
        r_rep["pose_distance"] = round(float(best_cand["score"]), 4)

        # Gate: pose_distance — reject pose mismatch unless explicitly overridden
        gate_pose_distance_ok = bool(best_cand["score"] <= DEFAULT_POSE_DIST_THRESHOLD or allow_pose_mismatch_ok)
        if not gate_pose_distance_ok:
            r_rep["gates"] = {"landmarks_visible": gate_landmarks_visible_ok, "pose_distance": False}
            r_rep["warnings"].append("pose_distance_gate_failed")
            region_reports.append(r_rep)
            failures += 1
            all_regions_gates_passed = False
            continue

        ref_mask, ref_meta = get_or_create_mask(best_cand["path"], best_cand["bgr"], best_cand["lm"], canonical_region, cfg.debug_dir, force_remask_ok)
        r_rep["ref_mask_meta"] = ref_meta
        r_rep["retry_count"] = int(tgt_meta.get("retry_count", 0)) + int(ref_meta.get("retry_count", 0))

        # Gate: mask_nonempty — target and reference masks must contain foreground pixels
        gate_mask_nonempty_ok = bool(np.count_nonzero(tgt_mask > 127) > 0 and np.count_nonzero(ref_mask > 127) > 0)

        min_cov = DEFAULT_TORSO_MIN_COVERAGE if canonical_region == "torso" else DEFAULT_MIN_COVERAGE
        # Gate: coverage_range — mask area fractions must stay inside plausible bounds
        gate_coverage_range_ok = bool(min_cov <= tgt_meta["coverage"] <= DEFAULT_MAX_COVERAGE and min_cov <= ref_meta["coverage"] <= DEFAULT_MAX_COVERAGE)

        # Gate: mask_purity — geometric purity inside dilated pose-seed polygon must be >= 0.80
        gate_mask_purity_ok = bool(float(tgt_meta.get("purity", 0.0)) >= DEFAULT_MIN_MASK_PURITY and float(ref_meta.get("purity", 0.0)) >= DEFAULT_MIN_MASK_PURITY)

        region_gates = {
            "landmarks_visible": gate_landmarks_visible_ok,
            "pose_distance": gate_pose_distance_ok,
            "mask_nonempty": gate_mask_nonempty_ok,
            "coverage_range": gate_coverage_range_ok,
            "mask_purity": gate_mask_purity_ok,
        }

        if mask_only_ok:
            r_rep["gates"] = region_gates
            ok_m = all(region_gates.values())
            r_rep["status"] = "ok" if ok_m else "failed"
            region_reports.append(r_rep)
            if ok_m:
                successes += 1
            else:
                failures += 1
                all_regions_gates_passed = False
            continue

        ref_bbox = ref_meta.get("mask_bbox", [0, 0, 0, 0])
        tgt_bbox = tgt_meta.get("mask_bbox", [0, 0, 0, 0])

        try:
            warped_img, warped_mask, warp_type, warp_pts, scale_metrics = warp_region(
                best_cand["bgr"], ref_mask, best_cand["lm"], lm_tgt, canonical_region, (th, tw), ref_bbox, tgt_bbox
            )
            iou = compute_iou(tgt_mask, warped_mask)
            gap_ring, gap_pct = compute_gap_and_seam_ring(tgt_mask, warped_mask)
        except Exception as exc:
            r_rep["warnings"].append(f"warp_error:{exc}")
            r_rep["gates"] = region_gates
            region_reports.append(r_rep)
            failures += 1
            all_regions_gates_passed = False
            continue

        r_rep.update(scale_metrics)
        if float(scale_metrics["distortion"]) > DEFAULT_MAX_DISTORTION:
            r_rep["warnings"].append(f"proportion_distortion_exceeds_cap:{scale_metrics['distortion']}")

        # Gate: warped_iou — warped mask must overlap target region mask >= 0.25
        gate_warped_iou_ok = bool(iou >= DEFAULT_MIN_WARPED_IOU)

        # Gate: gap_pct — gap fraction must be < 0.18 before seam inpaint
        gate_gap_pct_ok = bool(gap_pct < DEFAULT_MAX_GAP_PCT)

        region_gates["warped_iou"] = gate_warped_iou_ok
        region_gates["gap_pct"] = gate_gap_pct_ok

        if cfg.debug_dir is not None:
            atomic_write_png(cfg.debug_dir / f"{canonical_region}_warped_mask.png", warped_mask)
            atomic_write_png(cfg.debug_dir / f"{canonical_region}_gap_ring.png", gap_ring)

        r_rep.update({"warp_type": warp_type, "warp_points": warp_pts, "iou": round(iou, 4), "gap_pct": round(gap_pct, 4), "gates": region_gates})

        if not all(region_gates.values()):
            r_rep["warnings"].append("one_or_more_region_gates_failed")
            region_reports.append(r_rep)
            failures += 1
            all_regions_gates_passed = False
            continue

        try:
            matched_img, eff_color = lab_color_match(warped_img, canvas, warped_mask, strength=0.25)
            r_rep["color_strength"] = round(eff_color, 4)
            r_rep["blend"] = cfg.blend
            clipped_alpha = compute_clipped_alpha(warped_mask, tgt_mask, sigma=DEFAULT_FEATHER_SIGMA)
            clipped_mask_u8 = (clipped_alpha > 0.05).astype(np.uint8) * 255

            if cfg.blend == "seamless":
                ys, xs = np.where(clipped_mask_u8 > 127)
                if len(xs) > 0:
                    center = (int(xs.mean()), int(ys.mean()))
                    canvas = cv2.seamlessClone(matched_img, canvas, clipped_mask_u8, center, cv2.NORMAL_CLONE)
            else:
                alpha3 = clipped_alpha[..., None]
                canvas = np.clip(matched_img.astype(np.float32) * alpha3 + canvas.astype(np.float32) * (1.0 - alpha3), 0, 255).astype(np.uint8)

            if np.count_nonzero(gap_ring > 127) > 0:
                canvas = cv2.inpaint(canvas, gap_ring, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
        except Exception as exc:
            r_rep["warnings"].append(f"blend_inpaint_error:{exc}")
            region_reports.append(r_rep)
            failures += 1
            all_regions_gates_passed = False
            continue

        r_rep["status"] = "ok"
        region_reports.append(r_rep)
        successes += 1

    # Gate pre-init: output_reopen_dimensions defaults to True when commented
    gate_output_dims_ok: bool = True
    write_ok = False
    if mask_only_ok:
        # Gate: output_reopen_dimensions — mask_only does not write an output image
        gate_output_dims_ok = True
        run_status = "mask_only_ok" if successes > 0 and failures == 0 else "failed"
        run_success = bool(successes > 0 and failures == 0)
    elif successes == 0:
        # Gate: output_reopen_dimensions — no output written when zero regions succeed
        gate_output_dims_ok = False
        run_status = "failed"
        run_success = False
    else:
        write_ok = atomic_write_image(cfg.output, canvas)
        reopen = cv2.imread(str(cfg.output), cv2.IMREAD_COLOR) if write_ok else None
        # Gate: output_reopen_dimensions — written output must reopen with exact target dimensions
        gate_output_dims_ok = bool(write_ok and reopen is not None and reopen.shape[:2] == target_bgr.shape[:2])
        run_status = "ok" if (failures == 0 and gate_output_dims_ok) else "partial"
        run_success = bool(successes > 0 and gate_output_dims_ok)

    report = {
        "version": VERSION,
        "status": run_status,
        "success": run_success,
        "runtime_s": round(time.perf_counter() - t0, 4),
        "totals": {"success": successes, "failure": failures},
        "occlusion_order": ["legs", "torso", "arms", "hands", "hair"],
        "gates": {
            "hard_refuse": gate_hard_refuse_ok,
            "allow_list": gate_allowlist_ok,
            "consent": gate_consent_ok,
            "distinct_io": gate_distinct_io_ok,
            "override_scope": gate_override_scope_ok,
            "files_decode": gate_files_decode_ok,
            "output_reopen_dimensions": gate_output_dims_ok,
            "all_regions_passed": bool(all_regions_gates_passed),
        },
        "warnings": warnings,
        "regions": region_reports,
    }
    if not atomic_write_json(report_path, report):
        raise RuntimeError(f"Failed to write report JSON: {report_path}")
    return report_path if mask_only_ok else cfg.output


def run_self_tests() -> Dict[str, Any]:
    passed: List[str] = []
    failed: List[str] = []
    skipped: List[str] = []

    alias_ok = (
        all(resolve_region_spec(a)[0] is not None for a in ALIAS_TO_CANONICAL)
        and resolve_region_spec("clothing")[0] == "torso"
        and resolve_region_spec("torso_clothing")[0] == "torso"
        and resolve_region_spec("unknown_bogus")[0] is None
        and REGION_SPECS["left_leg"]["labels"] == ["Left-leg"]
        and REGION_SPECS["right_leg"]["labels"] == ["Right-leg"]
    )
    (passed if alias_ok else failed).append("mapping_aliases")

    if all(check_hard_refuse(t)[0] for t in HARD_REFUSE_SUBSTRINGS):
        passed.append("hard_refuse")
    else:
        failed.append("hard_refuse")

    if not check_hard_refuse("torso_clothing")[0] and resolve_region_spec("torso_clothing")[0] == "torso":
        passed.append("torso_clothing_allowed")
    else:
        failed.append("torso_clothing_allowed")

    try:
        import cv2  # noqa: F401
        np = _import_numpy()
    except ImportError:
        skipped.extend(["largest_component", "identity_warp", "tps_direction", "alpha_clip", "gap_calc", "mask_purity"])
        return {"passed": passed, "failed": failed, "skipped": skipped}

    comp = np.zeros((64, 64), dtype=np.uint8)
    comp[5:15, 5:15] = 255
    comp[30:55, 30:55] = 255
    lc = keep_largest_components(comp, top_k=1)
    (passed if lc[10, 10] == 0 and lc[40, 40] == 255 else failed).append("largest_component")

    src = np.array([[10, 10], [50, 10], [50, 50], [10, 50]], dtype=np.float32)
    img = np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
    m = np.full((64, 64), 255, dtype=np.uint8)
    wi, _ = warp_tps_remap(img, m, src, src, (64, 64))
    (passed if np.mean(np.abs(wi[12:48, 12:48].astype(np.float32) - img[12:48, 12:48].astype(np.float32))) < 2.0 else failed).append("identity_warp")

    src_d = np.array([[10, 10], [40, 10], [40, 40], [10, 40]], dtype=np.float32)
    dst_d = src_d + np.array([10, 0], dtype=np.float32)
    test_img = np.zeros((64, 64, 3), dtype=np.uint8)
    test_img[:, 20:25, :] = 255
    w_dir, _ = warp_tps_remap(test_img, m, src_d, dst_d, (64, 64))
    (passed if w_dir[25, 32, 0] > 200 and w_dir[25, 22, 0] < 50 else failed).append("tps_direction")

    wm = np.zeros((64, 64), dtype=np.uint8)
    tm = np.zeros((64, 64), dtype=np.uint8)
    wm[10:50, 10:50] = 255
    tm[20:40, 20:40] = 255
    al = compute_clipped_alpha(wm, tm, sigma=4.0)
    (passed if float(al[5, 5]) == 0.0 and float(al[30, 30]) > 0.9 else failed).append("alpha_clip")

    _, gap_pct = compute_gap_and_seam_ring(tm, wm)
    tm2 = np.zeros((64, 64), dtype=np.uint8)
    wm2 = np.zeros((64, 64), dtype=np.uint8)
    tm2[20:40, 20:40] = 255
    wm2[20:40, 20:30] = 255
    _, gap_pct_half = compute_gap_and_seam_ring(tm2, wm2)
    (passed if gap_pct == 0.0 and 0.45 <= gap_pct_half <= 0.55 else failed).append("gap_calc")

    lm = np.zeros((33, 4), dtype=np.float32)
    lm[MP_LEFT_SHOULDER] = [10, 10, 0, 1]
    lm[MP_RIGHT_SHOULDER] = [50, 10, 0, 1]
    lm[MP_RIGHT_HIP] = [50, 50, 0, 1]
    lm[MP_LEFT_HIP] = [10, 50, 0, 1]
    purity = compute_mask_purity(tm, lm, "torso")
    (passed if purity >= 0.80 else failed).append("mask_purity")

    return {"passed": passed, "failed": failed, "skipped": skipped}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Tier 1 CPU clothed non-intimate body-part swap")
    p.add_argument("--target", type=Path, help="Target image path")
    p.add_argument("--reference-root", type=Path, help="Root folder containing arms/hands/legs/hair/torso/face/")
    p.add_argument("--output", type=Path, help="Output image path")
    p.add_argument("--regions", nargs="+", default=["torso"], help="Regions to swap (default: torso)")
    p.add_argument("--mask-only", action="store_true", help="Generate masks and report only")
    p.add_argument("--debug-dir", type=Path, default=None, help="Optional directory for debug overlays and masks")
    p.add_argument("--report", type=Path, default=None, help="Optional JSON report path")
    p.add_argument("--blend", choices=["alpha", "seamless"], default="alpha", help="Blend mode")
    p.add_argument("--allow-pose-mismatch", action="store_true", help="Proceed even if pose distance exceeds threshold")
    p.add_argument("--force-remask", action="store_true", help="Ignore cached mask sidecars")
    p.add_argument("--setup-check", action="store_true", help="Check dependencies and exit")
    p.add_argument("--self-test", action="store_true", help="Run synthetic unit tests and exit")
    p.add_argument("--i-confirm-adult-clothed-consent", action="store_true", help="Confirm adult clothed consent")
    p.add_argument("--source", type=Path, default=None, help="Optional explicit reference image override (single region)")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        res = run_self_tests()
        print(json.dumps(res, indent=2))
        return 0 if len(res["failed"]) == 0 else 1

    if args.setup_check:
        probs = setup_check()
        for line in probs:
            print(line)
        if _has_required_dep_failures(probs):
            return 2
        print("OK: required dependencies present.")
        return 0

    probs = setup_check()
    if _has_required_dep_failures(probs):
        for line in probs:
            if line.startswith("REQUIRED missing:"):
                print(line, file=sys.stderr)
        return 2

    if not args.target or not args.reference_root or not args.output:
        parser.error("--target, --reference-root, and --output are required unless --setup-check or --self-test is used.")

    cfg = Tier1Config(
        target=args.target,
        reference_root=args.reference_root,
        output=args.output,
        regions=args.regions,
        report=args.report,
        debug_dir=args.debug_dir,
        mask_only=args.mask_only is True,
        blend=args.blend,
        allow_pose_mismatch=args.allow_pose_mismatch is True,
        force_remask=args.force_remask is True,
        consent=args.i_confirm_adult_clothed_consent is True,
        source_override=args.source,
    )
    report_path = cfg.report if cfg.report is not None else cfg.output.with_suffix(".report.json")
    try:
        out = run_tier1(cfg)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(str(out))
    if not report_path.is_file():
        return 1
    try:
        rep = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception:
        return 1
    if not rep.get("success", False):
        return 1
    if rep.get("status") == "partial":
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())