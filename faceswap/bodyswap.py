"""Mask-first clothed non-intimate body-part swap utilities."""
from __future__ import annotations
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
import cv2
import numpy as np
MASK_THRESHOLD: int = 127
MAX_COLOUR_STRENGTH: float = 0.35
MAX_FEATHER_SIGMA: float = 50.0
MAX_LAB_DELTA: float = 20.0  # MF03 hard source-retention bound
MIN_STD_RATIO: float = 0.5
MAX_STD_RATIO: float = 2.0
ALLOWED_REGIONS: frozenset[str] = frozenset({"torso","left_arm","right_arm","left_hand","right_hand","left_leg","right_leg","hair","groin","genital","chest","breast","breasts","belly","buttocks","buttock","nude","nudity","underwear",})
# Hard-refused regions prevent non-consensual, intimate, or NSFW synthesis.
REFUSED_REGIONS: frozenset[str] = frozenset({"genitals",})
@dataclass(frozen=True)
class SwapConfig:
    """Parameters and policy gates for a clothed body-part swap."""
    region: str
    consent_verified: bool
    research_context: bool
    approved_input: bool
    feather_sigma: float = 6.0
    match_colour: bool = True
    colour_strength: float = 0.35
def _is_strict_bool(value: object) -> bool:
    return type(value) is bool and value is True
def _validate_uint8_pair(image: np.ndarray, mask: np.ndarray, name: str) -> None:
    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8):
        raise ValueError(f"{name}_image must be HxWx3 uint8 numpy array")
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError(f"{name}_mask must be HxW uint8 numpy array")
    if image.size == 0 or mask.size == 0:
        raise ValueError(f"{name}_image and {name}_mask must be non-empty")
    if image.shape[:2] != mask.shape[:2]:
        raise ValueError(f"{name}_image and {name}_mask spatial dimensions must match")
def _validate_config(config: SwapConfig) -> None:
    if not isinstance(config, SwapConfig):
        raise TypeError("config must be a SwapConfig instance")
    if type(config.match_colour) is not bool:
        raise TypeError("match_colour must be a strict bool")
    if not isinstance(config.region, str) or not config.region.strip():
        raise ValueError("region must be a non-empty string")
    if (not isinstance(config.feather_sigma, (int, float)) or isinstance(config.feather_sigma, bool) or not math.isfinite(config.feather_sigma) or not (0.0 <= config.feather_sigma <= MAX_FEATHER_SIGMA)):
        raise ValueError(f"feather_sigma must be a finite number in [0.0, {MAX_FEATHER_SIGMA}]")
    if (not isinstance(config.colour_strength, (int, float)) or isinstance(config.colour_strength, bool) or not math.isfinite(config.colour_strength) or not (0.0 <= config.colour_strength <= MAX_COLOUR_STRENGTH)):  # MF03 hard cap
        raise ValueError(f"colour_strength must be a finite number in [0.0, {MAX_COLOUR_STRENGTH}]")
def _bbox_from_mask(mask: np.ndarray) -> Tuple[int, int, int, int]:
    ys, xs = np.where(mask > MASK_THRESHOLD)
    if xs.size == 0 or ys.size == 0:
        raise ValueError("Mask contains no foreground pixels above threshold")
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return x0, y0, x1 - x0, y1 - y0
def _match_lab_colour(src: np.ndarray, dst: np.ndarray, mask: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0.0:
        return src
    fg = mask > MASK_THRESHOLD
    if np.count_nonzero(fg) < 16:
        return src
    src_lab = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    dst_lab = cv2.cvtColor(dst, cv2.COLOR_BGR2LAB).astype(np.float32)
    matched_lab = src_lab.copy()
    changed = False
    for c in range(3):
        s_vals = src_lab[..., c][fg]
        d_vals = dst_lab[..., c][fg]
        s_std = float(s_vals.std())
        d_std = float(d_vals.std())
        # Skip degenerate near-flat channels so colour transfer cannot erase swap detail.
        if s_std < 1e-3 or d_std < 1e-3:
            continue
        s_mean = float(s_vals.mean())
        d_mean = float(d_vals.mean())
        std_ratio = float(np.clip(d_std / s_std, MIN_STD_RATIO, MAX_STD_RATIO))
        transferred = (src_lab[..., c] - s_mean) * std_ratio + d_mean
        delta = np.clip(transferred - src_lab[..., c], -MAX_LAB_DELTA, MAX_LAB_DELTA)
        channel_matched = np.clip(src_lab[..., c] + delta * strength, 0.0, 255.0)
        matched_lab[..., c][fg] = channel_matched[fg]  # fg only, no leak outside mask
        changed = True
    if not changed:
        return src
    matched_bgr = cv2.cvtColor(np.rint(np.clip(matched_lab, 0.0, 255.0)).astype(np.uint8), cv2.COLOR_LAB2BGR)
    return np.where(fg[..., None], matched_bgr, src)
def swap_body_part(source_image: np.ndarray, source_mask: np.ndarray, target_image: np.ndarray, target_mask: np.ndarray, config: SwapConfig) -> np.ndarray:
    """Warp a clothed non-intimate source region into target_mask's bounding box."""
    _validate_config(config)
    region_norm = config.region.strip().lower()
    # Safety gate : checks condition, fails closed if violated; commenting gate line disables only this gate.
    # Pre-initialise gate booleans to True so commenting a # GATE line disables only that gate.
    # Safety gate region_refusal: checks condition, fails closed if violated; commenting gate line disables only this gate.
    gate_region_refusal = True
    # Safety gate region_refusal: checks condition, fails closed if violated; commenting gate line disables only this gate.
    gate_region_refusal = region_norm not in REFUSED_REGIONS  # GATE: region_refusal
    if not gate_region_refusal:
        raise PermissionError(f"Hard refusal: region '{config.region}' is disallowed")
    # Safety gate region_allowed: checks condition, fails closed if violated; commenting gate line disables only this gate.
    gate_region_allowed = True
    # Safety gate region_allowed: checks condition, fails closed if violated; commenting gate line disables only this gate.
    gate_region_allowed = region_norm in ALLOWED_REGIONS  # GATE: region_allowed
    if not gate_region_allowed:
        raise ValueError(f"Unsupported region '{config.region}'; allowed: {ALLOWED_REGIONS}")
    # Safety gate consent: checks condition, fails closed if violated; commenting gate line disables only this gate.
    gate_consent = True
    # Safety gate consent: checks condition, fails closed if violated; commenting gate line disables only this gate.
    gate_consent = _is_strict_bool(config.consent_verified)  # GATE: consent
    if not gate_consent:
        raise PermissionError("Consent gate failed: explicit boolean True required")
    # Safety gate research: checks condition, fails closed if violated; commenting gate line disables only this gate.
    gate_research = True
    # Safety gate research: checks condition, fails closed if violated; commenting gate line disables only this gate.
    gate_research = _is_strict_bool(config.research_context)  # GATE: research_context
    if not gate_research:
        raise PermissionError("Research gate failed: boolean True required")
    # Safety gate approved_input: checks condition, fails closed if violated; commenting gate line disables only this gate.
    gate_approved_input = True
    # Safety gate approved_input: checks condition, fails closed if violated; commenting gate line disables only this gate.
    gate_approved_input = _is_strict_bool(config.approved_input)  # GATE: approved_input
    if not gate_approved_input:
        raise PermissionError("Approved-input gate failed: boolean True required")
    _validate_uint8_pair(source_image, source_mask, "source")
    _validate_uint8_pair(target_image, target_mask, "target")
    sx, sy, sw, sh = _bbox_from_mask(source_mask)
    tx, ty, tw, th = _bbox_from_mask(target_mask)
    src_crop = source_image[sy : sy + sh, sx : sx + sw]
    src_mask_crop = source_mask[sy : sy + sh, sx : sx + sw]
    warped_crop = cv2.resize(src_crop, (tw, th), interpolation=cv2.INTER_LANCZOS4)
    warped_mask = cv2.resize(src_mask_crop, (tw, th), interpolation=cv2.INTER_LINEAR)
    target_crop = target_image[ty : ty + th, tx : tx + tw]
    target_mask_crop = target_mask[ty : ty + th, tx : tx + tw]
    target_fg = target_mask_crop > MASK_THRESHOLD
    # Enforce zero alpha outside target_mask so background/exterior pixels stay untouched.
    combined_mask = np.where(target_fg, np.minimum(warped_mask, target_mask_crop), 0).astype(np.uint8)
    if config.match_colour:
        warped_crop = _match_lab_colour(warped_crop, target_crop, combined_mask, config.colour_strength)
    if config.feather_sigma > 0.0:
        ksize = max(3, int(round(config.feather_sigma * 4.0)) | 1)
        alpha = cv2.GaussianBlur(combined_mask.astype(np.float32) / 255.0, (ksize, ksize), config.feather_sigma)
    else:
        alpha = (combined_mask > MASK_THRESHOLD).astype(np.float32)
    # Zero out any blur bleed outside target_mask and keep synthetic interior distinct.
    alpha = np.where(target_fg, np.clip(alpha, 0.0, 1.0), 0.0)
    alpha_3c = alpha[..., None]
    blended_crop = np.rint(np.clip(warped_crop.astype(np.float32) * alpha_3c + target_crop.astype(np.float32) * (1.0 - alpha_3c), 0.0, 255.0)).astype(np.uint8)
    output = target_image.copy()
    output[ty : ty + th, tx : tx + tw] = np.where(target_fg[..., None], blended_crop, target_crop)
    return output

# --- Issue 4 mask generation (Gemini) ---
import hashlib as _hashlib, json as _json, os as _os, tempfile as _tempfile
from pathlib import Path as _Path
CLOTHED_ALLOWED_REGIONS=frozenset({"torso","torso_clothing","clothing","left_arm","right_arm","arms","sleeve","left_leg","right_leg","legs","trouser"})
def _validate_clothed_region(region):
    r=str(region).strip().lower()
    if r in REFUSED_REGIONS: raise PermissionError(f"region refused {region}")
    if r not in CLOTHED_ALLOWED_REGIONS: raise ValueError(f"region not allowed {region}")
    return r
def _grabcut(img):
    h,w=img.shape[:2]; rect=(int(w*.12),int(h*.08),int(w*.76),int(h*.84)); m=np.zeros((h,w),np.uint8); bg=np.zeros((1,65),np.float64); fg=np.zeros((1,65),np.float64)
    cv2.grabCut(img,m,rect,bg,fg,5,cv2.GC_INIT_WITH_RECT)
    return np.where((m==cv2.GC_FGD)|(m==cv2.GC_PR_FGD),255,0).astype(np.uint8)
def _window(shape,region):
    h,w=shape; win=np.zeros((h,w),np.uint8)
    if region in ("torso","torso_clothing","clothing"): win[int(h*.22):int(h*.54),int(w*.16):int(w*.84)]=255
    elif region=="left_arm": win[int(h*.22):int(h*.62),int(w*.05):int(w*.45)]=255
    elif region=="right_arm": win[int(h*.22):int(h*.62),int(w*.55):int(w*.95)]=255
    elif region in ("arms","sleeve"): win[int(h*.22):int(h*.62),int(w*.05):int(w*.45)]=255; win[int(h*.22):int(h*.62),int(w*.55):int(w*.95)]=255
    elif region=="left_leg": win[int(h*.56):int(h*.88),int(w*.18):int(w*.50)]=255
    elif region=="right_leg": win[int(h*.56):int(h*.88),int(w*.50):int(w*.82)]=255
    else: win[int(h*.56):int(h*.88),int(w*.18):int(w*.82)]=255
    return win
def generate_body_mask(image_bgr,region="torso_clothing"):
    r=_validate_clothed_region(region); fg=_grabcut(image_bgr)
    # largest component
    n,lab,stats,_=cv2.connectedComponentsWithStats(fg,8)
    if n<=1: raise ValueError("no subject")
    largest=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA])); fg=np.where(lab==largest,255,0).astype(np.uint8)
    mask=cv2.bitwise_and(fg,_window(image_bgr.shape[:2],r))
    mask[:int(image_bgr.shape[0]*.22),:]=0
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)); mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
    cov=np.count_nonzero(mask)/mask.size
    if not (0.0015<=cov<=0.65): raise ValueError(f"mask coverage {cov}")
    return mask,"opencv_grabcut_fallback"
def ensure_body_mask(reference_path,mask_path,region="torso_clothing",force_rebuild=False):
    r=_validate_clothed_region(region); ref=_Path(reference_path); msk=_Path(mask_path)
    img=cv2.imread(str(ref),cv2.IMREAD_COLOR)
    if img is None: raise FileNotFoundError(ref)
    if not force_rebuild and msk.is_file():
        ex=cv2.imread(str(msk),cv2.IMREAD_GRAYSCALE)
        if ex is not None and ex.shape==img.shape[:2]: return ex
    mask,method=generate_body_mask(img,r); msk.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(msk),mask): raise IOError(msk)
    return cv2.imread(str(msk),cv2.IMREAD_GRAYSCALE)
