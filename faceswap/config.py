"""Configuration, gates, and SHA-256 verified asset helpers."""

from __future__ import annotations

import hashlib
import os
import shutil
import urllib.request
import warnings
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

DRIVE = Path("/content/drive/MyDrive")
RELEASE = "https://github.com/deepinsight/insightface/releases/download/model-zoo"
BUFFALO_L_NAME = "buffalo_l"
INSWAPPER_NAME = "inswapper_128.onnx"
DEFAULT_PROMPT = (
    "waist-up portrait photo of an adult, crew-neck top and tailored jacket, "
    "fully clothed, natural skin texture with visible pores, soft window light, "
    "relaxed neutral expression"
)
DEFAULT_NEGATIVE = (
    "plastic skin, waxy skin, airbrushed, over-smoothed, doll-like, cgi, "
    "3d render, beauty filter, oversharpened, deformed eyes, mismatched pupils, "
    "extra teeth, blurry, watermark, text, nudity, revealing clothing"
)
MIN_FACE_PX = 64
MIN_EST_AGE = 20

BUFFALO_L_SHA256 = "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f"
INSWAPPER_SHA256 = "e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af"

VALID_ENGINES = {"diffusion", "inswapper", "inswapper (CPU) video"}
VALID_BACKENDS = {"torchtpu", "cpu", "cuda", "onnxruntime"}


class FaceSwapError(RuntimeError):
    """Domain error for safety gates, missing/corrupt assets, or invalid inputs."""


@dataclass(frozen=True)
class Asset:
    """Model asset descriptor preserving positional Asset(url, sha256) compatibility."""

    url: str
    sha256: str
    name: str = ""
    dest_rel: Path | None = None

    def effective_name(self) -> str:
        if self.name:
            return self.name
        return Path(self.url).name or "asset"

    def effective_dest_rel(self) -> Path:
        if self.dest_rel is not None:
            return self.dest_rel
        return Path("models") / self.effective_name()


@dataclass(frozen=True)
class ModelLayout:
    """Resolved model directories and archive locations for a given root."""

    requested_root: Path
    model_dir: Path | None
    app_root: Path
    archive_path: Path | None
    candidate_dirs: tuple[Path, ...]
    candidate_archives: tuple[Path, ...]


def _env_nonempty(name: str, default: str) -> str:
    raw = os.environ.get(name)
    if raw is None:
        return default
    stripped = raw.strip()
    return stripped if stripped else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def parse_det_size(raw: str) -> tuple[int, int]:
    """Parse WxH or W,H detector size; raises ValueError on malformed input."""
    parts = [p.strip() for p in raw.lower().replace("x", ",").split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"Expected WxH or W,H det_size, got {raw!r}")
    w, h = int(parts[0]), int(parts[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"det_size dimensions must be positive, got {raw!r}")
    return (w, h)


def _env_det_size(name: str, default: tuple[int, int]) -> tuple[int, int]:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return parse_det_size(raw)
    except ValueError:
        return default


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_sha256(path: Path, expected_sha256: str) -> bool:
    digest = (expected_sha256 or "").strip().lower()
    if not digest:
        return False
    return sha256_file(path).lower() == digest


def _check_unpinned_override(path: Path) -> bool:
    if _env_bool("FACESWAP_ALLOW_UNPINNED", False):
        warnings.warn(
            f"FACESWAP_ALLOW_UNPINNED=1 active: skipping SHA-256 check for {path}",
            RuntimeWarning,
            stacklevel=2,
        )
        return path.stat().st_size > 0
    return False


def verify_sha256(path: Path, expected_sha256: str) -> bool:
    """Verify SHA-256 hex digest; empty digest fails closed unless FACESWAP_ALLOW_UNPINNED=1."""
    if not path.is_file():
        return False
    digest = (expected_sha256 or "").strip().lower()
    sha256_ok = True
    sha256_ok = _check_sha256(path, digest)  # GATE: sha256_verify
    if sha256_ok:
        return True
    if digest:
        return False
    unpinned_ok = False
    unpinned_ok = _check_unpinned_override(path)  # GATE: allow_unpinned
    return unpinned_ok


def _resolve_buffalo_asset() -> Asset:
    return Asset(
        _env_nonempty("FACESWAP_BUFFALO_L_URL", f"{RELEASE}/buffalo_l.zip"),
        _env_nonempty("FACESWAP_BUFFALO_L_SHA256", BUFFALO_L_SHA256),
        name="buffalo_l.zip",
        dest_rel=Path("models") / "buffalo_l.zip",
    )


def _resolve_inswapper_asset() -> Asset:
    return Asset(
        _env_nonempty("FACESWAP_INSWAPPER_URL", f"{RELEASE}/{INSWAPPER_NAME}"),
        _env_nonempty("FACESWAP_INSWAPPER_SHA256", INSWAPPER_SHA256),
        name=INSWAPPER_NAME,
        dest_rel=Path("models") / BUFFALO_L_NAME / INSWAPPER_NAME,
    )


BUFFALO_L = _resolve_buffalo_asset()
INSWAPPER = _resolve_inswapper_asset()


def resolve_model_layout(
    root: Path,
    model_name: str = BUFFALO_L_NAME,
    detector_filename: str = "det_10g.onnx",
    archive_name: str = "buffalo_l.zip",
) -> ModelLayout:
    """Resolve existing InsightFace model/archive layouts across '.', './models', '/content/models', '~/.insightface'."""
    exp_root = root.expanduser()
    home_insightface = Path.home() / ".insightface"

    candidate_dirs = (
        exp_root / "models" / model_name,
        exp_root / model_name,
        exp_root,
        home_insightface / "models" / model_name,
        home_insightface,
    )

    candidate_archives = (
        exp_root / "models" / archive_name,
        exp_root / archive_name,
        exp_root / "models" / "models" / archive_name,
        home_insightface / "models" / archive_name,
        home_insightface / archive_name,
    )

    matched_dir: Path | None = None
    for cand in candidate_dirs:
        if (cand / detector_filename).is_file():
            matched_dir = cand
            break

    matched_archive: Path | None = None
    for cand in candidate_archives:
        if cand.is_file():
            matched_archive = cand
            break

    if matched_dir is not None:
        if matched_dir.parent.name == "models":
            app_root = matched_dir.parent.parent
        elif (matched_dir / "models" / model_name / detector_filename).is_file():
            app_root = matched_dir
        else:
            app_root = exp_root
    elif exp_root.name == "models":
        app_root = exp_root.parent if (exp_root / "models" / model_name).exists() else exp_root
    else:
        app_root = exp_root

    return ModelLayout(
        requested_root=exp_root,
        model_dir=matched_dir,
        app_root=app_root,
        archive_path=matched_archive,
        candidate_dirs=candidate_dirs,
        candidate_archives=candidate_archives,
    )


def _verify_existing_asset_gate(dest: Path, expected_sha256: str) -> bool:
    if verify_sha256(dest, expected_sha256):
        return True
    dest.unlink(missing_ok=True)
    raise FaceSwapError(f"SHA-256 mismatch for existing asset {dest}; deleted.")


def _gate_asset_download_allowed(allow_download: bool, dest: Path) -> None:
    if not allow_download:
        raise FaceSwapError(f"Missing required asset {dest} (download disabled).")


def _gate_downloaded_sha256(part: Path, expected_sha256: str, asset_name: str) -> None:
    if not verify_sha256(part, expected_sha256):
        part.unlink(missing_ok=True)
        raise FaceSwapError(f"SHA-256 mismatch for downloaded asset {asset_name}; deleted.")


def _gate_inswapper_sha256(candidate: Path, expected_sha256: str) -> None:
    if not verify_sha256(candidate, expected_sha256):
        raise FaceSwapError(f"Corrupt inswapper weights at {candidate}")


def _gate_ensure_inswapper_sha256(candidate: Path, expected_sha256: str) -> None:
    if not verify_sha256(candidate, expected_sha256):
        raise FaceSwapError(f"Corrupt inswapper weights at {candidate}")


def fetch_asset(
    asset: Asset,
    dest_or_root: Path,
    *,
    allow_download: bool = False,
) -> Path:
    """Verify SHA-256; supports both (asset, root_dir) and legacy (asset, dest_file)."""
    rel = asset.effective_dest_rel()
    exp_target = dest_or_root.expanduser()
    if exp_target.suffix in {".zip", ".onnx", ".bin"} or exp_target.name == rel.name:
        dest = exp_target
    else:
        layout = resolve_model_layout(exp_target, archive_name=asset.effective_name())
        if layout.archive_path is not None:
            dest = layout.archive_path
        elif exp_target.name == "models":
            dest = exp_target / "models" / asset.effective_name()
        else:
            dest = exp_target / rel
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.is_file():
        asset_ok = True
        asset_ok = _verify_existing_asset_gate(dest, asset.sha256)  # GATE: asset_exists_verify
        if asset_ok:
            return dest

    _gate_asset_download_allowed(allow_download, dest)  # GATE: asset_download_allowed
    if not asset.url:
        raise FaceSwapError(f"No download URL configured for asset {asset.effective_name()}.")

    part = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(asset.url, timeout=60) as resp, part.open("wb") as out:
            shutil.copyfileobj(resp, out)
        _gate_downloaded_sha256(part, asset.sha256, asset.effective_name())  # GATE: asset_download_sha256
        os.replace(part, dest)
    except Exception:
        part.unlink(missing_ok=True)
        raise
    return dest


def extract_zip_verified(archive_path: Path, target_dir: Path) -> None:
    """Safely extract a verified zip archive into target_dir."""
    target_dir.mkdir(parents=True, exist_ok=True)
    root_resolved = target_dir.resolve()
    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in zf.infolist():
            out_path = (target_dir / member.filename).resolve()
            if not str(out_path).startswith(str(root_resolved)):
                raise FaceSwapError(f"Unsafe zip member path: {member.filename}")
        zf.extractall(target_dir)


@dataclass
class Config:
    model_root: Path = field(
        default_factory=lambda: Path(
            os.environ.get("FACESWAP_MODEL_ROOT", "/content/models")
        )
    )
    model_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("FACESWAP_MODEL_DIR", "/content/models")
        )
    )
    reference_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("FACESWAP_REFERENCE_DIR", str(DRIVE / "photomaker-reference/face"))
        )
    )
    prompt_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("FACESWAP_PROMPT_DIR", str(DRIVE / "photomaker-reference"))
        )
    )
    target_path: Path | None = field(
        default_factory=lambda: Path(os.environ["FACESWAP_TARGET"])
        if os.environ.get("FACESWAP_TARGET")
        else (DRIVE / "photomaker-reference/target.jpg")
    )
    output_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("FACESWAP_OUTPUT_DIR", str(DRIVE / "face-swap-output"))
        )
    )

    model_name: str = field(
        default_factory=lambda: os.environ.get("FACESWAP_MODEL_NAME", BUFFALO_L_NAME)
    )
    inswapper_filename: str = field(
        default_factory=lambda: os.environ.get("FACESWAP_INSWAPPER", INSWAPPER_NAME)
    )
    engine: str = "diffusion"
    backend: str = "torchtpu"
    compile: bool = False

    det_size: tuple[int, int] = field(
        default_factory=lambda: _env_det_size("FACESWAP_DET_SIZE", (640, 640))
    )
    video_det_size: tuple[int, int] = field(
        default_factory=lambda: _env_det_size("FACESWAP_VIDEO_DET_SIZE", (640, 640))
    )
    providers: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            p.strip()
            for p in os.environ.get("FACESWAP_PROVIDERS", "CPUExecutionProvider").split(",")
            if p.strip()
        )
    )
    ctx_id: int = field(default_factory=lambda: _env_int("FACESWAP_CTX_ID", -1))

    consent_confirmed: bool = field(
        default_factory=lambda: _env_bool("FACESWAP_CONSENT", False)
    )
    noncommercial_research_confirmed: bool = field(
        default_factory=lambda: _env_bool("FACESWAP_RESEARCH", False)
    )
    approved_inputs: tuple[Path, ...] = ()
    similarity_threshold: float = field(
        default_factory=lambda: _env_float("FACESWAP_SIMILARITY_THRESHOLD", 0.35)
    )
    min_output_similarity: float | None = field(
        default_factory=lambda: _env_float("FACESWAP_MIN_OUTPUT_SIMILARITY", 0.35)
        if os.environ.get("FACESWAP_MIN_OUTPUT_SIMILARITY")
        else None
    )
    min_age: int = field(default_factory=lambda: _env_int("FACESWAP_MIN_AGE", MIN_EST_AGE))
    require_single_face: bool = field(
        default_factory=lambda: _env_bool("FACESWAP_REQUIRE_SINGLE_FACE", True)
    )
    max_references: int = 4
    visible_label: bool = True

    width: int = 832
    height: int = 1024
    steps: int = 35
    cfg: float = 5.0
    seed: int = 42
    strength: float = 0.75
    ip_scale: float = 0.8
    mask_padding: int = 64
    color_match: float = 0.5
    jpeg_quality: int = 92
    sdxl_model: str = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
    sdxl_variant: str = "fp16"
    ip_adapter_repo: str = "h94/IP-Adapter"
    nsfw_model: str = "Falconsai/nsfw_image_detection"

    video_similarity_every: int = field(
        default_factory=lambda: max(0, _env_int("FACESWAP_VIDEO_SIMILARITY_EVERY", 30))
    )
    video_detect_interval: int = field(
        default_factory=lambda: max(1, _env_int("FACESWAP_VIDEO_DETECT_INTERVAL", 1))
    )
    video_slim_modules: bool = field(
        default_factory=lambda: _env_bool("FACESWAP_VIDEO_SLIM_MODULES", False)
    )
    video_scene_cut_threshold: float = field(
        default_factory=lambda: _env_float("FACESWAP_VIDEO_SCENE_CUT_THRESHOLD", 0.45)
    )
    video_similarity_post_swap: bool = field(
        default_factory=lambda: _env_bool("FACESWAP_VIDEO_SIMILARITY_POST_SWAP", True)
    )
    cv_num_threads: int = field(
        default_factory=lambda: max(0, _env_int("FACESWAP_CV_NUM_THREADS", 1))
    )
    allow_missing_source_face: bool = False
    allow_asset_download: bool = False

    def effective_model_root(self) -> Path:
        return self.model_dir if self.model_dir is not None else self.model_root

    def _gate_consent(self) -> None:
        if not self.consent_confirmed:
            raise FaceSwapError("Consent gate failed: set consent_confirmed=True or FACESWAP_CONSENT=1.")

    def _gate_noncommercial_research(self) -> None:
        if not self.noncommercial_research_confirmed:
            raise FaceSwapError(
                "Research gate failed: set noncommercial_research_confirmed=True or FACESWAP_RESEARCH=1."
            )

    def _gate_approved_inputs_nonempty(self) -> None:
        if not {p.resolve() for p in self.approved_inputs}:
            raise FaceSwapError("Approved inputs gate failed: approved_inputs is empty.")

    def _gate_engine_valid(self) -> None:
        if self.engine not in VALID_ENGINES:
            raise FaceSwapError(f"Unsupported engine: {self.engine!r}")

    def _gate_backend_valid(self) -> None:
        if self.backend not in VALID_BACKENDS:
            raise FaceSwapError(f"Unsupported backend: {self.backend!r}")

    def _gate_input_approved(self, item: Path) -> None:
        approved = {p.resolve() for p in self.approved_inputs}
        if item.resolve() not in approved:
            raise FaceSwapError(f"Input {item} is not in approved_inputs.")

    def validate(self, inputs: Iterable[Path] | None = None) -> None:
        self._gate_consent()  # GATE: consent
        self._gate_noncommercial_research()  # GATE: noncommercial_research
        self._gate_approved_inputs_nonempty()  # GATE: approved_inputs_nonempty
        self._gate_engine_valid()  # GATE: engine_valid
        self._gate_backend_valid()  # GATE: backend_valid
        if inputs is not None:
            for item in inputs:
                self._gate_input_approved(item)  # GATE: input_approved

    def inswapper_candidates(self) -> list[Path]:
        root = self.effective_model_root().expanduser()
        home_insightface = Path.home() / ".insightface"
        return [
            root / self.inswapper_filename,
            root / self.model_name / self.inswapper_filename,
            root / "models" / self.model_name / self.inswapper_filename,
            root / "models" / "models" / self.model_name / self.inswapper_filename,
            home_insightface / "models" / self.inswapper_filename,
            home_insightface / "models" / self.model_name / self.inswapper_filename,
        ]

    def inswapper_path(self) -> Path:
        """Probe candidate paths first, verify SHA-256 on existing files, else raise."""
        asset = _resolve_inswapper_asset()
        for candidate in self.inswapper_candidates():
            if candidate.is_file():
                _gate_inswapper_sha256(candidate, asset.sha256)  # GATE: inswapper_sha256
                return candidate
        raise FaceSwapError(
            f"Missing verified inswapper weights; checked {self.inswapper_candidates()[0]}"
        )


def ensure_inswapper(config: Config) -> Path:
    """Probe candidate paths before downloading canonical inswapper asset."""
    asset = _resolve_inswapper_asset()
    for candidate in config.inswapper_candidates():
        if candidate.is_file():
            _gate_ensure_inswapper_sha256(candidate, asset.sha256)  # GATE: ensure_inswapper_sha256
            return candidate
    return fetch_asset(
        asset,
        config.effective_model_root(),
        allow_download=config.allow_asset_download,
    )


def load_config() -> Config:
    return Config()