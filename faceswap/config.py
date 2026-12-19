"""Settings, model sources and the shared error type."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DRIVE = Path("/content/drive/MyDrive")
RELEASE = "https://github.com/deepinsight/insightface/releases/download/model-zoo"


class FaceSwapError(RuntimeError):
    """Expected, user-fixable failure."""


@dataclass(frozen=True)
class Asset:
    url: str
    sha256: str


# Licence: InsightFace model packs are for NON-COMMERCIAL RESEARCH only.
BUFFALO_L = Asset(f"{RELEASE}/buffalo_l.zip",
                  "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f")
# Licence: non-commercial; inswapper licensing via <your-email>
INSWAPPER = Asset(f"{RELEASE}/inswapper_128.onnx",
                  "e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af")

DEFAULT_PROMPT = (
    "waist-up portrait photo of an adult, crew-neck top and tailored jacket, fully clothed, "
    "natural skin texture with visible pores, soft window light, relaxed neutral expression"
)
DEFAULT_NEGATIVE = (
    "plastic skin, waxy skin, airbrushed, over-smoothed, doll-like, cgi, 3d render, "
    "beauty filter, oversharpened, deformed eyes, mismatched pupils, extra teeth, blurry, "
    "watermark, text, nudity, revealing clothing"
)


@dataclass
class Config:
    reference_dir: Path = DRIVE / "photomaker-reference/face"
    prompt_dir: Path = DRIVE / "photomaker-reference"
    target_path: Path = DRIVE / "photomaker-reference/target.jpg"
    output_dir: Path = DRIVE / "face-swap-output"
    model_dir: Path = Path("/content/models")

    engine: str = "diffusion"   # "diffusion" (TPU) or "inswapper" (CPU only)
    backend: str = "torchtpu"   # explicit: "torchtpu", "xla" (legacy), "cpu" (debug)
    compile: bool = False       # Copilot check: start eager, compile only after smoke test

    width: int = 832
    height: int = 1024
    steps: int = 35             # denoising steps actually run
    cfg: float = 5.0
    seed: int = 42
    strength: float = 0.75      # higher = more identity change, less target structure
    ip_scale: float = 0.8       # reference face influence
    mask_padding: int = 64      # context around the face crop, in pixels
    color_match: float = 0.5    # 0 = off, 1 = full
    max_references: int = 4
    visible_label: bool = True  # small "AI-generated" tag; PNG metadata is always written
    consent_confirmed: bool = False
    noncommercial_research_confirmed: bool = False  # InsightFace weights licence
    approved_inputs: tuple[Path, ...] = ()          # explicitly reviewed input files
    min_output_similarity: float | None = None      # calibrated identity floor

    # Hugging Face sources
    sdxl_model: str = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"  # OpenRAIL++-M
    sdxl_variant: str | None = "fp16"
    ip_adapter_repo: str = "h94/IP-Adapter"                               # Apache-2.0
    nsfw_model: str = "Falconsai/nsfw_image_detection"                    # Apache-2.0

    def validate(self) -> None:
        if not self.consent_confirmed:
            raise FaceSwapError(
                "Set consent_confirmed=True only if every person shown has agreed to this use.")
        if self.engine not in ("diffusion", "inswapper"):
            raise FaceSwapError(f"Unknown engine: {self.engine}")
        if not self.noncommercial_research_confirmed or not self.approved_inputs:
            raise FaceSwapError("Confirm permitted research use and approve input files.")
        if self.backend not in ("torchtpu", "xla", "cpu"):
            raise FaceSwapError(f"Unknown backend: {self.backend}")
        if self.width <= 0 or self.height <= 0 or self.width % 8 or self.height % 8:
            raise FaceSwapError("width and height must be multiples of 8")
        if not 0 < self.strength <= 1 or self.steps < 1:
            raise FaceSwapError("Need 0 < strength <= 1 and steps >= 1")
        if self.max_references < 1:
            raise FaceSwapError("max_references must be >= 1")
