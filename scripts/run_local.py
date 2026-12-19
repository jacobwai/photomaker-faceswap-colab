"""Run one still-image face swap locally (CPU inswapper, no text prompt).

Layout (all overridable by env vars):
  FACESWAP_REFERENCE_DIR  folder of reference face photos (one face each)
  FACESWAP_PROMPT_DIR     folder holding input_prompt.md / input_negative.md
  FACESWAP_TARGET         target image to swap into
  FACESWAP_OUTPUT_DIR     where PNG + JSON sidecar are written
  FACESWAP_MODEL_DIR      model cache (buffalo_l, inswapper_128.onnx)
Defaults are repo-relative: data/photomaker-reference/{face,target.jpg},
face-swap-output/, models/.

Before running, confirm the gates below for your own inputs: everyone shown
has consented, InsightFace weights are used for non-commercial research
only, and the target is an explicitly approved input.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "faceswap"))

from config import Config
from drive_io import setup_logging
from pipeline import FaceSwapPipeline


def env_path(name, default):
    return Path(os.environ.get(name, default))


def main():
    setup_logging()
    data = ROOT / "data" / "photomaker-reference"
    target = env_path("FACESWAP_TARGET", data / "target.jpg")
    cfg = Config(
        reference_dir=env_path("FACESWAP_REFERENCE_DIR", data / "face"),
        prompt_dir=env_path("FACESWAP_PROMPT_DIR", data),
        target_path=target,
        output_dir=env_path("FACESWAP_OUTPUT_DIR", ROOT / "face-swap-output"),
        model_dir=env_path("FACESWAP_MODEL_DIR", ROOT / "models"),
        engine="inswapper",
        backend="cpu",
        # Confirm these for your own run; they default off in the notebook.
        consent_confirmed=os.environ.get("FACESWAP_CONSENT") == "1",
        noncommercial_research_confirmed=os.environ.get("FACESWAP_RESEARCH") == "1",
        approved_inputs=(target,),
        min_output_similarity=0.35,
    )
    cfg.validate()
    result = FaceSwapPipeline(cfg).run_single()
    print("RESULT_PATH", result["path"])
    print("RESULT_META", result["meta"])


if __name__ == "__main__":
    main()
