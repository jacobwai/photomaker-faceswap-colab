"""Run a video face swap locally (CPU inswapper, per frame, audio preserved).

Usage: python scripts/run_video.py <clip.mp4> [-o out.mp4] [--max-seconds N]
Reference/output/model dirs follow the same FACESWAP_* env vars as
run_local.py. Confirm FACESWAP_CONSENT=1 and FACESWAP_RESEARCH=1 for your
own inputs before running.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "faceswap"))

from config import Config
from drive_io import setup_logging
from video import swap_video


def env_path(name, default):
    return Path(os.environ.get(name, default))


def main():
    ap = argparse.ArgumentParser(description="Video face-swap (inswapper, CPU)")
    ap.add_argument("video", help="input clip, e.g. target.mp4")
    ap.add_argument("-o", "--output", help="output mp4 (default: face-swap-output/<stem>_faceswap.mp4)")
    ap.add_argument("--max-seconds", type=float, default=None, help="only process first N seconds")
    args = ap.parse_args()

    setup_logging()
    data = ROOT / "data" / "photomaker-reference"
    video = Path(args.video)
    output_dir = env_path("FACESWAP_OUTPUT_DIR", ROOT / "face-swap-output")
    out = Path(args.output) if args.output else output_dir / f"{video.stem}_faceswap.mp4"
    cfg = Config(
        reference_dir=env_path("FACESWAP_REFERENCE_DIR", data / "face"),
        prompt_dir=env_path("FACESWAP_PROMPT_DIR", data),
        target_path=video,
        output_dir=output_dir,
        model_dir=env_path("FACESWAP_MODEL_DIR", ROOT / "models"),
        engine="inswapper",
        backend="cpu",
        consent_confirmed=os.environ.get("FACESWAP_CONSENT") == "1",
        noncommercial_research_confirmed=os.environ.get("FACESWAP_RESEARCH") == "1",
        approved_inputs=(video,),
        min_output_similarity=0.35,
    )
    result = swap_video(cfg, video, out, max_seconds=args.max_seconds)
    print("RESULT_PATH", result["path"])
    print("RESULT_STATS", result["stats"])


if __name__ == "__main__":
    main()
