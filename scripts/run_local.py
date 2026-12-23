"""Run one still-image face swap or body-part swap locally.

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
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "faceswap"))

REGION_FOLDERS = {
    "left_arm": "arms",
    "right_arm": "arms",
    "left_hand": "hands",
    "right_hand": "hands",
    "left_leg": "legs",
    "right_leg": "legs",
    "hair": "hair",
}

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def env_path(name, default):
    return Path(os.environ.get(name, default))


def _find_source_image(folder: Path, target_path: Path) -> Path:
    candidates = sorted(
        p
        for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTS
        and not p.name.endswith("_mask.png")
        and p.resolve() != target_path.resolve()
    )
    if not candidates:
        raise FileNotFoundError(f"No source image found in {folder}")
    return candidates[0]


def _mask_path_for(image_path: Path) -> Path:
    return image_path.with_name(f"{image_path.stem}_mask.png")


def _run_face() -> None:
    from config import Config
    from drive_io import setup_logging
    from pipeline import FaceSwapPipeline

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
        consent_confirmed=os.environ.get("FACESWAP_CONSENT") == "1",
        noncommercial_research_confirmed=os.environ.get("FACESWAP_RESEARCH") == "1",
        approved_inputs=(target,),
        min_output_similarity=0.35,
    )
    cfg.validate()
    result = FaceSwapPipeline(cfg).run_single()
    print("RESULT_PATH", result["path"])
    print("RESULT_META", result["meta"])


def _run_body(synthetic: bool) -> None:
    try:
        from drive_io import setup_logging
    except Exception:
        setup_logging = None
    if callable(setup_logging):
        try:
            setup_logging()
        except Exception:
            pass

    import cv2
    import numpy as np
    from bodyswap import SwapConfig, swap_body_part

    region = os.environ.get("BODYSWAP_REGION", "left_arm")
    cfg = SwapConfig(
        region=region,
        consent_verified=os.environ.get("BODYSWAP_CONSENT") == "1",
        research_context=os.environ.get("BODYSWAP_RESEARCH") == "1",
        approved_input=os.environ.get("BODYSWAP_APPROVED") == "1",
    )

    ref_root = env_path("BODYSWAP_REFERENCE_DIR", ROOT / "data" / "photomaker-reference")
    target_path = env_path("BODYSWAP_TARGET", ref_root / "target.jpg")
    target_mask_path = env_path("BODYSWAP_TARGET_MASK", _mask_path_for(target_path))
    output_path = env_path("BODYSWAP_OUTPUT", ROOT / "face-swap-output" / "bodyswap.png")

    if synthetic:
        h, w = 256, 256
        source_img = np.full((h, w, 3), (40, 120, 200), dtype=np.uint8)
        target_img = np.full((h, w, 3), (180, 180, 180), dtype=np.uint8)
        source_mask = np.zeros((h, w), dtype=np.uint8)
        target_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(source_mask, (w // 2, h // 2), (60, 90), 0, 0, 360, 255, -1)
        cv2.ellipse(target_mask, (w // 2, h // 2), (60, 90), 0, 0, 360, 255, -1)
        source_path_str = "<synthetic>"
    else:
        if region == "torso_clothing":
            source_env = os.environ.get("BODYSWAP_SOURCE", "").strip()
            if not source_env:
                raise ValueError(
                    "BODYSWAP_SOURCE is required when BODYSWAP_REGION=torso_clothing"
                )
            source_path = Path(source_env)
        else:
            folder_name = REGION_FOLDERS.get(region)
            if folder_name is None:
                source_path = _find_source_image(ref_root, target_path)
            else:
                source_path = _find_source_image(ref_root / folder_name, target_path)

        source_mask_path = _mask_path_for(source_path)

        source_img = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        target_img = cv2.imread(str(target_path), cv2.IMREAD_COLOR)
        source_mask = cv2.imread(str(source_mask_path), cv2.IMREAD_GRAYSCALE)
        target_mask = cv2.imread(str(target_mask_path), cv2.IMREAD_GRAYSCALE)

        if source_img is None:
            raise FileNotFoundError(f"Failed to load source image: {source_path}")
        if target_img is None:
            raise FileNotFoundError(f"Failed to load target image: {target_path}")
        if source_mask is None:
            raise FileNotFoundError(f"Failed to load source mask: {source_mask_path}")
        if target_mask is None:
            raise FileNotFoundError(f"Failed to load target mask: {target_mask_path}")

        source_path_str = str(source_path)

    blended = swap_body_part(source_img, source_mask, target_img, target_mask, cfg)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), blended):
        raise IOError(f"Failed to write output image: {output_path}")

    meta = {
        "mode": "body",
        "region": region,
        "synthetic": synthetic,
        "source": source_path_str,
        "target": str(target_path),
        "output": str(output_path),
    }
    sidecar_path = output_path.with_suffix(".json")
    sidecar_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("RESULT_PATH", str(output_path))
    print("RESULT_META", meta)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run local face swap or body swap.")
    parser.add_argument(
        "mode",
        nargs="?",
        default="face",
        choices=("face", "body"),
        help="Execution mode: face (default) or body.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate synthetic ellipse inputs (only valid with body).",
    )
    return parser.parse_args(argv)


def main():
    args = parse_args()
    if args.synthetic and args.mode != "body":
        raise ValueError("--synthetic is only valid with body mode")
    if args.mode == "face":
        _run_face()
    else:
        _run_body(synthetic=args.synthetic)


if __name__ == "__main__":
    main()
