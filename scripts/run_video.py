"""CLI: swap a source face into a target video (S3: asset_download_flag fail-closed by default)."""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from faceswap.config import FaceSwapError, load_config, parse_det_size
from faceswap.video import swap_video


def _arg_det_size(raw: str) -> tuple[int, int]:
    try:
        return parse_det_size(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _resolve_reference_source(reference_dir: Path) -> tuple[Path, list[str]]:
    images = sorted(
        p
        for p in reference_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )
    if not images:
        raise FaceSwapError(f"No reference images found in {reference_dir}.")
    try:
        from faceswap import face_embed  # type: ignore[import-not-found]

        if hasattr(face_embed, "build_identity"):
            face_embed.build_identity(images)
    except ImportError:
        pass
    warnings.warn(
        "FACESWAP_REFERENCE_DIR identity fallback is deprecated; pass --source <image>.",
        DeprecationWarning,
        stacklevel=2,
    )
    return images[0], [p.name for p in images]


def _gate_cli_asset_download(flag: bool) -> bool:
    return bool(flag)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Video face-swap (CPU)")
    parser.add_argument("clip", nargs="?", help="Target video (legacy positional)")
    parser.add_argument("-o", "--output", default=None, help="Output video path")
    parser.add_argument("--source", default=None, help="Source face image")
    parser.add_argument("--target", default=None, help="Target video")
    parser.add_argument("--model-dir", type=Path, default=None, help="Local model root override")
    parser.add_argument("--allow-asset-download", action="store_true")
    parser.add_argument("--max-seconds", type=float, default=None, help="Cap duration")
    parser.add_argument("--similarity-threshold", type=float, default=None)
    parser.add_argument("--min-age", type=int, default=None)
    parser.add_argument("--allow-multiple-faces", action="store_true")
    parser.add_argument("--video-det-size", type=_arg_det_size, default=None)
    parser.add_argument("--detect-interval", type=int, default=None)
    parser.add_argument("--slim-modules", action="store_true")
    parser.add_argument("--similarity-post-swap", action="store_true")
    parser.add_argument("--pre-swap-telemetry-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config()
    config.engine = "inswapper"

    if args.model_dir is not None:
        config.model_dir = args.model_dir
        config.model_root = args.model_dir

    target_raw = args.target or args.clip
    if not target_raw:
        raise SystemExit("Target video required via positional <clip.mp4> or --target.")
    target_path = Path(target_raw)

    references: list[str] | None = None
    if args.source:
        source_path = Path(args.source)
        references = [source_path.name]
    elif config.reference_dir.is_dir():
        source_path, references = _resolve_reference_source(config.reference_dir)
    else:
        raise SystemExit("--source image is required when FACESWAP_REFERENCE_DIR does not exist.")

    output_path = (
        Path(args.output) if args.output else (config.output_dir / f"{target_path.stem}_swap.mp4")
    )

    if args.similarity_threshold is not None:
        config.similarity_threshold = args.similarity_threshold
    if args.min_age is not None:
        config.min_age = args.min_age
    if args.allow_multiple_faces:
        config.require_single_face = False
    if args.video_det_size is not None:
        config.video_det_size = args.video_det_size
    if args.detect_interval is not None:
        config.video_detect_interval = max(1, args.detect_interval)
    if args.slim_modules:
        config.video_slim_modules = True
    if args.similarity_post_swap:
        config.video_similarity_post_swap = True
    if args.pre_swap_telemetry_only:
        config.video_similarity_post_swap = False

    config.approved_inputs = (source_path, target_path)
    config.allow_asset_download = _gate_cli_asset_download(args.allow_asset_download)  # GATE: asset_download_flag

    result = swap_video(
        source_path,
        target_path,
        output_path,
        config,
        max_seconds=args.max_seconds,
        references=references,
    )
    print(f"Wrote {result.output_path} sidecar={result.sidecar_path}")
    print(
        f"frames={result.total_frames} swapped={result.swapped_frames} "
        f"no_face={result.no_face_frames} refused={result.refused_frames} "
        f"similarity_mean={result.similarity_mean} elapsed={result.elapsed_sec:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())