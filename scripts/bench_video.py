"""Synthetic CPU benchmark for video face-swap (no real faces or user media)."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from faceswap.config import Config, load_config, parse_det_size, resolve_model_layout
from faceswap.face_detect import detect_faces
from faceswap.video import swap_video


def _onnxruntime_version() -> str:
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]

        return str(getattr(ort, "__version__", "unknown"))
    except Exception:
        return "unavailable"


def _arg_det_size(raw: str) -> tuple[int, int]:
    try:
        return parse_det_size(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _make_synthetic_video(path: Path, frames: int, w: int, h: int, fps: float = 25.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    rng = np.random.default_rng(42)
    try:
        for i in range(frames):
            img = np.zeros((h, w, 3), dtype=np.uint8)
            img[:, :, 0] = (i * 7) % 256
            cx = int((0.25 + 0.5 * ((i % 30) / 30.0)) * w)
            cy = int(0.5 * h)
            if i % 5 != 4:
                cv2.circle(img, (cx, cy), min(w, h) // 6, (220, 180, 120), -1)
                cv2.rectangle(img, (cx - 40, cy - 20), (cx + 40, cy + 20), (40, 200, 90), 2)
            else:
                img[:] = rng.integers(0, 16, size=(h, w, 3), dtype=np.uint8)
            writer.write(img)
    finally:
        writer.release()


def _default_local_model_root() -> Path:
    env_root = os.environ.get("FACESWAP_MODEL_DIR") or os.environ.get("FACESWAP_MODEL_ROOT")
    if env_root:
        return Path(env_root)
    repo_models = Path(__file__).resolve().parent.parent / "models"
    if repo_models.exists():
        return repo_models
    return Path("models")


def _enable_bench_consent(cfg: Config) -> None:
    cfg.consent_confirmed = True


def _enable_bench_research(cfg: Config) -> None:
    cfg.noncommercial_research_confirmed = True


def _enable_bench_asset_download(cfg: Config, allow_download: bool) -> None:
    cfg.allow_asset_download = bool(allow_download)


def main() -> int:
    parser = argparse.ArgumentParser(description="Synthetic video face-swap benchmark.")
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--det-size", type=_arg_det_size, default=(640, 640))
    parser.add_argument("--detect-interval", type=int, default=1)
    parser.add_argument("--slim-modules", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--allow-asset-download", action="store_true")
    parser.add_argument("--stage-only-detect", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config()
    model_root = args.model_dir if args.model_dir is not None else _default_local_model_root()
    cfg.model_dir = model_root
    cfg.model_root = model_root
    cfg.video_det_size = args.det_size
    cfg.video_detect_interval = max(1, args.detect_interval)
    cfg.video_slim_modules = args.slim_modules
    _enable_bench_consent(cfg)
    _enable_bench_research(cfg)
    _enable_bench_asset_download(cfg, args.allow_asset_download)
    cfg.allow_missing_source_face = True

    layout = resolve_model_layout(model_root, model_name=cfg.model_name)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        target = tmp_path / "synth_target.mp4"
        source = tmp_path / "synth_source.png"
        out = tmp_path / "synth_out.mp4"
        _make_synthetic_video(target, args.frames, args.width, args.height)
        cv2.imwrite(str(source), np.full((256, 256, 3), 128, dtype=np.uint8))
        cfg.approved_inputs = (source, target)

        if args.stage_only_detect:
            cap = cv2.VideoCapture(str(target))
            times = []
            detections = 0
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    t0 = time.monotonic()
                    faces = detect_faces(
                        frame,
                        config=cfg,
                        allowed_modules=["detection", "recognition"] if cfg.video_slim_modules else None,
                        det_size=args.det_size,
                    )
                    times.append(time.monotonic() - t0)
                    detections += len(faces)
            finally:
                cap.release()
            arr = np.asarray(times, dtype=np.float64)
            report = {
                "mode": "stage_only_detect",
                "swap_path_exercised": False,
                "note": "Synthetic shapes yield 0 faces; swap_engine is not exercised.",
                "model_root": str(model_root),
                "resolved_model_dir": str(layout.model_dir) if layout.model_dir else None,
                "resolved_app_root": str(layout.app_root),
                "frames": len(times),
                "resolution": f"{args.width}x{args.height}",
                "det_size": list(args.det_size),
                "slim_modules": cfg.video_slim_modules,
                "detections": detections,
                "sec_per_frame_mean": float(arr.mean()) if arr.size else 0.0,
                "sec_per_frame_p50": float(np.percentile(arr, 50)) if arr.size else 0.0,
                "sec_per_frame_p95": float(np.percentile(arr, 95)) if arr.size else 0.0,
                "python": sys.version.split()[0],
                "onnxruntime": _onnxruntime_version(),
                "platform": platform.platform(),
            }
            if args.json_out:
                args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report, indent=2))
            return 0

        res = swap_video(source, target, out, cfg)
        sidecar = json.loads(res.sidecar_path.read_text(encoding="utf-8"))
        report = {
            "mode": "end_to_end",
            "swap_path_exercised": res.swapped_frames > 0,
            "note": "Synthetic grey source has no face; swapped_frames=0 is honest.",
            "model_root": str(model_root),
            "resolved_model_dir": str(layout.model_dir) if layout.model_dir else None,
            "resolved_app_root": str(layout.app_root),
            "frames": res.total_frames,
            "resolution": f"{args.width}x{args.height}",
            "total_wall_sec": res.elapsed_sec,
            "sec_per_frame_stats": sidecar["frame_time_stats"],
            "swapped_frames": res.swapped_frames,
            "no_face_frames": res.no_face_frames,
            "refused_frames": res.refused_frames,
            "similarity_mean": res.similarity_mean,
            "similarity_mode": sidecar.get("similarity_mode"),
            "mux_failed": sidecar.get("mux_failed"),
            "config": {
                "det_size": list(args.det_size),
                "detect_interval": cfg.video_detect_interval,
                "slim_modules": cfg.video_slim_modules,
                "cv_num_threads": cfg.cv_num_threads,
            },
            "python": sys.version.split()[0],
            "onnxruntime": _onnxruntime_version(),
            "platform": platform.platform(),
        }
        if args.json_out:
            args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())