"""Video face-swap extension: per-frame inswapper with tracking + audio passthrough.

Reuses the still-image modules unchanged: FaceDetector (buffalo_l),
build_identity (ArcFace centroid from reference folder), InswapperEngine.
Per frame: detect faces, pick the tracked/largest face, swap, write frame.
Frames with no face pass through untouched (counted in stats).
Audio is copied from the source with ffmpeg when present.
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from config import Config, FaceSwapError
from face_detect import FaceDetector
from face_embed import build_identity, similarity
from swap_engine import InswapperEngine

log = logging.getLogger("faceswap")


def _pick_face(faces, prev_center):
    """Largest face, biased to stay on the previously tracked face."""
    def score(f):
        x1, y1, x2, y2 = f.bbox
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if prev_center is None:
            return area
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        dist = ((cx - prev_center[0]) ** 2 + (cy - prev_center[1]) ** 2) ** 0.5
        return area / (1.0 + dist / 100.0)
    return max(faces, key=score)


def swap_video(cfg: Config, video_path: Path, output_path: Path,
               max_seconds: float | None = None) -> dict:
    cfg.validate()
    if cfg.engine != "inswapper":
        raise FaceSwapError("Video path uses the inswapper engine (CPU).")
    video_path, output_path = Path(video_path), Path(output_path)
    if not video_path.is_file():
        raise FaceSwapError(f"Video not found: {video_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    detector = FaceDetector(cfg.model_dir)
    identity = build_identity(detector, cfg.reference_dir, cfg.max_references)
    engine = InswapperEngine(cfg)
    engine.load()
    log.info("MODEL_READY engine=inswapper (CPU) video")
    source = SimpleNamespace(normed_embedding=identity.normed_embedding)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FaceSwapError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frames = int(max_seconds * fps) if max_seconds else None
    log.info("VIDEO_IN %s %dx%d fps=%.2f frames=%d", video_path.name, width, height, fps, total)

    silent = output_path.with_name(output_path.stem + "_silent.mp4")
    writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise FaceSwapError("Cannot open video writer (mp4v).")

    started, idx, swapped, no_face = time.time(), 0, 0, 0
    prev_center, sims = None, []
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (max_frames and idx >= max_frames):
                break
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            faces = detector.detect(image)
            if not faces:
                no_face += 1
                writer.write(frame)
            else:
                face = _pick_face(faces, prev_center)
                x1, y1, x2, y2 = face.bbox
                prev_center = ((x1 + x2) / 2, (y1 + y2) / 2)
                out = engine.model.get(frame, face, source, paste_back=True)
                writer.write(out)
                swapped += 1
                if idx % max(1, int(fps)) == 0:  # sample similarity ~1/sec
                    check = detector.detect(Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)))
                    if check:
                        sims.append(round(similarity(_pick_face(check, prev_center), identity), 3))
            idx += 1
            if idx % 100 == 0:
                log.info("VIDEO_PROGRESS frame=%d/%d swapped=%d no_face=%d", idx, total, swapped, no_face)
    finally:
        cap.release()
        writer.release()

    # Mux original audio back in when ffmpeg + an audio stream exist.
    final = silent
    if shutil.which("ffmpeg"):
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
             "stream=index", "-of", "csv=p=0", str(video_path)],
            capture_output=True, text=True)
        if probe.stdout.strip():
            muxed = output_path
            cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(silent), "-i", str(video_path),
                   "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                   "-c:a", "aac", "-shortest", str(muxed)]
            if subprocess.run(cmd).returncode == 0 and muxed.is_file():
                final = muxed
                silent.unlink(missing_ok=True)
            else:
                log.warning("Audio mux failed; keeping silent video")
        else:
            silent.replace(output_path)
            final = output_path
    else:
        silent.replace(output_path)
        final = output_path

    stats = {"ai_generated": True, "engine": "inswapper (CPU) video",
             "source": video_path.name, "output": final.name,
             "width": width, "height": height, "fps": round(fps, 2),
             "frames": idx, "frames_swapped": swapped, "frames_no_face": no_face,
             "references": identity.sources,
             "similarity_samples": sims,
             "similarity_mean": round(float(np.mean(sims)), 3) if sims else None,
             "seconds": round(time.time() - started, 1)}
    final.with_suffix(".json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    log.info("VIDEO_SWAP_OK %s frames=%d swapped=%d no_face=%d sim_mean=%s",
             final.name, idx, swapped, no_face, stats["similarity_mean"])
    return {"path": final, "stats": stats}
