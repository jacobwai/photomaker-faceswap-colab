"""Video face-swap with gates, tracking resets, post-swap gating, and legacy sidecar keys."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import Config, sha256_file
from .face_detect import DetectedFace, detect_faces, ensure_models, estimate_age, propagate_face
from .labelling import label_frame
from .swap_engine import SwapEngine


@dataclass
class VideoResult:
    output_path: Path
    sidecar_path: Path
    total_frames: int = 0
    swapped_frames: int = 0
    no_face_frames: int = 0
    refused_frames: int = 0
    similarity_samples: list[float] = field(default_factory=list)
    pre_swap_similarity_samples: list[float] = field(default_factory=list)
    elapsed_sec: float = 0.0
    frame_times_sec: list[float] = field(default_factory=list)
    keyframe_detections: int = 0
    propagated_frames: int = 0
    scene_cuts: int = 0
    mux_failed: bool = False
    mux_error: str | None = None

    @property
    def similarity_mean(self) -> float | None:
        if not self.similarity_samples:
            return None
        return float(np.mean(self.similarity_samples))


def _mux_audio(silent_video: Path, source_video: Path, output: Path) -> tuple[bool, str | None]:
    """Mux audio with ffmpeg; on failure or missing binary, fall back to silent video."""
    cmd = [
        "ffmpeg", "-y",
        "-i", str(silent_video),
        "-i", str(source_video),
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "copy", "-c:a", "aac", "-shortest",
        str(output),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            err = proc.stderr[-2000:]
            silent_video.replace(output)
            return True, err
        silent_video.unlink(missing_ok=True)
        return False, None
    except Exception as exc:
        silent_video.replace(output)
        return True, str(exc)


def _select_face(faces: list[DetectedFace], prev_center: tuple[float, float] | None):
    if not faces:
        return None
    if prev_center is None:
        return faces[0]
    return min(
        faces,
        key=lambda f: (f.center[0] - prev_center[0]) ** 2
        + (f.center[1] - prev_center[1]) ** 2,
    )


def _hist_diff(prev_hist: np.ndarray | None, curr_bgr: np.ndarray) -> tuple[float, np.ndarray]:
    gray = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
    cv2.normalize(hist, hist)
    if prev_hist is None:
        return 0.0, hist
    dist = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
    return dist, hist


def swap_video(
    source_image: Path,
    target_video: Path,
    output_video: Path,
    config: Config,
    *,
    max_seconds: float | None = None,
    references: list[str] | None = None,
) -> VideoResult:
    started = time.monotonic()
    config.validate([source_image, target_video])

    if config.cv_num_threads > 0:
        cv2.setNumThreads(config.cv_num_threads)

    ensure_models(config)
    engine = SwapEngine(config)

    source_bgr = cv2.imread(str(source_image))
    source_faces = detect_faces(
        source_bgr, config=config, allowed_modules=None, det_size=config.det_size
    )
    has_source_face = len(source_faces) == 1
    if not has_source_face and not config.allow_missing_source_face:
        raise ValueError(f"Source image must contain exactly one face, got {len(source_faces)}")
    source_face = source_faces[0] if has_source_face else None
    if source_face is not None and source_face.age < config.min_age:
        raise ValueError("Source face estimated below minimum age; refusing.")

    cap = cv2.VideoCapture(str(target_video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {target_video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_frames = int(max_seconds * fps) if max_seconds is not None and max_seconds > 0 else None

    output_video.parent.mkdir(parents=True, exist_ok=True)
    silent = output_video.with_suffix(".silent.mp4")
    writer = cv2.VideoWriter(
        str(silent), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    result = VideoResult(output_path=output_video, sidecar_path=output_video.with_suffix(".json"))

    allowed_mods = ["detection", "recognition"] if config.video_slim_modules else None
    interval = max(1, int(config.video_detect_interval))
    every = max(0, int(config.video_similarity_every))

    prev_center: tuple[float, float] | None = None
    prev_face: DetectedFace | None = None
    prev_hist: np.ndarray | None = None
    cached_age_ok: bool | None = None
    similarity_mode = (
        "post_swap_detect" if config.video_similarity_post_swap else "pre_swap_telemetry_only"
    )
    ref_list = references if references is not None else [source_image.name]

    try:
        while True:
            if max_frames is not None and result.total_frames >= max_frames:
                break
            t0 = time.monotonic()
            ok, frame = cap.read()
            if not ok:
                break
            result.total_frames += 1

            cut_dist, curr_hist = _hist_diff(prev_hist, frame)
            scene_cut = prev_hist is not None and cut_dist >= config.video_scene_cut_threshold
            if scene_cut:
                result.scene_cuts += 1
                prev_face = None
                prev_center = None
                cached_age_ok = None

            need_full_detect = (
                prev_face is None
                or scene_cut
                or interval == 1
                or ((result.total_frames - 1) % interval == 0)
            )

            if need_full_detect:
                faces = detect_faces(
                    frame,
                    config=config,
                    allowed_modules=allowed_mods,
                    det_size=config.video_det_size,
                )
                result.keyframe_detections += 1
                if not faces:
                    result.no_face_frames += 1
                    prev_face = None
                    prev_center = None
                    cached_age_ok = None
                    prev_hist = curr_hist
                    writer.write(label_frame(frame, visible=config.visible_label))
                    result.frame_times_sec.append(time.monotonic() - t0)
                    continue
                if config.require_single_face and len(faces) > 1:
                    result.refused_frames += 1
                    prev_hist = curr_hist
                    writer.write(label_frame(frame, visible=config.visible_label))
                    result.frame_times_sec.append(time.monotonic() - t0)
                    continue
                face = _select_face(faces, prev_center)
                assert face is not None
                age = face.age if face.age >= 0 else estimate_age(frame, face, config)
                cached_age_ok = age >= config.min_age
                if not cached_age_ok:
                    result.refused_frames += 1
                    prev_face = face
                    prev_center = face.center
                    prev_hist = curr_hist
                    writer.write(label_frame(frame, visible=config.visible_label))
                    result.frame_times_sec.append(time.monotonic() - t0)
                    continue
            else:
                if prev_center is not None and prev_face is not None:
                    face = propagate_face(prev_face, 0.0, 0.0, frame.shape[:2])
                    result.propagated_frames += 1
                    if cached_age_ok is False:
                        result.refused_frames += 1
                        prev_hist = curr_hist
                        writer.write(label_frame(frame, visible=config.visible_label))
                        result.frame_times_sec.append(time.monotonic() - t0)
                        continue
                else:
                    result.no_face_frames += 1
                    prev_hist = curr_hist
                    writer.write(label_frame(frame, visible=config.visible_label))
                    result.frame_times_sec.append(time.monotonic() - t0)
                    continue

            if source_face is None:
                result.refused_frames += 1
                prev_face = face
                prev_center = face.center
                prev_hist = curr_hist
                writer.write(label_frame(frame, visible=config.visible_label))
                result.frame_times_sec.append(time.monotonic() - t0)
                continue

            swapped = engine.swap(frame, face, source_face)
            prev_face = face
            prev_center = face.center
            prev_hist = curr_hist

            pre_sim = float(np.dot(face.normed_embedding, source_face.normed_embedding))
            if every == 0 or (result.swapped_frames + 1) % every == 0:
                result.pre_swap_similarity_samples.append(pre_sim)

            if config.video_similarity_post_swap:
                check = detect_faces(
                    swapped,
                    config=config,
                    allowed_modules=("detection", "recognition"),
                    det_size=config.video_det_size,
                )
                if not check:
                    result.refused_frames += 1
                    writer.write(label_frame(frame, visible=config.visible_label))
                    result.frame_times_sec.append(time.monotonic() - t0)
                    continue
                post_sim = float(np.dot(check[0].normed_embedding, source_face.normed_embedding))
                if post_sim < config.similarity_threshold:
                    result.refused_frames += 1
                    writer.write(label_frame(frame, visible=config.visible_label))
                    result.frame_times_sec.append(time.monotonic() - t0)
                    continue
                result.swapped_frames += 1
                if every == 0 or result.swapped_frames % every == 0:
                    result.similarity_samples.append(post_sim)
            else:
                result.swapped_frames += 1
                if every == 0 or result.swapped_frames % every == 0:
                    result.similarity_samples.append(pre_sim)

            writer.write(label_frame(swapped, visible=config.visible_label))
            result.frame_times_sec.append(time.monotonic() - t0)
    finally:
        cap.release()
        writer.release()

    mux_failed, mux_error = _mux_audio(silent, target_video, output_video)
    result.mux_failed = mux_failed
    result.mux_error = mux_error
    result.elapsed_sec = time.monotonic() - started

    frame_times = np.asarray(result.frame_times_sec, dtype=np.float64)
    sidecar = {
        "ai_generated": True,
        "engine": "inswapper (CPU) video",
        "source": target_video.name,
        "source_image": str(source_image),
        "output": output_video.name,
        "width": width,
        "height": height,
        "fps": fps,
        "frames": result.total_frames,
        "frames_swapped": result.swapped_frames,
        "frames_no_face": result.no_face_frames,
        "references": ref_list,
        "similarity_samples": result.similarity_samples,
        "pre_swap_similarity_samples": result.pre_swap_similarity_samples,
        "similarity_mean": result.similarity_mean,
        "seconds": result.elapsed_sec,
        "source_sha256": sha256_file(source_image),
        "target_sha256": sha256_file(target_video),
        "total_frames": result.total_frames,
        "swapped_frames": result.swapped_frames,
        "no_face_frames": result.no_face_frames,
        "refused_frames": result.refused_frames,
        "elapsed_sec": result.elapsed_sec,
        "model": config.model_name,
        "similarity_mode": similarity_mode,
        "video_det_size": list(config.video_det_size),
        "video_detect_interval": interval,
        "video_slim_modules": config.video_slim_modules,
        "keyframe_detections": result.keyframe_detections,
        "propagated_frames": result.propagated_frames,
        "scene_cuts": result.scene_cuts,
        "mux_failed": mux_failed,
        "mux_error": mux_error,
        "frame_time_stats": {
            "mean": float(frame_times.mean()) if frame_times.size else 0.0,
            "p50": float(np.percentile(frame_times, 50)) if frame_times.size else 0.0,
            "p95": float(np.percentile(frame_times, 95)) if frame_times.size else 0.0,
        },
    }
    result.sidecar_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return result