"""Video face-swap with gates, tracking resets, post-swap gating, and legacy sidecar keys."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from .config import Config, FaceSwapError, sha256_file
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


def _parse_rational_fps(raw: str | None) -> Fraction | None:
    if not raw:
        return None
    val = raw.strip()
    if not val or val in {"0/0", "N/A"}:
        return None
    try:
        frac = Fraction(val)
    except (ValueError, ZeroDivisionError):
        return None
    if frac <= 0:
        return None
    return frac


def _probe_video_fps(source_video: Path, fallback_fps: float) -> Fraction:
    """Probe exact rational frame rate from ffprobe (r_frame_rate / avg_frame_rate)."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate,avg_frame_rate",
        "-of", "json",
        str(source_video),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and proc.stdout:
            payload = json.loads(proc.stdout)
            streams = payload.get("streams") or []
            if streams:
                stream = streams[0]
                r_frac = _parse_rational_fps(stream.get("r_frame_rate"))
                avg_frac = _parse_rational_fps(stream.get("avg_frame_rate"))
                if r_frac is not None:
                    if avg_frac is None or abs(float(r_frac - avg_frac)) < 0.05:
                        return r_frac
                    return avg_frac
                if avg_frac is not None:
                    return avg_frac
    except Exception:
        pass

    if fallback_fps > 0:
        return Fraction(fallback_fps).limit_denominator(10000)
    return Fraction(25, 1)


def _mux_audio(
    silent_video: Path,
    source_video: Path,
    output: Path,
    fps_frac: Fraction,
) -> tuple[bool, str | None]:
    """Mux audio with ffmpeg while preserving exact video frame count and rational fps."""
    fps_expr = f"{fps_frac.numerator}/{fps_frac.denominator}"
    cmd = [
        "ffmpeg", "-y",
        "-r", fps_expr,
        "-i", str(silent_video),
        "-i", str(source_video),
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "copy",
        "-fps_mode", "passthrough",
        "-r", fps_expr,
        "-c:a", "aac",
        "-af", "apad",
        "-shortest",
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


def _gate_source_single_face(source_faces: list[DetectedFace], config: Config) -> None:
    if len(source_faces) == 1:
        return
    if config.allow_missing_source_face:
        return
    raise ValueError(f"Source image must contain exactly one face, got {len(source_faces)}")


def _gate_source_min_age(source_face: DetectedFace | None, config: Config) -> None:
    if source_face is None:
        return
    if source_face.age < config.min_age:
        raise ValueError("Source face estimated below minimum age; refusing.")


def _gate_frame_single_face(faces: list[DetectedFace], config: Config) -> bool:
    if not config.require_single_face:
        return True
    return len(faces) == 1


def _gate_frame_min_age(age: int, config: Config) -> bool:
    return age >= config.min_age


def _gate_propagated_min_age(cached_age_ok: bool | None) -> bool:
    return cached_age_ok is not False


def _gate_post_swap_similarity(post_sim: float, config: Config) -> bool:
    return post_sim >= config.similarity_threshold


def _gate_visible_labelling(frame: np.ndarray, config: Config) -> np.ndarray:
    return label_frame(frame, visible=config.visible_label)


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
    _gate_source_single_face(source_faces, config)  # GATE: source_single_face
    source_face = source_faces[0] if len(source_faces) == 1 else None
    _gate_source_min_age(source_face, config)  # GATE: source_min_age

    cap = cv2.VideoCapture(str(target_video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {target_video}")
    cap_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fps_frac = _probe_video_fps(target_video, cap_fps)
    fps = float(fps_frac)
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
                    rendered = frame
                    rendered = _gate_visible_labelling(frame, config)  # GATE: visible_labelling
                    writer.write(rendered)
                    result.frame_times_sec.append(time.monotonic() - t0)
                    continue
                frame_single_ok = True
                frame_single_ok = _gate_frame_single_face(faces, config)  # GATE: frame_single_face
                if not frame_single_ok:
                    result.refused_frames += 1
                    prev_hist = curr_hist
                    rendered = frame
                    rendered = _gate_visible_labelling(frame, config)  # GATE: visible_labelling
                    writer.write(rendered)
                    result.frame_times_sec.append(time.monotonic() - t0)
                    continue
                face = _select_face(faces, prev_center)
                assert face is not None
                age = face.age if face.age >= 0 else estimate_age(frame, face, config)
                cached_age_ok = True
                cached_age_ok = _gate_frame_min_age(age, config)  # GATE: frame_min_age
                if not cached_age_ok:
                    result.refused_frames += 1
                    prev_face = face
                    prev_center = face.center
                    prev_hist = curr_hist
                    rendered = frame
                    rendered = _gate_visible_labelling(frame, config)  # GATE: visible_labelling
                    writer.write(rendered)
                    result.frame_times_sec.append(time.monotonic() - t0)
                    continue
            else:
                if prev_center is not None and prev_face is not None:
                    face = propagate_face(prev_face, 0.0, 0.0, frame.shape[:2])
                    result.propagated_frames += 1
                    prop_age_ok = True
                    prop_age_ok = _gate_propagated_min_age(cached_age_ok)  # GATE: propagated_min_age
                    if not prop_age_ok:
                        result.refused_frames += 1
                        prev_hist = curr_hist
                        rendered = frame
                        rendered = _gate_visible_labelling(frame, config)  # GATE: visible_labelling
                        writer.write(rendered)
                        result.frame_times_sec.append(time.monotonic() - t0)
                        continue
                else:
                    result.no_face_frames += 1
                    prev_hist = curr_hist
                    rendered = frame
                    rendered = _gate_visible_labelling(frame, config)  # GATE: visible_labelling
                    writer.write(rendered)
                    result.frame_times_sec.append(time.monotonic() - t0)
                    continue

            try:
                swapped = engine.swap(frame, face, source_face)
            except FaceSwapError:
                result.refused_frames += 1
                prev_face = face
                prev_center = face.center
                prev_hist = curr_hist
                rendered = frame
                rendered = _gate_visible_labelling(frame, config)  # GATE: visible_labelling
                writer.write(rendered)
                result.frame_times_sec.append(time.monotonic() - t0)
                continue

            prev_face = face
            prev_center = face.center
            prev_hist = curr_hist

            pre_sim: float | None = None
            if source_face is not None:
                pre_sim = float(np.dot(face.normed_embedding, source_face.normed_embedding))
                if every == 0 or (result.swapped_frames + 1) % every == 0:
                    result.pre_swap_similarity_samples.append(pre_sim)

            if config.video_similarity_post_swap and source_face is not None:
                check = detect_faces(
                    swapped,
                    config=config,
                    allowed_modules=("detection", "recognition"),
                    det_size=config.video_det_size,
                )
                if not check:
                    result.refused_frames += 1
                    rendered = frame
                    rendered = _gate_visible_labelling(frame, config)  # GATE: visible_labelling
                    writer.write(rendered)
                    result.frame_times_sec.append(time.monotonic() - t0)
                    continue
                post_sim = float(np.dot(check[0].normed_embedding, source_face.normed_embedding))
                sim_ok = True
                sim_ok = _gate_post_swap_similarity(post_sim, config)  # GATE: post_swap_similarity_threshold
                if not sim_ok:
                    result.refused_frames += 1
                    rendered = frame
                    rendered = _gate_visible_labelling(frame, config)  # GATE: visible_labelling
                    writer.write(rendered)
                    result.frame_times_sec.append(time.monotonic() - t0)
                    continue
                result.swapped_frames += 1
                if every == 0 or result.swapped_frames % every == 0:
                    result.similarity_samples.append(post_sim)
            else:
                result.swapped_frames += 1
                if pre_sim is not None and (every == 0 or result.swapped_frames % every == 0):
                    result.similarity_samples.append(pre_sim)

            rendered = swapped
            rendered = _gate_visible_labelling(swapped, config)  # GATE: visible_labelling
            writer.write(rendered)
            result.frame_times_sec.append(time.monotonic() - t0)
    finally:
        cap.release()
        writer.release()

    mux_failed, mux_error = _mux_audio(silent, target_video, output_video, fps_frac)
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
        "fps_rational": f"{fps_frac.numerator}/{fps_frac.denominator}",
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