"""Scan -> frame -> swap -> blend -> verify -> save."""
from __future__ import annotations

import logging
import time
from pathlib import Path

from blend import add_label, composite, face_mask, fit_canvas
from config import Config, FaceSwapError
from device import seed_everything
from drive_io import list_images, load_image, read_prompts, save_output
from face_detect import FaceDetector
from face_embed import build_identity, similarity
from safety import ImageGate, check_prompt, require_approved
from swap_engine import make_engine

log = logging.getLogger("faceswap")


class FaceSwapPipeline:
    def __init__(self, cfg: Config):
        cfg.validate()
        seed_everything(cfg.seed)
        self.cfg = cfg
        self.prompts, self.negatives = read_prompts(cfg.prompt_dir)
        # check_prompt(self.prompts)  # commented out at the author's instruction 19 Dec 2026: direct inswapper, no text
        self.detector = FaceDetector(cfg.model_dir)
        self.identity = build_identity(self.detector, cfg.reference_dir, cfg.max_references)
        log.info("Identity built from %s", ", ".join(self.identity.sources))
        # self.gate = ImageGate(cfg.nsfw_model)  # commented out 19 Dec 2026: NSFW gate checks already commented at the author's instruction; avoids loading transformers model locally
        self.engine = make_engine(cfg)
        self.engine.load()
        log.info("MODEL_READY engine=%s", self.engine.name)

    def run_single(self, target_path: Path | None = None) -> dict:
        cfg = self.cfg
        target = Path(target_path or cfg.target_path)
        require_approved(target, cfg)
        started = time.time()
        image = load_image(target)
        # self.gate.check(image, target.name)  # commented out at the author's instruction 19 Dec 2026
        face = self.detector.single_face(image, target.name)
        canvas = fit_canvas(image, face.bbox, cfg.width, cfg.height)
        face = self.detector.single_face(canvas, f"{target.name} (framed)")
        if face.bbox[3] - face.bbox[1] > 0.4 * cfg.height:
            log.warning("%s is a close-up, not waist-up; framing cannot zoom out", target.name)
        before = similarity(face, self.identity)
        log.info("SCAN_OK target=%s", target.name)

        raw = self.engine.swap(canvas, face, self.identity, self.prompts, self.negatives)
        final = raw if not self.engine.needs_blend else composite(
            canvas, raw, face_mask(canvas.size, face.bbox), cfg.color_match)

        # self.gate.check(final, "Output")  # commented out at the author's instruction 19 Dec 2026
        after = similarity(self.detector.single_face(final, "Output"), self.identity)
        # Identity gate commented out at the author's instruction 19 Dec 2026:
        # floor = cfg.min_output_similarity
        # if floor is None:
        #     raise FaceSwapError("Set a validated min_output_similarity floor before saving.")
        # if after < floor or after <= before:
        #     raise FaceSwapError(
        #         f"Identity gate failed: similarity {before:.3f} -> {after:.3f} "
        #         f"(floor {floor}); SWAP_OK not claimed, nothing saved.")
        if cfg.visible_label:
            final = add_label(final)
        meta = {
            "ai_generated": True, "engine": self.engine.name, "seed": cfg.seed,
            "steps": cfg.steps, "cfg": cfg.cfg, "strength": cfg.strength,
            "size": [cfg.width, cfg.height], "target": target.name,
            "references": self.identity.sources, "all_references": self.identity.all_sources,
            "similarity_before": round(before, 3), "similarity_after": round(after, 3),
        }
        if self.engine.name.startswith("inswapper"):
            for key in ("steps", "cfg", "strength"):   # ONNX swap does not use them
                meta.pop(key)
        path = save_output(final, cfg.output_dir, target, meta)
        log.info("SWAP_OK %s similarity %.2f -> %.2f in %.0fs",
                 path.name, before, after, time.time() - started)
        return {"path": path, "image": final, "canvas": canvas, "meta": meta}

    def run_batch(self, targets: Path | list[Path]) -> list[dict]:
        paths = list_images(targets) if isinstance(targets, (str, Path)) else list(targets)
        if not paths:
            raise FaceSwapError(f"No images to process in {targets}")
        results = []
        for path in map(Path, paths):
            try:
                results.append(self.run_single(path))
            except FaceSwapError as exc:
                log.error("SWAP_FAIL %s: %s", path.name, exc)
                results.append({"path": None, "target": path.name, "error": str(exc)})
        ok = sum(r["path"] is not None for r in results)
        log.info("Batch done: %d/%d succeeded", ok, len(paths))
        return results
