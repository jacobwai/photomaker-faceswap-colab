"""Prompt and image guards. Consent itself is enforced in Config.validate()."""
from __future__ import annotations

import math
import re

from PIL import Image

from config import FaceSwapError

BLOCKED = re.compile(
    r"\b(nude|nudity|naked|topless|nsfw|lingerie|underwear|bikini|swimsuit|erotic|sexual|sexy|"
    r"seductive|porn\w*|explicit|undress\w*|child|children|kids?|teens?|teenage\w*|underage|"
    r"schoolgirl|schoolboy|toddler|infant|baby(?![\s-]+hairs?))\b", re.I)


def check_prompt(parts: list[str]) -> None:
    hits = sorted({m.group(0).lower() for p in parts for m in BLOCKED.finditer(p)})
    if hits:
        raise FaceSwapError(f"Prompt rejected (clothed, adult, non-sexual only): {', '.join(hits)}")


class ImageGate:
    """CPU classifier that rejects explicit target or output images."""

    def __init__(self, model_id: str, threshold: float = 0.5):
        from transformers import pipeline
        self.classify = pipeline("image-classification", model=model_id, device="cpu")
        self.threshold = threshold

    def check(self, image: Image.Image, label: str) -> None:
        try:
            rows = self.classify(image, top_k=2)
            scores = {str(r["label"]).lower(): float(r["score"]) for r in rows}
            score = scores["nsfw"]
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError("Invalid moderation score")
        except Exception as exc:
            raise FaceSwapError(f"{label}: moderation unavailable; stopped.") from exc
        if score >= self.threshold:
            raise FaceSwapError(f"{label}: moderation rejected the image.")


def require_approved(path, cfg) -> None:
    from pathlib import Path
    if Path(path).resolve() not in {p.resolve() for p in cfg.approved_inputs}:
        raise FaceSwapError(f"{Path(path).name}: input has not been approved.")
