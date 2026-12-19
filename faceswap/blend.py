"""Canvas framing, face mask, colour match and compositing (CPU)."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw


def fit_canvas(image: Image.Image, bbox, width: int, height: int) -> Image.Image:
    """Largest width:height crop, centred on the face with the face about 28% from the top."""
    ratio = width / height
    crop_w = min(image.width, round(image.height * ratio))
    crop_h = min(image.height, round(crop_w / ratio))
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    left = int(min(max(cx - crop_w / 2, 0), image.width - crop_w))
    top = int(min(max(cy - crop_h * 0.28, 0), image.height - crop_h))
    crop = image.crop((left, top, left + crop_w, top + crop_h))
    return crop.resize((width, height), Image.LANCZOS)


def face_mask(size: tuple[int, int], bbox, feather: float = 0.06) -> Image.Image:
    """Soft ellipse over forehead to chin; hair, neck and clothing stay untouched."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    w, h = x2 - x1, y2 - y1
    mask = np.zeros((size[1], size[0]), np.uint8)
    cv2.ellipse(mask, (round((x1 + x2) / 2), round((y1 + y2) / 2)),
                (round(w * 0.58), round(h * 0.60)), 0, 0, 360, 255, -1)
    return Image.fromarray(cv2.GaussianBlur(mask, (0, 0), max(w * feather, 1.0)))


def composite(original: Image.Image, generated: Image.Image, mask: Image.Image,
              amount: float) -> Image.Image:
    orig = np.asarray(original)
    gen = np.asarray(generated.resize(original.size, Image.LANCZOS))
    alpha = np.asarray(mask, np.float32)[..., None] / 255.0
    core = alpha[..., 0] > 0.5
    if amount > 0 and core.any():
        a = cv2.cvtColor(gen, cv2.COLOR_RGB2LAB).astype(np.float32)
        b = cv2.cvtColor(orig, cv2.COLOR_RGB2LAB).astype(np.float32)
        matched = (a - a[core].mean(0)) * (b[core].std(0) / (a[core].std(0) + 1e-6)) + b[core].mean(0)
        a = a + (matched - a) * amount
        gen = cv2.cvtColor(np.clip(a, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    out = gen * alpha + orig * (1.0 - alpha)
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))


def add_label(image: Image.Image, text: str = "AI-generated") -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    left, top, right, bottom = draw.textbbox((0, 0), text)
    x, y = out.width - (right - left) - 12, out.height - (bottom - top) - 12
    draw.rectangle((x - 5, y - 4, out.width - 6, out.height - 4), fill=(0, 0, 0))
    draw.text((x, y - top), text, fill=(255, 255, 255))
    return out
