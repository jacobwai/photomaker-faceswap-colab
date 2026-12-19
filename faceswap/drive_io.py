"""Drive mounting, image and prompt loading, timestamped saving."""
from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError
from PIL.PngImagePlugin import PngInfo

from config import DEFAULT_NEGATIVE, DEFAULT_PROMPT, FaceSwapError

log = logging.getLogger("faceswap")
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
FENCE = re.compile(r"^(`{3,}|~{3,})[^\n]*\n(.*?)^\1[ \t]*$", re.M | re.S)


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, force=True,
                        format="%(asctime)s %(levelname)s %(message)s")


def mount_drive() -> None:
    try:
        from google.colab import drive
    except ImportError:
        log.info("Not running in Colab; Drive mount skipped")
        return
    drive.mount("/content/drive")


def list_images(folder: Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FaceSwapError(f"Folder not found: {folder}")
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_TYPES)


def load_image(path: Path) -> Image.Image:
    try:
        with Image.open(path) as img:
            return ImageOps.exif_transpose(img).convert("RGB")
    except (FileNotFoundError, IsADirectoryError):
        raise FaceSwapError(f"Image not found: {path}") from None
    except UnidentifiedImageError:
        raise FaceSwapError(f"Not a readable image: {path}") from None


def read_fenced_parts(path: Path) -> list[str]:
    text = Path(path).read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    parts = [m.group(2).strip() for m in FENCE.finditer(text) if m.group(2).strip()]
    if not parts:
        raise FaceSwapError(f"{path} has no non-empty fenced block (``` ... ```)")
    return parts


def read_prompts(prompt_dir: Path) -> tuple[list[str], list[str]]:
    out = []
    for name, default in (("input_prompt.md", DEFAULT_PROMPT),
                          ("input_negative.md", DEFAULT_NEGATIVE)):
        path = Path(prompt_dir) / name
        if path.is_file():
            out.append(read_fenced_parts(path))
            log.info("Loaded %d part(s) from %s", len(out[-1]), name)
        else:
            out.append([default])
            log.warning("%s not found; using built-in default", path)
    return out[0], out[1]


def save_output(image: Image.Image, output_dir: Path, target: Path, meta: dict) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
    path = output_dir / f"faceswap_{stamp}_{Path(target).stem}_seed{meta['seed']}.png"
    info = PngInfo()
    info.add_text("AI-Generated", "true")
    info.add_text("Description", "Face altered with an AI face-swap pipeline")
    info.add_text("faceswap", json.dumps(meta))
    image.save(path, pnginfo=info)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path
