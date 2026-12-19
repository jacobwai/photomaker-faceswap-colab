"""Swap engines behind one interface.

DiffusionEngine  runs on TPU: SDXL inpainting + IP-Adapter Plus Face.
InswapperEngine  runs on CPU only: ONNX model, not portable to TPU through onnxruntime.
"""
from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from blend import face_mask
from config import INSWAPPER, Config, FaceSwapError
from device import check_environment, compile_module, get_device, step_sync
from face_detect import fetch_asset
from face_embed import Identity

log = logging.getLogger("faceswap")


class SwapEngine(ABC):
    name = "base"
    needs_blend = True

    def __init__(self, cfg: Config):
        self.cfg = cfg

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def swap(self, canvas: Image.Image, face, identity: Identity,
             prompts: list[str], negatives: list[str]) -> Image.Image: ...


class InswapperEngine(SwapEngine):
    name = "inswapper (CPU)"
    needs_blend = False          # paste_back already feathers

    def load(self) -> None:
        from insightface.model_zoo import get_model
        path = fetch_asset(INSWAPPER, self.cfg.model_dir / "inswapper_128.onnx")
        self.model = get_model(str(path), providers=["CPUExecutionProvider"])
        providers = getattr(getattr(self.model, "session", None), "get_providers", lambda: [])()
        if providers and "CPUExecutionProvider" not in providers:
            raise FaceSwapError(f"inswapper providers {providers} lack CPUExecutionProvider")

    def swap(self, canvas, face, identity, prompts, negatives):
        kps = np.asarray(getattr(face, "kps", []), dtype=np.float32)
        if kps.shape != (5, 2) or not np.isfinite(kps).all():
            raise FaceSwapError("Target landmarks missing or invalid for inswapper.")
        bgr = np.ascontiguousarray(np.asarray(canvas)[:, :, ::-1])
        source = SimpleNamespace(normed_embedding=identity.normed_embedding)
        out = self.model.get(bgr, face, source, paste_back=True)
        return Image.fromarray(np.ascontiguousarray(out[:, :, ::-1]))


class DiffusionEngine(SwapEngine):
    name = "SDXL inpaint + IP-Adapter Plus Face"

    def load(self) -> None:
        from diffusers import StableDiffusionXLInpaintPipeline
        self.device, self.backend = get_device(self.cfg.backend)
        check_environment(self.backend)
        dtype = torch.float32 if self.backend == "cpu" else torch.bfloat16
        log.info("Loading on %s (%s, %s)", self.device, self.backend, dtype)
        pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            self.cfg.sdxl_model, torch_dtype=dtype, variant=self.cfg.sdxl_variant,
            use_safetensors=True)
        pipe.load_ip_adapter(
            self.cfg.ip_adapter_repo, subfolder="sdxl_models",
            weight_name="ip-adapter-plus-face_sdxl_vit-h.safetensors",
            image_encoder_folder="models/image_encoder")
        pipe.set_ip_adapter_scale(self.cfg.ip_scale)
        pipe.to(self.device)
        if self.cfg.compile:
            for module in (pipe.unet, pipe.vae.encoder, pipe.vae.decoder):
                compile_module(module, self.backend)
        self.pipe = pipe

    def _checked_prompt(self, parts: list[str], label: str) -> str:
        """Join fenced parts in order; reject overflow instead of truncating."""
        text = "\n".join(parts)
        for tok in (self.pipe.tokenizer, self.pipe.tokenizer_2):
            ids = tok(text, add_special_tokens=True, truncation=False,
                      verbose=False)["input_ids"]
            if len(ids) > tok.model_max_length:
                raise FaceSwapError(
                    f"{label}: {len(ids)} tokens exceeds {tok.model_max_length}. "
                    "Shorten input_prompt.md / input_negative.md.")
        return text

    @torch.no_grad()
    def swap(self, canvas, face, identity, prompts, negatives):
        cfg = self.cfg
        prompt = self._checked_prompt(prompts, "Positive prompt")
        negative = self._checked_prompt(negatives, "Negative prompt")
        mask = face_mask(canvas.size, face.bbox)
        hard_mask = mask.point(lambda p: 255 if p >= 128 else 0)

        def on_step(pipe, i, t, kwargs):
            step_sync(self.backend)
            return kwargs

        return self.pipe(
            prompt=prompt, negative_prompt=negative,
            image=canvas, mask_image=hard_mask,
            ip_adapter_image=[identity.crops],
            width=cfg.width, height=cfg.height, strength=cfg.strength,
            # diffusers runs int(total * strength) steps, so scale total to get cfg.steps
            num_inference_steps=math.ceil(cfg.steps / cfg.strength),
            guidance_scale=cfg.cfg, padding_mask_crop=None,  # pipeline composites once
            generator=torch.Generator("cpu").manual_seed(cfg.seed),  # same noise on any device
            callback_on_step_end=on_step,
        ).images[0]


def make_engine(cfg: Config) -> SwapEngine:
    return {"diffusion": DiffusionEngine, "inswapper": InswapperEngine}[cfg.engine](cfg)
