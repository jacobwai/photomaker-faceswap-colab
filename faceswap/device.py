"""Accelerator selection, version checks and seeding. No CUDA calls anywhere."""
from __future__ import annotations

import importlib
import importlib.util
import logging
import random
import sys
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import torch

from config import FaceSwapError

log = logging.getLogger("faceswap")

PINS = {"diffusers": "0.43.0", "transformers": "5.25.1", "insightface": "1.0.1"}
BACKEND_PINS = {
    "torchtpu": {"torch": "2.14.1", "torch_tpu": "0.3.0", "libtpu": "0.0.54"},
    "xla": {"torch": "2.9.0", "torch_xla": "2.9.0"},
}


def check_environment(backend: str) -> None:
    if sys.version_info < (3, 11):
        raise FaceSwapError("Python 3.11+ is required")
    for name, want in {**PINS, **BACKEND_PINS.get(backend, {})}.items():
        try:
            have = version(name)
        except PackageNotFoundError:
            raise FaceSwapError(f"{name} is not installed; run the setup cell") from None
        if have.split("+")[0] != want:
            raise FaceSwapError(f"{name} {have} != tested pin {want}; rerun setup cell")
        log.info("%s %s (tested pin %s)", name, have, want)
    for name in ("torchvision", "accelerate", "safetensors", "onnxruntime"):
        try:
            version(name)
        except PackageNotFoundError:
            raise FaceSwapError(f"{name} is not installed; run the setup cell") from None


def get_device(backend: str) -> tuple[torch.device, str]:
    """Explicit backend only; fail closed if the physical TPU does not answer."""
    if backend not in {"cpu", "torchtpu", "xla"}:
        raise FaceSwapError("Select cpu, torchtpu or xla explicitly (must match setup cell).")
    check_environment(backend)
    if backend == "cpu":
        return torch.device("cpu"), backend
    try:
        if backend == "xla":
            import torch_xla
            from torch_xla import runtime as xr
            if xr.device_type() != "TPU":
                raise FaceSwapError(f"Expected PJRT TPU, got {xr.device_type()!r}.")
            device = torch_xla.device()
        else:
            import torch_tpu  # noqa: F401
            device = torch.device("tpu")
        x = torch.ones((2, 2), device=device, dtype=torch.bfloat16)
        y = x @ x
        if y.device.type != device.type or not torch.equal(
                y.cpu().float(), torch.full((2, 2), 2.0)):
            raise FaceSwapError("TPU BF16 matrix-multiply probe failed.")
    except FaceSwapError:
        raise
    except Exception as exc:
        raise FaceSwapError(f"{backend} initialisation failed: {exc}. Pick Runtime > "
                            "Change runtime type > v5e-1 TPU, run setup, restart.") from exc
    return device, backend


def compile_module(module: torch.nn.Module, backend: str) -> None:
    """In-place graph compile. XLA lazy tensors already build graphs."""
    if backend == "torchtpu":
        module.compile(backend="tpu", dynamic=False)


def step_sync(backend: str) -> None:
    """torch_xla needs an explicit graph cut per step; TorchTPU does not."""
    if backend == "xla":
        importlib.import_module("torch_xla").sync()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
