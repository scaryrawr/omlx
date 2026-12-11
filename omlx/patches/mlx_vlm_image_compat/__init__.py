# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import logging
from functools import wraps
from pathlib import Path
from typing import Any

from mlx.utils import tree_flatten, tree_unflatten
from mlx_vlm.models.flux2 import pipeline as flux2_pipeline
from mlx_vlm.models.flux2 import weights as flux2_weights
from mlx_vlm.models.flux2.vae import Flux2VAE

from ..mlx_vlm_ideogram46 import register_ideogram46_image_model

logger = logging.getLogger(__name__)

_APPLIED = False


def apply_mlx_vlm_image_compat_patch() -> bool:
    global _APPLIED
    if _APPLIED:
        return False

    _patch_z_image_tokenizer_security()
    _patch_local_generation_model_selection()
    _patch_flux2_vae_conv_layout()
    register_ideogram46_image_model()

    _APPLIED = True
    logger.info("mlx-vlm image compatibility patch applied")
    return True


def is_applied() -> bool:
    """Return whether the compatibility layer has been registered."""
    return _APPLIED


def _patch_z_image_tokenizer_security() -> None:
    """Keep native Z-Image tokenizer loading local and remote-code-free."""
    pipeline = importlib.import_module("mlx_vlm.models.z_image.pipeline")
    tokenizer = pipeline.AutoTokenizer
    if getattr(tokenizer, "_omlx_safe_z_image_tokenizer", False):
        return

    class SafeAutoTokenizer:
        _omlx_safe_z_image_tokenizer = True

        @staticmethod
        def from_pretrained(*args: Any, **kwargs: Any) -> Any:
            kwargs["local_files_only"] = True
            kwargs["trust_remote_code"] = False
            return tokenizer.from_pretrained(*args, **kwargs)

    pipeline.AutoTokenizer = SafeAutoTokenizer


def _patch_local_generation_model_selection() -> None:
    image = importlib.import_module("mlx_vlm.generate.image")
    original = image.load_image_generation_model

    @wraps(original)
    def load_image_generation_model(model: str | None, **kwargs: Any) -> Any:
        if model is not None:
            root = Path(model).expanduser()
            if root.exists():
                for model_type in image._local_image_model_types(str(root)):
                    model_class = image._supported_image_model_class(
                        model_type, str(root)
                    )
                    if model_class is not None:
                        kwargs.pop("force_download", None)
                        kwargs.pop("revision", None)
                        kwargs.setdefault("model_path", root)
                        return model_class.from_model_id(model, **kwargs)
        return original(model, **kwargs)

    image.load_image_generation_model = load_image_generation_model


def _patch_flux2_vae_conv_layout() -> None:
    """Load every conv of a PyTorch-layout FLUX.2 VAE checkpoint transposed."""
    original = flux2_weights.load_vae

    @wraps(original)
    def load_vae(model_path: str | Path, *, include_encoder: bool = False) -> Flux2VAE:
        vae = original(model_path, include_encoder=include_encoder)
        raw, _ = flux2_weights._load_safetensors(Path(model_path).expanduser() / "vae")
        loaded = dict(tree_flatten(vae.parameters()))
        convs = {key: raw[key] for key, value in loaded.items() if value.ndim == 4}
        if all(tensor.shape == loaded[key].shape for key, tensor in convs.items()):
            return vae
        # mlx-vlm transposes by shape alone, so a conv with as many input channels
        # as kernel rows and columns (the RGB encoder conv_in) keeps PyTorch layout.
        kept = [
            (key, flux2_weights._cast_float(tensor).transpose(0, 2, 3, 1))
            for key, tensor in convs.items()
            if tensor.shape == loaded[key].shape
        ]
        vae.update(tree_unflatten(kept))
        return vae

    flux2_weights.load_vae = load_vae
    flux2_pipeline.load_vae = load_vae


__all__ = ["apply_mlx_vlm_image_compat_patch", "is_applied"]
