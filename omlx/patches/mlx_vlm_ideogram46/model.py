# SPDX-License-Identifier: Apache-2.0
"""mlx-vlm image generation and edit entry points for Ideogram 4.6 dev."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar, Self

import mlx.core as mx
import numpy as np
from mlx_vlm.generate.edit_image import ImageEditRequest
from mlx_vlm.generate.image import ImageGenerationRequest, ImageGenerationResult
from mlx_vlm.generate.image_defaults import ImageSamplingDefaults
from PIL import Image

from .pipeline import DEFAULT_STEPS, Ideogram46ImagePipeline

MODEL_TYPE = "ideogram46"
VARIANT = "ideogram-4.6-dev"
SAMPLING_DEFAULTS = ImageSamplingDefaults(DEFAULT_STEPS, 0.0)
_REQUIRED_FILES = (
    "tokenizer/tokenizer.json",
    "text_encoder/config.json",
    "text_encoder/model.safetensors",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model.safetensors.index.json",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
)


def is_ideogram46_checkpoint(root: Path) -> bool:
    """Return whether ``root`` is a local diffusers Ideogram 4.6 snapshot."""
    try:
        index = json.loads((root / "model_index.json").read_text())
    except (OSError, ValueError):
        return False
    return (
        isinstance(index, dict)
        and index.get("_class_name") == "Ideogram46Pipeline"
        and all((root / name).is_file() for name in _REQUIRED_FILES)
    )


class _Ideogram46Model:
    model_type: ClassVar[str] = MODEL_TYPE
    family = MODEL_TYPE

    def __init__(self, pipeline: Ideogram46ImagePipeline, model_id: str) -> None:
        self.pipeline = pipeline
        self.model_id = model_id

    @property
    def default_sampling(self) -> ImageSamplingDefaults:
        return SAMPLING_DEFAULTS

    @classmethod
    def resolve_defaults(
        cls, model: str, *, model_path: Path | None = None
    ) -> ImageSamplingDefaults:
        return SAMPLING_DEFAULTS

    @classmethod
    def supports_model(cls, model: str) -> bool:
        return is_ideogram46_checkpoint(Path(model).expanduser())

    @classmethod
    def from_model_id(cls, model: str, *, model_path: str | Path | None = None) -> Self:
        root = Path(model if model_path is None else model_path).expanduser()
        return cls(Ideogram46ImagePipeline(root), model_id=model)

    def _run(
        self,
        prompt: str,
        references: Sequence[Image.Image],
        *,
        width: int | None,
        height: int | None,
        steps: int | None,
        guidance: float | None,
        seed: int | None,
    ) -> ImageGenerationResult:
        if guidance:
            raise ValueError(
                "Ideogram 4.6 samples without classifier-free guidance; omit guidance"
            )
        seed = 0 if seed is None else seed
        steps = SAMPLING_DEFAULTS.steps if steps is None else steps
        output = self.pipeline.generate(
            prompt, references, width=width, height=height, steps=steps, seed=seed
        )
        return ImageGenerationResult(
            array=mx.array(np.asarray(output.image)),
            seed=seed,
            width=output.image.width,
            height=output.image.height,
            steps=steps,
            model=self.model_id,
            family=self.family,
            guidance=SAMPLING_DEFAULTS.guidance,
            variant=VARIANT,
            prompt_tokens=output.prompt_tokens,
            peak_memory=mx.get_peak_memory() / 1e9,
            metadata={"reference_tokens": output.reference_tokens},
        )


class Ideogram46ImageGenerationModel(_Ideogram46Model):
    """Text-to-image generation."""

    is_image_generation_model: ClassVar[bool] = True

    def generate(self, request: ImageGenerationRequest) -> ImageGenerationResult:
        return self._run(
            request.prompt,
            (),
            width=request.width,
            height=request.height,
            steps=request.steps,
            guidance=request.guidance,
            seed=request.seed,
        )


class Ideogram46ImageEditModel(_Ideogram46Model):
    """Edits that take one or more reference images."""

    is_image_edit_model: ClassVar[bool] = True

    def edit(self, request: ImageEditRequest) -> ImageGenerationResult:
        return self._run(
            request.prompt,
            [_open_rgb(path) for path in request.image_paths],
            width=request.width,
            height=request.height,
            steps=request.steps,
            guidance=request.guidance,
            seed=request.seed,
        )


def _open_rgb(path: str | Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")
