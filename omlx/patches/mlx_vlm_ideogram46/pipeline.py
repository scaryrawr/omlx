# SPDX-License-Identifier: Apache-2.0
"""Ideogram 4.6 dev text-to-image and reference-image editing pipeline.

Follows the reference pipeline in ideogram-oss/ideogram4.6 without the
optional magic-prompt rewrite and caption checks: prompts reach the model
as written.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_vlm.models.flux2 import weights as flux2_weights
from mlx_vlm.models.ideogram4.latent_norm import get_latent_norm
from mlx_vlm.models.ideogram4.pipeline import (
    AE_SCALE_FACTOR,
    IMAGE_POSITION_OFFSET,
    LATENT_DIM,
    MAX_TEXT_TOKENS,
    PATCH_SIZE,
    QWEN3_VL_ACTIVATION_LAYERS,
)
from mlx_vlm.models.ideogram4.scheduler import LogitNormalSchedule, make_step_intervals
from mlx_vlm.models.ideogram4.weights import load_text_encoder
from numpy.typing import NDArray
from PIL import Image
from transformers import AutoTokenizer

from .snapback import diff_snapback
from .transformer import load_transformer

# The V4_6_TURBO_12 preset, the only sampler Ideogram 4.6 dev ships.
DEFAULT_STEPS = 12
SCHEDULE_MU = 1.25
SCHEDULE_STD = 2.25
SCHEDULE_ALPHA = 0.25
SCHEDULE_BASE_PIXELS = 512 * 512

REFERENCE_PATCH_SIZE = 4
REFERENCE_PIXELS_PER_TOKEN = AE_SCALE_FACTOR * REFERENCE_PATCH_SIZE
REFERENCE_LATENT_DIM = LATENT_DIM // PATCH_SIZE**2 * REFERENCE_PATCH_SIZE**2
MAX_REFERENCE_TOKENS = 20480
MAX_REFERENCE_PIXELS = 4096 * 4096
MIN_IMAGE_SIDE = 256
MAX_IMAGE_SIDE = 8192
MAX_IMAGE_PIXELS = 4096 * 4096
MAX_ASPECT_RATIO = 6.0


@dataclass(frozen=True, slots=True)
class Ideogram46Output:
    image: Image.Image
    prompt_tokens: int
    reference_tokens: int


class Ideogram46ImagePipeline:
    """Qwen3-VL text features, FLUX.2 VAE and the Ideogram 4.6 transformer."""

    def __init__(self, model_path: Path) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path / "tokenizer", local_files_only=True
        )
        self.text_encoder = load_text_encoder(model_path)
        self.transformer = load_transformer(model_path)
        self.vae = flux2_weights.load_vae(model_path, include_encoder=True)
        self.latent_shift, self.latent_scale = get_latent_norm()
        mx.eval(self.text_encoder.parameters(), self.vae.parameters())

    def generate(
        self,
        prompt: str,
        references: Sequence[Image.Image],
        *,
        width: int | None,
        height: int | None,
        steps: int,
        seed: int,
    ) -> Ideogram46Output:
        """Generate one image; with references, describe the edit to make."""
        if steps < 1:
            raise ValueError(f"steps must be at least 1, got {steps}")
        if (width is None) != (height is None):
            raise ValueError("pass both width and height, or neither")
        output_size = None
        if width is None or height is None:
            if not references:
                raise ValueError(
                    "width and height are required without reference images"
                )
            output_size = references[0].size
            width, height = snap_reference_size(output_size)
        pixels_per_token = PATCH_SIZE * AE_SCALE_FACTOR
        if width % pixels_per_token or height % pixels_per_token:
            raise ValueError(
                f"width and height must be multiples of {pixels_per_token}; "
                f"got {width}x{height}"
            )
        _check_image_size("the output image", width, height)
        reference_sizes = [snap_reference_size(image.size) for image in references]
        for index, (image, size) in enumerate(zip(references, reference_sizes)):
            _check_image_size(
                f"reference image {index} ({image.width}x{image.height} before resizing)",
                *size,
            )
        reference_tokens = sum(
            (w // REFERENCE_PIXELS_PER_TOKEN) * (h // REFERENCE_PIXELS_PER_TOKEN)
            for w, h in reference_sizes
        )
        if reference_tokens > MAX_REFERENCE_TOKENS:
            raise ValueError(
                f"{len(references)} reference image(s) need {reference_tokens} tokens, "
                f"more than the {MAX_REFERENCE_TOKENS} Ideogram 4.6 supports"
            )

        token_ids = self._tokenize(prompt, add_generation_prompt=not references)
        prompt_tokens = token_ids.shape[1]
        ref_latents, grids = self._encode_references(references, reference_sizes)
        grid_h = height // pixels_per_token
        grid_w = width // pixels_per_token
        position_ids = mx.array(
            packed_position_ids(prompt_tokens, grids, grid_h, grid_w)
        )[None]

        transformer = self.transformer
        conditioning = transformer.embed_conditioning(
            self._encode_text(token_ids), ref_latents
        )
        cos, sin = transformer.position_embeddings(position_ids)
        segment_ids = mx.ones(position_ids.shape[:2], dtype=mx.int32)
        mx.eval(conditioning, cos, sin)

        schedule = LogitNormalSchedule(
            mean=SCHEDULE_MU
            + SCHEDULE_ALPHA * math.log(width * height / SCHEDULE_BASE_PIXELS),
            std=SCHEDULE_STD,
        )
        intervals = make_step_intervals(steps)
        z = mx.random.normal((1, grid_h * grid_w, LATENT_DIM), key=mx.random.key(seed))
        for i in range(steps - 1, -1, -1):
            t = schedule(intervals[i + 1])
            s = schedule(intervals[i])
            velocity = transformer(
                conditioning,
                z,
                mx.array([t], dtype=mx.float32),
                cos=cos,
                sin=sin,
                segment_ids=segment_ids,
            )
            z = z + velocity * (s - t)
            mx.eval(z)

        image = Image.fromarray(self._decode(z, grid_h=grid_h, grid_w=grid_w))
        if output_size is not None and output_size != image.size:
            image = image.resize(output_size, Image.Resampling.BICUBIC)
        if references and image.size == references[0].size:
            image = diff_snapback(image, references[0])
        return Ideogram46Output(image, prompt_tokens, reference_tokens)

    def _tokenize(self, prompt: str, *, add_generation_prompt: bool) -> mx.array:
        text = f"<|im_start|>user\n{prompt}<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
        token_ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(token_ids) > MAX_TEXT_TOKENS:
            raise ValueError(
                f"prompt has {len(token_ids)} tokens, more than the "
                f"{MAX_TEXT_TOKENS} Ideogram 4.6 supports"
            )
        return mx.array(token_ids, dtype=mx.int32)[None]

    def _encode_text(self, token_ids: mx.array) -> mx.array:
        _, hidden_states = self.text_encoder(
            input_ids=token_ids, output_hidden_states=True
        )
        assert hidden_states is not None
        # Hidden size varies slowest and the tapped layer fastest.
        stacked = mx.stack(
            [hidden_states[layer + 1] for layer in QWEN3_VL_ACTIVATION_LAYERS], axis=-1
        )
        return stacked.reshape(*token_ids.shape, -1)

    def _encode_references(
        self,
        references: Sequence[Image.Image],
        sizes: Sequence[tuple[int, int]],
    ) -> tuple[mx.array, list[tuple[int, int]]]:
        tokens = [mx.zeros((0, REFERENCE_LATENT_DIM))]
        grids = []
        for image, size in zip(references, sizes):
            if image.size != size:
                image = image.resize(size, Image.Resampling.BICUBIC)
            pixels = mx.array(np.asarray(image, dtype=np.float32)) / 127.5 - 1.0
            latents = self.vae.encode(
                mx.transpose(pixels, (2, 0, 1))[None].astype(mx.bfloat16)
            )
            packed = pack_reference_latents(
                latents[0].astype(mx.float32), self.latent_shift, self.latent_scale
            )
            tokens.append(packed)
            grids.append(
                (
                    latents.shape[2] // REFERENCE_PATCH_SIZE,
                    latents.shape[3] // REFERENCE_PATCH_SIZE,
                )
            )
        return mx.concatenate(tokens)[None], grids

    def _decode(self, z: mx.array, *, grid_h: int, grid_w: int) -> NDArray[np.uint8]:
        z = z * self.latent_scale + self.latent_shift
        channels = z.shape[-1] // PATCH_SIZE**2
        latents = z.reshape(1, grid_h, grid_w, PATCH_SIZE, PATCH_SIZE, channels)
        latents = mx.transpose(latents, (0, 5, 1, 3, 2, 4)).reshape(
            1, channels, grid_h * PATCH_SIZE, grid_w * PATCH_SIZE
        )
        decoded = self.vae.decode(latents.astype(mx.bfloat16)).astype(mx.float32)
        decoded = mx.round((mx.clip(decoded, -1.0, 1.0) + 1.0) * 127.5)
        return np.array(mx.transpose(decoded[0], (1, 2, 0)).astype(mx.uint8))


def snap_reference_size(size: tuple[int, int]) -> tuple[int, int]:
    """Fit ``(width, height)`` to the reference token grid and pixel budget."""
    width, height = size
    scale = min(1.0, (MAX_REFERENCE_PIXELS / (width * height)) ** 0.5)
    step = REFERENCE_PIXELS_PER_TOKEN
    return (
        max(step, int(width * scale) // step * step),
        max(step, int(height * scale) // step * step),
    )


def pack_reference_latents(
    latents: mx.array, shift: mx.array, scale: mx.array
) -> mx.array:
    """Normalize ``(channels, h, w)`` VAE latents into 4x4-patch reference tokens.

    The latent statistics are stored per ``(row, col, channel)`` slot of the
    2x2 output patch, so they are tiled over the latent grid first. Each token
    packs its patch as ``(row, col, channel)`` with the channel fastest.
    """
    channels, latent_h, latent_w = latents.shape
    tiles = (1, latent_h // PATCH_SIZE, latent_w // PATCH_SIZE)
    shift = mx.transpose(shift.reshape(PATCH_SIZE, PATCH_SIZE, channels), (2, 0, 1))
    scale = mx.transpose(scale.reshape(PATCH_SIZE, PATCH_SIZE, channels), (2, 0, 1))
    latents = (latents - mx.tile(shift, tiles)) / mx.tile(scale, tiles)
    grid_h = latent_h // REFERENCE_PATCH_SIZE
    grid_w = latent_w // REFERENCE_PATCH_SIZE
    latents = latents.reshape(
        channels, grid_h, REFERENCE_PATCH_SIZE, grid_w, REFERENCE_PATCH_SIZE
    )
    return mx.transpose(latents, (1, 3, 2, 4, 0)).reshape(grid_h * grid_w, -1)


def packed_position_ids(
    num_text: int,
    reference_grids: Sequence[tuple[int, int]],
    grid_h: int,
    grid_w: int,
) -> NDArray[np.int32]:
    """Return ``(tokens, 3)`` MRoPE positions for text, references, then output.

    References follow Qwen-VL vision positions: each grid starts one past the
    previous block (its vision-start token), and the run begins right after
    the text. Output positions are offset far beyond any text position.
    """
    text = np.repeat(np.arange(num_text, dtype=np.int32)[:, None], 3, axis=1)
    blocks = [text]
    next_start = 0
    for ref_h, ref_w in reference_grids:
        offset = next_start + 1
        blocks.append(_grid_positions(ref_h, ref_w) + offset - 1 + num_text)
        next_start = offset + max(ref_h, ref_w)
    blocks.append(_grid_positions(grid_h, grid_w) + IMAGE_POSITION_OFFSET)
    return np.concatenate(blocks).astype(np.int32)


def _grid_positions(grid_h: int, grid_w: int) -> NDArray[np.int32]:
    rows, cols = np.meshgrid(
        np.arange(grid_h, dtype=np.int32),
        np.arange(grid_w, dtype=np.int32),
        indexing="ij",
    )
    return np.stack([np.zeros_like(rows), rows, cols], axis=-1).reshape(-1, 3)


def _check_image_size(name: str, width: int, height: int) -> None:
    if (
        min(width, height) < MIN_IMAGE_SIDE
        or max(width, height) > MAX_IMAGE_SIDE
        or width * height > MAX_IMAGE_PIXELS
        or max(width, height) > MAX_ASPECT_RATIO * min(width, height)
    ):
        raise ValueError(
            f"{name} is {width}x{height}; Ideogram 4.6 supports sides from "
            f"{MIN_IMAGE_SIDE} to {MAX_IMAGE_SIDE} pixels, at most "
            f"{MAX_IMAGE_PIXELS} pixels and an aspect ratio of at most "
            f"{MAX_ASPECT_RATIO:g}:1"
        )
