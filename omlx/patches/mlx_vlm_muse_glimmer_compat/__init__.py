# SPDX-License-Identifier: Apache-2.0
"""Expose Muse Glimmer's vision encoder to the image feature cache."""

import importlib

import mlx.core as mx
from mlx_vlm.models.base import create_attention_mask, scaled_dot_product_attention
from mlx_vlm.models.cache import RotatingKVCache

from ..qwen35_verify_sdpa_split import _chunked_causal_sdpa

_APPLIED = False


def _attention_mask(h, cache=None, window_size=None, return_array=False):
    # mlx-vlm's grouped verification kernel consumes an explicit mask for 3-8 rows.
    if (
        window_size
        and isinstance(cache, RotatingKVCache)
        and h.shape[1] > 8
        and not return_array
    ):
        return None
    return create_attention_mask(h, cache, window_size, return_array)


def _attention_sdpa(queries, keys, values, *, cache, scale, mask):
    if (
        isinstance(cache, RotatingKVCache)
        and mask is None
        and isinstance(keys, mx.array)
    ):
        return mx.fast.scaled_dot_product_attention(
            queries,
            keys,
            values,
            scale=scale,
            mask="causal",
            window_size=cache.max_size,
        )
    if (
        8 < queries.shape[2] <= 16
        and isinstance(mask, str)
        and isinstance(keys, mx.array)
    ):
        return _chunked_causal_sdpa(queries, keys, values, scale, 8)
    return scaled_dot_product_attention(
        queries, keys, values, cache=cache, scale=scale, mask=mask
    )


def apply_mlx_vlm_muse_glimmer_compat_patch() -> bool:
    """Adapt the shared image and video encoder to oMLX's image API."""
    global _APPLIED
    if _APPLIED:
        return False

    def encode_image(self, pixel_values, image_grid_thw):
        return self._encode_vision(pixel_values, image_grid_thw)

    module = importlib.import_module("mlx_vlm.models.muse_glimmer")
    module.Model.encode_image = encode_image
    language = importlib.import_module("mlx_vlm.models.muse_glimmer.language")
    language.create_attention_mask = _attention_mask
    language.scaled_dot_product_attention = _attention_sdpa
    _APPLIED = True
    return True


def is_applied() -> bool:
    return _APPLIED
