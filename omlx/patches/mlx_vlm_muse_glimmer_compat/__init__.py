# SPDX-License-Identifier: Apache-2.0
"""Expose Muse Glimmer's vision encoder to the image feature cache."""

import importlib
import math

import mlx.core as mx
from mlx_lm.models import cache as lm_cache
from mlx_vlm.models import base as vlm_base
from mlx_vlm.models.base import create_attention_mask
from mlx_vlm.models.cache import (
    BatchKVCache,
    BatchRotatingKVCache,
    KVCache,
    RotatingKVCache,
)

from ..qwen35_deferred_realign import tails
from ..qwen35_verify_sdpa_split import _chunked_causal_sdpa
from . import norm_kernels, span_attention

_APPLIED = False


# mlx: the split SDPA kernel takes at most 8 query rows and no mask or window.
_SPLIT_ROWS = 8
_MAX_VERIFY_ROWS = 16


def _row_spans(caches, length: int):
    cache = caches[0]
    if not all(
        isinstance(
            c,
            (
                BatchKVCache,
                BatchRotatingKVCache,
                lm_cache.BatchKVCache,
                lm_cache.BatchRotatingKVCache,
            ),
        )
        for c in caches
    ):
        return None
    starts = cache.left_padding.tolist()
    if not hasattr(cache, "max_size"):
        behind = tails(cache) or [0] * len(starts)
        return [
            (start, cache._idx - tail + length) for start, tail in zip(starts, behind)
        ]
    if length == 1:
        if not cache.rotated and cache._idx < cache.max_size:
            return [(start, cache._idx + 1) for start in starts]
        oversize = max(0, cache.keys.shape[2] - cache.max_size)
        whole = all(start <= oversize + 1 for start in starts)
        return [(0, cache.max_size)] * len(starts) if whole else None
    width = cache.keys.shape[2] if cache.rotated else cache._idx
    dropped = max(0, width - cache.max_size + 1)
    end = width - dropped + length
    return [(max(0, start - dropped), end) for start in starts]


def _causal_sdpa(queries, keys, values, scale, window):
    if queries.shape[2] > _MAX_VERIFY_ROWS or keys.shape[2] > (window or math.inf):
        return mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=scale, mask="causal", window_size=window or -1
        )
    return _chunked_causal_sdpa(queries, keys, values, scale, _SPLIT_ROWS)


def _attention_sdpa(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    *,
    cache: object,
    scale: float,
    mask: mx.array | str | list | None,
    sliding_window: int | None = None,
) -> mx.array:
    if isinstance(
        cache, (RotatingKVCache, BatchRotatingKVCache, lm_cache.BatchRotatingKVCache)
    ):
        sliding_window = cache.max_size
    plain = isinstance(keys, mx.array) and (
        isinstance(mask, str) or (sliding_window and mask is None)
    )
    if (isinstance(mask, list) or (plain and queries.shape[2] > 1)) and (
        span_attention.fits(queries, keys)
    ):
        whole = ((0, keys.shape[2]),) * queries.shape[0]
        rows = whole if plain else tuple(mask)
        spans = span_attention.query_spans(rows, queries.shape[2], sliding_window)
        return span_attention.span_attention(queries, keys, values, scale, spans)
    if isinstance(mask, list):
        rows = [
            _causal_sdpa(
                queries[row : row + 1],
                keys[row : row + 1, :, start:end],
                values[row : row + 1, :, start:end],
                scale,
                sliding_window,
            )
            for row, (start, end) in enumerate(mask)
        ]
        return mx.concatenate(rows)
    if plain:
        return _causal_sdpa(queries, keys, values, scale, sliding_window)
    return vlm_base.scaled_dot_product_attention(
        queries,
        keys,
        values,
        cache=cache,
        scale=scale,
        mask=mask,
    )


@mx.compile
def _rescale(x: mx.array, factor: float) -> mx.array:
    return (x.astype(mx.float32) * factor).astype(x.dtype)


def _attention_mask(h, cache=None, window_size=None, return_array=False):
    length = h.shape[1]
    if (
        not return_array
        and length <= _MAX_VERIFY_ROWS
        and (length > _SPLIT_ROWS or (length == 1 and span_attention.available()))
    ):
        spans = _row_spans([cache], length)
        if spans is not None:
            return spans
    # mlx-vlm's grouped verification kernel consumes an explicit mask for 3-8 rows.
    if (
        window_size
        and isinstance(cache, RotatingKVCache)
        and h.shape[1] > 8
        and not return_array
    ):
        return None
    return create_attention_mask(h, cache, window_size, return_array)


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
    original_norm = language.CenteredRMSNorm.__call__
    original_cache = language.LanguageModel.make_cache

    def make_cache(self):
        if not getattr(self, "_omlx_drafter_target", False):
            return original_cache(self)
        # Native RaggedKVCache owns its own write cursors, incompatible with deferred tails.
        return [
            RotatingKVCache(max_size=self.args.sliding_window)
            if layer.is_sliding
            else KVCache()
            for layer in self.layers
        ]

    original_layer = language.DecoderLayer.__call__

    def norm(self, x):
        if norm_kernels.fits(x):
            return norm_kernels.norm_add_norm(None, x, self)
        return original_norm(self, x)

    def layer(self, x, mask=None, cache=None, verify_block=False):
        if not norm_kernels.fits(x):
            return original_layer(
                self, x, mask=mask, cache=cache, verify_block=verify_block
            )
        attention = self.self_attn(
            self.input_layernorm(x), mask=mask, cache=cache, verify_block=verify_block
        )
        residual, mlp_input = norm_kernels.norm_add_norm(
            x, attention, self.post_attention_layernorm, self.pre_feedforward_layernorm
        )
        return norm_kernels.norm_add_norm(
            residual, self.mlp(mlp_input), self.post_feedforward_layernorm
        )

    language.CenteredRMSNorm.__call__ = norm
    language.LanguageModel.make_cache = make_cache
    language.DecoderLayer.__call__ = layer
    language._rescale = _rescale
    language._row_spans = _row_spans
    language._attention_sdpa = _attention_sdpa
    language.create_attention_mask = _attention_mask
    language.scaled_dot_product_attention = _attention_sdpa
    _APPLIED = True
    return True


def is_applied() -> bool:
    return _APPLIED
