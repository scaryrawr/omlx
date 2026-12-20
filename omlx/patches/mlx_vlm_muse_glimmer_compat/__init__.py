# SPDX-License-Identifier: Apache-2.0
"""Muse Glimmer vision caching and DFlash compatibility."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_APPLIED = False


def apply_mlx_vlm_muse_glimmer_compat_patch() -> bool:
    """Adapt the native Muse Glimmer model for vision caching and DFlash."""
    global _APPLIED
    if _APPLIED:
        return False

    try:
        _patch_native_model()
        _patch_dflash_model()
    except Exception as exc:
        logger.debug("Muse Glimmer mlx-vlm compat patch failed: %s", exc)
        return False

    _APPLIED = True
    logger.info("Muse Glimmer mlx-vlm compatibility patch applied")
    return True


def is_applied() -> bool:
    return _APPLIED


def _patch_native_model() -> None:
    from mlx_vlm.models.muse_glimmer.muse_glimmer import Model

    if not hasattr(Model, "encode_image") and hasattr(Model, "_encode_image"):
        Model.encode_image = Model._encode_image


def _patch_dflash_model() -> None:
    try:
        from dflash_mlx.models.muse_glimmer import Attention, DecoderLayer
        from mlx_vlm.models.muse_glimmer.language import (
            _finish_mlp,
            _prepare_mlp_input,
        )
        from mlx_vlm.models.rope_utils import initialize_rope
    except ImportError:
        return
    if getattr(DecoderLayer, "_omlx_mlx_vlm_parity", False):
        return

    original_attention_init = Attention.__init__

    def attention_init(self, args, layer_idx):
        original_attention_init(self, args, layer_idx)
        theta = (
            float(args.layer_rope_theta[layer_idx])
            if self.use_rope
            else float(args.rope_parameters.get("rope_theta", 500000.0))
        )
        self.rope = initialize_rope(
            self.head_dim,
            base=theta,
            traditional=False,
            scaling_config={"rope_type": "default", "rope_theta": theta},
            max_position_embeddings=args.max_position_embeddings,
            implementation="eager",
        )

    def __call__(self, x, mask=None, cache=None):
        residual = x
        attention_output = self.self_attn(
            self.input_layernorm(x), mask=mask, cache=cache
        )
        residual, mlp_input = _prepare_mlp_input(
            residual,
            attention_output,
            self.post_attention_layernorm.weight,
            self.pre_feedforward_layernorm.weight,
            self.post_attention_layernorm.eps,
            self.pre_feedforward_layernorm.eps,
        )
        return _finish_mlp(
            residual,
            self.mlp(mlp_input),
            self.post_feedforward_layernorm.weight,
            self.post_feedforward_layernorm.eps,
        )

    Attention.__init__ = attention_init
    DecoderLayer.__call__ = __call__
    DecoderLayer._omlx_mlx_vlm_parity = True


__all__ = ["apply_mlx_vlm_muse_glimmer_compat_patch", "is_applied"]
