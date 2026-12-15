# SPDX-License-Identifier: Apache-2.0
"""Fish Audio Realtime1 Thinker: causal audio encoder + Qwen3.5 MoE text model."""

from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from ..base import InputEmbeddingsFeatures
from ..qwen3_5_moe import LanguageModel as Qwen3_5MoeLanguageModel
from ..qwen3_5_moe import Model as Qwen3_5MoeModel
from ..qwen3_vl.qwen3_vl import masked_scatter
from .audio import AudioEncoder
from .config import ModelConfig

_AUDIO_PREFIXES = ("audio_encoder.", "audio_tower.")
_CONV_NAMES = ("conv2d1", "conv2d2", "conv2d3")


class LanguageModel(Qwen3_5MoeLanguageModel):
    def get_rope_index(
        self,
        input_ids: mx.array,
        image_grid_thw: Optional[mx.array] = None,
        video_grid_thw: Optional[mx.array] = None,
        attention_mask: Optional[mx.array] = None,
    ):
        batch_size, seq_length = input_ids.shape
        if attention_mask is None:
            position_ids = mx.broadcast_to(
                mx.arange(seq_length)[None, :], (batch_size, seq_length)
            )
            return position_ids, mx.zeros((batch_size, 1), dtype=input_ids.dtype)
        position_ids = mx.cumsum(attention_mask.astype(mx.int64), axis=-1) - 1
        rope_deltas = position_ids.max(axis=-1, keepdims=True) + 1
        rope_deltas = rope_deltas - attention_mask.sum(axis=-1, keepdims=True)
        position_ids = mx.where(attention_mask == 0, 1, position_ids)
        return position_ids, rope_deltas


class Model(Qwen3_5MoeModel):
    def __init__(self, config: ModelConfig):
        nn.Module.__init__(self)
        self.config = config
        self.audio_tower = AudioEncoder(config.audio_encoder_config)
        self.language_model = LanguageModel(config.text_config, config)

    def get_input_embeddings(
        self,
        input_ids: Optional[mx.array] = None,
        pixel_values: Optional[mx.array] = None,
        **kwargs,
    ):
        inputs_embeds = self.language_model.model.embed_tokens(input_ids)
        input_features = kwargs.get("input_features")
        if input_features is not None:
            lengths = kwargs["input_features_mask"].sum(axis=-1).tolist()
            audio_embeds = mx.concatenate(
                [
                    self.audio_tower(input_features[i, :length])
                    for i, length in enumerate(lengths)
                ]
            )
            audio_mask = input_ids == self.config.audio_token_id
            audio_tokens = audio_mask.sum().item()
            if audio_tokens != audio_embeds.shape[0]:
                raise ValueError(
                    f"Fish audio placeholders ({audio_tokens}) do not match "
                    f"encoded audio frames ({audio_embeds.shape[0]})"
                )
            inputs_embeds = masked_scatter(
                inputs_embeds,
                mx.broadcast_to(audio_mask[..., None], inputs_embeds.shape),
                audio_embeds.astype(inputs_embeds.dtype),
            )

        position_ids, rope_deltas = self.language_model.get_rope_index(
            input_ids, attention_mask=kwargs.get("mask")
        )
        return InputEmbeddingsFeatures(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            rope_deltas=rope_deltas,
        )

    def sanitize(self, weights):
        audio = {}
        text = {}
        for key, value in weights.items():
            if key.startswith(_AUDIO_PREFIXES):
                audio[f"audio_tower.{key.split('.', 1)[1]}"] = value
            elif not key.startswith("mtp."):
                text[key] = value

        sanitized = super().sanitize(text)
        conv_shapes = {
            f"audio_tower.{name}.weight": getattr(self.audio_tower, name).weight.shape
            for name in _CONV_NAMES
        }
        for key, value in audio.items():
            if key in conv_shapes and value.shape != conv_shapes[key]:
                value = value.transpose(0, 2, 3, 1)
            sanitized[key] = value
        return sanitized
