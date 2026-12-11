# SPDX-License-Identifier: Apache-2.0
"""Ideogram 4.6 transformer: Ideogram 4 blocks plus reference-latent tokens."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
from mlx import nn
from mlx_vlm.models.ideogram4.config import Ideogram4TransformerConfig
from mlx_vlm.models.ideogram4.transformer import (
    Ideogram4EmbedScalar,
    Ideogram4FinalLayer,
    Ideogram4MRoPE,
    Ideogram4RMSNorm,
    Ideogram4TransformerBlock,
)
from mlx_vlm.models.ideogram4.weights import _load_safetensors


class Ideogram46Transformer(nn.Module):
    """Single-stream DiT over packed text, reference and output image tokens."""

    def __init__(
        self, config: Ideogram4TransformerConfig, ref_in_channels: int
    ) -> None:
        super().__init__()
        dim = config.emb_dim
        self.input_proj = nn.Linear(config.in_channels, dim)
        self.ref_latent_proj = nn.Linear(ref_in_channels, dim)
        self.llm_cond_norm = Ideogram4RMSNorm(config.llm_features_dim, eps=1e-6)
        self.llm_cond_proj = nn.Linear(config.llm_features_dim, dim)
        self.t_embedding = Ideogram4EmbedScalar(dim, input_range=(0.0, 1.0))
        self.adaln_proj = nn.Linear(dim, config.adanln_dim)
        self.embed_image_indicator = nn.Embedding(2, dim)
        self.reference_latent_indicator = nn.Embedding(2, dim)
        self.rotary_emb = Ideogram4MRoPE(
            head_dim=dim // config.num_heads,
            base=config.rope_theta,
            mrope_section=config.mrope_section,
        )
        self.layers = [
            Ideogram4TransformerBlock(
                hidden_size=dim,
                intermediate_size=config.intermediate_size,
                num_heads=config.num_heads,
                norm_eps=config.norm_eps,
                adanln_dim=config.adanln_dim,
            )
            for _ in range(config.num_layers)
        ]
        self.final_layer = Ideogram4FinalLayer(
            hidden_size=dim,
            out_channels=config.in_channels,
            adanln_dim=config.adanln_dim,
        )

    def embed_conditioning(
        self, llm_features: mx.array, ref_latents: mx.array
    ) -> mx.array:
        """Embed the text and reference tokens, which are fixed across steps."""
        dtype = self.input_proj.weight.dtype
        image_role = self.embed_image_indicator.weight
        reference_role = self.reference_latent_indicator.weight
        text = self.llm_cond_proj(self.llm_cond_norm(llm_features.astype(dtype)))
        text = text + image_role[0] + reference_role[0]
        references = self.ref_latent_proj(ref_latents.astype(dtype))
        references = references + image_role[0] + reference_role[1]
        return mx.concatenate([text, references], axis=1)

    def position_embeddings(self, position_ids: mx.array) -> tuple[mx.array, mx.array]:
        """Return MRoPE cos/sin tables for ``(batch, tokens, 3)`` positions."""
        dtype = self.input_proj.weight.dtype
        cos, sin = self.rotary_emb(position_ids)
        return cos.astype(dtype), sin.astype(dtype)

    def __call__(
        self,
        conditioning: mx.array,
        x: mx.array,
        t: mx.array,
        *,
        cos: mx.array,
        sin: mx.array,
        segment_ids: mx.array,
    ) -> mx.array:
        """Predict the flow-matching velocity of the output image tokens ``x``."""
        dtype = self.input_proj.weight.dtype
        image = self.input_proj(x.astype(dtype))
        image = (
            image
            + self.embed_image_indicator.weight[1]
            + self.reference_latent_indicator.weight[0]
        )
        h = mx.concatenate([conditioning, image], axis=1)
        t_cond = mx.expand_dims(self.t_embedding(t.astype(dtype)), axis=1)
        adaln_input = nn.silu(self.adaln_proj(t_cond))
        for layer in self.layers:
            h = layer(
                h,
                segment_ids=segment_ids,
                cos=cos,
                sin=sin,
                adaln_input=adaln_input,
            )
        image_tokens = h[:, conditioning.shape[1] :]
        return self.final_layer(image_tokens, c=adaln_input).astype(mx.float32)


def load_transformer(model_path: Path) -> Ideogram46Transformer:
    """Load the diffusers ``transformer`` component of an Ideogram 4.6 checkpoint."""
    root = model_path / "transformer"
    config = json.loads((root / "config.json").read_text())
    transformer = Ideogram46Transformer(
        Ideogram4TransformerConfig.from_dict(config),
        ref_in_channels=int(config["ref_in_channels"]),
    )
    transformer.load_weights(
        list(fuse_attention_projections(_load_safetensors(root)).items()),
        strict=True,
    )
    mx.eval(transformer.parameters())
    return transformer


def fuse_attention_projections(weights: dict[str, mx.array]) -> dict[str, mx.array]:
    """Map diffusers' split q/k/v and ``to_out.0`` onto fused ``qkv`` and ``o``."""
    fused: dict[str, mx.array] = {}
    for key, value in weights.items():
        if key.endswith((".attention.to_k.weight", ".attention.to_v.weight")):
            continue
        if key.endswith(".attention.to_q.weight"):
            prefix = key.removesuffix("to_q.weight")
            fused[f"{prefix}qkv.weight"] = mx.concatenate(
                [
                    value,
                    weights[f"{prefix}to_k.weight"],
                    weights[f"{prefix}to_v.weight"],
                ]
            )
        else:
            fused[key.replace(".attention.to_out.0.", ".attention.o.")] = value
    return fused
