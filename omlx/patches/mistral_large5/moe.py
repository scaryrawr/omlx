# SPDX-License-Identifier: Apache-2.0
"""Dense Clamped-ReLU2 FFN and Latent Shortcut MoE for Mistral Large 5."""

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.switch_layers import (
    QuantizedSwitchLinear,
    SwitchLinear,
    _gather_sort,
    _scatter_unsort,
)

from .config import TextConfig
from .kernels import (
    clamped_relu2_fast,
    mxfp4_switch_mlp,
    route_topk,
    wide_read_rms_norm,
    wide_write,
)


def clamped_relu2(x: mx.array, clamp_scale: float) -> mx.array:
    """Apply Mistral Large 5 tanh-clamped squared ReLU activation."""
    return clamped_relu2_fast(x, clamp_scale)


class ClampedReLU2FeedForward(nn.Module):
    """Non-gated feed-forward network with tanh-clamped squared ReLU."""

    def __init__(
        self, hidden_size: int, intermediate_size: int, clamp_scale: float
    ) -> None:
        super().__init__()
        self.clamp_scale = clamp_scale
        self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(clamped_relu2(self.w1(x), self.clamp_scale))


class SwitchClampedReLU2MLP(nn.Module):
    """Non-gated switched expert MLP with clamped squared-ReLU activation."""

    def __init__(
        self,
        input_dims: int,
        hidden_dims: int,
        num_experts: int,
        clamp_scale: float,
    ) -> None:
        super().__init__()
        self.clamp_scale = clamp_scale
        self.w1 = SwitchLinear(input_dims, hidden_dims, num_experts, bias=False)
        self.w2 = SwitchLinear(hidden_dims, input_dims, num_experts, bias=False)

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        scores: mx.array | None = None,
        weighted_sum: bool = False,
    ) -> mx.array:
        do_sort = indices.size >= 64
        if (
            scores is not None
            and weighted_sum
            and mx.default_device() == mx.gpu
            and 0 < indices.size < 64
            and indices.shape[-1] <= 32
            and _is_mxfp4(self.w1)
            and _is_mxfp4(self.w2)
        ):
            return mxfp4_switch_mlp(
                x,
                indices,
                scores,
                self.w1.weight,
                self.w1.scales,
                self.w2.weight,
                self.w2.scales,
                self.clamp_scale,
            )
        x = mx.expand_dims(x, (-2, -3))
        idx = indices
        inv_order = None
        if do_sort:
            x, idx, inv_order = _gather_sort(x, indices)
        h = clamped_relu2(self.w1(x, idx, sorted_indices=do_sort), self.clamp_scale)
        y = self.w2(h, idx, sorted_indices=do_sort)
        if do_sort:
            y = _scatter_unsort(y, inv_order, indices.shape)
        y = y.squeeze(-2)
        if scores is not None and weighted_sum:
            return mx.sum(y * scores[..., None].astype(y.dtype), axis=-2)
        return y


def _is_mxfp4(layer: nn.Module) -> bool:
    return isinstance(layer, QuantizedSwitchLinear) and layer.mode == "mxfp4"


class WideResidualReadout(nn.Module):
    """Mix wide residual streams into one model-width tensor."""

    def __init__(self, num_residuals: int) -> None:
        super().__init__()
        self.num_residuals = num_residuals
        self.read_logit = mx.zeros((num_residuals,), dtype=mx.float32)

    def read(self, streams: mx.array) -> mx.array:
        # streams: (B, T, S, D)
        factors = mx.sigmoid(self.read_logit.astype(mx.float32)).astype(streams.dtype)
        # Sum over stream axis in float32 for precision matching vLLM
        return mx.sum(
            streams.astype(mx.float32)
            * factors.astype(mx.float32)[None, None, :, None],
            axis=-2,
        ).astype(streams.dtype)

    def read_normed(self, streams: mx.array, norm: nn.RMSNorm) -> mx.array:
        return wide_read_rms_norm(streams, self.read_logit, norm.weight, norm.eps)


class WideResidualConnection(WideResidualReadout):
    """Wide residual stream reader + retention-discounted writer."""

    def __init__(self, num_residuals: int, max_forget: float) -> None:
        super().__init__(num_residuals)
        self.max_forget = float(max_forget)
        self.write_logit = mx.zeros((num_residuals,), dtype=mx.float32)
        self.retention_logit = mx.zeros((num_residuals,), dtype=mx.float32)

    def write(self, streams: mx.array, update: mx.array) -> mx.array:
        return wide_write(
            streams, update, self.write_logit, self.retention_logit, self.max_forget
        )


class MistralLatentMoE(nn.Module):
    """Shortcut latent MoE with clamped squared-ReLU routed and shared experts."""

    def __init__(
        self,
        config: TextConfig,
        *,
        has_shortcut: bool = True,
        uses_wide_residual: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.latent_size = config.moe_latent_size
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = float(config.routed_scaling_factor)
        self.scoring_func = config.scoring_func
        self.norm_topk_prob = config.norm_topk_prob
        self.router_bias_space = config.router_bias_space
        self.has_shortcut = has_shortcut
        self.uses_wide_residual = uses_wide_residual

        if uses_wide_residual:
            self.shortcut_wide_residual: WideResidualReadout | None = (
                WideResidualReadout(config.num_residual_streams)
            )
        else:
            self.shortcut_wide_residual = None

        if has_shortcut:
            self.shortcut_norm: nn.RMSNorm | None = nn.RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
        else:
            self.shortcut_norm = None

        self.gate = nn.Linear(config.hidden_size, self.num_experts, bias=False)
        if config.use_load_balancing_bias:
            self.router_biases: mx.array | None = mx.zeros(
                (self.num_experts,), dtype=mx.float32
            )
        else:
            self.router_biases = None

        self.routed_expert_down_proj = nn.Linear(
            config.hidden_size, self.latent_size, bias=False
        )
        self.routed_expert_norm = nn.RMSNorm(self.latent_size, eps=config.rms_norm_eps)
        self.routed_expert_up_proj = nn.Linear(
            self.latent_size, config.hidden_size, bias=False
        )
        self.switch_mlp = SwitchClampedReLU2MLP(
            self.latent_size,
            config.moe_intermediate_size,
            self.num_experts,
            config.activation_tanh_clamp_scale,
        )
        self.shared_experts = ClampedReLU2FeedForward(
            config.hidden_size,
            config.moe_intermediate_size * config.n_shared_experts,
            config.activation_tanh_clamp_scale,
        )

    def _route(self, router_input: mx.array) -> tuple[mx.array, mx.array]:
        return route_topk(
            self.gate(router_input),
            self.router_biases,
            top_k=self.top_k,
            softmax=self.scoring_func != "sigmoid",
            bias_in_logits=self.router_bias_space == "logit",
            normalize=self.norm_topk_prob,
            scale=self.routed_scaling_factor,
        )

    def __call__(self, ffn_input: mx.array, shortcut_input: mx.array) -> mx.array:
        inds, weights = self._route(shortcut_input)
        routed_in = self.routed_expert_down_proj(shortcut_input)
        routed_out = self.switch_mlp(routed_in, inds, scores=weights, weighted_sum=True)
        routed_out = self.routed_expert_up_proj(self.routed_expert_norm(routed_out))
        shared_out = self.shared_experts(ffn_input)
        return routed_out + shared_out
