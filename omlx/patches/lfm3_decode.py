# SPDX-License-Identifier: Apache-2.0
"""Fuse LFM3's gated short convolution and feed-forward activation."""

from functools import cache

import mlx.core as mx
from mlx_lm.models.activations import swiglu
from mlx_vlm.models.lfm3.language import MLP, DecoderLayer, ShortConv


@cache
def _decode_kernel():
    return mx.fast.metal_kernel(
        name="omlx_lfm3_decode_conv",
        input_names=["projected", "state", "weight"],
        output_names=["output", "next_state"],
        source=r"""
            uint d = thread_position_in_grid.x;
            uint batch = thread_position_in_grid.y;
            uint width = threads_per_grid.x;
            uint offset = batch * 3 * width + d;
            uint base = batch * (K - 1) * width + d;
            T value = projected[offset] * projected[offset + 2 * width];
            float acc = 0;
            for (uint j = 0; j < K - 1; ++j) {
                T past = state[base + j * width];
                acc += float(past) * float(weight[d * K + j]);
                if (j > 0) next_state[base + (j - 1) * width] = past;
            }
            next_state[base + (K - 2) * width] = value;
            acc += float(value) * float(weight[d * K + K - 1]);
            output[batch * width + d] = projected[offset + width] * T(acc);
        """,
    )


class _DecodeConv(ShortConv):
    def _convolve_projected(self, projected, mask, cache, gdn_sink):
        batch, steps, channels = projected.shape
        weight = self.conv.weight
        width = weight.shape[0]
        state = cache[0] if cache is not None else None
        if (
            steps != 1
            or mask is not None
            or gdn_sink is not None
            or state is None
            or cache.lengths is not None
            or channels != 3 * width
            or state.shape != (batch, self.L_cache - 1, width)
            or state.dtype != projected.dtype
            or weight.dtype != projected.dtype
            or projected.dtype not in (mx.float16, mx.bfloat16)
            or mx.default_device() != mx.gpu
        ):
            return super()._convolve_projected(projected, mask, cache, gdn_sink)

        output, cache[0] = _decode_kernel()(
            inputs=[projected, state, weight],
            template=[("T", projected.dtype), ("K", self.L_cache)],
            grid=(width, batch, 1),
            threadgroup=(min(256, width), 1, 1),
            output_shapes=[(batch, 1, width), state.shape],
            output_dtypes=[projected.dtype, projected.dtype],
        )
        cache.advance(1)
        return output


class _FusedMLP(MLP):
    def __call__(self, x):
        return self.w2(swiglu(self.w1(x), self.w3(x)))


def apply_lfm3_decode_patch(model) -> None:
    """Specialize loaded LFM3 layers without changing the shared LFM2 class."""
    for _, module in model.named_modules():
        if type(module) is MLP:
            module.__class__ = _FusedMLP
        elif isinstance(module, DecoderLayer) and not module.is_attention_layer:
            conv = module.conv
            if type(conv) is ShortConv and not conv.bias and conv.L_cache > 1:
                conv.__class__ = _DecodeConv
