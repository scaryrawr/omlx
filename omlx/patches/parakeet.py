# SPDX-License-Identifier: Apache-2.0

from functools import cache
from typing import TYPE_CHECKING

import mlx.core as mx
import mlx.nn as nn

if TYPE_CHECKING:
    from mlx_audio.stt.models.parakeet.conformer import Convolution


@cache
def _depthwise_kernel():
    return mx.fast.metal_kernel(
        name="omlx_parakeet_depthwise_bn_silu",
        input_names=["x", "w", "mean", "variance", "gamma", "beta", "eps"],
        output_names=["out"],
        source="""
            int i = thread_position_in_grid.x;
            int c = i % channels;
            int t = (i / channels) % x_shape[1];
            float sum = 0;
            for (int j = 0; j < 9; ++j) {
                if (uint(t + j - 4) < uint(x_shape[1])) {
                    sum += x[i + (j - 4) * channels] * w[c * 9 + j];
                }
            }
            float norm = (sum - mean[c]) * metal::precise::rsqrt(variance[c] + eps);
            // MLX rounds BatchNorm before adding the bias and uses a symmetric sigmoid.
            volatile float scaled = norm * gamma[c];
            float z = scaled + beta[c];
            float tail = 1.0f / (1.0f + metal::precise::exp(metal::abs(z)));
            out[i] = z * (z < 0 ? tail : 1.0f - tail);
        """,
    )


class ParakeetConv(nn.Module):
    """Fuse the nine-tap depthwise convolution, inference BatchNorm and SiLU."""

    def __init__(self, conv: "Convolution"):
        super().__init__()
        self.conv = conv

    def __call__(self, x: mx.array, valid: mx.array | None = None) -> mx.array:
        conv = self.conv
        bn = conv.batch_norm
        if bn.training or x.dtype != mx.float32 or mx.default_device() != mx.gpu:
            result: mx.array = conv(x, valid)
            return result
        x = nn.glu(conv.pointwise_conv1(x), axis=-1)
        if valid is not None:
            x = mx.where(valid[..., None], x, 0)
        out = _depthwise_kernel()(
            inputs=[
                x,
                conv.depthwise_conv.weight,
                bn.running_mean,
                bn.running_var,
                bn.weight,
                bn.bias,
                bn.eps,
            ],
            template=[("channels", x.shape[-1])],
            grid=(x.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[x.dtype],
        )
        projected: mx.array = conv.pointwise_conv2(out[0])
        return projected


def fuse_parakeet_convolutions(model: nn.Module) -> None:
    """Specialize the bias-free Parakeet TDT encoder after loading its weights."""
    cls = type(model)
    if (cls.__module__, cls.__name__) != (
        "mlx_audio.stt.models.parakeet.parakeet",
        "ParakeetTDT",
    ):
        return
    config = model.encoder_config
    if config.use_bias or config.conv_kernel_size != 9:
        return
    for layer in model.encoder.layers:
        if layer.conv.depthwise_conv.weight.dtype == mx.float32:
            layer.conv = ParakeetConv(layer.conv)
