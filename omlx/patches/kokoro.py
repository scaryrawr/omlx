# SPDX-License-Identifier: Apache-2.0

from functools import cache, partial

import mlx.core as mx
import mlx.nn as nn


@cache
def _gate_kernel():
    return mx.fast.metal_kernel(
        name="omlx_kokoro_lstm_gates",
        input_names=["projected", "recurrent", "cell", "step"],
        output_names=["h", "c"],
        header="""
            inline float kokoro_sigmoid(float x) {
                float tail = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
                return x < 0 ? tail : 1.0f - tail;
            }
        """,
        source="""
            uint j = thread_position_in_grid.x;
            uint batch = j / H;
            uint r = batch * 4 * H + j % H;
            uint p = (batch * projected_shape[1] + step) * 4 * H + j % H;
            float i = kokoro_sigmoid(projected[p] + recurrent[r]);
            float f = kokoro_sigmoid(projected[p+H] + recurrent[r+H]);
            float g = metal::precise::tanh(projected[p+2*H] + recurrent[r+2*H]);
            float o = kokoro_sigmoid(projected[p+3*H] + recurrent[r+3*H]);
            // MLX rounds both products before adding the cell contributions.
            volatile float keep = f * cell[j], write = i * g;
            float state = keep + write;
            c[j] = state;
            h[j] = o * metal::precise::tanh(state);
        """,
    )


def _direction(wx, wh, bias, reverse, x, hidden=None, cell=None):
    projected = mx.addmm(bias, x, wx.T)
    batch, length, _ = x.shape
    width = wh.shape[1]
    shape = (batch, width)
    if hidden is None:
        hidden = mx.zeros(shape)
    if cell is None:
        cell = mx.zeros(shape)
    outputs = []
    cells = []
    kernel = _gate_kernel()
    steps = range(length - 1, -1, -1) if reverse else range(length)
    for step in steps:
        hidden, cell = kernel(
            inputs=[projected, hidden @ wh.T, cell, step],
            template=[("H", width)],
            grid=(batch * width, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[shape, shape],
            output_dtypes=[mx.float32, mx.float32],
        )
        outputs.append(hidden)
        cells.append(cell)
    if reverse:
        outputs.reverse()
        cells.reverse()
    return mx.stack(outputs, axis=1), mx.stack(cells, axis=1)


def fuse_kokoro_lstm(model: nn.Module) -> None:
    """Install fused gate updates on Kokoro's FP32 recurrent layers."""
    for _, layer in model.named_modules():
        if (
            type(layer).__name__ != "LSTM"
            or not layer.bias
            or layer.Wh_forward.dtype != mx.float32
        ):
            continue
        layer._forward_direction = partial(
            _direction,
            layer.Wx_forward,
            layer.Wh_forward,
            layer.bias_ih_forward + layer.bias_hh_forward,
            False,
        )
        layer._backward_direction = partial(
            _direction,
            layer.Wx_backward,
            layer.Wh_backward,
            layer.bias_ih_backward + layer.bias_hh_backward,
            True,
        )
