# SPDX-License-Identifier: Apache-2.0

from functools import cache

import mlx.core as mx
from mlx_vlm.models.qwen_image import transformer as qwen_image

_original_qwen_rope = qwen_image._apply_rope


@cache
def _qwen_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen_image_rope",
        input_names=["x", "cosines", "sines"],
        output_names=["out"],
        source="""
            uint i = thread_position_in_grid.x;
            uint token = (i / (heads * pairs)) % x_shape[1];
            uint j = token * pairs + i % pairs;
            float a = x[2*i], b = x[2*i+1];
            float c = cosines[j], s = sines[j];
            // MLX rounds each product before the sum. Prevent FMA contraction.
            volatile float ac = a*c, bs = b*s, as_ = a*s, bc = b*c;
            out[2*i] = bfloat(ac - bs);
            out[2*i+1] = bfloat(as_ + bc);
        """,
    )


def qwen_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Rotate adjacent pairs in the projection's native token-major layout."""
    if x.dtype != mx.bfloat16 or mx.default_device() != mx.gpu:
        return _original_qwen_rope(x, cos, sin)
    tokens = x.transpose(0, 2, 1, 3)
    out: list[mx.array] = _qwen_kernel()(
        inputs=[tokens, cos, sin],
        template=[("heads", x.shape[1]), ("pairs", x.shape[-1] // 2)],
        grid=(x.size // 2, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[tokens.shape],
        output_dtypes=[x.dtype],
    )
    return out[0].transpose(0, 2, 1, 3)
