# SPDX-License-Identifier: Apache-2.0

from contextvars import ContextVar
from functools import cache
from weakref import proxy

import mlx.core as mx
import mlx.nn as nn

_guided = ContextVar("breeze_guided_depth", default=False)
_HEADS = 8
_KV_HEADS = 2
_DIM = 128
_PAIRS = (_HEADS + _KV_HEADS) * (_DIM // 2)


@cache
def _rope_append():
    return mx.fast.metal_kernel(
        name="omlx_breeze_rope_append",
        input_names=["query", "key", "value", "freqs", "prev_k", "prev_v", "offset"],
        output_names=["q", "k", "v"],
        source="""
            uint i = thread_position_in_grid.x;
            constexpr uint stride = D / 2;
            if (i < pairs) {
                uint head = i / stride, col = i % stride;
                bool is_query = head < heads;
                uint src = (is_query ? head : head - heads) * D + col;
                float phase = float(offset) * (1.0f / freqs[col]);
                float cs = metal::fast::cos(phase), sn = metal::fast::sin(phase);
                float a = is_query ? query[src] : key[src];
                float b = is_query ? query[src + stride] : key[src + stride];
                bfloat first = bfloat(a * cs - b * sn);
                bfloat second = bfloat(a * sn + b * cs);
                if (is_query) {
                    q[src] = first;
                    q[src + stride] = second;
                } else {
                    uint dst = ((head - heads) * (offset + 1) + offset) * D + col;
                    k[dst] = first;
                    k[dst + stride] = second;
                    v[dst] = value[src];
                    v[dst + stride] = value[src + stride];
                }
            } else {
                uint pos = i - pairs;
                // Two KV heads: leave one position after each head's prefix.
                uint dst = pos + (pos >= offset * D ? D : 0);
                k[dst] = prev_k[pos];
                v[dst] = prev_v[pos];
            }
        """,
    )


class BreezeAttention(nn.Module):
    """Rotate the depth decoder's Q/K heads and append one codebook position."""

    def __init__(self, attn):
        super().__init__()
        self.attn = attn

    def __call__(self, x, mask=None, cache=None):
        attn = self.attn
        if (
            _guided.get()
            or cache is None
            or x.shape != (1, 1, _HEADS * _DIM)
            or x.dtype != mx.bfloat16
        ):
            return attn(x, mask, cache)
        query, key, value = attn.q_proj(x), attn.k_proj(x), attn.v_proj(x)
        offset = cache.offset
        prev_k, prev_v = cache.state if offset else (key, value)
        shape = (1, _KV_HEADS, offset + 1, _DIM)
        q, k, v = _rope_append()(
            inputs=[query, key, value, attn.rope._freqs, prev_k, prev_v, offset],
            template=[("heads", _HEADS), ("D", _DIM), ("pairs", _PAIRS)],
            grid=(_PAIRS + _KV_HEADS * _DIM * offset, 1, 1),
            threadgroup=(_DIM, 1, 1),
            output_shapes=[(1, _HEADS, 1, _DIM), shape, shape],
            output_dtypes=[x.dtype] * 3,
        )
        cache.state = k, v
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale, mask=mask)
        return attn.o_proj(out.reshape(x.shape))


def fuse_breeze_depth(model: nn.Module) -> None:
    """Use compact per-frame KV storage for Breeze's single-branch depth decoder."""
    layers = model.depth_decoder.model.layers
    attn = layers[0].self_attn
    if (
        (attn.n_heads, attn.n_kv_heads, attn.head_dim) != (_HEADS, _KV_HEADS, _DIM)
        or type(attn.rope).__name__ != "Llama3RoPE"
        or attn.rope.traditional
        or attn.q_proj.weight.dtype != mx.bfloat16
    ):
        return

    original = model._depth_tokens.__func__
    instance = proxy(model)

    def depth_tokens(*args, unconditional_hidden, **kwargs):
        # Guided frames interleave two independent cache chains and run faster unfused.
        token = _guided.set(unconditional_hidden is not None)
        try:
            return original(
                instance, *args, unconditional_hidden=unconditional_hidden, **kwargs
            )
        finally:
            _guided.reset(token)

    model._depth_tokens = depth_tokens
    for layer in layers:
        layer.self_attn = BreezeAttention(layer.self_attn)
