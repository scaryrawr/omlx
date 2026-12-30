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


class BreezeLinear(nn.Linear):
    """Share guided decoder weights without changing single-row GEMV rounding."""

    def __call__(self, x):
        if not _guided.get():
            return super().__call__(x)
        return mx.concatenate(
            [super().__call__(x[:1]), super().__call__(x[1:])], axis=0
        )


def fuse_breeze_depth(model: nn.Module) -> None:
    """Fuse single-branch attention and pair guided depth decoding."""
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

    def depth_tokens(
        first_codebook,
        conditional_hidden,
        *,
        unconditional_hidden,
        cfg_scale,
        temperature,
        top_p,
        top_k,
    ):
        token = _guided.set(unconditional_hidden is not None)
        try:
            if unconditional_hidden is None:
                return original(
                    instance,
                    first_codebook,
                    conditional_hidden,
                    unconditional_hidden=None,
                    cfg_scale=cfg_scale,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                )
            depth = instance.depth_decoder
            cache = depth.model.make_cache()
            depth.start_frame(
                mx.concatenate([conditional_hidden, unconditional_hidden]), cache
            )
            sampled = []
            codebook = first_codebook
            for head_idx in range(instance.num_codebooks - 1):
                embeds = depth.model.embed_codebook_token(codebook, head_idx)
                hidden = depth.model.step(
                    mx.broadcast_to(embeds, (2, *embeds.shape[1:])), cache
                )[:, -1, :]
                weight = depth.codebooks_head.weight[head_idx]
                conditional = hidden[:1] @ weight
                unconditional = hidden[1:] @ weight
                logits = unconditional + cfg_scale * (conditional - unconditional)
                logits = instance._mask_reserved_codec_logits(logits)
                codebook = instance._sample_array(
                    logits, temperature=temperature, top_p=top_p, top_k=top_k
                ).reshape(1)
                mx.async_eval(codebook)
                sampled.append(codebook)
            if not sampled:
                return [first_codebook]
            return [first_codebook, *mx.concatenate(sampled).tolist()]
        finally:
            _guided.reset(token)

    model._depth_tokens = depth_tokens
    for layer in layers:
        layer.self_attn = BreezeAttention(layer.self_attn)
    for _, module in model.depth_decoder.model.named_modules():
        if type(module) is nn.Linear:
            module.__class__ = BreezeLinear
