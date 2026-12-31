# SPDX-License-Identifier: Apache-2.0
"""NoPE Sparse MQA and DSA Lightning Indexer for Mistral Large 5."""

from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import KVCache

from ...custom_kernels.nax import is_nax_available
from ...custom_kernels.sparse_index import fast as index_fast
from .. import qwen35_verify_qmm
from ..glm_moe_dsa.indexer_nax import indexer_scores_nax, max_rows_per_call
from ..qwen35_verify_sdpa_split import ChainKVCache
from . import kv_affine8, sparse_mqa_metal3, sparse_mqa_nax
from .config import TextConfig
from .kernels import (
    FP8_HEADER,
    _get_kernel,
    decode_exact_linear,
    indexer_scores_d128,
    project,
)

_NATIVE_TOPK_SIZES = (512, 2048)
_NAX_INDEXER_MIN_ROWS = 8
_SPARSE_MQA_MICRO_CHUNK = 16
_SPARSE_MQA_BATCHED_ROWS = 64


_ROUND_FP8 = """
    const uint base = thread_position_in_grid.x * 4;
    float v[4];
    uint peak = 0;
    for (uint i = 0; i < 4; ++i) {
        v[i] = float(x[base + i]);
        peak = max(peak, as_type<uint>(v[i]) & 0x7fffffffu);
    }
    peak = simd_max(peak);
    const float scale = exp2(ceil(log2(max(as_type<float>(peak) / 448.0f, 0x1p-126f))));
    const uint block = (base / 128) * 129;
    if (PACK && base % 128 == 0) {
        y[block + 128] = peak >= 0x7f800000u ? 255u : as_type<uint>(scale) >> 23;
    }
    for (uint i = 0; i < 4; ++i) {
        const float a = clamp(v[i] / scale, -448.0f, 448.0f);
        // E4M3 has three fraction bits and a minimum normal exponent of -6.
        const uint exponent = as_type<uint>(max(abs(a), 0x1p-6f)) & 0x7f800000u;
        const float step = as_type<float>(exponent) * 0.125f;
        const float rounded = rint(a / step) * step;
        if constexpr (PACK) {
            const uint mag = as_type<uint>(abs(rounded));
            const uint code = mag < 0x3c800000u ? uint(abs(rounded) * 512) : (mag >> 20) - 960u;
            y[block + base % 128 + i] = uchar(code | ((as_type<uint>(rounded) >> 24) & 128u));
        } else {
            y[base + i] = bfloat16_t(peak >= 0x7f800000u ? NAN : rounded * scale);
        }
    }
"""


def _round_fp8(x: mx.array, width: int, *, pack: bool = False) -> mx.array:
    if width == 128 and x.dtype == mx.bfloat16 and mx.default_device() == mx.gpu:
        kernel = _get_kernel("ml5_round_fp8", ["x"], ["y"], _ROUND_FP8)
        output: mx.array
        (output,) = kernel(
            inputs=[x],
            template=[("PACK", pack)],
            grid=(x.size // 4, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[
                (*x.shape[:-1], x.shape[-1] // 128 * 129) if pack else x.shape
            ],
            output_dtypes=[mx.uint8 if pack else x.dtype],
        )
        return output
    return _round_fp8_mlx(x, width, pack)


@mx.compile
def _round_fp8_mlx(x: mx.array, width: int, pack: bool = False) -> mx.array:
    blocks = x.reshape(-1, width).astype(mx.float32)
    peak = mx.max(mx.abs(blocks), axis=1, keepdims=True)
    exponent = mx.ceil(mx.log2(mx.maximum(peak / 448, 2.0**-126)))
    scale = mx.power(2.0, exponent)
    codes = mx.to_fp8(mx.clip(blocks / scale, -448, 448))
    if pack:
        scales = (exponent + 127).astype(mx.uint8)
        return mx.concatenate([codes, scales], axis=1).reshape(*x.shape[:-1], -1)
    return (mx.from_fp8(codes, mx.float32) * scale).astype(x.dtype).reshape(x.shape)


_EXPAND_FP8 = """
    const uint i = thread_position_in_grid.x * 4;
    const auto v = ml5_load4(x + (i / 128) * 129, i % 128);
    for (uint j = 0; j < 4; ++j) y[i + j] = v[j];
"""


def _expand_fp8(x: mx.array, dtype: mx.Dtype) -> mx.array:
    if x.dtype != mx.uint8:
        return x
    shape = (*x.shape[:-1], x.shape[-1] // 129 * 128)
    if dtype == mx.bfloat16 and mx.default_device() == mx.gpu:
        kernel = _get_kernel("ml5_expand_fp8", ["x"], ["y"], _EXPAND_FP8, FP8_HEADER)
        output: mx.array
        (output,) = kernel(
            inputs=[x],
            grid=(x.size // 129 * 32, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[shape],
            output_dtypes=[dtype],
        )
        return output
    blocks = x.reshape(-1, 129)
    scale = mx.power(2.0, blocks[:, 128:].astype(mx.float32) - 127)
    return (
        (mx.from_fp8(blocks[:, :128], mx.float32) * scale).astype(dtype).reshape(shape)
    )


_GATHER_FP8 = """
    const uint i = thread_position_in_grid.x * 4;
    const uint row = i / 256;
    const uint pos = min(uint(idx[row]), uint(k_shape[2] - 1));
    const auto keys = ml5_load4(k + pos * 258, i % 256);
    const auto vals = ml5_load4(v + pos * 258, i % 256);
    for (uint j = 0; j < 4; ++j) {
        ko[i + j] = keys[j];
        vo[i + j] = vals[j];
    }
"""


def _gather_fp8(
    keys: mx.array, values: mx.array, idx: mx.array
) -> tuple[mx.array, mx.array]:
    kernel = _get_kernel(
        "ml5_gather_fp8", ["k", "v", "idx"], ["ko", "vo"], _GATHER_FP8, FP8_HEADER
    )
    k, v = kernel(
        inputs=[keys, values, idx],
        grid=(idx.size * 64, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(*idx.shape, 256)] * 2,
        output_dtypes=[mx.bfloat16] * 2,
    )
    return k, v


def _select_topk(scores: mx.array, topk: int) -> mx.array:
    """Select top-k key indices per query row using native radix top-k when supported."""
    if (
        mx.default_device() == mx.gpu
        and index_fast.is_native_available()
        and topk in _NATIVE_TOPK_SIZES
        and scores.dtype in (mx.bfloat16, mx.float16)
    ):
        idx = index_fast.dsa_topk_indices(
            scores[:, None, :, :], topk, causal_valid_prefix=False
        )
        return idx[:, 0, :, :].astype(mx.int32)
    return mx.argpartition(-scores, kth=topk - 1, axis=-1)[..., :topk].astype(mx.int32)


class MistralLarge5Indexer(nn.Module):
    """NoPE DSA lightning indexer (4 or 8 heads, dim 128, topk 2048)."""

    def __init__(
        self,
        hidden_size: int,
        n_heads: int,
        head_dim: int,
        topk: int,
        norm_eps: float = 1e-6,
        fp8: bool = False,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.index_topk = topk
        self.fp8 = fp8
        self.weights_scale = (head_dim**-0.5) * (n_heads**-0.5)

        self.q_input_norm = nn.LayerNorm(hidden_size, eps=norm_eps)
        self.wq_b = nn.Linear(hidden_size, n_heads * head_dim, bias=False)
        self.wk = nn.Linear(hidden_size, head_dim, bias=False)
        self.weights_proj = nn.Linear(hidden_size, n_heads, bias=False)
        self.k_norm = nn.LayerNorm(head_dim, eps=norm_eps)

    def _score_chunk(
        self,
        q_chunk: mx.array,
        k: mx.array,
        w_chunk: mx.array,
        q_offset: int,
        mask_chunk: Any | None,
    ) -> mx.array:
        batch, lc, _, head_dim = q_chunk.shape
        kv_len = k.shape[2]
        if q_chunk.dtype != mx.bfloat16:
            k = _expand_fp8(k, q_chunk.dtype)

        decode_scores = (
            lc < _NAX_INDEXER_MIN_ROWS or qwen35_verify_qmm.is_row_exact_armed()
        )
        if (
            mx.default_device() == mx.gpu
            and batch == 1
            and mask_chunk is None
            and head_dim == 128
            and not decode_scores
            and q_chunk.dtype == mx.bfloat16
            and k.dtype in (mx.bfloat16, mx.uint8)
            and is_nax_available()
        ):
            out = indexer_scores_nax(
                mx.contiguous(q_chunk[0]),
                mx.contiguous(_expand_fp8(k, q_chunk.dtype).squeeze((0, 1))),
                mx.contiguous(w_chunk[0].astype(mx.bfloat16)),
                q_offset,
                kv_len,
                1,
            )
            if out is not None:
                return out[None, :, :]

        if (
            mx.default_device() == mx.gpu
            and mask_chunk is None
            and not decode_scores
            and not is_nax_available()
            and sparse_mqa_metal3.supports_indexer(q_chunk, k, w_chunk)
        ):
            use_native_topk = (
                index_fast.is_native_available()
                and self.index_topk in _NATIVE_TOPK_SIZES
            )
            return sparse_mqa_metal3.indexer_scores_tiled(
                q_chunk,
                k,
                w_chunk,
                q_offset,
                out_dtype=q_chunk.dtype if use_native_topk else mx.float32,
                sentinel=-1e30 if use_native_topk else -float("inf"),
            )

        if (
            mx.default_device() == mx.gpu
            and mask_chunk is None
            and decode_scores
            and head_dim == 128
            and q_chunk.shape[2] in (4, 8)
            and (q_chunk.dtype == k.dtype or k.dtype == mx.uint8)
            and q_chunk.dtype in (mx.bfloat16, mx.float16)
        ):
            use_native_topk = (
                index_fast.is_native_available()
                and self.index_topk in _NATIVE_TOPK_SIZES
            )
            return indexer_scores_d128(
                q_chunk,
                k,
                w_chunk,
                q_offset,
                out_dtype=q_chunk.dtype if use_native_topk else mx.float32,
                sentinel=-1e30 if use_native_topk else -float("inf"),
            )

        k = _expand_fp8(k, q_chunk.dtype)
        q_h = q_chunk.transpose(0, 2, 1, 3)
        dots = mx.matmul(q_h, k.swapaxes(-1, -2)).astype(mx.float32)
        scores = mx.sum(
            mx.maximum(dots, 0.0) * w_chunk.transpose(0, 2, 1)[..., None],
            axis=1,
        )

        neg_inf = mx.array(-float("inf"), dtype=mx.float32)
        if q_offset < kv_len - 1:
            q_pos = mx.arange(q_offset, q_offset + lc, dtype=mx.int32)[None, :, None]
            k_pos = mx.arange(kv_len, dtype=mx.int32)[None, None, :]
            scores = mx.where(k_pos <= q_pos, scores, neg_inf)

        if isinstance(mask_chunk, mx.array):
            if mask_chunk.dtype == mx.bool_:
                scores = mx.where(mask_chunk.squeeze(1), scores, neg_inf)
            else:
                scores = scores + mask_chunk.squeeze(1).astype(mx.float32)

        if (
            mx.default_device() == mx.gpu
            and index_fast.is_native_available()
            and self.index_topk in _NATIVE_TOPK_SIZES
            and q_chunk.dtype in (mx.bfloat16, mx.float16)
        ):
            sentinel = mx.array(-1e30, dtype=mx.float32)
            scores = mx.where(mx.isfinite(scores), scores, sentinel).astype(
                q_chunk.dtype
            )
        return scores

    def __call__(
        self,
        x: mx.array,
        mask: Any | None = None,
        cache: Any | None = None,
        *,
        pack: bool = False,
    ) -> mx.array | None:
        batch, q_len, _ = x.shape
        q = decode_exact_linear(self.wq_b, self.q_input_norm(x)).reshape(
            batch, q_len, self.n_heads, self.head_dim
        )
        k = self.k_norm(decode_exact_linear(self.wk, x))
        k = k.reshape(batch, 1, q_len, self.head_dim)
        if self.fp8:
            k = _round_fp8(k, self.head_dim, pack=pack)
        weights = decode_exact_linear(self.weights_proj, x).astype(mx.float32)
        weights = weights * self.weights_scale

        if cache is not None:
            k, _ = cache.update_and_fetch(
                k, mx.zeros((batch, 1, q_len, 0), dtype=k.dtype)
            )
        if isinstance(cache, ChainKVCache):
            base = cache.base
            parts = (base.keys[..., : base.offset, :], k)
            scores = [
                self._score_chunk(q, part, weights, part.shape[2] - 1, None)
                for part in parts
            ]
            return _select_topk(mx.concatenate(scores, axis=-1), self.index_topk)

        kv_len = k.shape[2]
        if self.index_topk >= kv_len:
            return None

        if self.fp8:
            q = _round_fp8(q, self.head_dim)
        offset = kv_len - q_len
        step = max_rows_per_call(kv_len)
        picks: list[mx.array] = []
        for lo in range(0, q_len, step):
            hi = min(q_len, lo + step)
            mask_chunk = (
                mask[:, :, lo:hi, :]
                if isinstance(mask, mx.array) and mask.ndim == 4
                else None
            )
            scores = self._score_chunk(
                q[:, lo:hi],
                k,
                weights[:, lo:hi],
                offset + lo,
                mask_chunk,
            )
            picks.append(_select_topk(scores, self.index_topk))
            if hi < q_len:
                mx.eval(picks[-1])
        return picks[0] if len(picks) == 1 else mx.concatenate(picks, axis=1)


class MistralSparseMQAAttention(nn.Module):
    """NoPE Multi-Query Attention with optional DSA top-k sparse selection."""

    kv_affine8 = False

    def __init__(
        self,
        config: TextConfig,
        *,
        has_indexer: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.v_head_dim = config.v_head_dim or config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.k_size = self.num_kv_heads * self.head_dim
        self.v_size = self.num_kv_heads * self.v_head_dim
        self.scale = self.head_dim**-0.5

        self.qkv_proj = nn.Linear(
            self.hidden_size, self.q_size + self.k_size + self.v_size, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim, self.hidden_size, bias=False
        )

        self.fp8_kv_cache = config.fp8_kv_cache
        topk = config.index_topk
        self.has_indexer = bool(has_indexer and topk is not None)
        self.packed_mqa = self.has_indexer and config.packed_mqa
        if self.has_indexer:
            assert topk is not None
            self.indexer: MistralLarge5Indexer | None = MistralLarge5Indexer(
                hidden_size=config.hidden_size,
                n_heads=config.index_n_heads,
                head_dim=config.index_head_dim,
                topk=topk,
                norm_eps=config.indexer_norm_eps,
                fp8=config.fp8_indexer,
            )
        else:
            self.indexer = None

    def _sparse_mqa(
        self,
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        topk_idx: mx.array,
        mask: Any | None,
    ) -> mx.array:
        """Exact top-k sparse MQA attention over selected key/value rows."""
        batch, _, q_len, _ = queries.shape
        kv_len = keys.shape[2]

        offset = kv_len - q_len
        q_pos = mx.arange(offset, kv_len, dtype=mx.int32)[None, :, None]
        valid = topk_idx <= q_pos
        if isinstance(mask, mx.array) and mask.ndim == 4 and mask.dtype == mx.bool_:
            valid = valid & mx.take_along_axis(mask[:, 0], topk_idx, axis=-1)

        packed_affine = self.kv_affine8 and keys.dtype == mx.uint8
        if packed_affine and q_len >= _SPARSE_MQA_BATCHED_ROWS:
            keys = kv_affine8.unpack(keys, queries.dtype)
            values = kv_affine8.unpack(values, queries.dtype)
            packed_affine = False
        fused_gather = (
            keys.dtype == mx.uint8
            and not packed_affine
            and queries.dtype == mx.bfloat16
            and batch == 1
            and mx.default_device() == mx.gpu
        )
        if q_len == 1 and not packed_affine:
            if fused_gather:
                k_sel, v_sel = _gather_fp8(keys, values, topk_idx)
            else:
                idx_1 = topk_idx[:, 0, :]
                k_sel = mx.take_along_axis(keys.squeeze(1), idx_1[:, :, None], axis=1)[
                    :, None, :, :
                ]
                v_sel = mx.take_along_axis(
                    values.squeeze(1), idx_1[:, :, None], axis=1
                )[:, None, :, :]
                k_sel = _expand_fp8(k_sel, queries.dtype)
                v_sel = _expand_fp8(v_sel, queries.dtype)
            sel_mask = valid[:, None, :, :]
            return mx.fast.scaled_dot_product_attention(
                queries, k_sel, v_sel, scale=self.scale, mask=sel_mask
            )

        if (
            mx.default_device() == mx.gpu
            and not isinstance(mask, mx.array)
            and q_len >= _SPARSE_MQA_BATCHED_ROWS
            and sparse_mqa_nax.supports(queries, keys, values, topk_idx)
        ):
            if is_nax_available():
                attention = sparse_mqa_nax.sparse_mqa_attention
                keys = _expand_fp8(keys, queries.dtype)
                values = _expand_fp8(values, queries.dtype)
            else:
                attention = sparse_mqa_metal3.sparse_mqa_attention
            return attention(queries, keys, values, topk_idx, self.scale)

        outs: list[mx.array] = []
        # Integer indexing the singleton batch in MLX copies the entire KV prefix.
        axes = (0, 1) if batch == 1 else (1,)
        k_flat = keys.squeeze(axes)
        v_flat = values.squeeze(axes)
        topk = topk_idx.shape[-1]
        b_idx = mx.arange(batch, dtype=mx.int32)[:, None, None] if batch > 1 else None
        for start in range(0, q_len, _SPARSE_MQA_MICRO_CHUNK):
            end = min(start + _SPARSE_MQA_MICRO_CHUNK, q_len)
            chunk_len = end - start
            q_c = queries[:, :, start:end, :].transpose(0, 2, 1, 3)
            idx_c = topk_idx[:, start:end, :]
            val_c = valid[:, start:end, :]
            if packed_affine:
                k_sel = kv_affine8.gather(k_flat, idx_c, queries.dtype)
                v_sel = kv_affine8.gather(v_flat, idx_c, queries.dtype)
            elif fused_gather:
                k_sel, v_sel = _gather_fp8(keys, values, idx_c)
            elif b_idx is None:
                k_sel = mx.take(k_flat.reshape(-1, k_flat.shape[-1]), idx_c, axis=0)
                v_sel = mx.take(v_flat.reshape(-1, v_flat.shape[-1]), idx_c, axis=0)
            else:
                k_sel = k_flat[b_idx, idx_c]
                v_sel = v_flat[b_idx, idx_c]

            k_sel = _expand_fp8(k_sel, queries.dtype)
            v_sel = _expand_fp8(v_sel, queries.dtype)
            bias = None
            if isinstance(mask, mx.array) and mask.ndim == 4 and mask.dtype != mx.bool_:
                bias = mx.take_along_axis(mask[:, 0, start:end, :], idx_c, axis=-1)
            if q_len >= _SPARSE_MQA_BATCHED_ROWS or bias is not None:
                scores = (
                    mx.matmul(q_c, k_sel.swapaxes(-1, -2)).astype(mx.float32)
                    * self.scale
                )
                if bias is not None:
                    scores = scores + bias[:, :, None, :].astype(mx.float32)
                scores = mx.where(val_c[:, :, None, :], scores, -mx.inf)
                probs = mx.softmax(scores, axis=-1).astype(v_sel.dtype)
                outs.append(mx.matmul(probs, v_sel).transpose(0, 2, 1, 3))
                continue

            eff_b = batch * chunk_len
            out_c = mx.fast.scaled_dot_product_attention(
                q_c.reshape(eff_b, self.num_heads, 1, self.head_dim),
                k_sel.reshape(eff_b, 1, topk, self.head_dim),
                v_sel.reshape(eff_b, 1, topk, self.v_head_dim),
                scale=self.scale,
                mask=val_c.reshape(eff_b, 1, 1, topk),
            )
            out_c = out_c.reshape(
                batch, chunk_len, self.num_heads, self.v_head_dim
            ).transpose(0, 2, 1, 3)
            outs.append(out_c)
        return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)

    def _chain_sparse_mqa(
        self,
        queries: mx.array,
        base: KVCache,
        tail_keys: mx.array,
        tail_values: mx.array,
        topk_idx: mx.array,
    ) -> mx.array:
        split = base.offset
        row = topk_idx[:, 0, :, None]
        base_row = mx.minimum(row, split - 1)
        tail_row = mx.maximum(row - split, 0)

        def pick(stored: mx.array, tail: mx.array) -> mx.array:
            return mx.where(
                row < split,
                mx.take_along_axis(stored.squeeze(1), base_row, axis=1),
                mx.take_along_axis(tail.squeeze(1), tail_row, axis=1),
            )[:, None]

        return mx.fast.scaled_dot_product_attention(
            queries,
            pick(base.keys, tail_keys),
            pick(base.values, tail_values),
            scale=self.scale,
        )

    def _full_attention(
        self, queries: mx.array, keys: mx.array, values: mx.array, mask: Any | None
    ) -> mx.array:
        if self.kv_affine8 and keys.dtype == mx.uint8:
            keys = kv_affine8.unpack(keys, queries.dtype)
            values = kv_affine8.unpack(values, queries.dtype)
        else:
            keys = _expand_fp8(keys, queries.dtype)
            values = _expand_fp8(values, queries.dtype)
        return mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=self.scale, mask=mask
        )

    def __call__(
        self,
        x: mx.array,
        mask: Any | None = None,
        cache: Any | None = None,
        shared_topk_idx: mx.array | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        batch, q_len, _ = x.shape

        qkv = project(self.qkv_proj, x)
        queries, keys, values = mx.split(
            qkv, [self.q_size, self.q_size + self.k_size], axis=-1
        )
        queries = queries.reshape(
            batch, q_len, self.num_heads, self.head_dim
        ).transpose(0, 2, 1, 3)
        keys = keys.reshape(batch, q_len, self.num_kv_heads, self.head_dim).transpose(
            0, 2, 1, 3
        )
        values = values.reshape(
            batch, q_len, self.num_kv_heads, self.v_head_dim
        ).transpose(0, 2, 1, 3)

        pack = self.packed_mqa and cache is not None
        if self.fp8_kv_cache:
            keys = _round_fp8(
                keys, min(self.head_dim, 128), pack=pack and not self.kv_affine8
            )
            values = _round_fp8(
                values, min(self.v_head_dim, 128), pack=pack and not self.kv_affine8
            )

        kv_cache = (
            cache[0] if (cache is not None and self.indexer is not None) else cache
        )
        idx_cache = (
            cache[1] if (cache is not None and self.indexer is not None) else None
        )

        if kv_cache is not None:
            if self.kv_affine8:
                keys, values = kv_affine8.pack(keys), kv_affine8.pack(values)
            keys, values = kv_cache.update_and_fetch(keys, values)

        topk_idx = shared_topk_idx
        if self.indexer is not None:
            topk_idx = self.indexer(x, mask=mask, cache=idx_cache, pack=pack)

        if (
            q_len > 1
            and qwen35_verify_qmm.is_row_exact_armed()
            and (topk_idx is None or keys.shape[2] - q_len < topk_idx.shape[-1])
        ):
            rows = []
            for i in range(q_len):
                length = keys.shape[2] - q_len + i + 1
                q = queries[:, :, i : i + 1]
                k, v = keys[:, :, :length], values[:, :, :length]
                row_mask = (
                    mask[..., i : i + 1, :length]
                    if isinstance(mask, mx.array)
                    else None
                )
                if topk_idx is None or length <= topk_idx.shape[-1]:
                    rows.append(self._full_attention(q, k, v, row_mask))
                else:
                    rows.append(
                        self._sparse_mqa(q, k, v, topk_idx[:, i : i + 1], row_mask)
                    )
            output = mx.concatenate(rows, axis=2)
        elif isinstance(kv_cache, ChainKVCache):
            output = self._chain_sparse_mqa(
                queries, kv_cache.base, keys, values, topk_idx
            )
        elif topk_idx is not None:
            output = self._sparse_mqa(queries, keys, values, topk_idx, mask)
        else:
            output = self._full_attention(queries, keys, values, mask)

        output = output.transpose(0, 2, 1, 3).reshape(
            batch, q_len, self.num_heads * self.v_head_dim
        )
        return project(self.o_proj, output), topk_idx
