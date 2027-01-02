# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Mistral Large 5 (NemoChonk) architecture and oMLX integration."""

import base64
import dataclasses
import errno
import json
import os
import tempfile
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from jinja2 import Template
from mlx.utils import tree_flatten
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from omlx import oq
from omlx.adapter.output_parser import detect_output_parser
from omlx.admin import routes as admin_routes
from omlx.api.thinking import prompt_opens_thinking
from omlx.api.utils import (
    cache_reasoning_output,
    chat_template_preserves_mid_system,
    uses_native_reasoning_content,
)
from omlx.cache.paged_ssd_cache import numerics_revision_for_model
from omlx.cache.vision_feature_cache import VisionFeatureSSDCache
from omlx.custom_kernels import moe_staging
from omlx.custom_kernels.nax import is_nax_available
from omlx.engine.base import GenerationOutput
from omlx.engine.vlm import VLMBatchedEngine, _apply_template_thinking_mode
from omlx.engine_pool import EnginePool
from omlx.lora_adapters import (
    AdapterError,
    adapter_info,
    apply_adapter,
    compatibility_problem,
)
from omlx.model_discovery import (
    VLM_MODEL_TYPES,
    VLM_NATIVE_TEXT_MODEL_TYPES,
    discover_models,
    estimate_model_size,
)
from omlx.models.vlm import VLMModelAdapter
from omlx.patches import m5_gather_qmm_nax as nax
from omlx.patches.mistral_large5 import a8 as mistral5_a8
from omlx.patches.mistral_large5 import compact as mistral5_compact
from omlx.patches.mistral_large5 import compact_estimate as mistral5_estimate
from omlx.patches.mistral_large5 import kv_affine8, loading, sparse_mqa_metal3
from omlx.patches.mistral_large5 import language as mistral5_language
from omlx.patches.mistral_large5 import loading as mistral5_loading
from omlx.patches.mistral_large5 import moe as mistral5_moe
from omlx.patches.mistral_large5 import oq as mistral5_oq
from omlx.patches.mistral_large5 import sparse_mqa as mistral5_sparse_mqa
from omlx.patches.mistral_large5.compact_decode import decode as compact_decode
from omlx.patches.mistral_large5.compact_down import project_down
from omlx.patches.mistral_large5.compact_pack import pack_experts
from omlx.patches.mistral_large5.compact_up import project_up
from omlx.patches.mistral_large5.config import (
    ModelConfig,
    TextConfig,
    VisionConfig,
    blocks_of_sublayers,
    parse_hybrid_layer_pattern,
    release_config,
)
from omlx.patches.mistral_large5.convert import convert_checkpoint
from omlx.patches.mistral_large5.gdp import (
    MistralGDPAttention,
    RMSNormGated,
    _conv_silu,
    gdp_recurrence,
    gdp_recurrence_ref,
)
from omlx.patches.mistral_large5.kernels import (
    DRAFT_SCAN_BLOCK,
    affine_decode_head,
    affine_q4_decode_head,
    clamped_relu2_fast,
    draft_candidate_head,
    indexer_scores_d128,
    mxfp4_switch_mlp,
    rms_norm_gated_64,
    route_topk,
    wide_read2_rms_norm,
    wide_read_rms_norm,
    wide_write,
)
from omlx.patches.mistral_large5.loading import _quantize_model_for_weights
from omlx.patches.mistral_large5.model import Model
from omlx.patches.mistral_large5.moe import (
    ClampedReLU2FeedForward,
    MistralLatentMoE,
    SwitchClampedReLU2MLP,
    WideResidualConnection,
    clamped_relu2,
)
from omlx.patches.mistral_large5.processing import (
    CHAT_TEMPLATE,
    MistralEffortHistory,
    load_tokenizer,
    tekken_tokenizer,
)
from omlx.patches.mistral_large5.vision import MistralLarge5PatchMerger
from omlx.patches.mlx_lm_mtp import batch_generator as mtp_batch_generator
from omlx.patches.mlx_lm_mtp import batch_generator as mtp_bg
from omlx.patches.mlx_lm_mtp import batched_head
from omlx.patches.mlx_lm_mtp.draft_scan import (
    DRAFT_SCAN_GROUP,
    draft_scan,
    draft_scan_rows,
)
from omlx.patches.moe_expert_offload import (
    _mistral_capacities,
    apply_moe_expert_offload,
    estimate_offload_admission_bytes,
    moe_offload_caches,
)
from omlx.patches.moe_offload_compat import moe_offload_compatibility
from omlx.patches.moe_verify_gather import ExpertReads
from omlx.patches.qwen35_verify_qmm import _is_armed, set_verify_qmm_armed
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, SchedulerConfig, _token_bytes
from omlx.utils.model_loading import (
    _has_mtp_heads,
    _is_mtp_compatible,
    cast_bf16_params_to_fp16,
    lightning_mtp_supported,
)
from omlx.utils.sampling import make_sampler
from omlx.utils.tokenizer import create_streaming_detokenizer

NEMOCHONK_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)

needs_metal = pytest.mark.skipif(
    not mx.metal.is_available() or mx.default_device() != mx.gpu,
    reason="requires Metal",
)

needs_nax = pytest.mark.skipif(
    not is_nax_available() or mx.default_device() != mx.gpu,
    reason="requires a NAX GPU",
)


def _tiny_config(
    *,
    with_vision: bool = False,
    index_topk: int = 8,
    pattern: str = "M-M*E",
    packed: bool = False,
    head_dim: int = 32,
) -> ModelConfig:
    text = TextConfig(
        vocab_size=128,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=head_dim,
        intermediate_size=128,
        rms_norm_eps=1e-5,
        hybrid_layer_pattern=pattern,
        num_residual_streams=3,
        wide_residual_max_forget=0.1,
        activation_tanh_clamp_scale=16.0,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        linear_num_householder=3,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        moe_latent_size=32,
        n_shared_experts=1,
        routed_scaling_factor=3.16,
        use_load_balancing_bias=True,
        router_bias_space="score",
        index_topk=index_topk,
        index_n_heads=2,
        index_head_dim=16,
        unemb_logits_in_fp32=True,
        mtp_config={
            "n_layers": 1,
            "depth": 3,
            "norm_strategy": "megatron",
            "is_moe": True,
            "shortcut_moe": True,
            "dsa": {"topk": index_topk, "n_heads": 2, "head_dim": 16, "norm_eps": 1e-6},
        },
    )
    if packed:
        text = replace(
            text,
            num_attention_heads=16,
            head_dim=256,
            v_head_dim=256,
            index_n_heads=4,
            index_head_dim=128,
            fp8_kv_cache=True,
            fp8_indexer=True,
        )
    vis = (
        VisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            head_dim=8,
            image_size=56,
            patch_size=14,
        )
        if with_vision
        else None
    )
    return ModelConfig(text_config=text, vision_config=vis, spatial_merge_size=2)


def test_nemochonk_hybrid_layer_pattern() -> None:
    mixers, ffns = parse_hybrid_layer_pattern(NEMOCHONK_PATTERN)
    assert len(NEMOCHONK_PATTERN) == 72
    assert len(mixers) == 40
    assert mixers.count("linear_attention") == 32
    assert mixers.count("full_attention") == 8
    assert ffns.count("moe") == 28
    assert ffns.count("dense") == 4
    assert ffns.count("none") == 8
    sub_blocks = blocks_of_sublayers(NEMOCHONK_PATTERN)
    assert len(sub_blocks) == 72
    assert sub_blocks[0] == 0 and sub_blocks[1] == 0
    assert sub_blocks[4] == 2 and sub_blocks[5] == 3 and sub_blocks[6] == 3
    assert sub_blocks[-1] == 39


@pytest.mark.parametrize(
    "batch,seq_len,use_state,use_mask",
    [
        (1, 1, False, False),
        (1, 1, True, False),
        (2, 4, True, False),
        (2, 16, False, False),
        (2, 8, True, True),
    ],
)
def test_gdp_metal_matches_reference(
    batch: int, seq_len: int, use_state: bool, use_mask: bool
) -> None:
    mx.random.seed(42)
    n_heads, head_k, head_v, h_steps = 4, 128, 64, 3
    q = mx.random.normal((batch, seq_len, n_heads, head_k), dtype=mx.bfloat16) * 0.2
    k = (
        mx.random.normal((batch, seq_len, n_heads, h_steps, head_k), dtype=mx.bfloat16)
        * 0.2
    )
    v = (
        mx.random.normal((batch, seq_len, n_heads, h_steps, head_v), dtype=mx.bfloat16)
        * 0.2
    )
    g = mx.sigmoid(mx.random.normal((batch, seq_len, n_heads), dtype=mx.float32))
    beta = mx.sigmoid(
        mx.random.normal((batch, seq_len, n_heads, h_steps), dtype=mx.float32)
    )
    state = (
        mx.random.normal((batch, n_heads, head_v, head_k), dtype=mx.float32) * 0.1
        if use_state
        else None
    )
    mask = None
    if use_mask:
        mask = mx.array(
            [
                [True] * (seq_len - 2) + [False, False],
                [False, False] + [True] * (seq_len - 2),
            ]
        )

    y_ref, s_ref = gdp_recurrence_ref(q, k, v, g, beta, state=state, mask=mask)
    y_got, s_got = gdp_recurrence(q, k, v, g, beta, state=state, mask=mask)
    mx.eval(y_ref, s_ref, y_got, s_got)

    assert (
        float(mx.max(mx.abs(y_got.astype(mx.float32) - y_ref.astype(mx.float32))))
        < 5e-3
    )
    assert float(mx.max(mx.abs(s_got - s_ref))) < 1e-4


def test_rms_norm_gated_mamba2_order() -> None:
    mx.random.seed(7)
    norm = RMSNormGated(128, group_size=64, eps=1e-5)
    norm.weight = mx.random.normal((128,), dtype=mx.bfloat16)
    x = mx.random.normal((2, 3, 128), dtype=mx.bfloat16)
    gate = mx.random.normal((2, 3, 128), dtype=mx.bfloat16)
    got = norm(x, gate)

    # Reference: rms_norm(x * silu(gate)) * weight per 64-dim group
    xf = x.astype(mx.float32) * nn.silu(gate.astype(mx.float32))
    xg = xf.reshape(2, 3, 2, 64)
    ref = (xg * mx.rsqrt(mx.mean(xg * xg, axis=-1, keepdims=True) + 1e-5)).reshape(
        2, 3, 128
    )
    ref = (ref * norm.weight.astype(mx.float32)).astype(mx.bfloat16)
    mx.eval(got, ref)
    assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)))) < 1e-4


def test_wide_residual_read_write() -> None:
    conn = WideResidualConnection(3, max_forget=0.1)
    conn.read_logit = mx.array([0.0, 1.0, -1.0], dtype=mx.float32)
    conn.write_logit = mx.array([0.5, -0.5, 0.0], dtype=mx.float32)
    conn.retention_logit = mx.array([2.0, 0.0, -2.0], dtype=mx.float32)
    streams = mx.ones((1, 2, 3, 4), dtype=mx.float32)
    update = mx.full((1, 2, 4), 2.0, dtype=mx.float32)
    new_streams = conn.write(streams, update)
    read_out = conn.read(new_streams)
    mx.eval(new_streams, read_out)

    expected_w = 2.0 * mx.sigmoid(conn.write_logit)
    expected_ret = 1.0 - 0.1 * mx.sigmoid(-conn.retention_logit)
    expected_s = expected_ret + 2.0 * expected_w
    expected_r = mx.sum(mx.sigmoid(conn.read_logit) * expected_s)
    assert float(mx.max(mx.abs(read_out - expected_r))) < 1e-5


def test_clamped_relu2_bounds() -> None:
    x = mx.array([-100.0, -1.0, 0.0, 2.0, 100.0], dtype=mx.float32)
    y = clamped_relu2(x, clamp_scale=16.0)
    mx.eval(y)
    vals = y.tolist()
    assert vals[0] == 0.0 and vals[1] == 0.0 and vals[2] == 0.0
    assert 3.9 < vals[3] < 4.0
    assert abs(vals[4] - 256.0) < 1e-2


def test_shared_and_routed_experts_round_on_opposite_sides_of_square() -> None:
    dense = ClampedReLU2FeedForward(1, 1, 16.0)
    routed = SwitchClampedReLU2MLP(1, 1, 1, 16.0)
    for layer in (dense.w1, dense.w2, routed.w1, routed.w2):
        layer.weight = mx.ones(layer.weight.shape, dtype=mx.bfloat16)
    x = mx.array([[[0.9375]]], dtype=mx.bfloat16)
    assert dense(x).item() == 0.875
    assert routed(x, mx.array([[[0]]])).item() == 0.87890625


def test_router_preserves_small_logit_differences_before_bias() -> None:
    cfg = replace(
        _tiny_config().text_config,
        hidden_size=2,
        n_routed_experts=2,
        num_experts_per_tok=1,
        router_bias_space="logit",
    )
    moe = MistralLatentMoE(cfg)
    moe.gate.weight = mx.array([[1, 0], [1, 1]], mx.bfloat16)
    moe.router_biases = mx.array([1 / 1024, 0])
    indices, _ = moe._route(mx.array([[[1, 1 / 512]]], mx.bfloat16))
    assert indices.item() == 1


def test_routed_norm_applies_gain_before_bf16_rounding() -> None:
    cfg = replace(_tiny_config().text_config, moe_latent_size=4)
    norm = MistralLatentMoE(cfg).routed_expert_norm
    norm.weight = mx.full((4,), 11 / 64, mx.bfloat16)
    y = norm(mx.array([[1, 2, 3, 4]], mx.bfloat16))
    assert y.dtype == mx.bfloat16
    assert y[0, 2].item() == 0.1884765625


def test_fp8_attention_rounding_matches_mlx_across_bf16_scales() -> None:
    peaks = mx.arange(0x7F80, dtype=mx.uint16).view(mx.bfloat16)
    values = mx.linspace(-1, 1, 128)[None] * peaks[:, None]
    x = values.astype(mx.bfloat16)
    expected = mistral5_sparse_mqa._round_fp8_mlx(x, 128)
    actual = mistral5_sparse_mqa._round_fp8(x, 128)
    assert mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item()
    packed = mistral5_sparse_mqa._round_fp8(x, 128, pack=True)
    restored = mistral5_sparse_mqa._expand_fp8(packed, x.dtype)
    assert mx.array_equal(restored.view(mx.uint16), expected.view(mx.uint16)).item()


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_packed_mqa_preserves_scores_and_selected_rows(dtype) -> None:
    mx.random.seed(31)
    cfg = _tiny_config(packed=True, index_topk=512)
    attn = mistral5_sparse_mqa.MistralSparseMQAAttention(cfg.text_config)
    attn.set_dtype(dtype)
    cache = CacheList(KVCache(), KVCache())
    tokens = mx.random.normal((1, 577, 64)).astype(dtype)
    expected, picks = attn(tokens)
    got, cached_picks = attn(tokens, cache=cache)
    assert mx.array_equal(picks, cached_picks).item()
    assert mx.array_equal(expected.view(mx.uint16), got.view(mx.uint16)).item()
    for member, widths in zip(cache.caches, [(258, 258), (129, 0)], strict=True):
        k, v = member.keys_and_values()
        assert (k.dtype, v.dtype) == (mx.uint8, mx.uint8)
        assert (k.shape[-1], v.shape[-1]) == widths
        assert member.offset == tokens.shape[1]

    for count in (1, 4):
        q = mx.random.normal((1, 16, count, 256)).astype(dtype)
        selected = picks[:, -count:]
        k, v = cache[0].keys_and_values()
        unpacked = [mistral5_sparse_mqa._expand_fp8(x, dtype) for x in (k, v)]
        ref = attn._sparse_mqa(q, *unpacked, selected, None)
        out = attn._sparse_mqa(q, k, v, selected, None)
        assert mx.array_equal(out.view(mx.uint16), ref.view(mx.uint16)).item()


def test_tiny_model_prefill_decode_equivalence_and_sparse_topk() -> None:
    mx.random.seed(123)
    cfg = _tiny_config(with_vision=False, index_topk=4)
    model = Model(cfg)
    model.language_model.attach_mtp()
    mx.eval(model.parameters())

    caches_full = model.language_model.make_cache()
    assert isinstance(caches_full[0], ArraysCache)
    assert isinstance(caches_full[1], ArraysCache)
    assert isinstance(caches_full[2], CacheList)
    assert isinstance(caches_full[2][0], KVCache)
    assert isinstance(caches_full[2][1], KVCache)

    # Sequence of length 7 (> index_topk=4 to exercise sparse top-k attention!)
    tokens = mx.array([[1, 5, 12, 33, 7, 19, 42]], dtype=mx.int32)
    out_full = model.language_model(tokens, cache=caches_full)

    # Split: prefill first 4 tokens, then decode tokens 4, 5, 6 one by one
    caches_step = model.language_model.make_cache()
    model.language_model(tokens[:, :4], cache=caches_step)
    step_logits = []
    for pos in range(4, 7):
        step_out = model.language_model(tokens[:, pos : pos + 1], cache=caches_step)
        step_logits.append(step_out.logits)
    got = mx.concatenate(step_logits, axis=1)
    ref = out_full.logits[:, 4:, :]
    mx.eval(got, ref)
    assert float(mx.max(mx.abs(got - ref))) < 1e-3

    # Exercise MTP forward pass
    mtp = model.language_model.mtp
    mtp_cache = mtp.make_cache()
    trunk_out = model.language_model(tokens[:, :4], return_hidden=True)
    embed = model.language_model.model.embed_tokens
    mtp_h = mtp(trunk_out.hidden_states, tokens[:, 1:5], embed, cache=mtp_cache)
    mx.eval(mtp_h)
    assert mtp_h.shape == (1, 4, cfg.text_config.hidden_size)


def test_patch_merger_matches_unfold_order() -> None:
    cfg = _tiny_config(with_vision=True)
    merger = MistralLarge5PatchMerger(cfg)
    # Single 4x4 patch grid (56x56 pixels with patch_size=14), dim=32
    x = mx.arange(16 * 32, dtype=mx.float32).reshape(16, 32)
    image_sizes = mx.array([[56, 56]])
    # Identity-check channel-major unfold ordering via raw linear weight
    merger.merging_layer.weight = mx.eye(32, 32 * 4, dtype=mx.float32)
    out = merger(x, image_sizes)
    mx.eval(out)
    assert out.shape == (4, 32)
    # Patch (0,0) has 2x2 sub-patches at rows [0, 1, 4, 5]; channel 0 is indices 0..3
    # With eye(32, 128), row 0 picks channel 0..7 across the first 4*8 entries:
    # Specifically entry 0 = x[0,0], entry 1 = x[1,0], entry 2 = x[4,0], entry 3 = x[5,0]
    assert out[0, 0].item() == x[0, 0].item()
    assert out[0, 1].item() == x[1, 0].item()
    assert out[0, 2].item() == x[4, 0].item()
    assert out[0, 3].item() == x[5, 0].item()


def test_vision_cache_reuses_images_in_growing_tool_history(monkeypatch) -> None:
    engine = VLMBatchedEngine("mistral_large5")
    model = Model(_tiny_config(with_vision=True))
    engine._vlm_model = model
    engine._processor = SimpleNamespace(tokenizer=_TemplateTok())
    engine._tokenizer = engine._processor.tokenizer
    images = [Image.new("RGB", (28, 28), "red"), Image.new("RGB", (56, 28), "blue")]
    pixels = mx.random.normal((2, 3, 28, 56), key=mx.random.key(12))
    sizes = mx.array([[28, 28], [28, 56]])
    ids = mx.array([[1, 10, 3, 10, 10, 4]])
    expected = model.get_input_embeddings(ids, pixels, image_sizes=sizes).inputs_embeds
    mx.eval(expected)

    def prepare(processor, *, images, **kwargs):
        n = len(images)
        return {
            "input_ids": ids[:, : 3 * n],
            "pixel_values": pixels[:n],
            "image_sizes": sizes[:n],
        }

    monkeypatch.setattr("mlx_vlm.utils.prepare_inputs", prepare)
    engine._vision_cache = VisionFeatureSSDCache()
    try:
        for n in (1, 2, 2):
            content = [{"type": "image"} for _ in range(n)]
            _, embeds, *_ = engine._prepare_vision_inputs(
                [{"role": "tool", "content": content}], images[:n]
            )
            assert mx.allclose(embeds, expected[:, : 3 * n], atol=1e-5).item()
        assert engine._vision_cache.stats["saves"] == 2
        assert engine._vision_cache.stats["hits"] == 3
    finally:
        engine._vision_cache.close()


def test_tool_parser_and_discovery_registration(tmp_path) -> None:
    assert "mistral_large5" in VLM_MODEL_TYPES
    assert "mistral_large5" in VLM_NATIVE_TEXT_MODEL_TYPES

    source = tmp_path / "release"
    _write_release(source)
    _, processor = loading.load(source)
    parsed = processor.tokenizer.tool_parser(
        '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
        '[TOOL_CALLS]get_time[ARGS]{"tz": "CET"}',
        None,
    )
    assert parsed == [
        {"name": "get_weather", "arguments": {"city": "Paris"}},
        {"name": "get_time", "arguments": {"tz": "CET"}},
    ]


def test_output_parser_normalizes_mistral5_think_tokens() -> None:
    class _FakeTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return {"[THINK]": [34], "[/THINK]": [35]}.get(text, [100])

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(
                {34: "[THINK]", 35: "[/THINK]", 100: "hi"}.get(i, "") for i in ids
            )

    tok = _FakeTok()
    factory = detect_output_parser("nemochonk", tok, {"model_type": "mistral_large5"})
    assert factory is not None
    assert factory.kind == "mistral_large5"
    session = factory.create_session(tok)
    assert session.process_token(34).stream_text == "<think>"
    assert session.process_token(100).stream_text == "hi"
    assert session.process_token(35).stream_text == "</think>"


def test_fused_metal_kernels_match_references() -> None:
    mx.random.seed(99)
    streams = mx.random.normal((2, 3, 3, 128)).astype(mx.bfloat16)
    r1 = mx.array([0.2, -0.5, 0.9], dtype=mx.float32)
    r2 = mx.array([-0.3, 0.7, 0.1], dtype=mx.float32)
    w1 = mx.random.normal((128,)).astype(mx.bfloat16)
    w2 = mx.random.normal((128,)).astype(mx.bfloat16)
    eps = 1e-5

    # Reference wide_read + RMSNorm (exact BF16 readout -> mx.fast.rms_norm)
    def ref_read_norm(s: mx.array, logit: mx.array, weight: mx.array) -> mx.array:
        weights = (
            mx.sigmoid(logit).astype(s.dtype).astype(mx.float32).reshape(1, 1, 3, 1)
        )
        x = mx.sum(s.astype(mx.float32) * weights, axis=-2).astype(s.dtype)
        return mx.fast.rms_norm(x, weight, eps)

    got1 = wide_read_rms_norm(streams, r1, w1, eps)
    exp1 = ref_read_norm(streams, r1, w1)
    assert mx.allclose(
        got1.astype(mx.float32), exp1.astype(mx.float32), rtol=2e-2, atol=2e-2
    ).item()

    got1_f32 = wide_read_rms_norm(
        streams.astype(mx.float32), r1, w1.astype(mx.float32), eps
    )
    exp1_f32 = ref_read_norm(streams.astype(mx.float32), r1, w1.astype(mx.float32))
    assert mx.max(mx.abs(got1_f32 - exp1_f32)).item() < 1e-5

    got_a, got_b = wide_read2_rms_norm(streams, r1, w1, r2, w2, eps)
    exp_b = ref_read_norm(streams, r2, w2)
    assert mx.allclose(
        got_a.astype(mx.float32), exp1.astype(mx.float32), rtol=2e-2, atol=2e-2
    ).item()
    assert mx.allclose(
        got_b.astype(mx.float32), exp_b.astype(mx.float32), rtol=2e-2, atol=2e-2
    ).item()

    # Reference wide_write
    upd = mx.random.normal((2, 3, 128)).astype(mx.bfloat16)
    wl = mx.array([0.1, 0.4, -0.2], dtype=mx.float32)
    ret = mx.array([-0.6, 0.2, 0.8], dtype=mx.float32)
    got_w = wide_write(streams, upd, wl, ret, 0.1)
    scale_w = (2.0 * mx.sigmoid(wl)).astype(mx.bfloat16).reshape(1, 1, 3, 1)
    scale_r = (1.0 - 0.1 * mx.sigmoid(-ret)).astype(mx.bfloat16).reshape(1, 1, 3, 1)
    exp_w = streams * scale_r + upd[:, :, None, :] * scale_w
    assert mx.allclose(
        got_w.astype(mx.float32), exp_w.astype(mx.float32), rtol=2e-2, atol=2e-2
    ).item()

    # Reference rms_norm_gated_64
    x = mx.random.normal((2, 4, 256)).astype(mx.bfloat16)
    g = mx.random.normal((2, 4, 256)).astype(mx.bfloat16)
    ow = mx.random.normal((256,)).astype(mx.bfloat16)
    got_rg = rms_norm_gated_64(x, g, ow, eps)
    gated = x.astype(mx.float32) * nn.silu(g.astype(mx.float32))
    gated = gated.reshape(2, 4, 4, 64)
    exp_rg = (
        mx.fast.rms_norm(gated, None, eps).reshape(2, 4, 256) * ow.astype(mx.float32)
    ).astype(mx.bfloat16)
    assert mx.allclose(
        got_rg.astype(mx.float32), exp_rg.astype(mx.float32), rtol=2e-2, atol=2e-2
    ).item()

    # Reference clamped_relu2_fast
    z = mx.random.normal((3, 5, 128)).astype(mx.bfloat16) * 4.0
    got_act = clamped_relu2_fast(z, 16.0)
    exp_act = clamped_relu2(z, 16.0)
    assert mx.allclose(
        got_act.astype(mx.float32), exp_act.astype(mx.float32), rtol=2e-2, atol=2e-2
    ).item()


@pytest.mark.parametrize(
    ("softmax", "bias_space", "normalize"),
    [
        (False, "score", True),
        (False, "logit", True),
        (True, None, False),
        (True, "score", True),
    ],
)
def test_route_topk_matches_reference_router(
    softmax: bool, bias_space: str | None, normalize: bool
) -> None:
    mx.random.seed(7)
    num_experts, top_k, scale = 300, 6, 2.5
    logits = mx.random.normal((5, num_experts))
    bias = None if bias_space is None else mx.random.normal((num_experts,)) * 0.1

    scores = mx.softmax(logits, axis=-1) if softmax else mx.sigmoid(logits)
    keys = scores
    if bias is not None:
        keys = (logits if bias_space == "logit" else scores) + bias
    want_inds = mx.argpartition(-keys, kth=top_k - 1, axis=-1)[..., :top_k]
    want_weights = mx.take_along_axis(scores, want_inds, axis=-1)
    if normalize:
        want_weights = want_weights / mx.sum(want_weights, axis=-1, keepdims=True)
    want_weights = want_weights * scale

    inds, weights = route_topk(
        logits,
        bias,
        top_k=top_k,
        softmax=softmax,
        bias_in_logits=bias_space == "logit",
        normalize=normalize,
        scale=scale,
    )
    got_order = mx.argsort(inds, axis=-1)
    want_order = mx.argsort(want_inds, axis=-1)
    got_inds = mx.take_along_axis(inds, got_order, axis=-1)
    assert mx.array_equal(
        got_inds, mx.take_along_axis(want_inds, want_order, axis=-1).astype(mx.uint32)
    ).item()
    assert mx.allclose(
        mx.take_along_axis(weights, got_order, axis=-1),
        mx.take_along_axis(want_weights, want_order, axis=-1),
        rtol=1e-5,
        atol=1e-6,
    ).item()
    got_keys = mx.take_along_axis(keys, inds.astype(mx.int32), axis=-1)
    assert mx.all(got_keys[:, :-1] >= got_keys[:, 1:]).item()


def test_route_topk_selects_distinct_valid_experts_for_nan_logits() -> None:
    logits = mx.full((2, 300), float("nan"))
    logits[1, 7] = 5.0
    inds, _ = route_topk(
        logits,
        mx.zeros((300,)),
        top_k=6,
        softmax=False,
        bias_in_logits=False,
        normalize=True,
        scale=1.0,
    )
    assert inds.tolist() == [[0, 1, 2, 3, 4, 5], [7, 0, 1, 2, 3, 4]]


def test_mxfp4_switch_mlp_matches_gather_path() -> None:
    mx.random.seed(11)
    # 288 and 1056 leave the last 32-lane pack and scale-group step partly filled.
    num_experts, dim, hidden, top_k = 16, 288, 1056, 4
    mlp = SwitchClampedReLU2MLP(dim, hidden, num_experts, clamp_scale=16.0)
    # Exact E2M1 values times a power-of-two scale per group, so every code occurs.
    e2m1 = mx.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
    for layer in (mlp.w1, mlp.w2):
        shape = layer.weight.shape
        codes = mx.random.randint(0, 16, shape)
        exps = mx.random.randint(-6, -2, (*shape[:-1], shape[-1] // 32, 1))
        layer.weight = (
            e2m1[codes].reshape(*shape[:-1], -1, 32) * mx.power(2.0, exps)
        ).reshape(shape)
    nn.quantize(mlp, group_size=32, bits=4, mode="mxfp4")
    x = mx.random.normal((1, 16, dim)).astype(mx.bfloat16)
    inds = mx.stack(
        [mx.random.permutation(num_experts)[:top_k] for _ in range(16)]
    ).reshape(1, 16, top_k)
    weights = mx.random.uniform(shape=(1, 16, top_k))

    want = mlp(x, inds, scores=weights, weighted_sum=True)[:, :3]
    got = mxfp4_switch_mlp(
        x[:, :3],
        inds[:, :3],
        weights[:, :3],
        mlp.w1.weight,
        mlp.w1.scales,
        mlp.w2.weight,
        mlp.w2.scales,
        mlp.clamp_scale,
    )
    assert got.shape == (1, 3, dim) and got.dtype == mx.bfloat16
    diff = mx.linalg.norm((got - want).astype(mx.float32))
    assert (diff / mx.linalg.norm(want.astype(mx.float32))).item() < 1e-2
    assert mlp(
        x[:, :0], inds[:, :0], scores=weights[:, :0], weighted_sum=True
    ).shape == (1, 0, dim)


def test_mixed_affine8_and_mxfp4_quantization_roundtrip() -> None:
    cfg = _tiny_config(with_vision=False)
    model = Model(cfg)
    raw_weights = dict(tree_flatten(model.parameters()))
    affine8 = {"group_size": 64, "bits": 8, "mode": "affine"}
    quantization: dict = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    quant_weights: dict[str, mx.array] = {}
    for k, v in raw_weights.items():
        if k.endswith(
            ("embed_tokens.weight", "lm_head.weight", ".self_attn.wqkv_gate.weight")
        ):
            stem = k.removesuffix(".weight")
            w, s, b = mx.quantize(v, **affine8)
            quant_weights[f"{stem}.weight"] = w
            quant_weights[f"{stem}.scales"] = s
            quant_weights[f"{stem}.biases"] = b
            quantization[stem] = affine8
        elif ".switch_mlp." in k and k.endswith(".weight"):
            stem = k.removesuffix(".weight")
            w, s = mx.quantize(v, group_size=32, bits=4, mode="mxfp4")
            quant_weights[f"{stem}.weight"] = w
            quant_weights[f"{stem}.scales"] = s
        else:
            quant_weights[k] = v
    cfg.quantization = quantization

    reloaded = Model(cfg)
    _quantize_model_for_weights(reloaded, quant_weights, cfg)
    reloaded.load_weights(list(quant_weights.items()), strict=True)
    embed = reloaded.language_model.model.embed_tokens
    assert isinstance(embed, nn.QuantizedEmbedding)
    assert (embed.bits, embed.group_size, embed.mode) == (8, 64, "affine")
    assert isinstance(reloaded.language_model.lm_head, nn.QuantizedLinear)
    experts = reloaded.language_model.layers[-1].mlp.switch_mlp.w1
    assert (experts.bits, experts.group_size, experts.mode) == (4, 32, "mxfp4")

    ids = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    out = reloaded(ids)
    assert out.logits.shape == (1, 4, cfg.text_config.vocab_size)


@pytest.mark.parametrize("accepted", [0, 1, 3])
def test_mtp_verify_and_gdp_rollback_matches_clean_decode(accepted: int) -> None:
    mx.random.seed(123)
    cfg = _tiny_config(with_vision=False)
    model = Model(cfg)
    lm = model.language_model
    lm.attach_mtp()
    lm.configure_mtp(True, depth=3, depth_fixed=True)
    assert lm.get_mtp_module() is not None
    assert lm._omlx_mtp_decode_enabled is True
    assert lm._omlx_mtp_head_hidden_normed is True

    prefix = mx.array([[3, 7, 11]], dtype=mx.int32)
    draft_block = mx.array([[15, 21, 29, 37]], dtype=mx.int32)
    next_tok = mx.array([[42]], dtype=mx.int32)

    # 1. Speculative path: prefill prefix, verify 4-token block with return_hidden=True,
    #    rollback to `accepted`, then decode `next_tok`.
    spec_cache = lm.make_cache()
    lm(prefix, cache=spec_cache)
    verify_out = lm(draft_block, cache=spec_cache, return_hidden=True)
    assert verify_out.gdn_states is not None
    assert len(verify_out.gdn_states) == 2  # Two GDP layers in "M-M*E"
    lm.rollback_speculative_cache(spec_cache, verify_out.gdn_states, accepted, 4)
    spec_next = lm(next_tok, cache=spec_cache).logits

    # 2. Clean reference path: prefill prefix + accepted+1 tokens, then decode `next_tok`.
    ref_cache = lm.make_cache()
    lm(prefix, cache=ref_cache)
    lm(draft_block[:, : accepted + 1], cache=ref_cache)
    ref_next = lm(next_tok, cache=ref_cache).logits

    diff = mx.max(mx.abs(spec_next - ref_next)).item()
    assert diff < 1e-4

    # 3. Smoke-test MTP forward with flat cache list.
    mtp_cache = lm.make_mtp_cache()
    assert len(mtp_cache) == 2
    mtp_logits, mtp_h = lm.mtp_forward(
        verify_out.hidden_states[:, :1, :],
        draft_block[:, :1],
        mtp_cache,
        return_hidden=True,
        logits_keep=1,
    )
    assert mtp_logits.shape == (1, 1, cfg.text_config.vocab_size)
    assert mtp_h.shape == (1, 1, cfg.text_config.hidden_size)


def test_mtp_drafts_through_the_coarse_lm_head() -> None:
    mx.random.seed(5)
    cfg = _tiny_config()
    cfg.text_config = replace(cfg.text_config, hidden_size=128, vocab_size=1 << 16)
    model = Model(cfg)
    lm = model.language_model
    lm.attach_mtp()
    lm.configure_mtp(True, depth=3, depth_fixed=True)
    nn.quantize(lm, group_size=64, bits=8, class_predicate=lambda p, _: p == "lm_head")
    head = mtp_batch_generator._coarse_draft_head(model)

    h = mx.random.normal((1, 1, 128))
    tokens = mx.array([[7]], dtype=mx.int32)
    logits, want = lm.mtp_forward(h, tokens, lm.make_mtp_cache(), return_hidden=True)
    source, chain = head.hidden(h, tokens, lm.make_mtp_cache())
    assert mx.allclose(chain, want).item()
    assert head.greedy_token(source).item() == mx.argmax(logits[0, -1]).item()


def test_mtp_compatibility_registration() -> None:
    cfg = _tiny_config(with_vision=False).to_dict()
    assert cfg["text_config"]["num_nextn_predict_layers"] == 1
    assert _has_mtp_heads(cfg) is True
    assert _is_mtp_compatible(cfg, "mistral_large5") is True


def test_dsa_indexer_nax_dispatch_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    mx.random.seed(21)
    idx_mod = mistral5_sparse_mqa.MistralLarge5Indexer(
        hidden_size=128, n_heads=4, head_dim=128, topk=8, norm_eps=1e-6
    )
    for sub in (
        idx_mod.q_input_norm,
        idx_mod.wq_b,
        idx_mod.wk,
        idx_mod.weights_proj,
        idx_mod.k_norm,
    ):
        for name, val in sub.parameters().items():
            setattr(sub, name, val.astype(mx.bfloat16))

    x = mx.random.normal((1, 16, 128)).astype(mx.bfloat16)
    ref_topk = idx_mod(x)
    assert ref_topk is not None

    calls: list[
        tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], int, int, int]
    ] = []

    def fake_nax(
        q, k, w, before, pool_len, ratio, rounded=False, out_dtype=mx.bfloat16
    ):
        del rounded
        calls.append((q.shape, k.shape, w.shape, before, pool_len, ratio))
        assert q.dtype == mx.bfloat16
        assert k.dtype == mx.bfloat16
        assert w.dtype == mx.bfloat16
        dots = mx.einsum("shd,pd->shp", q.astype(mx.float32), k.astype(mx.float32))
        scores = mx.sum(mx.maximum(dots, 0.0) * w.astype(mx.float32)[..., None], axis=1)
        s_idx = mx.arange(q.shape[0], dtype=mx.int32)[:, None] + before
        p_idx = mx.arange(pool_len, dtype=mx.int32)[None, :]
        scores = mx.where(p_idx <= s_idx, scores, mx.array(-1e30, dtype=mx.float32))
        return scores.astype(out_dtype)

    monkeypatch.setattr(mistral5_sparse_mqa, "is_nax_available", lambda: True)
    monkeypatch.setattr(mistral5_sparse_mqa, "indexer_scores_nax", fake_nax)

    nax_topk = idx_mod(x)
    assert nax_topk is not None
    assert calls == [((16, 4, 128), (16, 128), (16, 4), 0, 16, 1)]
    assert nax_topk.shape == (1, 16, 8)
    # Last row attends all 16 keys; top-8 index sets should agree.
    assert set(nax_topk[0, -1].tolist()) == set(ref_topk[0, -1].tolist())


def test_gdp_8lane_kernel_parity_production_dims() -> None:
    mx.random.seed(55)
    for seq_len in (1, 4, 24):
        q = mx.random.normal((1, seq_len, 4, 128)).astype(mx.bfloat16)
        k = mx.random.normal((1, seq_len, 4, 3, 128)).astype(mx.bfloat16)
        v = mx.random.normal((1, seq_len, 4, 3, 64)).astype(mx.bfloat16)
        g = mx.exp(-mx.abs(mx.random.normal((1, seq_len, 4))) * 0.1).astype(mx.float32)
        beta = mx.sigmoid(mx.random.normal((1, seq_len, 4, 3))).astype(mx.float32)
        s0 = mx.random.normal((1, 4, 64, 128)).astype(mx.float32) * 0.1
        mask = (
            mx.array([[i % 3 != 0 for i in range(seq_len)]], dtype=mx.bool_)
            if seq_len == 4
            else None
        )
        y_got, s_got = gdp_recurrence(q, k, v, g, beta, state=s0, mask=mask)
        y_ref, s_ref = gdp_recurrence_ref(q, k, v, g, beta, state=s0, mask=mask)
        assert (
            mx.max(mx.abs(y_got.astype(mx.float32) - y_ref.astype(mx.float32))).item()
            < 2e-2
        )
        assert mx.max(mx.abs(s_got - s_ref)).item() < 1e-4


def test_native_reasoning_and_mid_system_prefix_stability() -> None:
    assert (
        uses_native_reasoning_content(
            "NemoChonk-Nano-95BA7B",
            config_model_type="mistral_large5",
            engine_model_type="mistral_large5",
        )
        is True
    )
    assert (
        cache_reasoning_output(None, native_reasoning=True, chat_template_kwargs=None)
        is True
    )

    tpl = Template(CHAT_TEMPLATE)

    class _TemplateTok:
        chat_template = CHAT_TEMPLATE
        bos_token = "<s>"
        eos_token = "</s>"

        def apply_chat_template(
            self,
            messages,
            *,
            tools=None,
            tokenize=False,
            add_generation_prompt=False,
            continue_final_message=False,
            **kwargs,
        ):
            del tokenize, add_generation_prompt
            return tpl.render(
                messages=messages,
                tools=tools,
                bos_token=self.bos_token,
                eos_token=self.eos_token,
                continue_final_message=continue_final_message,
                **kwargs,
            )

    tok = _TemplateTok()
    assert chat_template_preserves_mid_system(
        tok, preceding_role="user", placement="tail"
    )
    assert chat_template_preserves_mid_system(
        tok, preceding_role="tool", placement="tail"
    )

    # Multi-turn prefix stability with reasoning_content + tool call + mid-system
    t1 = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
    ]
    t2 = t1 + [
        {
            "role": "assistant",
            "reasoning_content": "plan",
            "content": "",
            "tool_calls": [
                {"function": {"name": "Read", "arguments": {"path": "a.py"}}}
            ],
        },
        {"role": "tool", "content": "ok"},
        {"role": "system", "content": "reminder"},
        {"role": "user", "content": "next"},
    ]
    p1 = tok.apply_chat_template(t1)
    p2 = tok.apply_chat_template(t2)
    assert p2.startswith(p1)
    assert "[THINK]plan[/THINK]" in p2
    assert "[SYSTEM_PROMPT]reminder[/SYSTEM_PROMPT]" in p2

    # The model has no reasoning-off mode; off and unsupported efforts use its settings.
    low = '[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]'
    assert low in tok.apply_chat_template(t1, enable_thinking=False)
    assert low in tok.apply_chat_template(
        t1, enable_thinking=False, reasoning_effort="none"
    )
    assert '"reasoning_effort": "high"' in tok.apply_chat_template(
        t1, reasoning_effort="medium"
    )


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("affine8", [False, True])
def test_scheduler_hot_cache_only_prefix_hit_mistral_large5(
    packed: bool, affine8: bool
) -> None:
    cfg = _tiny_config(with_vision=False, index_topk=8, packed=packed, head_dim=64)
    model = Model(cfg)
    model.language_model.configure_kv_affine8(affine8)
    adapter = VLMModelAdapter(model)
    revision = numerics_revision_for_model(adapter)
    assert ("mistral5-packed-mqa-1" in revision.split(",")) == packed

    class _FakeTok:
        eos_token_id = 2
        eos_token_ids = {2}

        def encode(self, text: str, **kw):
            del kw
            return [int(x) for x in text.split()]

        def decode(self, ids, **kw):
            del kw
            return " ".join(str(i) for i in ids)

    with tempfile.TemporaryDirectory() as td:
        sc = SchedulerConfig(
            paged_cache_block_size=256,
            max_num_seqs=2,
            paged_ssd_cache_dir=td,
            hot_cache_only=True,
            hot_cache_max_size=256 * 1024 * 1024,
            completion_batch_size=2,
            prefill_step_size=512,
        )
        sched = Scheduler(adapter, _FakeTok(), sc)

        p1 = [10 + (i % 100) for i in range(2100)]
        r1 = Request(
            request_id="ml5-t1",
            prompt=" ".join(str(x) for x in p1),
            prompt_token_ids=p1,
            sampling_params=SamplingParams(max_tokens=2, temperature=0.0),
        )
        sched.add_request(r1)
        while not r1.is_finished():
            sched.step()
        assert r1.cached_tokens == 0

        p2 = p1 + [50, 51, 52, 53]
        r2 = Request(
            request_id="ml5-t2",
            prompt=" ".join(str(x) for x in p2),
            prompt_token_ids=p2,
            sampling_params=SamplingParams(max_tokens=2, temperature=0.0),
        )
        sched.add_request(r2)
        while not r2.is_finished():
            sched.step()
        assert r2.cached_tokens == 2099


_AFFINE8 = {"group_size": 64, "bits": 8, "mode": "affine"}
_MXFP8 = {"group_size": 32, "bits": 8, "mode": "mxfp8"}
_MXFP8_TRUNK = (
    "qkv_proj.weight",
    "shared_experts.w1.weight",
    "shared_experts.w2.weight",
)
_AFFINE8_TRUNK = (
    "embed_tokens.weight",
    "lm_head.weight",
    "wqkv_gate.weight",
    "eagle_linear.weight",
)


def _write_conversion(path):
    """A converter-layout checkpoint: MXFP4 experts, MXFP8 and affine 8-bit trunk."""
    cfg = _tiny_config(with_vision=True)
    cfg.text_config.moe_latent_size = 64
    mx.random.seed(0)
    model = Model(cfg)
    model.language_model.attach_mtp()
    quantization = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    weights = {}
    for key, value in tree_flatten(model.parameters()):
        stem = key.removesuffix(".weight")
        if ".switch_mlp." in key:
            weights[key], weights[f"{stem}.scales"] = mx.quantize(
                value, group_size=32, bits=4, mode="mxfp4"
            )
        elif key.endswith(_MXFP8_TRUNK):
            weights[key], weights[f"{stem}.scales"] = mx.quantize(value, **_MXFP8)
            quantization[stem] = _MXFP8
        elif key.endswith(_AFFINE8_TRUNK):
            weight, scales, biases = mx.quantize(value, **_AFFINE8)
            weights.update(
                {key: weight, f"{stem}.scales": scales, f"{stem}.biases": biases}
            )
            quantization[stem] = _AFFINE8
        else:
            weights[key] = value
    cfg.quantization = quantization
    path.mkdir()
    mx.save_safetensors(str(path / "model.safetensors"), weights, {"format": "mlx"})
    (path / "config.json").write_text(json.dumps(cfg.to_dict()))
    vocabulary = ["<pad>", "<s>", "</s>"] + [f"t{i}" for i in range(3, 128)]
    backend = Tokenizer(
        models.WordLevel(dict(zip(vocabulary, range(128))), unk_token="<pad>")
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="<s>", eos_token="</s>", pad_token="<pad>"
    ).save_pretrained(path)
    return path


def _mean_kl(reference, built, tokens):
    total = 0.0
    for row in tokens:
        p = reference(row[None]).logits[0].astype(mx.float32)
        q = built(row[None]).logits[0].astype(mx.float32)
        log_p = p - mx.logsumexp(p, -1, keepdims=True)
        log_q = q - mx.logsumexp(q, -1, keepdims=True)
        total += (mx.exp(log_p) * (log_p - log_q)).sum(-1).mean().item()
    return total / len(tokens)


def test_oq_builds_from_conversion_keep_experts_and_order_by_level(
    tmp_path, monkeypatch
) -> None:
    source = _write_conversion(tmp_path / "source")
    source_config = json.loads((source / "config.json").read_text())
    assert oq.validate_quantizable(source_config)
    tokens = mx.array(np.random.default_rng(1).integers(3, 128, (4, 48)))
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **k: tokens)
    with pytest.raises(ValueError, match="4-bit experts"):
        oq.quantize_oq_streaming(str(source), str(tmp_path / "oq5"), 5)
    with pytest.raises(ValueError, match="choose oQ3 or a higher level"):
        oq.quantize_oq_streaming(str(source), str(tmp_path / "oq2"), 2)

    reference, _ = loading.load(source, load_mtp=True)
    source_tensors = mx.load(str(source / "model.safetensors"))
    experts = "language_model.model.layers.2.mlp.switch_mlp.w1"
    kl = {}
    for level in (3, 4):
        output = tmp_path / f"oq{level}e"
        oq.quantize_oq_streaming(
            str(source),
            str(output),
            level,
            enhanced=True,
            preserve_mtp=True,
            imatrix_num_samples=len(tokens),
            imatrix_seq_length=tokens.shape[1],
        )
        config = json.loads((output / "config.json").read_text())
        assert not oq.validate_quantizable(config)
        tensors = {}
        for shard in output.glob("*.safetensors"):
            tensors.update(mx.load(str(shard)))
        estimate = oq.estimate_bpw_and_size(str(source), level, preserve_mtp=True)
        written = sum(value.nbytes for value in tensors.values())
        assert estimate["output_size_bytes"] == pytest.approx(written, rel=1e-3)
        built, _ = loading.load(output, load_mtp=True)
        assert built.language_model.get_mtp_module() is not None
        kl[level] = _mean_kl(reference, built, tokens)
        report = json.loads((output / "oq_imatrix_report.json").read_text())
        assert report["missing"] == []
        for key in ("vision_tower.ln_pre.weight", "multi_modal_projector.norm.weight"):
            assert mx.array_equal(tensors[key], source_tensors[key]).item()
        if level == 4:
            assert config["quantization"][experts] == {
                "bits": 4,
                "group_size": 32,
                "mode": "mxfp4",
            }
            for part in ("weight", "scales"):
                key = f"{experts}.{part}"
                assert mx.array_equal(tensors[key], source_tensors[key]).item()
            assert report["refine"]["reason"] == "no affine routed experts"
        else:
            assert experts in report["applied"]
            assert f"{experts}.biases" in tensors
            assert report["refine"]["status"] == "done"
    assert 0 < kl[4] < kl[3] < 1.0, kl


_RELEASE_SPECIALS = [
    "<unk>",
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "[IMG]",
    "<pad>",
    "[IMG_BREAK]",
    "[IMG_END]",
]


_RELEASE_VOCAB = 128


class _TemplateTok:
    chat_template = CHAT_TEMPLATE
    bos_token = "<s>"
    eos_token = "</s>"

    def apply_chat_template(
        self, messages, *, tokenize=False, add_generation_prompt=False, **kwargs
    ):
        del tokenize, add_generation_prompt
        return Template(CHAT_TEMPLATE).render(
            messages=messages,
            bos_token=self.bos_token,
            eos_token=self.eos_token,
            **kwargs,
        )


def _greedy_logprobs(model: Model, prompts: list[list[int]], steps: int = 8):
    gen = BatchGenerator(
        VLMModelAdapter(model),
        max_tokens=steps,
        prefill_step_size=64,
        prefill_batch_size=len(prompts),
        completion_batch_size=len(prompts),
        sampler=lambda logprobs: mx.argmax(logprobs, -1),
    )
    try:
        uids = gen.insert(prompts)
        rows: dict[int, list[mx.array]] = {uid: [] for uid in uids}
        while any(len(row) < steps for row in rows.values()):
            for response in gen.next()[1]:
                rows[response.uid].append(response.logprobs)
    finally:
        gen.close()
    return [mx.stack(rows[uid]) for uid in uids]


def test_indexer_distinguishes_last_query_from_single_row_prefill() -> None:
    indexer = mistral5_sparse_mqa.MistralLarge5Indexer(
        hidden_size=8, n_heads=1, head_dim=2, topk=2
    )
    q = mx.ones((2, 1, 1, 2))
    k = mx.broadcast_to(
        mx.arange(1, 5, dtype=mx.float32)[None, None, :, None], (2, 1, 4, 2)
    )
    weights = mx.ones((2, 1, 1))
    mask = mx.array([[[[True] * 4]], [[[False, False, True, True]]]])
    assert indexer._score_chunk(q, k, weights, 3, mask).tolist() == [
        [[2, 4, 6, 8]],
        [[-mx.inf, -mx.inf, 6, 8]],
    ]
    assert indexer._score_chunk(q, k, weights, 2, mask).tolist() == [
        [[2, 4, 6, -mx.inf]],
        [[-mx.inf, -mx.inf, 6, -mx.inf]],
    ]


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("packed", [False, True])
def test_indexer_scores_read_the_key_cache_in_place(rows: int, packed: bool) -> None:
    mx.random.seed(11)
    length = 100_000
    buffer = mx.random.normal((1, 1, length + 256, 128)).astype(mx.bfloat16)
    alone = buffer[..., :length, :] + 0
    if packed:
        alone = mistral5_sparse_mqa._round_fp8(alone, 128)
        buffer = mistral5_sparse_mqa._round_fp8(buffer, 128, pack=True)
    q = mx.random.normal((1, rows, 4, 128)).astype(mx.bfloat16)
    w = mx.random.normal((1, rows, 4))
    mx.eval(buffer, alone, q, w)

    def scores(keys):
        return indexer_scores_d128(
            q, keys, w, length - rows, out_dtype=mx.bfloat16, sentinel=-1e30
        )

    expected = scores(alone)
    mx.eval(expected)
    mx.clear_cache()
    mx.reset_peak_memory()
    before = mx.get_active_memory()
    got = scores(buffer[..., :length, :])
    mx.eval(got)
    grown = mx.get_peak_memory() - before
    assert mx.array_equal(got.view(mx.uint16), expected.view(mx.uint16)).item()
    assert grown < alone.nbytes // 2


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_fused_kernels_match_pure_mlx_path() -> None:
    mx.random.seed(99)
    streams = mx.random.normal((2, 3, 3, 128)).astype(mx.bfloat16)
    logits = [mx.random.normal((3,)) for _ in range(4)]
    w1, w2 = (mx.random.normal((128,)).astype(mx.bfloat16) for _ in range(2))
    x, gate = (mx.random.normal((2, 4, 256)).astype(mx.bfloat16) for _ in range(2))
    q = mx.random.normal((1, 24, 4, 128)).astype(mx.bfloat16)
    k = mx.random.normal((1, 24, 4, 3, 128)).astype(mx.bfloat16)
    v = mx.random.normal((1, 24, 4, 3, 64)).astype(mx.bfloat16)
    g = mx.exp(-mx.abs(mx.random.normal((1, 24, 4))) * 0.1)
    beta = mx.sigmoid(mx.random.normal((1, 24, 4, 3)))
    state = mx.random.normal((1, 4, 64, 128)) * 0.1
    mask = mx.arange(24)[None] % 3 != 0
    cases = [
        (wide_read_rms_norm, (streams, logits[0], w1, 1e-5)),
        (wide_read2_rms_norm, (streams, logits[0], w1, logits[1], w2, 1e-5)),
        (wide_write, (streams, streams[:, :, 0], logits[2], logits[3], 0.1)),
        (rms_norm_gated_64, (x, gate, mx.concatenate([w1, w2]), 1e-5)),
        (clamped_relu2_fast, (x * 4.0, 16.0)),
        (gdp_recurrence, (q, k, v, g, beta, state, mask)),
        (gdp_recurrence, (q, k, v, g, beta, state, mask, True)),
    ]
    for fn, args in cases:
        got = fn(*args)
        with mx.stream(mx.cpu):
            ref = fn(*args)
        if not isinstance(got, tuple):
            got, ref = (got,), (ref,)
        for a, b in zip(got, ref):
            assert mx.allclose(
                a.astype(mx.float32), b.astype(mx.float32), rtol=2e-2, atol=2e-2
            ).item(), fn.__name__

    k_idx = mx.random.normal((1, 1, 600, 128)).astype(mx.bfloat16)
    for rows, heads in ((64, 4), (4, 4), (4, 8)):
        indexer = mistral5_sparse_mqa.MistralLarge5Indexer(
            hidden_size=128, n_heads=heads, head_dim=128, topk=512
        )
        q_idx = mx.random.normal((1, rows, heads, 128)).astype(mx.bfloat16)
        w_idx = mx.random.normal((1, rows, heads))
        got = indexer._score_chunk(q_idx, k_idx, w_idx, 600 - rows, None)
        with mx.stream(mx.cpu):
            ref = indexer._score_chunk(q_idx, k_idx, w_idx, 600 - rows, None)
        visible = ref > -1e29
        assert mx.array_equal(got.astype(mx.float32) > -1e29, visible).item()
        scale = mx.max(mx.abs(mx.where(visible, ref, 0))).item()
        err = mx.where(visible, got.astype(mx.float32) - ref, 0)
        assert mx.max(mx.abs(err)).item() <= 2e-2 * scale

    scores = mx.stack([mx.random.permutation(1000) for _ in range(2)])[None]
    picked = mistral5_sparse_mqa._select_topk(scores.astype(mx.float16), 512)
    with mx.stream(mx.cpu):
        expected = mistral5_sparse_mqa._select_topk(scores.astype(mx.float16), 512)
    for row in range(2):
        assert sorted(picked[0, row].tolist()) == sorted(expected[0, row].tolist())


@needs_nax
@pytest.mark.parametrize("heads", [4, 8])
def test_eight_row_verify_index_scores_match_serial_decode(heads: int) -> None:
    mx.random.seed(23)
    indexer = mistral5_sparse_mqa.MistralLarge5Indexer(
        hidden_size=128, n_heads=heads, head_dim=128, topk=512
    )
    q = mx.random.normal((1, 8, heads, 128)).astype(mx.bfloat16)
    k = mx.random.normal((1, 1, 600, 128)).astype(mx.bfloat16)
    w = mx.random.normal((1, 8, heads))
    serial = [
        indexer._score_chunk(
            q[:, i : i + 1], k[:, :, : 593 + i], w[:, i : i + 1], 592 + i, None
        )
        for i in range(8)
    ]
    set_verify_qmm_armed(True, row_exact=True)
    try:
        scores = indexer._score_chunk(q, k, w, 592, None)
    finally:
        set_verify_qmm_armed(False)
    for i, expected in enumerate(serial):
        assert mx.array_equal(scores[:, i : i + 1, : 593 + i], expected).item()


def test_verify_routes_and_index_keys_match_serial_decode() -> None:
    mx.random.seed(23)
    cfg = _tiny_config().text_config
    cfg.hidden_size = 3072
    cfg.n_routed_experts = 512
    cfg.num_experts_per_tok = 10
    moe = MistralLatentMoE(cfg)
    indexer = mistral5_sparse_mqa.MistralLarge5Indexer(3072, 4, 128, 2048)
    for module in (moe, indexer):
        module.set_dtype(mx.bfloat16)
    half = 4 * mx.random.normal((1, 8, 1536)).astype(mx.bfloat16)
    x = mx.concatenate([half, -half], axis=-1)
    for projection in (moe.gate, indexer.wk):
        w = projection.weight[:, :1536]
        projection.weight = mx.concatenate([w, w], axis=-1)

    serial, verify = KVCache(), KVCache()
    routes = []
    for i in range(8):
        row = x[:, i : i + 1]
        routes.append(moe._route(row))
        indexer(row, cache=serial)
    set_verify_qmm_armed(True, row_exact=True)
    try:
        actual = moe._route(x)
        indexer(x, cache=verify)
    finally:
        set_verify_qmm_armed(False)
    for got, expected in zip(actual, zip(*routes, strict=True), strict=True):
        assert mx.array_equal(got, mx.concatenate(expected, axis=1)).item()
    assert mx.array_equal(verify.state[0], serial.state[0]).item()


def test_cached_forward_hands_layers_to_the_gpu_as_built() -> None:
    lm = Model(_tiny_config(index_topk=4, pattern="M-M*E" * 3)).language_model
    rows = mistral5_language._HAND_OFF_MIN_TOKENS + 1
    tokens = (mx.arange(rows, dtype=mx.int32)[None] * 7 + 3) % lm.config.vocab_size
    for inputs, calls in ((tokens, 8), (tokens[:, :4], 1)):
        with patch.object(mx, "async_eval", wraps=mx.async_eval) as handed:
            cached = lm(inputs, cache=lm.make_cache()).logits
        assert handed.call_count == calls
        with patch.object(mx, "async_eval"):
            whole = lm(inputs, cache=lm.make_cache()).logits
        assert mx.array_equal(cached, whole).item()


def test_fp16_recast_keeps_image_features_finite() -> None:
    model = Model(_tiny_config(with_vision=True))
    down_proj = model.vision_tower.transformer.layers[-1].feed_forward.down_proj
    down_proj.weight = mx.full(down_proj.weight.shape, 6e4)
    model.set_dtype(mx.bfloat16)
    ids = mx.array([[10, 10, 10, 10, 1]])
    pixels = mx.random.normal((1, 3, 56, 56))
    before = model.get_input_embeddings(ids, pixels, image_sizes=[(56, 56)])

    cast_bf16_params_to_fp16(model)
    after = model.get_input_embeddings(ids, pixels, image_sizes=[(56, 56)])

    assert mx.allclose(after.inputs_embeds, before.inputs_embeds, atol=1e-2)
    assert numerics_revision_for_model(model) == (
        "fp16-recast-lm,mistral5-ffn-2,mistral5-gdp-1"
    )


def test_logits_are_projected_in_float32() -> None:
    mx.random.seed(5)
    lm = Model(_tiny_config()).language_model
    vocab, hidden = lm.lm_head.weight.shape
    head = nn.Linear(hidden, vocab, bias=False)
    head.weight = head.weight.astype(mx.bfloat16)
    lm.lm_head = nn.QuantizedLinear.from_linear(head, group_size=32, bits=8)
    h = (mx.random.normal((1, 1, hidden)) * 4).astype(mx.bfloat16)
    q = lm.lm_head
    w = mx.dequantize(
        q.weight, q.scales.astype(mx.float32), q.biases.astype(mx.float32), 32, 8
    )
    expected = h.astype(mx.float32) @ w.T
    assert mx.max(mx.abs(lm._project_logits(h) - expected)).item() < 1e-4


@pytest.mark.parametrize("tied", [False, True])
def test_verify_dense_logits_match_serial_decode(tied):
    mx.random.seed(23)
    cfg = _tiny_config()
    cfg.text_config.tie_word_embeddings = tied
    lm = Model(cfg).language_model
    lm.set_dtype(mx.bfloat16)
    lm.eval()
    head = lm.model.embed_tokens if tied else lm.lm_head
    half = mx.random.normal((1, 8, 32)).astype(mx.bfloat16)
    h = mx.concatenate([half, -half], axis=-1)
    w = head.weight[:, :32]
    head.weight = mx.concatenate([w, w], axis=-1)
    serial = mx.concatenate(
        [lm._project_logits(h[:, i : i + 1]) for i in range(8)], axis=1
    )
    set_verify_qmm_armed(True, row_exact=True)
    try:
        actual = lm._project_logits(h)
    finally:
        set_verify_qmm_armed(False)
    assert mx.array_equal(actual, serial).item()


@needs_metal
@pytest.mark.parametrize("hidden", [3072, 5632])
def test_decode_logits_match_fp32_quantized_head(
    monkeypatch: pytest.MonkeyPatch, hidden: int
) -> None:
    lm = Model(_tiny_config()).language_model
    head = nn.Linear(hidden, 4096, bias=False)
    head.set_dtype(mx.bfloat16)
    lm.lm_head = nn.QuantizedLinear.from_linear(head, group_size=64, bits=8)
    lm.eval()
    h = mx.random.normal((4, 8, hidden), key=mx.random.key(17)).astype(mx.bfloat16)
    shapes = ((1, 1), (1, 2), (2, 1), (1, 4), (4, 1), (2, 4), (2, 5), (4, 3))
    expected = [lm.lm_head(h[:b, :t].astype(mx.float32)) for b, t in shapes]
    mx.eval(expected)

    fallback_rows = []
    quantized_call = nn.QuantizedLinear.__call__

    def record_head_fallback(layer, x):
        if layer is lm.lm_head:
            fallback_rows.append(x.shape[0] * x.shape[1])
        return quantized_call(layer, x)

    monkeypatch.setattr(nn.QuantizedLinear, "__call__", record_head_fallback)
    for (b, t), reference in zip(shapes, expected):
        actual = lm._project_logits(h[:b, :t])
        assert actual.shape == reference.shape
        assert actual.dtype == mx.float32
        assert mx.allclose(actual, reference, rtol=1e-5, atol=2e-5).item()
    assert fallback_rows == [12]
    h = h[:1]
    serial = mx.concatenate(
        [lm._project_logits(h[:, i : i + 1]) for i in range(8)], axis=1
    )
    set_verify_qmm_armed(True, row_exact=True)
    try:
        for n in range(2, 9):
            actual = lm._project_logits(h[:, :n])
            assert mx.array_equal(
                actual.view(mx.uint8), serial[:, :n].view(mx.uint8)
            ).item()
    finally:
        set_verify_qmm_armed(False)
    assert fallback_rows == [12]


@needs_metal
def test_bf16_head_logits_skip_the_float32_weight_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lm = Model(_tiny_config()).language_model
    head = nn.Linear(3072, 4096, bias=False)
    head.set_dtype(mx.bfloat16)
    lm.lm_head = head
    lm.eval()
    h = mx.random.normal((1, 8, 3072), key=mx.random.key(29)).astype(mx.bfloat16)
    serial = mx.concatenate(
        [h[:, i : i + 1].astype(mx.float32) @ head.weight.T for i in range(8)], axis=1
    )
    mx.eval(serial)

    head_calls = []
    linear_call = nn.Linear.__call__

    def record_head_call(layer, x):
        if layer is head:
            head_calls.append(x.shape)
        return linear_call(layer, x)

    monkeypatch.setattr(nn.Linear, "__call__", record_head_call)
    for n in range(1, 9):
        assert mx.array_equal(lm._project_logits(h[:, :n]), serial[:, :n]).item()
    set_verify_qmm_armed(True, row_exact=True)
    try:
        for n in range(2, 9):
            assert mx.array_equal(lm._project_logits(h[:, :n]), serial[:, :n]).item()
    finally:
        set_verify_qmm_armed(False)
    assert head_calls == []


@needs_metal
def test_decode_switch_mlp_matches_stock_expert_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experts = 12
    switch = SwitchClampedReLU2MLP(768, 4096, experts, clamp_scale=16.0)
    switch.set_dtype(mx.bfloat16)
    nn.quantize(switch, group_size=32, bits=4, mode="mxfp4")
    x = mx.random.normal((16, 16, 768), key=mx.random.key(23)).astype(mx.bfloat16)
    indices = ((mx.arange(16 * 16 * 10).reshape(16, 16, 10) * 7 + 9) % experts).astype(
        mx.uint32
    )
    scores = mx.softmax(mx.random.normal((16, 16, 10), key=mx.random.key(31)), axis=-1)
    shapes = ((1, 1), (1, 6), (1, 16), (2, 4), (16, 1))
    expected = []
    for b, t in shapes:
        h = switch.w1(mx.expand_dims(x[:b, :t], (-2, -3)), indices[:b, :t])
        h = switch.w2(clamped_relu2(h, switch.clamp_scale), indices[:b, :t])
        y = h.squeeze(-2)
        expected.append((y, mistral5_moe._combine_experts(y, scores[:b, :t])))
    mx.eval(expected)

    stock_calls = []
    switch_type = type(switch.w1)
    switch_call = switch_type.__call__

    def record_stock(layer, x, ids, sorted_indices=False):
        stock_calls.append(ids.size)
        return switch_call(layer, x, ids, sorted_indices=sorted_indices)

    switch.eval()
    monkeypatch.setattr(switch_type, "__call__", record_stock)
    for (b, t), (reference, weighted) in zip(shapes, expected):
        actual = switch(x[:b, :t], indices[:b, :t])
        assert actual.shape == reference.shape
        assert actual.dtype == reference.dtype
        assert mx.allclose(actual, reference, rtol=2e-2, atol=2e-2).item()
        stock_calls.clear()
        actual = switch(
            x[:b, :t], indices[:b, :t], scores=scores[:b, :t], weighted_sum=True
        )
        assert stock_calls == []
        assert actual.shape == weighted.shape
        assert mx.allclose(actual, weighted, rtol=2e-2, atol=5e-2).item()


@needs_nax
@pytest.mark.parametrize("routed", ["mxfp4", "affine"])
def test_a8_prefill_tags_the_backbone_and_keeps_short_rows_exact(routed) -> None:
    mx.random.seed(13)
    config = _tiny_config()
    config.text_config = dataclasses.replace(
        config.text_config,
        hidden_size=128,
        head_dim=64,
        v_head_dim=64,
        intermediate_size=256,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        moe_intermediate_size=128,
        moe_latent_size=128,
    )
    model = Model(config)
    lm = model.language_model
    lm.attach_mtp()
    model.set_dtype(mx.bfloat16)
    expert_spec = (
        {"group_size": 32, "bits": 4, "mode": "mxfp4"}
        if routed == "mxfp4"
        else {"group_size": 64, "bits": 4, "mode": "affine"}
    )

    def spec(path, module):
        if ".switch_mlp." in path:
            return expert_spec
        if isinstance(module, nn.Linear) and not path.endswith(
            (".indexer.wk", ".indexer.weights_proj")
        ):
            return {"group_size": 64, "bits": 8, "mode": "affine"}
        return False

    nn.quantize(model, class_predicate=spec)
    model.eval()
    switch = lm.model.layers[2].mlp.switch_mlp
    x = mx.random.normal((1, 128, 128)).astype(mx.bfloat16)
    routes = mx.random.randint(0, 8, (1, 128, 2)).astype(mx.uint32)
    short = mx.random.randint(0, 128, (1, 4))
    long = mx.random.randint(0, 128, (1, 128))
    reference = [switch(x, routes), model(short).logits, model(long).logits]
    mx.eval(reference)
    assert numerics_revision_for_model(model) is None

    assert mistral5_a8.tag(model, min_tokens=1) == 13

    assert {
        name
        for name, module in model.named_modules()
        if hasattr(module, mistral5_a8.A8_CALL)
    } == {
        f"language_model.model.layers.{name}"
        for name in (
            "0.self_attn.wqkv_gate",
            "0.self_attn.o_proj",
            "0.mlp.w1",
            "0.mlp.w2",
            "1.self_attn.wqkv_gate",
            "1.self_attn.o_proj",
            "2.self_attn.qkv_proj",
            "2.self_attn.o_proj",
            "2.mlp.routed_expert_down_proj",
            "2.mlp.routed_expert_up_proj",
            "2.mlp.shared_experts.w1",
            "2.mlp.shared_experts.w2",
            "2.mlp.switch_mlp.w1",
        )
    }
    assert numerics_revision_for_model(model) == "a8-prefill-1"
    routed_out = switch(x, routes)
    assert not mx.array_equal(routed_out, reference[0]).item()
    assert mx.linalg.norm(routed_out - reference[0]) < 0.05 * mx.linalg.norm(
        reference[0]
    )
    assert mx.array_equal(model(short).logits, reference[1]).item()
    cosine = nn.losses.cosine_similarity_loss(
        model(long).logits.flatten(), reference[2].flatten(), axis=0
    )
    assert cosine.item() > 0.98


@needs_nax
def test_offloaded_decode_matches_stock_mxfp4_projections(tmp_path, monkeypatch):
    mx.random.seed(5)
    cfg = _tiny_config()
    cfg.text_config.n_routed_experts = 20
    cfg.text_config.num_experts_per_tok = 10
    cfg.text_config.moe_latent_size = 768
    cfg.text_config.moe_intermediate_size = 4096
    model = Model(cfg)
    mlp = model.language_model.model.layers[2].mlp
    _save_offload_checkpoint(model, tmp_path)
    model.eval()
    stock = mlp.switch_mlp
    assert apply_moe_expert_offload(model, tmp_path, 0.5) == 1

    def unexpected_fallback(name, *args):
        pytest.fail(f"{name} fell back to gather_qmm")

    x = mx.random.normal((1, 6, 768), key=mx.random.key(42)).astype(mx.bfloat16)
    ids = ((mx.arange(60).reshape(1, 6, 10) * 7) % 20).astype(mx.uint32)
    serial = [mlp.switch_mlp(x[:, i : i + 1], ids[:, i : i + 1]) for i in range(6)]
    set_verify_qmm_armed(True, row_exact=True)
    try:
        split = mlp.switch_mlp(x, ids)
    finally:
        set_verify_qmm_armed(False)
    assert mx.array_equal(split, mx.concatenate(serial, axis=1)).item()

    monkeypatch.setattr(mlp.switch_mlp.cache, "qmm", unexpected_fallback)
    for n in range(1, 7):
        ids = ((mx.arange(n * 10).reshape(1, n, 10) * 7) % 10 + 10 * (n % 2)).astype(
            mx.uint32
        )
        h = stock.w1(mx.expand_dims(x[:, :n], (-2, -3)), ids)
        expected = stock.w2(clamped_relu2(h, stock.clamp_scale), ids).squeeze(-2)
        actual = mlp.switch_mlp(x[:, :n], ids)
        assert mx.array_equal(actual.view(mx.uint8), expected.view(mx.uint8)).item()


@needs_metal
def test_affine_experts_run_short_rows_grouped_with_stock_bits(tmp_path, monkeypatch):
    mx.random.seed(5)
    cfg = _tiny_config()
    cfg.text_config.n_routed_experts = 20
    cfg.text_config.num_experts_per_tok = 10
    cfg.text_config.moe_latent_size = 768
    cfg.text_config.moe_intermediate_size = 4096
    model = Model(cfg)
    model.set_dtype(mx.bfloat16)
    mlp = model.language_model.model.layers[2].mlp
    quant = {"group_size": 64, "bits": 3, "mode": "affine"}
    _save_offload_checkpoint(model, tmp_path, quant)
    model.eval()
    resident = mlp.switch_mlp
    x = mx.random.normal((1, 8, 768)).astype(mx.bfloat16)
    ids = ((mx.arange(80).reshape(1, 8, 10) * 7) % 10).astype(mx.uint32)
    expected = {}
    for n in (2, 3, 6):
        h = resident.w1(mx.expand_dims(x[:, :n], (-2, -3)), ids[:, :n])
        h = clamped_relu2(h, resident.clamp_scale)
        expected[n] = resident.w2(h, ids[:, :n]).squeeze(-2)
    mx.eval(expected)
    assert apply_moe_expert_offload(model, tmp_path, 0.5) == 1

    def stock_gather(*args, **kwargs):
        pytest.fail("fell back to gather_qmm")

    monkeypatch.setattr(mx, "gather_qmm", stock_gather)
    for switch in (resident, mlp.switch_mlp):
        for n, want in expected.items():
            assert mx.array_equal(switch(x[:, :n], ids[:, :n]), want).item()


@needs_nax
def test_compact_switch_preserves_score_precision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty = mx.zeros((1,))
    inner = SwitchClampedReLU2MLP(32, 32, 10, clamp_scale=16.0)
    nn.quantize(inner, group_size=32, bits=4, mode="mxfp4")
    ranks = mx.zeros((512, 1), dtype=mx.int32)
    switch = mistral5_compact.CompactSwitch(inner, empty, empty, ranks, 8, frozenset())
    switch.eval()

    def one_contribution(x, indices, bank, cap):
        row = mx.array([0.30078125] + [0.0] * 9, dtype=mx.bfloat16)
        return mx.broadcast_to(row[:, None], (*indices.shape, 1536))

    monkeypatch.setattr(mistral5_compact, "decode", one_contribution)
    native = 10 in mistral5_compact.quant_fast.moe_weighted_sum_top_ks()
    for batch, length in ((3, 2), (2, 3)):
        x = mx.zeros((batch, length, 1536), dtype=mx.bfloat16)
        ids = mx.broadcast_to(mx.arange(10, dtype=mx.uint32), (batch, length, 10))
        scores = mx.full(ids.shape, 0.1, dtype=mx.float32)
        out = switch(x, ids, scores, weighted_sum=True)
        expected = 0.030029296875 if native and length == 3 else 0.0301513671875
        assert out.shape == x.shape and out.dtype == x.dtype
        assert mx.all(out == expected).item()


@needs_nax
def test_only_chunks_past_the_row_limit_restore_the_bank() -> None:
    assert mistral5_compact.RESTORE_MIN_TOKENS == 29960
    empty = mx.zeros((1,))
    ranks = mx.zeros((512, 1), dtype=mx.int32)
    plans = frozenset(
        nax._plan(tokens * 10, 512, 1536, 7168) for tokens in (205, 29959)
    )
    switch = mistral5_compact.CompactSwitch(nn.Module(), empty, empty, ranks, 8, plans)
    switch.eval()
    with (
        patch.object(
            mistral5_compact.CompactSwitch, "_prefill", return_value=mx.array(1)
        ),
        patch.object(
            mistral5_compact.CompactSwitch,
            "_expanded",
            return_value=lambda *args: mx.array(2),
        ),
    ):
        for tokens, path in ((205, 1), (29959, 1), (29960, 2)):
            x = mx.zeros((1, tokens, 1536), dtype=mx.bfloat16)
            idx = mx.zeros((1, tokens, 10), dtype=mx.uint32)
            assert switch(x, idx).item() == path, tokens


@pytest.mark.parametrize("pattern", ["*-*-", "M-M-"])
def test_short_row_batched_with_long_row_matches_alone(pattern: str) -> None:
    mx.random.seed(7)
    model = Model(_tiny_config(pattern=pattern))
    mx.eval(model.parameters())
    long_prompt = mx.random.randint(3, 128, (40,), key=mx.random.key(1)).tolist()
    short_prompt = mx.random.randint(3, 128, (5,), key=mx.random.key(2)).tolist()
    (alone,) = _greedy_logprobs(model, [short_prompt])
    _, batched = _greedy_logprobs(model, [long_prompt, short_prompt])
    assert mx.max(mx.abs(batched - alone)).item() < 1e-4


@needs_metal
def test_affine8_short_row_batched_with_long_row_matches_alone() -> None:
    mx.random.seed(7)
    model = Model(_tiny_config(pattern="*-*-", head_dim=64))
    model.language_model.configure_kv_affine8(True)
    mx.eval(model.parameters())
    long_prompt = mx.random.randint(3, 128, (40,), key=mx.random.key(1)).tolist()
    short_prompt = mx.random.randint(3, 128, (5,), key=mx.random.key(2)).tolist()
    (alone,) = _greedy_logprobs(model, [short_prompt])
    _, batched = _greedy_logprobs(model, [long_prompt, short_prompt])
    assert mx.max(mx.abs(batched - alone)).item() < 0.03


def test_nano_residency_preserves_admitted_bytes():
    layout = dict.fromkeys(range(28), 3342336)
    assert (
        _mistral_capacities(layout, 512, 256, 10) == [512] * 9 + [135] * 14 + [134] * 5
    )
    for capacity in range(10, 513):
        slots = _mistral_capacities(layout, 512, capacity, 10)
        assert min(slots) >= 10 and max(slots) <= 512
        assert sum(slots) == 28 * capacity
    layout[0] *= 2
    assert _mistral_capacities(layout, 512, 256, 10) == [256] * 28


def _save_offload_checkpoint(model, tmp_path, quant=None):
    quant = quant or {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    nn.quantize(model.language_model.model.layers[2].mlp.switch_mlp, **quant)
    tensors = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors)
    (tmp_path / "config.json").write_text(
        json.dumps({**model.config.to_dict(), "quantization": quant})
    )
    return tensors


def test_offload_admission_drops_unrequested_mtp_head(tmp_path):
    cfg = _tiny_config()
    cfg.text_config.n_routed_experts = 16
    model = Model(cfg)
    model.language_model.attach_mtp()
    tensors = _save_offload_checkpoint(model, tmp_path)
    full = estimate_model_size(tmp_path)
    mtp = sum(
        t.nbytes for k, t in tensors.items() if k.startswith("language_model.mtp.")
    )
    trunk = sum(
        t.nbytes for k, t in tensors.items() if ".layers.2.mlp.switch_mlp." in k
    )
    assert mtp > 0 and trunk > 0
    assert estimate_offload_admission_bytes(tmp_path, full, 0.5) == (
        full - mtp - trunk // 2
    )


def test_offload_requires_both_mistral_projections(tmp_path):
    cfg = _tiny_config()
    cfg.text_config.n_routed_experts = 16
    tensors = _save_offload_checkpoint(Model(cfg), tmp_path)
    name = "language_model.model.layers.2.mlp.switch_mlp.w2.scales"
    del tensors[name]
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors)
    assert moe_offload_compatibility(tmp_path) == (
        False,
        f"Could not read the expert layout: Checkpoint is missing expert tensor: {name}",
    )
    full = estimate_model_size(tmp_path)
    assert estimate_offload_admission_bytes(tmp_path, full, 0.5) == full


def test_full_expert_layer_can_release_and_refill_slots(tmp_path):
    cfg = _tiny_config()
    cfg.text_config.n_routed_experts = 16
    model = Model(cfg)
    _save_offload_checkpoint(model, tmp_path)
    mlp = model.language_model.model.layers[2].mlp
    original = mlp.switch_mlp
    apply_moe_expert_offload(model, tmp_path, 1.0)
    (cache,) = moe_offload_caches(model)
    x = mx.random.normal((1, 1, 32))
    ids = mx.array([[[14, 15]]], dtype=mx.uint32)
    expected = original(x, ids)
    assert mx.array_equal(mlp.switch_mlp(x, ids), expected).item()
    assert cache.fetched_bytes == 0
    assert cache.release_slots() == 8 * cache.expert_bytes
    assert mx.array_equal(mlp.switch_mlp(x, ids), expected).item()
    assert cache.fetched_bytes == 2 * cache.expert_bytes
    assert cache.restore_slots() == 8 * cache.expert_bytes
    cache.ensure(mx.arange(16))
    assert mx.array_equal(mlp.switch_mlp(x, ids), expected).item()


def test_offloaded_mxfp4_experts_match_resident_after_eviction(tmp_path):
    cfg = _tiny_config()
    cfg.text_config.n_routed_experts = 16
    model = Model(cfg)
    mlp = model.language_model.model.layers[2].mlp
    _save_offload_checkpoint(model, tmp_path)
    model.eval()
    assert moe_offload_compatibility(tmp_path) == (True, "")
    resident = mlp.switch_mlp
    tokens = mx.array([[1, 5, 12, 33, 7, 19, 42]], dtype=mx.int32)
    lm = model.language_model
    cache = lm.make_cache()
    lm(tokens[:, :-1], cache=cache)
    logits = lm(tokens[:, -1:], cache=cache).logits
    mx.eval(logits)
    assert apply_moe_expert_offload(model, tmp_path, 0.5) == 1
    (cache,) = moe_offload_caches(model)
    assert cache.capacity == 8
    for n in (1, 40, 1):
        x = mx.random.normal((1, n, 32))
        ids = (mx.arange(n * 2).reshape(1, n, 2) % 16).astype(mx.uint32)
        scores = mx.random.uniform(shape=ids.shape)
        expected = resident(x, ids, scores, weighted_sum=True)
        actual = mlp.switch_mlp(x, ids, scores, weighted_sum=True)
        assert mx.array_equal(actual, expected).item()
    assert cache.misses == 18
    decode_cache = lm.make_cache()
    lm(tokens[:, :-1], cache=decode_cache)
    actual = lm(tokens[:, -1:], cache=decode_cache).logits
    assert mx.array_equal(actual, logits).item()


@needs_metal
def test_sigmoid_router_kernel_matches_reference_routing():
    cfg = _tiny_config()
    cfg.text_config.n_routed_experts = 512
    cfg.text_config.num_experts_per_tok = 10
    moe = mistral5_moe.MistralLatentMoE(cfg.text_config)
    moe.router_biases = mx.random.normal((512,), key=mx.random.key(5)) * 0.05
    moe.set_dtype(mx.bfloat16)
    x = mx.random.normal((1, 4, 64), key=mx.random.key(7)).astype(mx.bfloat16)

    inds, weights = moe._route(x)
    scores, neg_keys = mistral5_moe._route_scores(
        moe.gate(x.astype(mx.float32)), moe.router_biases, True, False
    )
    want_inds = mx.argpartition(neg_keys, kth=9, axis=-1)[..., :10]
    want = mistral5_moe._scale_route_weights(
        mx.take_along_axis(scores, want_inds, axis=-1), 3.16, True
    )

    assert inds.shape == weights.shape == (1, 4, 10)
    order, want_order = mx.argsort(inds, axis=-1), mx.argsort(want_inds, axis=-1)
    assert mx.array_equal(
        mx.take_along_axis(inds, order, axis=-1),
        mx.take_along_axis(want_inds, want_order, axis=-1),
    ).item()
    assert mx.allclose(
        mx.take_along_axis(weights, order, axis=-1),
        mx.take_along_axis(want, want_order, axis=-1),
        rtol=1e-5,
        atol=1e-6,
    ).item()


@pytest.mark.parametrize(
    "experts,tokens",
    [
        (32, [[118, 60, 79, 89, 52, 24, 50, 38, 100]]),
        (160, [[i] for i in range(10, 17)]),
    ],
    ids=["prefill", "batched-decode"],
)
def test_offloaded_top10_matches_resident_logits(tmp_path, experts, tokens):
    mx.random.seed(23)
    cfg = _tiny_config(index_topk=32)
    cfg.text_config.n_routed_experts = experts
    cfg.text_config.num_experts_per_tok = 10
    model = Model(cfg)
    model.set_dtype(mx.bfloat16)
    model.eval()
    _save_offload_checkpoint(model, tmp_path)
    lm = model.language_model
    tokens = mx.array(tokens)
    expected = lm(tokens, cache=lm.make_cache()).logits
    mx.eval(expected)
    assert apply_moe_expert_offload(model, tmp_path, 0.5) == 1
    actual = lm(tokens, cache=lm.make_cache()).logits
    assert mx.array_equal(actual, expected).item()


def test_offloaded_mtp_limits_native_and_copied_drafts(tmp_path):
    cfg = _tiny_config()
    cfg.text_config.mtp_config["depth"] = 8
    model = Model(cfg)
    lm = model.language_model
    lm.attach_mtp()
    lm.configure_mtp(True, depth=8, depth_fixed=True)
    _save_offload_checkpoint(model, tmp_path)
    apply_moe_expert_offload(model, tmp_path, 0.5, mtp_resident=True)
    adapter = VLMModelAdapter(model)
    assert mtp_bg._resolve_mtp_chain_depth(adapter) == (True, 7, False)

    source = list(range(120))
    batch = SimpleNamespace(
        model=adapter,
        tokens=[source + source[:80]],
        max_tokens=[400],
        _num_tokens=[0],
        samplers=[make_sampler(temp=0.7)],
        fallback_sampler=None,
    )
    state = mtp_bg._MtpState(uid=0)
    assert mtp_bg._context_copy_drafts(batch, state, []) == source[80:87]
    state.context_copy.observe(7, 7)
    batch.tokens[0].extend(source[80:87])
    assert mtp_bg._context_copy_drafts(batch, state, []) == source[87:94]


@needs_nax
@pytest.mark.parametrize(
    "topk,head_dim,recovered", [(512, 128, False), (2048, 256, True)]
)
def test_offloaded_verify_matches_decode_across_sparse_threshold(
    tmp_path, topk, head_dim, recovered
):
    mx.random.seed(23)
    cfg = _tiny_config(index_topk=topk)
    cfg.text_config.n_routed_experts = 32
    cfg.text_config.num_experts_per_tok = 10
    cfg.text_config.index_n_heads = 4
    cfg.text_config.index_head_dim = 128
    cfg.text_config.head_dim = cfg.text_config.v_head_dim = head_dim
    cfg.text_config.linear_key_head_dim = 128
    model = Model(cfg)
    lm = model.language_model
    lm.attach_mtp()
    lm.configure_mtp(True)
    model.set_dtype(mx.bfloat16)
    model.eval()
    _save_offload_checkpoint(model, tmp_path)
    apply_moe_expert_offload(model, tmp_path, 0.5, mtp_resident=True)
    prefix = mx.arange(topk - 3)[None] % cfg.text_config.vocab_size
    block = mx.arange(8)[None] + 5
    cache, serial = lm.make_cache(), lm.make_cache()
    mx.eval(lm(prefix, cache=cache).logits, lm(prefix, cache=serial).logits)
    if recovered:
        cache = [layer.merge([layer, layer]) for layer in cache]
        serial = [layer.merge([layer, layer]) for layer in serial]
        for layer in cache + serial:
            layer.filter(mx.array([0]))
    expected = []
    for i in range(8):
        expected.append(lm(block[:, i : i + 1], cache=serial, return_hidden=True))
        if i == 2:
            at_boundary = [layer[1] for layer in serial[:2]]
    logits, hidden, states = mtp_bg._call_backbone(lm, block, cache, n_confirmed=1)
    assert mx.array_equal(
        hidden, mx.concatenate([row.hidden_states for row in expected], axis=1)
    ).item()
    assert mx.argmax(logits, axis=-1).tolist()[0] == [
        mx.argmax(row.logits).item() for row in expected
    ]
    lm.rollback_speculative_cache(cache, states, accepted=2, block_size=8)
    for layer, state in zip(cache[:2], at_boundary, strict=True):
        assert mx.array_equal(layer[1], state).item()


@needs_nax
def test_offloaded_gdp_keeps_route_reads_outside_compiled_verify(tmp_path):
    mx.random.seed(123)
    cfg = _tiny_config(pattern="M-MME")
    cfg.text_config.n_routed_experts = 16
    model = Model(cfg)
    model.set_dtype(mx.bfloat16)
    model.eval()
    _save_offload_checkpoint(model, tmp_path)
    apply_moe_expert_offload(model, tmp_path, 0.5)
    lm = model.language_model
    cache, serial = lm.make_cache(), lm.make_cache()
    prefix = mx.array([[10, 11, 12, 13]])
    mx.eval(lm(prefix, cache=cache).logits, lm(prefix, cache=serial).logits)
    for i in range(2):
        block = mx.array([[21, 22, 23]]) + i
        actual = lm(block, cache=cache, return_hidden=True)
        expected = [
            lm(block[:, j : j + 1], cache=serial, return_hidden=True).hidden_states
            for j in range(3)
        ]
        assert mx.array_equal(
            actual.hidden_states, mx.concatenate(expected, axis=1)
        ).item()


@pytest.fixture
def native_experts(tmp_path):
    if moe_staging.load_routes is None:
        pytest.skip("native route reads not built")
    cfg = _tiny_config()
    cfg.text_config.n_routed_experts = 16
    model = Model(cfg)
    _save_offload_checkpoint(model, tmp_path)
    mlp = model.language_model.model.layers[2].mlp
    stock = mlp.switch_mlp
    apply_moe_expert_offload(model, tmp_path, 0.5)
    cache = mlp.switch_mlp.cache
    cache.ensure(mx.arange(8))
    mx.eval(cache.resident, cache.map)
    mx.synchronize()
    return model, mlp.switch_mlp, stock


def test_native_route_reads_preserve_lazy_gathers_and_retry(native_experts, tmp_path):
    _, switch, stock = native_experts
    cache = switch.cache
    x = mx.random.normal((1, 1, 32), key=mx.random.key(93))
    ids = mx.array([[[8, 9, 9, 10]]], dtype=mx.uint32)
    pending = switch._glu(mx.expand_dims(x, (-2, -3)), mx.array([[[0, 1]]]))
    assert switch._start_reads(ids) is None
    expected = stock(x, mx.array([[[7, 6]]], dtype=mx.uint32))
    assert mx.array_equal(pending.squeeze(-2), expected).item()
    mx.synchronize()

    shard = tmp_path / "model.safetensors"
    saved = shard.read_bytes()
    last = max((p for _, _, p in cache._plans(10)), key=lambda p: p.offset)
    shard.write_bytes(saved[: last.offset + last.nbytes // 2])
    with pytest.raises(OSError) as exc:
        switch(x, ids)
    assert exc.value.errno == errno.EIO
    assert cache.map.tolist() == [7, 6, 5, 4, 3] + [-1] * 11

    shard.write_bytes(saved)
    assert mx.array_equal(switch(x, ids), stock(x, ids)).item()
    assert cache.score.tolist() == [1] * 8 + [2, 4, 2] + [0] * 5
    assert cache.fetched_bytes == 11 * cache.expert_bytes


@pytest.mark.parametrize("error", [MemoryError, ValueError])
def test_failed_route_handoff_cannot_reuse_overwritten_experts(native_experts, error):
    _, switch, stock = native_experts
    slots, result = switch._start_reads(mx.array([[[8, 9]]], dtype=mx.uint32))
    mx.eval(slots)
    assert switch._start_reads(mx.array([[[10, 11]]], dtype=mx.uint32)) is None

    def fail_handoff():
        result()
        raise error("expert map")

    with pytest.raises(error, match="expert map"):
        switch._finish_reads(slots, fail_handoff)
    x = mx.random.normal((1, 1, 32), key=mx.random.key(93))
    ids = mx.array([[[7, 6]]], dtype=mx.uint32)
    assert mx.array_equal(switch(x, ids), stock(x, ids)).item()


def test_invalid_route_does_not_count_or_evict_valid_experts(native_experts):
    _, switch, _ = native_experts
    cache = switch.cache
    ids = mx.array([[[3, 16]]], dtype=mx.uint32)
    with pytest.raises(ValueError, match="Invalid expert index"):
        switch(mx.ones((1, 1, 32)), ids)
    assert cache.map.tolist() == list(reversed(range(8))) + [-1] * 8
    assert cache.score.tolist() == [1] * 8 + [0] * 8
    assert (cache.hits, cache.misses) == (0, 8)


def test_attention_failure_still_finishes_expert_reads(native_experts, monkeypatch):
    model, switch, stock = native_experts
    layer = model.language_model.model.layers[2]
    ids = mx.array([[[8, 9]]], dtype=mx.uint32)
    monkeypatch.setattr(
        type(layer.mlp), "_route", lambda self, x: (ids, mx.ones(ids.shape))
    )

    def fail_attention(self, *args, **kwargs):
        raise RuntimeError("attention failed")

    monkeypatch.setattr(type(layer.self_attn), "__call__", fail_attention)
    with pytest.raises(RuntimeError, match="attention failed"):
        model.language_model(mx.array([[11]]))
    cache = switch.cache
    assert cache.fetched_bytes == 10 * cache.expert_bytes
    x = mx.random.normal((1, 1, 32), key=mx.random.key(93))
    assert mx.array_equal(switch(x, ids), stock(x, ids)).item()
    assert cache.fetched_bytes == 10 * cache.expert_bytes


def test_next_layer_waits_for_pending_reads(native_experts, monkeypatch):
    _, switch, _ = native_experts
    busy = mx.ones((2048, 2048))
    for _ in range(40):
        busy = busy @ busy * 0
    ids = mx.array([[[8, 9]]], dtype=mx.uint32) + busy[0, 0].astype(mx.uint32)
    slots, result = switch._start_reads(ids)
    starts = iter([lambda: (slots, result), lambda: result() and None])
    monkeypatch.setattr(type(switch), "_start_reads", lambda *_: next(starts)())
    with ExpertReads() as reads:
        switch.prepare_routes(ids, ids, reads)
        switch.prepare_routes(ids, ids, reads)


def test_decode_hand_off_skips_layers_with_pending_reads(native_experts, monkeypatch):
    lm = native_experts[0].language_model
    monkeypatch.setattr(mistral5_language, "_DECODE_HAND_OFF_LAYERS", 1)
    with patch.object(mx, "async_eval", wraps=mx.async_eval) as handed:
        lm(mx.array([[11]]), cache=lm.make_cache())
    streams = [c for c in handed.call_args_list if c.args[0].ndim == 4]
    assert len(streams) == len(lm.model.layers) - 1


def test_forward_reports_overlapped_read_failure_before_return(
    native_experts, tmp_path, monkeypatch
):
    model, switch, _ = native_experts
    layer = model.language_model.model.layers[2]
    ids = mx.array([[[8, 9]]], dtype=mx.uint32)
    monkeypatch.setattr(
        type(layer.mlp), "_route", lambda self, x: (ids, mx.ones(ids.shape))
    )
    (tmp_path / "model.safetensors").write_bytes(b"")
    with pytest.raises(OSError) as exc:
        model.language_model(mx.array([[11]]))
    assert exc.value.errno == errno.EIO
    assert switch.cache.map.tolist() == [7, 6, 5, 4, 3, 2] + [-1] * 10


@pytest.mark.parametrize("hidden", [64, 128])
def test_offloaded_greedy_chain_uses_resident_draft_head(tmp_path, monkeypatch, hidden):
    mx.random.seed(23)
    cfg = _tiny_config()
    cfg.text_config.hidden_size = hidden
    cfg.text_config.n_routed_experts = 16
    model = Model(cfg)
    lm = model.language_model
    lm.attach_mtp()
    lm.configure_mtp(True)
    model.eval()
    _save_offload_checkpoint(model, tmp_path)
    lm.lm_head.weight = lm.lm_head.weight.astype(mx.bfloat16)
    if hidden == 64:
        lm.lm_head = nn.QuantizedLinear.from_linear(lm.lm_head, group_size=64, bits=8)
    monkeypatch.setattr(mtp_bg, "_COARSE_MIN_VOCAB", cfg.text_config.vocab_size)
    apply_moe_expert_offload(model, tmp_path, 0.5, mtp_resident=True)
    (cache,) = moe_offload_caches(model)
    assert cache.capacity == 8
    assert not lm.mtp.layers[0].mlp.switch_mlp.offloaded
    assert mtp_bg._coarse_draft_head(lm) is None
    batch = SimpleNamespace(
        model=VLMModelAdapter(model),
        samplers=[lambda lp: mx.argmax(lp, -1)],
        logits_processors=None,
    )
    h = mx.random.normal((1, 2, hidden), key=mx.random.key(42)).astype(mx.bfloat16)
    ids = mx.array([5, 12], dtype=mx.uint32)
    expected = lm.mtp_forward(h, ids[None], lm.make_mtp_cache(), logits_keep=1)
    state = mtp_bg._MtpState(uid=0, mtp_cache=lm.make_mtp_cache(), depth=1)
    mtp_bg._chain_next_drafts(batch, state, h, ids, None)
    assert state.drafts.tolist() == [mx.argmax(expected[:, -1]).item()]
    assert state.hist_offset == 2
    expected_lps = mtp_bg._logprobs(expected[:, -1]).tolist() if hidden == 64 else []
    assert [row.tolist() for row in state.draft_lps] == expected_lps
    assert [row.tolist() for row in state.draft_accept_lps] == expected_lps


def test_load_reads_per_path_quantization(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _tiny_config()
    model = Model(cfg)
    mxfp4 = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    quantization = {
        "group_size": 32,
        "bits": 4,
        "mode": "affine",
        "language_model.lm_head": {"group_size": 64, "bits": 8, "mode": "affine"},
        "language_model.model.layers.2.mlp.switch_mlp.w1": mxfp4,
        "language_model.model.layers.2.mlp.switch_mlp.w2": mxfp4,
    }
    nn.quantize(
        model,
        group_size=32,
        bits=4,
        class_predicate=lambda path, module: (
            hasattr(module, "to_quantized") and quantization.get(path, True)
        ),
    )
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"), dict(tree_flatten(model.parameters()))
    )
    (tmp_path / "config.json").write_text(
        json.dumps({**cfg.to_dict(), "quantization": quantization})
    )
    monkeypatch.setattr(loading, "load_processor", lambda *a, **k: None)

    loaded, _ = loading.load(tmp_path)

    ids = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    assert mx.array_equal(loaded(ids).logits, model(ids).logits).item()


def test_compaction_requires_two_mxfp4_projections() -> None:
    cfg = _tiny_config()
    text = cfg.text_config
    text.moe_latent_size = 1536
    text.moe_intermediate_size = 7168
    text.n_routed_experts = 512
    text.num_experts_per_tok = 10
    prefix = "language_model.model.layers.2.mlp.switch_mlp."
    spec = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    cfg.quantization = {"group_size": 64, "bits": 2, "mode": "affine"}
    for name in ("w1", "w2"):
        cfg.quantization[prefix + name] = spec
        assert mistral5_loading._compact_candidates(cfg) == {}
        del cfg.quantization[prefix + name]
    cfg.quantization.update({prefix + "w1": spec, prefix + "w2": spec})
    assert mistral5_loading._compact_candidates(cfg) == {prefix: 2}


@needs_nax
@pytest.mark.parametrize("mode", ["partial", "failed", "ok"])
def test_compact_load_policy(tmp_path, monkeypatch, mode):
    cfg = _tiny_config()
    source = Model(cfg)
    items = list(tree_flatten(source.parameters()))
    for i in range(2):
        mx.save_safetensors(str(tmp_path / f"{i}.safetensors"), dict(items[i::2]))
    (tmp_path / "config.json").write_text(json.dumps(cfg.to_dict()))
    events = []
    read = mistral5_loading._load_shard

    def read_shard(*args):
        events.append("read")
        return read(*args)

    def check(rows, plan):
        events.append("check")
        if mode == "failed":
            raise RuntimeError("forced canary failure")
        return mode != "partial" or events.count("check") != 3

    def pack(weights, pending):
        events.append("pack")
        return {}

    monkeypatch.setattr(mistral5_loading, "_load_shard", read_shard)
    monkeypatch.setattr(mistral5_loading, "load_processor", lambda *a, **k: None)
    monkeypatch.setattr(
        mistral5_loading, "_compact_candidates", lambda cfg: {"bank.": 2}
    )
    monkeypatch.setattr(mistral5_compact, "_can_prefill", check)
    monkeypatch.setattr(mistral5_loading, "pack_available", pack)
    loaded, _ = mistral5_loading.load(tmp_path)
    expected = ["check"] * (1 if mode == "failed" else 4)
    expected += ["read", "pack"] * 2 if mode == "ok" else ["read"] * 2
    assert events == expected
    ids = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    assert mx.array_equal(loaded(ids).logits, source(ids).logits).item()


_D = 1536
_W = 7168
needs_metal = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")


def _bank():
    rng = np.random.default_rng(617)
    w1 = rng.integers(2**32, size=(2, _W, _D // 8), dtype=np.uint32)
    s1 = rng.integers(120, 124, size=(2, _W, _D // 32), dtype=np.uint8)
    w2 = np.full((2, _D, _W // 8), 0x80808080, np.uint32)
    s2 = rng.integers(117, 124, size=(2, _D, _W // 32), dtype=np.uint8)
    s2[:, 0, :2] = [117, 123]
    columns = (
        np.array([0, 7, 8, 15, 16, 31, 32, 63, _W - 1]),
        np.r_[0:7, 16:33, 63:66, 511:514, 1024 : _W - 1 : 5, _W - 1],
    )
    for e, live in enumerate(columns):
        for col in live:
            shift = 4 * int(col % 8)
            word = w2[e, :, col // 8]
            word &= np.uint32(0xFFFFFFFF ^ (15 << shift))
            codes = rng.integers(16, size=_D, dtype=np.uint32)
            codes[0] = 1
            if col == _W - 1:
                codes[:] = 8
                codes[-1] = 9
            word |= codes << shift
    return (w1, s1, w2, s2), columns


def _oracle(bank, columns):
    w1, s1, w2, s2 = bank
    widths = [(len(live) + 7) // 8 * 8 for live in columns]
    offsets = np.cumsum([0, *widths], dtype=np.int32)
    rows = int(offsets[-1])
    up = np.zeros((rows, _D // 8), np.uint32)
    scales = np.zeros((rows, _D // 32), np.uint8)
    down = np.zeros(rows * (_D // 8), np.uint32)
    segments = np.empty((len(columns), _W // 16), np.uint32)
    ranks = np.full((len(columns), _W), -1, np.int32)
    for e, live in enumerate(columns):
        start, end = offsets[e : e + 2]
        up[start : start + len(live)] = w1[e, live]
        scales[start : start + len(live)] = s1[e, live]
        words = down[start * (_D // 8) : end * (_D // 8)].reshape(_D, -1)
        segments[e] = live.searchsorted(np.arange(0, _W, 16))
        for rank, col in enumerate(live.tolist()):
            ranks[e, col] = rank
            segments[e, col // 16] |= np.uint32(1 << (16 + col % 16))
            code = (w2[e, :, col // 8] >> (4 * (col % 8))) & 15
            words[:, rank // 8] |= code << (4 * (rank % 8))
    return up, scales, down, s2, offsets, segments, ranks, max(widths)


def test_compact_oracle_keeps_signed_zeros_and_original_scale_groups() -> None:
    bank, columns = _bank()
    _, _, w2, s2 = bank
    _, _, down, _, offsets, segments, ranks, cap = _oracle(bank, columns)
    assert offsets.tolist() == [0, 16, 16 + cap]
    assert segments[0, :3].tolist() == [0x81810000, 0x80010004, 0x10006]
    assert segments[1, 1] == 0xFFFF0007
    assert int(down[0]) == 0x11111111
    assert int(down[1]) == 8
    assert int(down[2 * _D - 1]) == 9
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    magnitudes = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    fp4 = np.r_[magnitudes, -magnitudes]
    for e, live in enumerate(columns):
        reduced = np.bitwise_or.reduce(w2[e], axis=0)
        present = ((reduced[:, None] >> shifts) & 7).ravel() != 0
        np.testing.assert_array_equal(np.flatnonzero(present), live)
        np.testing.assert_array_equal(ranks[e] >= 0, present)
        start, end = offsets[e : e + 2] * (_D // 8)
        words = down[start:end].reshape(_D, -1)
        for row in (0, 17, _D - 1):
            src = ((w2[e, row, :, None] >> shifts) & 15).ravel()
            dst = ((words[row, :, None] >> shifts) & 15).ravel()
            np.testing.assert_array_equal(src[live], dst[: len(live)])
            assert not dst[len(live) :].any()
            scales = np.exp2(s2[e, row].astype(int) - 127)
            restored = np.zeros(_W)
            for segment, entry in enumerate(segments[e].tolist()):
                rank = entry & 0xFFFF
                for bit in range(16):
                    if entry & (1 << (bit + 16)):
                        restored[16 * segment + bit] = (
                            fp4[dst[rank]] * scales[segment // 2]
                        )
                        rank += 1
            np.testing.assert_array_equal(restored, fp4[src] * scales.repeat(32))


@needs_metal
def test_pack_experts_matches_the_oracle_layout() -> None:
    bank, columns = _bank()
    bank[1][0, 0, :2] = [0, 254]
    bank[3][1, -1, -2:] = [254, 0]
    expected = _oracle(bank, columns)
    packed = pack_experts(*map(mx.array, bank))
    assert packed is not None
    assert len(packed) == 8
    assert type(packed[-1]) is int
    assert packed[-1] == expected[-1]
    for i, reference in enumerate(expected[:-1]):
        actual = np.asarray(packed[i])
        assert actual.shape == reference.shape
        assert actual.dtype == reference.dtype
        if i == 1:
            mask = expected[0].any(axis=1)
            actual, reference = actual[mask], reference[mask]
        np.testing.assert_array_equal(actual, reference)


@needs_metal
def test_pack_experts_rejects_empty_experts_and_nan_scales() -> None:
    bank, _ = _bank()
    w1, s1, w2, s2 = map(mx.array, bank)
    empty = bank[2].copy()
    empty[1] = 0x88888888
    assert pack_experts(w1, s1, mx.array(empty), s2) is None
    for i in (1, 3):
        args = [w1, s1, w2, s2]
        invalid = bank[i].copy()
        invalid[-1, -1, -1] = 255
        args[i] = mx.array(invalid)
        assert pack_experts(*args) is None


@needs_metal
def test_pack_experts_counts_metadata_in_the_saving() -> None:
    w1 = mx.array(np.ones((1, _W, _D // 8), np.uint32))
    s1 = mx.array(np.full((1, _W, _D // 32), 120, np.uint8))
    w2 = np.full((1, _D, _W // 8), 0x11111111, np.uint32)
    s2 = mx.array(np.full((1, _D, _W // 32), 120, np.uint8))
    assert pack_experts(w1, s1, mx.array(w2), s2) is None
    w2[:, :, :45] = 0x88888888
    assert pack_experts(w1, s1, mx.array(w2), s2) is None
    assert pack_experts(w1, s1, mx.array(w2), s2, min_saving=0.04) is not None


@needs_metal
@pytest.mark.parametrize("bank_kind", ["sparse", "dense", "empty", "nan_scale"])
def test_compaction_estimate_matches_the_packer(tmp_path, monkeypatch, bank_kind):
    w1, s1, w2, s2 = _bank()[0]
    if bank_kind == "dense":
        w2[:] = 0x11111111
    elif bank_kind == "empty":
        w2[1] = 0x88888888
    elif bank_kind == "nan_scale":
        s1[-1, -1, -1] = 255
    bank = [mx.array(a) for a in (w1, s1, w2, s2)]
    packed = pack_experts(*bank, min_saving=mistral5_estimate.MIN_SAVING)
    expected = 0
    if packed is not None:
        expected = sum(a.nbytes for a in bank) - sum(a.nbytes for a in packed[:7])
    names = ("w1.weight", "w1.scales", "w2.weight", "w2.scales")
    shard = tmp_path / "model.safetensors"
    mx.save_safetensors(str(shard), {f"bank.{n}": a for n, a in zip(names, bank)})
    (tmp_path / "config.json").write_text(json.dumps(_tiny_config().to_dict()))
    monkeypatch.setattr(
        mistral5_estimate, "_compact_candidates", lambda cfg: {"bank.": 2}
    )
    monkeypatch.setattr(
        mistral5_estimate, "get_settings", lambda: SimpleNamespace(base_path=tmp_path)
    )

    assert (expected > 0) == (bank_kind == "sparse")
    assert mistral5_estimate.compaction_saving_bytes(tmp_path) == expected

    mistral5_estimate._saving.cache_clear()
    with patch.object(mistral5_estimate, "_layer_saving", return_value=7) as scan:
        assert mistral5_estimate.compaction_saving_bytes(tmp_path) == expected
        scan.assert_not_called()
        os.utime(shard, ns=(1, 1))
        assert mistral5_estimate.compaction_saving_bytes(tmp_path) == 7
        scan.side_effect = OSError("read failed")
        os.utime(shard, ns=(2, 2))
        for _ in range(2):
            assert mistral5_estimate.compaction_saving_bytes(tmp_path) == 0
        assert scan.call_count == 2


@needs_metal
def test_compact_decode_matches_stock_gather_qmm() -> None:
    bank, _ = _bank()
    weights = tuple(map(mx.array, bank))
    del bank
    packed = pack_experts(*weights)
    assert packed is not None
    rng = np.random.default_rng(401)
    inputs = rng.standard_normal((2, _D), dtype=np.float32)
    routes = np.array([[1, 0, 1, 1, 0, 0, 1, 0, 0, 1], [0, 1, 0, 1, 0] * 2], np.uint32)
    x = mx.array(inputs, dtype=mx.bfloat16)
    opts = dict(
        rhs_indices=mx.arange(2, dtype=mx.uint32).reshape(1, 1, 2),
        transpose=True,
        bits=4,
        group_size=32,
        mode="mxfp4",
        sorted_indices=False,
    )
    reference = []
    for token in range(2):
        row = x[token].reshape(1, 1, 1, 1, _D)
        h = mx.gather_qmm(row, *weights[:2], None, **opts)
        h = clamped_relu2_fast(h, 16.0)
        y = mx.gather_qmm(h, *weights[2:], None, **opts)
        values = np.asarray(y.astype(mx.float32)).reshape(2, _D)
        assert np.isfinite(values).all()
        assert values.any(axis=1).all()
        reference.append(values[routes[token]])
    for batch, tokens in ((1, 1), (1, 2), (2, 1)):
        n = batch * tokens
        ids = mx.array(routes[:n]).reshape(batch, tokens, 10)
        out = compact_decode(
            x[:n].reshape(batch, tokens, _D), ids, packed[:6], packed[-1]
        )
        assert out.shape == (batch, tokens, 10, _D)
        assert out.dtype == mx.bfloat16
        actual = np.asarray(out.astype(mx.float32))
        expected = np.stack(reference[:n]).reshape(out.shape)
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


@needs_nax
def test_compact_prefill_checks_every_plan_real_chunks_use() -> None:
    with (
        patch.object(mistral5_compact, "_can_prefill", return_value=False),
        patch.object(
            mistral5_compact,
            "project_up",
            side_effect=AssertionError("unsupported hardware"),
        ),
    ):
        assert mistral5_compact.prepare_prefill() == frozenset()
    with patch.object(mistral5_compact, "_can_prefill", return_value=True):
        with patch.object(
            mistral5_compact, "project_up", wraps=mistral5_compact.project_up
        ) as up:
            checked = mistral5_compact.prepare_prefill()
            assert len(checked) == 4
        for args, _ in up.call_args_list:
            assert args[5].size >= 8
        plans = {
            nax._plan(args[2].size, args[5].size - 1, 1536, 7168)
            for args, _ in up.call_args_list
        }
        assert checked == plans
        assert plans == {
            nax._plan(i * 10, 512, 1536, 7168) for i in (205, 2048, 4096, 8192)
        }
        with (
            patch.object(mistral5_compact, "project_down", return_value=mx.zeros((1,))),
            pytest.raises(RuntimeError, match="prefill canary"),
        ):
            mistral5_compact.prepare_prefill()


@needs_nax
def test_duplicate_plan_does_not_authorize_packing() -> None:
    plan = nax._plan(2050, 512, _D, _W)
    with (
        patch.object(mistral5_compact, "_can_prefill", return_value=True),
        patch.object(nax, "_plan", return_value=plan),
    ):
        assert not mistral5_compact.prepare_compaction()


@needs_metal
def test_only_checked_matching_plans_can_prefill() -> None:
    plan = nax._plan(2050, 512, _D, _W)
    other = plan._replace(pad=plan.pad + 1)
    empty = mx.zeros((1,))
    ranks = mx.zeros((512, 1), dtype=mx.int32)
    switch = mistral5_compact.CompactSwitch(
        nn.Module(), empty, empty, ranks, 8, frozenset({plan})
    )
    switch.eval()
    x = mx.zeros((1, 205, _D), dtype=mx.bfloat16)
    idx = mx.zeros((1, 205, 10), dtype=mx.uint32)
    with (
        patch.object(mistral5_compact, "_can_prefill", return_value=True),
        patch.object(
            mistral5_compact.CompactSwitch, "_prefill", return_value=mx.array(1)
        ),
        patch.object(
            mistral5_compact.CompactSwitch,
            "_expanded",
            return_value=lambda *args: mx.array(2),
        ),
    ):
        assert switch(x, idx).item() == 1
        for pair in ((plan, other), (other, plan), (other, other)):
            with patch.object(nax, "_plan", side_effect=pair):
                assert switch(x, idx).item() == 2


@needs_nax
def test_compaction_canary_rejects_a_wrong_decode() -> None:
    with patch.object(mistral5_compact, "_can_prefill", return_value=True):
        assert len(mistral5_compact.prepare_compaction()) == 4
        with (
            patch.object(
                mistral5_compact, "decode", return_value=mx.zeros((1, 1, 10, 1536))
            ),
            pytest.raises(RuntimeError, match="decode canary"),
        ):
            mistral5_compact.prepare_compaction()


@needs_nax
def test_compaction_canary_rejects_a_wrong_reconstruction() -> None:
    up, down = mistral5_compact._expand_kernels()

    def corrupt(**kw):
        return [mx.zeros(kw["output_shapes"][0], dtype=kw["output_dtypes"][0])]

    def bad_scales(**kw):
        if kw["output_dtypes"][0] == mx.uint8:
            return [mx.full(kw["output_shapes"][0], 127, dtype=mx.uint8)]
        return up(**kw)

    with patch.object(mistral5_compact, "_can_prefill", return_value=True):
        for kernels in ((corrupt, down), (bad_scales, down), (up, corrupt)):
            with (
                patch.object(mistral5_compact, "_expand_kernels", return_value=kernels),
                pytest.raises(RuntimeError, match="reconstruction canary"),
            ):
                mistral5_compact.prepare_compaction()


@needs_nax
def test_compact_sorted_prefill_matches_nax_gather_qmm() -> None:
    bank, columns = _bank()
    live = np.zeros((8, _W), dtype=bool)
    for expert in range(8):
        live[expert, columns[expert % 2]] = True
    weights = tuple(mx.tile(mx.array(a), (4, 1, 1)) for a in bank)
    del bank
    packed = pack_experts(*weights)
    assert packed is not None
    a, b, c, d, offsets, segments, ranks, cap = packed
    opts = dict(group_size=32, bits=4, mode="mxfp4")
    rng = np.random.default_rng(8183)
    for rows in (33, 320, 640, 817):
        xt = mx.array(rng.standard_normal((rows // 3, 1, _D)), dtype=mx.bfloat16)
        row_map = mx.arange(rows, dtype=mx.uint32) % (rows // 3)
        ids = mx.array(np.sort(rng.integers(0, 8, rows, dtype=np.uint32)))
        ref = nax.sorted_gather_qmm(
            xt, *weights[:2], None, ids, row_map=row_map, **opts
        )
        assert ref is not None
        h = project_up(xt, row_map, ids, a, b, offsets, ranks, cap)
        masked = mx.where(mx.array(live)[ids][:, None, :], ref, mx.zeros_like(ref))
        np.testing.assert_array_equal(
            np.asarray(h.view(mx.uint16)), np.asarray(masked.view(mx.uint16))
        )
        expected = nax.sorted_gather_qmm(
            clamped_relu2_fast(ref, 16.0), *weights[2:], None, ids, **opts
        )
        assert expected is not None
        out = project_down(clamped_relu2_fast(h, 16.0), ids, c, d, offsets, segments)
        np.testing.assert_array_equal(
            np.asarray(out.view(mx.uint16)), np.asarray(expected.view(mx.uint16))
        )


def test_load_skips_the_vision_encoder_and_unrequested_mtp(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _tiny_config(with_vision=True)
    model = Model(cfg)
    model.language_model.attach_mtp()
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"), dict(tree_flatten(model.parameters()))
    )
    (tmp_path / "config.json").write_text(json.dumps(cfg.to_dict()))
    monkeypatch.setattr(loading, "load_processor", lambda *a, **k: None)
    read: list[str] = []
    original_load = mx.load

    def tracked_load(*args, **kwargs):
        values = original_load(*args, **kwargs)
        read.extend(values)
        return values

    monkeypatch.setattr(mx, "load", tracked_load)

    loaded, _ = loading.load(tmp_path, load_vision=False)

    assert loaded.vision_tower is None
    assert any(key.startswith("language_model.") for key in read)
    skipped = ("vision_tower.", "multi_modal_projector.", "language_model.mtp.")
    assert not any(key.startswith(skipped) for key in read)
    ids = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    assert mx.array_equal(loaded(ids).logits, model(ids).logits).item()


def _release_params() -> dict:
    dsa = {"topk": 8, "n_heads": 2, "head_dim": 32, "norm_eps": 1e-6}
    return {
        "dim": 64,
        "n_layers": 4,
        "head_dim": 32,
        "hidden_dim": 128,
        "n_heads": 2,
        "n_kv_heads": 1,
        "vocab_size": _RELEASE_VOCAB,
        "hybrid_layer_pattern": "M-*E",
        "dsa": {**dsa, "sharing": "off,off,full,off"},
        "moe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "expert_hidden_dim": 64,
            "expert_latent_dim": 64,
            "routed_scale": 3.16,
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "is_moe": True,
            "shortcut_moe": True,
            "dsa": dsa,
        },
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 32,
            "v_head_dim": 32,
            "conv_kernel_size": 4,
            "num_householder": 3,
        },
        "residual": {
            "wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}
        },
        "vision_encoder": {
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "image_size": 56,
        },
    }


def _release_shapes(expert_dim=64) -> dict[str, tuple[int, ...]]:
    shapes = {
        "tok_embeddings.weight": (_RELEASE_VOCAB, 64),
        "output.weight": (_RELEASE_VOCAB, 64),
        "norm.weight": (64,),
        "wide_residual_readout.read_logit": (3,),
        "mtp_linear.weight": (64, 128),
        "mtp_norm.weight": (64,),
        "mtp_norm_e.weight": (64,),
        "mtp_norm_h.weight": (64,),
        "layers.0.attention.decay.A_log": (2,),
        "layers.0.attention.decay.dt_bias": (2,),
        "layers.0.attention.o_norm.weight": (64,),
        "layers.1.ffn.ffn.w1.weight": (128, 64),
        "layers.1.ffn.ffn.w2.weight": (64, 128),
        "layers.3.shortcut_moe_reader.read_logit": (3,),
        "vision_encoder.patch_conv.weight": (64, 3, 14, 14),
        "vision_encoder.ln_pre.weight": (64,),
        "patch_merger.merging_layer.weight": (64, 256),
        "pre_mm_projector_norm.weight": (64,),
        "vision_language_adapter.w_in.weight": (64, 64),
        "vision_language_adapter.w_out.weight": (64, 64),
    }
    gdp = {"wq": 64, "wk": 192, "wv": 192, "wo_gate": 64, "w_decay": 2, "w_beta": 6}
    for name, rows in gdp.items():
        shapes[f"layers.0.attention.{name}.weight"] = (rows, 64)
    for name in ("q", "k", "v"):
        shapes[f"layers.0.attention.{name}_conv1d.weight"] = (gdp[f"w{name}"], 4)
    shapes["layers.0.attention.wo.weight"] = (64, 64)
    mqa = {"wq": (64, 64), "wk": (32, 64), "wv": (32, 64), "wo": (64, 64)}
    indexer = {"wq_b": (64, 64), "wk": (32, 64), "weights_proj": (2, 64)}
    moe = {
        "gate.weight": (4, 64),
        "routed_expert_down_proj.weight": (64, 64),
        "routed_expert_norm.weight": (64,),
        "routed_expert_up_proj.weight": (64, 64),
        "shared_experts.w1.weight": (expert_dim, 64),
        "shared_experts.w2.weight": (64, expert_dim),
        "shortcut_moe_pre_norm.weight": (64,),
        "ffn_norm.weight": (64,),
    }
    for attention, ffn in (("layers.2", "layers.3"), ("mtp_layers.0", "mtp_layers.0")):
        for name, shape in mqa.items():
            shapes[f"{attention}.attention.{name}.weight"] = shape
        for name, shape in indexer.items():
            shapes[f"{attention}.attention.indexer.{name}.weight"] = shape
        for norm, width in (("k_norm", 32), ("q_input_norm", 64)):
            for part in ("weight", "bias"):
                shapes[f"{attention}.attention.indexer.{norm}.{part}"] = (width,)
        shapes[f"{attention}.attention_norm.weight"] = (64,)
        for name, shape in moe.items():
            shapes[f"{ffn}.{name}"] = shape
    for layer, kind in (
        ("0", "attention"),
        ("1", "ffn"),
        ("2", "attention"),
        ("3", "ffn"),
    ):
        shapes[f"layers.{layer}.{kind}_norm.weight"] = (64,)
        for part in ("reader.read", "writer.write", "writer.discount.retention"):
            shapes[f"layers.{layer}.{kind}_connection.{part}_logit"] = (3,)
    vision = "vision_encoder.transformer.layers.0"
    for name in ("wq", "wk", "wv", "wo"):
        shapes[f"{vision}.attention.{name}.weight"] = (64, 64)
    for name, shape in (("w1", (128, 64)), ("w2", (64, 128)), ("w3", (128, 64))):
        shapes[f"{vision}.feed_forward.{name}.weight"] = shape
    shapes[f"{vision}.attention_norm.weight"] = (64,)
    shapes[f"{vision}.ffn_norm.weight"] = (64,)
    return shapes


def _write_release(path, expert_dim=64):
    path.mkdir()
    keys = iter(mx.random.split(mx.random.key(0), 256))
    tensors = {
        name: (0.1 * mx.random.normal(shape, key=next(keys))).astype(mx.bfloat16)
        for name, shape in _release_shapes(expert_dim).items()
    }
    for name in [n for n, t in tensors.items() if t.ndim == 2 and t.shape[1] % 32 == 0]:
        rows, cols = tensors[name].shape
        tensors[name.removesuffix("weight") + "qscale_weight"] = mx.ones(
            (rows, cols // 32)
        )
    for layer in ("layers.3", "mtp_layers.0"):
        tensors[f"{layer}.router_biases"] = mx.zeros((4,))
        for expert in range(4):
            for proj in ("w1", "w2"):
                if expert_dim == 7168:
                    weight = mx.ones((expert_dim, 64))
                    if proj == "w2":
                        weight = mx.zeros((64, expert_dim))
                        weight[:, 0] = 1
                        weight[:, 32] = 1 / 256
                        weight[:, 1792] = -1
                        weight[:, 3584] = 1 / 8
                        weight[:, 5376] = 1 / 4
                else:
                    weight = mx.random.normal((64, 64), key=next(keys))
                packed, scales = mx.quantize(
                    weight, group_size=32, bits=4, mode="mxfp4"
                )
                stem = f"{layer}.experts.{expert}.{proj}"
                tensors[f"{stem}.weight"] = packed.view(mx.uint8)
                tensors[f"{stem}.weight_scale"] = scales
    mx.save_safetensors(str(path / "consolidated-00001-of-00001.safetensors"), tensors)
    params = _release_params()
    params["moe"]["expert_hidden_dim"] = expert_dim
    (path / "params.json").write_text(json.dumps(params))
    tekken = {
        "config": {
            "pattern": r"\s+|\S+",
            "default_vocab_size": 256 + len(_RELEASE_SPECIALS),
            "default_num_special_tokens": len(_RELEASE_SPECIALS),
        },
        "vocab": [
            {"rank": rank, "token_bytes": base64.b64encode(bytes([rank])).decode()}
            for rank in range(256)
        ],
        "special_tokens": [
            {"rank": rank, "token_str": token, "is_control": True}
            for rank, token in enumerate(_RELEASE_SPECIALS)
        ],
    }
    (path / "tekken.json").write_text(json.dumps(tekken))
    return tensors


@pytest.mark.parametrize("converted", [False, True])
def test_flash_rounds_expert_partitions_in_target_and_draft(
    tmp_path, converted
) -> None:
    source = tmp_path / "flash"
    _write_release(source, expert_dim=7168)
    if converted:
        output = tmp_path / "converted"
        convert_checkpoint(source, output)
        source = output
    model, _ = loading.load(source, load_mtp=True)
    lm = model.language_model
    for layer in (lm.model.layers[1], lm.mtp.layers[0]):
        for n in (1, 40):
            x = mx.full((1, n, 64), 1 / 64, mx.bfloat16)
            ids = mx.broadcast_to(mx.array([3, 0], mx.uint32), (1, n, 2))
            scores = mx.full(ids.shape, 0.5)
            result = layer.mlp.switch_mlp(x, ids, scores, weighted_sum=True)
            assert result.dtype == mx.bfloat16
            assert mx.array_equal(result, mx.full(x.shape, 0.375, x.dtype)).item()


def test_tekken_non_control_tokens_survive_special_token_filtering(tmp_path):
    source = tmp_path / "release"
    _write_release(source)
    path = source / "tekken.json"
    data = json.loads(path.read_text())
    data["special_tokens"][-1].update(token_str="[THINK]", is_control=False)
    path.write_text(json.dumps(data))
    tokenizer = tekken_tokenizer(path)
    assert tokenizer.decode([1, len(_RELEASE_SPECIALS) - 1, 2]) == "[THINK]"


def test_native_release_streaming_token_bytes(tmp_path) -> None:
    source = tmp_path / "release"
    _write_release(source)
    _, processor = loading.load(source)
    tokenizer = processor.tokenizer
    decoder = create_streaming_detokenizer(tokenizer, source)
    ids = tokenizer.encode("🦦", add_special_tokens=False)
    assert b"".join(_token_bytes(decoder, tokenizer, i) for i in ids) == "🦦".encode()


@pytest.mark.asyncio
async def test_download_manager_lists_local_native_releases(tmp_path, monkeypatch):
    _write_release(tmp_path / "direct")
    (tmp_path / "org").mkdir()
    _write_release(tmp_path / "org" / "nested")
    settings = SimpleNamespace(get_effective_model_dirs=lambda: [tmp_path])
    monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: settings)
    monkeypatch.setattr(admin_routes, "_get_engine_pool", lambda: None)

    result = await admin_routes.list_hf_models(is_admin=True)
    assert [(m["name"], m["repo_id"]) for m in result["models"]] == [
        ("direct", None),
        ("nested", "org/nested"),
    ]


def test_zero_vision_heads_only_skips_invalid_release(tmp_path) -> None:
    broken = tmp_path / "broken"
    _write_release(broken)
    params = _release_params()
    params["vision_encoder"]["num_attention_heads"] = 0
    (broken / "params.json").write_text(json.dumps(params))
    _write_release(tmp_path / "good")

    assert list(discover_models(tmp_path)) == ["good"]


@pytest.mark.asyncio
async def test_engine_pool_admits_native_release_without_config_json(tmp_path) -> None:
    _write_release(tmp_path / "nano")
    pool = EnginePool()
    pool.discover_models(str(tmp_path))
    with patch("omlx.engine_pool.VLMBatchedEngine") as engine:
        engine.return_value.start = AsyncMock()
        assert await pool.get_engine("nano") is engine.return_value


def test_native_release_from_hf_cache(tmp_path) -> None:
    snapshots = tmp_path / "models--org--NemoChonk" / "snapshots"
    snapshots.mkdir(parents=True)
    source = snapshots / "revision"
    released = _write_release(source)
    mx.save_safetensors(
        str(source / "abliteration_edit.safetensors"), {"B.10": mx.ones(1)}
    )

    entry = discover_models(tmp_path)["org--NemoChonk"]
    assert (entry.engine_type, entry.config_model_type) == ("vlm", "mistral_large5")
    assert entry.estimated_size - entry.text_only_size == 225_792
    info = {"model_path": entry.model_path}
    assert admin_routes._mtp_compat_for_model(info) == (True, "")
    assert lightning_mtp_supported(entry.model_path) is True
    model, processor = loading.load(entry.model_path, load_mtp=True)
    assert processor.tokenizer.convert_tokens_to_ids("[IMG]") == 10
    experts = model.language_model.model.layers[1].mlp.switch_mlp.w1
    assert (experts.mode, experts.bits) == ("mxfp4", 4)
    for index in range(4):
        stem = f"layers.3.experts.{index}.w1"
        assert mx.array_equal(
            experts.weight[index].view(mx.uint8), released[f"{stem}.weight"]
        ).item()
        assert mx.array_equal(
            experts.scales[index], released[f"{stem}.weight_scale"]
        ).item()
    embeddings = model.language_model.model.embed_tokens.weight
    assert embeddings.dtype == mx.bfloat16
    assert mx.array_equal(embeddings, released["tok_embeddings.weight"]).item()


def _write_release_adapter(path, targets, *, b_rows=0):
    shapes = _release_shapes()
    path.mkdir()
    tensors, deltas = {}, {}
    for seed, name in enumerate(targets):
        rows, cols = shapes.get(f"{name}.weight", (64, 64))
        keys = mx.random.split(mx.random.key(seed))
        a = 0.1 * mx.random.normal((4, cols), key=keys[0])
        b = 0.1 * mx.random.normal((rows + b_rows, 4), key=keys[1])
        tensors[f"base_model.model.{name}.lora_A.weight"] = a
        tensors[f"base_model.model.{name}.lora_B.weight"] = b
        deltas[f"{name}.weight"] = 2.0 * (b @ a)
    config = {"peft_type": "LORA", "r": 4, "lora_alpha": 8}
    (path / "adapter_config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(path / "adapter_model.safetensors"), tensors)
    return deltas


def _release_model(tmp_path):
    (tmp_path / "params.json").write_text(json.dumps(_release_params()))
    config = release_config(tmp_path)
    model = Model(ModelConfig.from_dict(config))
    released = {
        name: mx.random.normal(shape, key=mx.random.key(seed))
        for seed, (name, shape) in enumerate(_release_shapes().items())
    }
    sanitize = mistral5_oq.sanitizer(config, text_only=True)
    model.load_weights(list(sanitize(dict(released)).items()), strict=False)
    return config, model, released, sanitize


def test_release_adapter_matches_the_merged_release(tmp_path) -> None:
    config, model, released, sanitize = _release_model(tmp_path)
    deltas = _write_release_adapter(
        tmp_path / "adapter",
        [
            *(f"layers.0.attention.{name}" for name in ("wq", "wk", "wv", "wo")),
            "layers.0.attention.wo_gate",
            "layers.0.attention.w_beta",
            "layers.1.ffn.ffn.w1",
            *(f"layers.2.attention.{name}" for name in ("wq", "wv", "wo")),
            "layers.2.attention.indexer.wq_b",
            "layers.3.shared_experts.w1",
        ],
    )
    base = sanitize(dict(released))
    merged = sanitize(
        {name: value + deltas.get(name, 0) for name, value in released.items()}
    )
    changed = [
        name for name in merged if not mx.array_equal(merged[name], base[name]).item()
    ]

    info = adapter_info(tmp_path / "adapter")
    assert compatibility_problem(info, config) is None
    assert apply_adapter(model, tmp_path / "adapter") == len(changed) == 8
    modules = dict(model.named_modules())
    for name in changed:
        x = mx.random.normal((3, merged[name].shape[1]))
        got = modules[name.removesuffix(".weight")](x)
        assert mx.allclose(got, x @ merged[name].T, rtol=1e-4, atol=1e-4).item(), name


@pytest.mark.parametrize(
    "target, b_rows, problem",
    [
        ("layers.0.attention.wk", 1, "attention.wk of block 0 is 64 -> 192"),
        ("layers.3.experts.0.w1", 0, "Unmapped"),
        ("layers.4.attention.wq", 0, "sublayer 4; the model has 4"),
    ],
)
def test_refused_release_adapter_leaves_the_model_unchanged(
    tmp_path, target, b_rows, problem
) -> None:
    _, model, _, _ = _release_model(tmp_path)
    before = {name: type(module) for name, module in model.named_modules()}
    _write_release_adapter(
        tmp_path / "adapter", ["layers.0.attention.wo", target], b_rows=b_rows
    )
    with pytest.raises(AdapterError, match=problem):
        apply_adapter(model, tmp_path / "adapter")
    assert {name: type(module) for name, module in model.named_modules()} == before


def test_oq_builds_load_from_the_release_directory(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "release"
    released = _write_release(source)
    tokens = mx.random.randint(14, _RELEASE_VOCAB, (4, 32), key=mx.random.key(1))
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **k: tokens)
    with pytest.raises(ValueError, match="oQ4 keeps those experts"):
        oq.quantize_oq_streaming(str(source), str(tmp_path / "oq5"), 5)
    image_ids = mx.array([[1, 3, 10, 4, 20]], dtype=mx.int32)
    pixels = mx.random.normal((1, 3, 28, 28), key=mx.random.key(2))
    for level, enhanced in ((4, False), (3, True)):
        output = tmp_path / f"oq{level}"
        oq.quantize_oq_streaming(
            str(source),
            str(output),
            level,
            enhanced=enhanced,
            preserve_mtp=True,
            imatrix_num_samples=len(tokens),
            imatrix_seq_length=tokens.shape[1],
        )
        model, processor = loading.load(output, load_mtp=True)
        language = model.language_model
        assert language.get_mtp_module() is not None
        assert processor.tokenizer.convert_tokens_to_ids("[IMG]") == 10
        logits = model(image_ids, pixel_values=pixels, image_sizes=[[28, 28]]).logits
        assert mx.all(mx.isfinite(logits)).item()
        experts = language.model.layers[1].mlp.switch_mlp.w1
        if level == 4:
            packed = mx.stack(
                [released[f"layers.3.experts.{e}.w1.weight"] for e in range(4)]
            )
            assert mx.array_equal(experts.weight.view(mx.uint8), packed).item()
        else:
            assert (experts.bits, experts.mode) == (3, "affine")
            report = json.loads((output / "oq_imatrix_report.json").read_text())
            assert report["refine"]["status"] == "done"


def test_converted_release_with_params_uses_runtime_quantization(tmp_path) -> None:
    source = tmp_path / "release"
    _write_release(source)
    params = _release_params()
    params["dsa"].update(fp8_kv_cache=True, fp8_indexer=True)
    params["mtp"]["dsa"].update(fp8_kv_cache=False, fp8_indexer=True)
    (source / "params.json").write_text(json.dumps(params))
    output = tmp_path / "converted"
    convert_checkpoint(source, output)
    config = json.loads((output / "config.json").read_text())
    assert (output / "params.json").exists()
    assert oq.source_config(output) == config
    model, processor = loading.load(output, load_mtp=True)
    assert numerics_revision_for_model(VLMModelAdapter(model)) == (
        "mistral5-ffn-2,mistral5-fp8-indexer-1,mistral5-fp8-kv-1,mistral5-gdp-1"
    )
    experts = model.language_model.model.layers[1].mlp.switch_mlp.w1
    assert (experts.mode, experts.bits, experts.group_size) == ("mxfp4", 4, 32)
    assert model.language_model.get_mtp_module() is not None
    assert processor.tokenizer.convert_tokens_to_ids("[IMG]") == 10
    assert mx.all(mx.isfinite(model(mx.array([[1, 3, 14, 4]])).logits)).item()
    for attn, expected in (
        (model.language_model.model.layers[1].self_attn, 1.125),
        (model.language_model.mtp.layers[0].self_attn, 1.09375),
    ):
        cache = CacheList(KVCache(), KVCache())
        attn.qkv_proj = lambda x: mx.full((1, 1, 128), 1.09375)
        attn.indexer.k_norm = lambda x: mx.full_like(x, 1.09375)
        attn(mx.ones((1, 1, 64)), cache=cache)
        assert cache[0].keys[0, 0, 0, 0].item() == expected
        assert cache[0].values[0, 0, 0, 0].item() == expected
        assert cache[1].keys[0, 0, 0, 0].item() == 1.125


def test_oq3_5_keeps_the_oq3_plan_and_the_release_routed_up(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "release"
    _write_release(source)
    tokens = mx.random.randint(14, _RELEASE_VOCAB, (4, 32), key=mx.random.key(1))
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **k: tokens)
    with pytest.raises(ValueError, match="choose oQ3 or a higher level"):
        oq.quantize_oq_streaming(str(source), str(tmp_path / "oq2.5"), 2.5)
    with pytest.raises(ValueError, match="below oQ3.5"):
        oq.quantize_oq_streaming(
            str(source), str(tmp_path / "oq3.5h"), 3.5, hadamard=True
        )
    plans = {}
    for level in (3, 3.5):
        output = tmp_path / f"oq{level}"
        oq.quantize_oq_streaming(str(source), str(output), level)
        plans[level] = json.loads((output / "config.json").read_text())["quantization"]
    up = plans[3.5].pop("language_model.model.layers.1.mlp.switch_mlp.w1")
    assert up == {"bits": 4, "group_size": 32, "mode": "mxfp4"}
    assert plans[3.5] == plans[3]


def test_gdp_four_tap_silu_matches_fp32_for_batched_history() -> None:
    mx.random.seed(53)
    x = mx.random.normal((2, 131, 16896)).astype(mx.bfloat16)
    weight = mx.random.normal((16896, 4, 1)).astype(mx.bfloat16)
    filtered = mx.conv1d(x.astype(mx.float32), weight.astype(mx.float32), groups=16896)
    expected = nn.silu(filtered).astype(mx.bfloat16)
    assert mx.array_equal(_conv_silu(x, weight), expected).item()


def test_snap_to_fp8_rounds_to_nearest_even_e4m3() -> None:
    row = [1.0625, 1.1875, -0.0, 500.0, 0.0029296875, 0.0107421875] + [0.0] * 26
    expected = [1.0, 1.25, -0.0, 448.0, 0.00390625, 0.01171875] + [0.0] * 26
    weight = mx.array([row, [2 * v for v in row]], dtype=mx.bfloat16)
    want = mx.array([expected, [2 * v for v in expected]], dtype=mx.bfloat16)
    for scale in (mx.array([[1.0], [2.0]]), mx.array([[127], [128]], dtype=mx.uint8)):
        got = mistral5_oq.snap_to_fp8(weight, scale)
        assert mx.array_equal(got.view(mx.uint16), want.view(mx.uint16)).item()


def test_oq_replay_snaps_qscaled_weights_like_eager_sanitize(tmp_path) -> None:
    source = tmp_path / "release"
    released = _write_release(source)
    config = release_config(source)
    sanitize = mistral5_oq.sanitizer(config, text_only=False)
    index = oq._LazyTensorIndex(oq._source_weight_files(source), config=config)
    plan = oq._DiscoveredPlan(oq._discover_sanitize_plan(sanitize, index), index)
    raw = {k: v for k, v in released.items() if ".experts." not in k}
    unsnapped = sanitize({k: v for k, v in raw.items() if "qscale" not in k})
    changed = 0
    for key, value in sanitize(raw).items():
        assert mx.array_equal(plan.pop(key), value).item(), key
        changed += not mx.array_equal(value, unsnapped[key]).item()
    assert changed


def test_gdp_rounds_after_causal_silu() -> None:
    layer = MistralGDPAttention(_tiny_config().text_config)
    layer.conv1d.weight = mx.full(layer.conv1d.weight.shape, 1 / 64, mx.bfloat16)
    layer.wqkv_gate = lambda x: mx.full(
        (*x.shape[:2], layer.conv_dim + layer.output_dim), 0.9375, mx.bfloat16
    )
    captured = []
    layer(mx.ones((1, 9, layer.hidden_size), dtype=mx.bfloat16), gdn_sink=captured)
    q = captured[0][0]
    assert q[0, -1, 0, 0].item() == 0.0301513671875


def test_oq_calibration_skips_lm_head_and_releases_embed_tokens(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "release"
    _write_release(source)
    tokens = mx.random.randint(14, _RELEASE_VOCAB, (2, 16), key=mx.random.key(3))
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **k: tokens)
    popped, embed_sizes = [], []
    pop, forward = oq._DiscoveredPlan.pop, mistral5_oq._forward

    def record_pop(plan, key):
        popped.append(key)
        return pop(plan, key)

    def record_forward(language, *args):
        embed_sizes.append(language.model.embed_tokens.weight.size)
        return forward(language, *args)

    monkeypatch.setattr(oq._DiscoveredPlan, "pop", record_pop)
    monkeypatch.setattr(mistral5_oq, "_forward", record_forward)
    entries, _ = mistral5_oq.collect_checkpoint_imatrix(
        source,
        release_config(source),
        calib_dataset="unused",
        num_samples=len(tokens),
        seq_length=tokens.shape[1],
        progress_callback=None,
        progress_start=0.0,
        progress_end=1.0,
    )
    assert "language_model.model.embed_tokens.weight" in popped
    assert "language_model.lm_head.weight" not in popped
    assert embed_sizes == [0, 0]
    assert entries["language_model.lm_head"].counts[0] == tokens.size


@pytest.mark.parametrize(("block", "resident"), [(200, 1010), (3000, 3010)])
def test_oq_calibration_bytes_count_embedding_or_largest_block(block, resident) -> None:
    sizes = {
        "tok_embeddings.weight": 1000,
        "output.weight": 5000,
        "norm.weight": 10,
        "layers.0.attention.wq.weight": block,
        "layers.2.attention.wq.weight": 100,
    }
    index = SimpleNamespace(
        _index={key: (None, None, 0, size, None, None) for key, size in sizes.items()}
    )
    config = {"text_config": {"hybrid_layer_pattern": "M-*E"}}
    assert mistral5_oq.calibration_bytes(index, config) == resident


def test_mistral5_prompt_uses_native_think_ids(tmp_path) -> None:
    backend = Tokenizer(WordLevel({"<unk>": 0, "a": 1}, unk_token="<unk>"))
    boundaries = ["[/INST]", "[/TOOL_RESULTS]", "[/SYSTEM_PROMPT]"]
    backend.add_special_tokens(["[THINK]", "[/THINK]", *boundaries])
    backend.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load_tokenizer(tmp_path)

    assert prompt_opens_thinking(tokenizer, "[THINK]a") == (True, "<think>")
    assert prompt_opens_thinking(tokenizer, "[THINK]a[/THINK]") == (False, "<think>")
    for boundary in boundaries:
        assert not prompt_opens_thinking(tokenizer, "[THINK]" + boundary)[0]


@pytest.mark.parametrize(
    ("rows", "accepted"), [(4, 0), (4, 1), (4, 3), (16, 9), (256, 0), (256, 200)]
)
def test_wide_mtp_verify_and_gdp_rollback_matches_clean_decode(
    rows: int, accepted: int
) -> None:
    mx.random.seed(123)
    lm = Model(_tiny_config()).language_model
    assert rows <= lm._omlx_mtp_wide_copy_rows
    prefix = mx.array([[3, 7, 11]], dtype=mx.int32)
    draft_block = (mx.arange(rows, dtype=mx.int32)[None] * 7 + 15) % (
        lm.config.vocab_size
    )
    next_tok = mx.array([[42]], dtype=mx.int32)

    spec_cache = lm.make_cache()
    lm(prefix, cache=spec_cache)
    verify_out = lm(draft_block, cache=spec_cache, return_hidden=True)
    lm.rollback_speculative_cache(spec_cache, verify_out.gdn_states, accepted, rows)
    spec_next = lm(next_tok, cache=spec_cache).logits

    ref_cache = lm.make_cache()
    lm(prefix, cache=ref_cache)
    lm(draft_block[:, : accepted + 1], cache=ref_cache)
    ref_next = lm(next_tok, cache=ref_cache).logits

    assert mx.max(mx.abs(spec_next - ref_next)).item() < 1e-4


def test_context_copies_widen_in_steps() -> None:
    source = list(range(1000, 2000))
    batch = SimpleNamespace(
        model=Model(_tiny_config()).language_model,
        tokens=[source + source[:12]],
        max_tokens=[4096],
        _num_tokens=[0],
        samplers=[make_sampler(temp=0.7)],
        fallback_sampler=None,
    )
    state = SimpleNamespace(context_copy=None, batch_rows=1)
    widths = []
    for _ in range(4):
        copied = mtp_bg._context_copy_drafts(batch, state, [])
        state.context_copy.observe(len(copied), len(copied))
        batch.tokens = [batch.tokens[0] + copied]
        widths.append(len(copied))
    assert widths == [7, 15, 63, 255]


@pytest.mark.parametrize("offload", [False, True])
def test_gdp_prefill_conv_state_does_not_hold_the_chunk(tmp_path, offload) -> None:
    model = Model(_tiny_config())
    if offload:
        _save_offload_checkpoint(model, tmp_path)
        apply_moe_expert_offload(model, tmp_path, 0.5)
    lm = model.language_model
    attn = lm.model.layers[0].self_attn
    cache = lm.make_cache()[0]
    x = mx.random.normal((1, 4096, attn.hidden_size), key=mx.random.key(3))
    mx.eval(lm.parameters(), x)
    out = attn(x, cache=cache)
    if offload:
        mx.eval(out)
    else:
        mx.eval(out, cache[0], cache[1])
    del out
    del x
    mx.synchronize()
    state_bytes = cache[0].nbytes
    before = mx.get_active_memory()
    cache[0] = None
    mx.synchronize()
    assert before - mx.get_active_memory() < 2 * state_bytes


@needs_metal
def test_gdp_decode_compile_preserves_verify_mode_and_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lm = Model(_tiny_config(pattern="M-")).language_model
    lm.set_dtype(mx.bfloat16)
    projection = lm.layers[0].self_attn.wqkv_gate
    linear_call = nn.Linear.__call__
    timed = set()

    def project(layer, x):
        y = linear_call(layer, x)
        if layer is projection and _is_armed():
            if x.shape not in timed:
                timed.add(x.shape)
                mx.eval(layer.weight)
            return y + mx.array(0.25, dtype=y.dtype)
        return y

    monkeypatch.setattr(nn.Linear, "__call__", project)
    prefix = mx.array([[3, 7, 11, 13, 17]], dtype=mx.int32)
    draft = mx.array([[15, 21, 29, 37]], dtype=mx.int32)
    next_token = mx.array([[42]], dtype=mx.int32)

    def replay(armed):
        cache = lm.make_cache()
        mx.eval(lm(prefix, cache=cache).logits)
        set_verify_qmm_armed(armed)
        try:
            verify = lm(draft, cache=cache, return_hidden=True, n_confirmed=1)
        finally:
            set_verify_qmm_armed(False)
        result = [verify.logits, verify.hidden_states]
        result.extend(
            value
            for _, value in tree_flatten(verify.gdn_states)
            if isinstance(value, mx.array)
        )
        mx.eval(result)
        lm.rollback_speculative_cache(cache, verify.gdn_states, 1, draft.shape[1])
        result.extend(cache[0].cache)
        result.append(lm(next_token, cache=cache).logits)
        mx.eval(result)
        return result

    lm.train()
    expected = {armed: replay(armed) for armed in (True, False)}
    assert not mx.array_equal(expected[True][0], expected[False][0]).item()

    compile_modes = set()
    compile_graph = mx.compile

    def record_compile(fun, *args, **kwargs):
        compile_modes.add(_is_armed())
        return compile_graph(fun, *args, **kwargs)

    lm.eval()
    timed.clear()
    monkeypatch.setattr(mx, "compile", record_compile)
    for armed in (True, False, True):
        actual, reference = replay(armed), expected[armed]
        assert len(actual) == len(reference)
        for a, b in zip(actual, reference):
            assert a.shape == b.shape and a.dtype == b.dtype
            assert mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()
    assert compile_modes == {True, False}

    projection.update({"weight": mx.zeros_like(projection.weight)})
    lm.train()
    updated = replay(True)
    assert not mx.array_equal(updated[0], expected[True][0]).item()
    lm.eval()
    for a, b in zip(replay(True), updated):
        assert mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()


@pytest.mark.parametrize("packed", [False, True])
def test_sparse_mqa_verify_does_not_copy_the_full_kv_cache(packed: bool) -> None:
    cfg = TextConfig(
        hidden_size=128,
        num_attention_heads=16,
        num_key_value_heads=1,
        head_dim=256,
        intermediate_size=256,
        hybrid_layer_pattern="*",
        index_topk=2048,
    )
    attn = mistral5_sparse_mqa.MistralSparseMQAAttention(cfg, has_indexer=False)
    q = mx.ones((1, 16, 3, 256), dtype=mx.bfloat16)
    keys = mx.zeros((1, 1, 65536, 256), dtype=mx.bfloat16)
    values = mx.ones_like(keys)
    if packed:
        keys = mistral5_sparse_mqa._round_fp8(keys, 128, pack=True)
        values = mistral5_sparse_mqa._round_fp8(values, 128, pack=True)
    idx = mx.broadcast_to(mx.arange(2048), (1, 3, 2048))
    mx.eval(q, keys, values, idx)
    mx.synchronize()
    mx.reset_peak_memory()
    before = mx.get_active_memory()
    out = attn._sparse_mqa(q, keys[:, :, :-1], values[:, :, :-1], idx, None)
    mx.eval(out)
    assert mx.get_peak_memory() - before < keys.nbytes


@needs_nax
def test_offloaded_wide_prefill_matches_split_at_sparse_threshold(tmp_path):
    mx.random.seed(37)
    cfg = _tiny_config(index_topk=64)
    cfg.text_config.num_attention_heads = 16
    cfg.text_config.head_dim = cfg.text_config.v_head_dim = 256
    cfg.text_config.n_routed_experts = 16
    model = Model(cfg)
    model.set_dtype(mx.bfloat16)
    model.eval()
    _save_offload_checkpoint(model, tmp_path)
    assert apply_moe_expert_offload(model, tmp_path, 0.5) == 1
    lm = model.language_model
    ids = mx.random.randint(0, 128, (1, 131))
    cache = lm.make_cache()
    expected = []
    for chunk in (ids[:, :64], ids[:, 64:128], ids[:, 128:]):
        expected.append(lm(chunk, cache=cache).logits)
        mx.eval(expected[-1])

    actual = lm(ids, cache=lm.make_cache(), expert_batch_step=64).logits
    assert mx.allclose(actual, mx.concatenate(expected, axis=1), atol=1e-5).item()


@pytest.mark.skipif(
    not mx.metal.is_available() or mx.default_device() != mx.gpu,
    reason="requires Metal GPU",
)
def test_gdp_single_token_decode_compile_matches_eager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lm = Model(_tiny_config(pattern="M-ME")).language_model
    lm.set_dtype(mx.bfloat16)
    prefix = mx.array([[3, 7, 11, 13, 17]], dtype=mx.int32)
    tokens = [mx.array([[tok]], dtype=mx.int32) for tok in (21, 29, 37)]

    def run(return_hidden: bool):
        cache = lm.make_cache()
        mx.eval(lm(prefix, cache=cache).logits)
        out = []
        for tok in tokens:
            res = lm(tok, cache=cache, return_hidden=return_hidden)
            out.append(res.logits)
            if return_hidden:
                out.append(res.hidden_states)
                out.extend(
                    value
                    for _, value in tree_flatten(res.gdn_states)
                    if isinstance(value, mx.array)
                )
        for layer_cache in cache:
            out.extend(layer_cache.cache)
        mx.eval(out)
        return out

    lm.train()
    expected = {rh: run(rh) for rh in (False, True)}

    compiled = 0
    compile_graph = mx.compile

    def record_compile(fun, *args, **kwargs):
        nonlocal compiled
        compiled += 1
        return compile_graph(fun, *args, **kwargs)

    monkeypatch.setattr(mx, "compile", record_compile)
    lm.eval()
    for rh in (False, True):
        actual, reference = run(rh), expected[rh]
        assert len(actual) == len(reference)
        for a, b in zip(actual, reference):
            assert a.shape == b.shape and a.dtype == b.dtype
            assert mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()
    assert compiled == 2


@needs_metal
def test_staged_moe_layers_match_one_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mx.random.seed(31)
    lm = Model(_tiny_config(pattern="M-MME*E")).language_model
    lm.set_dtype(mx.bfloat16)
    lm.eval()
    mx.eval(lm.parameters())
    prefix = mx.array([[3, 7, 11, 13, 17]], dtype=mx.int32)
    block = mx.array([[21, 29, 37]], dtype=mx.int32)

    def run():
        cache = lm.make_cache()
        out = [lm(prefix, cache=cache).logits]
        verify = lm(block, cache=cache, return_hidden=True)
        out += [verify.logits, verify.hidden_states]
        out += [lm(mx.array([[41]], dtype=mx.int32), cache=cache).logits]
        out += [
            value
            for _, value in tree_flatten([verify.gdn_states, [c.state for c in cache]])
            if isinstance(value, mx.array)
        ]
        mx.eval(out)
        return out

    with patch.object(mx, "async_eval", wraps=mx.async_eval) as handed:
        staged = run()
    moe_layers = sum(layer.spec.is_moe for layer in lm.model.layers)
    assert moe_layers == 2 and handed.call_count == 4 * moe_layers * 3

    monkeypatch.setattr(mx, "async_eval", lambda *_, **__: None)
    whole = run()
    assert len(staged) == len(whole)
    for a, b in zip(staged, whole):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()


@needs_metal
def test_kv_affine8_rows_decode_within_one_code_step() -> None:
    mx.random.seed(5)
    x = (mx.random.normal((1, 1, 37, 128)) * 3).astype(mx.bfloat16)
    x[0, 0, 3, :64] = 0.25
    rows = kv_affine8.pack(x)
    assert rows.dtype == mx.uint8
    assert rows.shape == (1, 1, 37, kv_affine8.row_width(128)) == (1, 1, 37, 136)

    back = kv_affine8.unpack(rows, mx.float32).reshape(37, 2, 64)
    groups = x.astype(mx.float32).reshape(37, 2, 64)
    step = (mx.max(groups, axis=-1) - mx.min(groups, axis=-1)) / 255
    assert mx.all(mx.abs(back - groups) <= step[..., None]).item()
    assert mx.all(back[3, 0] == 0.25).item()

    full = kv_affine8.unpack(rows, mx.bfloat16)
    for batch in (1, 2):
        idx = mx.random.randint(0, 37, (batch, 5, 9)).astype(mx.int32)
        table = mx.repeat(rows[0], batch, axis=0)
        picked = kv_affine8.gather(table, idx, mx.bfloat16)
        assert mx.array_equal(picked, mx.take(full[0, 0], idx, axis=0)).item()


@needs_metal
@pytest.mark.parametrize(
    ("head_dim", "q_len", "kv_len", "topk"),
    [(64, 1, 40, 16), (64, 20, 40, 16), (256, 64, 96, 64)],
)
def test_sparse_mqa_reads_8bit_rows_like_their_unpacked_values(
    head_dim: int, q_len: int, kv_len: int, topk: int
) -> None:
    mx.random.seed(41)
    cfg = TextConfig(
        hidden_size=128,
        num_attention_heads=16,
        num_key_value_heads=1,
        head_dim=head_dim,
        intermediate_size=256,
        hybrid_layer_pattern="*",
        index_topk=topk,
    )
    attn = mistral5_sparse_mqa.MistralSparseMQAAttention(cfg, has_indexer=False)
    attn.kv_affine8 = True

    for batch in (1, 2):
        q = mx.random.normal((batch, 16, q_len, head_dim)).astype(mx.bfloat16)
        k, v = (
            kv_affine8.pack(
                mx.random.normal((batch, 1, kv_len, head_dim)).astype(mx.bfloat16)
            )
            for _ in range(2)
        )
        q_pos = mx.arange(kv_len - q_len, kv_len, dtype=mx.int32)[None, :, None]
        scores = mx.random.normal((batch, q_len, kv_len))
        scores = mx.where(mx.arange(kv_len)[None, None, :] <= q_pos, scores, -1e9)
        idx = mx.argpartition(-scores, kth=topk - 1, axis=-1)[..., :topk].astype(
            mx.int32
        )

        got = attn._sparse_mqa(q, k, v, idx, None)
        want = attn._sparse_mqa(
            q,
            kv_affine8.unpack(k, mx.bfloat16),
            kv_affine8.unpack(v, mx.bfloat16),
            idx,
            None,
        )
        assert mx.array_equal(got, want).item()


@needs_metal
@pytest.mark.parametrize("native_fp8", [False, True])
def test_affine8_cache_packs_trunk_kv_and_stays_close_to_exact(native_fp8) -> None:
    models = []
    for affine8 in (False, True):
        mx.random.seed(123)
        model = Model(
            _tiny_config(
                index_topk=4,
                head_dim=64,
                pattern="*" if native_fp8 else "*E*E",
                packed=native_fp8,
            )
        )
        model.language_model.attach_mtp()
        model.language_model.configure_kv_affine8(affine8)
        mx.eval(model.parameters())
        models.append(model)
    exact, packed = models
    tokens = mx.array(
        [[1, 5, 12, 33, 7, 19, 42, 3, 9, 77, 21, 60, 13, 14, 15, 90]], dtype=mx.int32
    )
    lm = packed.language_model
    cache = lm.make_cache()
    got = lm(tokens, cache=cache).logits
    want = exact.language_model(tokens, cache=exact.language_model.make_cache()).logits

    sparse = [c for c in cache if hasattr(c, "caches")]
    assert len(sparse) == (1 if native_fp8 else 2)
    for layer in sparse:
        kv, index_keys = layer.caches
        assert kv.keys.dtype == kv.values.dtype == mx.uint8
        assert (
            kv.keys.shape[-1]
            == kv.values.shape[-1]
            == kv_affine8.row_width(256 if native_fp8 else 64)
        )
        assert index_keys.keys.dtype == (mx.uint8 if native_fp8 else mx.float32)
    assert not lm.mtp.layers[0].self_attn.kv_affine8
    assert mx.max(mx.abs(got - want)).item() < 0.03

    revision = "mistral5-ffn-2" + (
        ",mistral5-fp8-indexer-1,mistral5-fp8-kv-1,mistral5-packed-mqa-1"
        if native_fp8
        else ""
    )
    assert numerics_revision_for_model(exact) == revision
    assert numerics_revision_for_model(packed) == "kv-affine8-1," + revision


@pytest.mark.parametrize(
    ("head_dim", "q_len", "kv_len", "topk"), [(64, 20, 40, 16), (256, 64, 96, 64)]
)
def test_sparse_mqa_gathered_matches_dense_masked_sdpa(
    head_dim: int, q_len: int, kv_len: int, topk: int
) -> None:
    mx.random.seed(37)
    cfg = TextConfig(
        hidden_size=128,
        num_attention_heads=16,
        num_key_value_heads=1,
        head_dim=head_dim,
        intermediate_size=256,
        hybrid_layer_pattern="*",
        index_topk=topk,
    )
    attn = mistral5_sparse_mqa.MistralSparseMQAAttention(cfg, has_indexer=False)

    for batch in (1, 2):
        q = mx.random.normal((batch, 16, q_len, head_dim)).astype(mx.bfloat16)
        k = mx.random.normal((batch, 1, kv_len, head_dim)).astype(mx.bfloat16)
        v = mx.random.normal((batch, 1, kv_len, head_dim)).astype(mx.bfloat16)
        q_pos = mx.arange(kv_len - q_len, kv_len, dtype=mx.int32)[None, :, None]
        rand_scores = mx.random.normal((batch, q_len, kv_len))
        rand_scores = mx.where(
            mx.arange(kv_len)[None, None, :] <= q_pos, rand_scores, -1e9
        )
        idx = mx.argpartition(-rand_scores, kth=topk - 1, axis=-1)[..., :topk].astype(
            mx.int32
        )
        valid = idx <= q_pos

        got = attn._sparse_mqa(q, k, v, idx, None)
        sel_mask = mx.zeros((batch, q_len, kv_len), dtype=mx.bool_)
        b_i = mx.arange(batch, dtype=mx.int32)[:, None, None]
        l_i = mx.arange(q_len, dtype=mx.int32)[None, :, None]
        sel_mask = sel_mask.at[b_i, l_i, idx].add(valid)
        ref = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=attn.scale, mask=sel_mask[:, None, :, :]
        )
        diff = mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()
        assert diff < 2e-2

        bias = mx.broadcast_to(
            -0.2 * mx.arange(kv_len, dtype=mx.float32), (batch, 1, q_len, kv_len)
        )
        biased = attn._sparse_mqa(q, k, v, idx, bias)
        expected = mx.fast.scaled_dot_product_attention(
            q.astype(mx.float32),
            k.astype(mx.float32),
            v.astype(mx.float32),
            scale=attn.scale,
            mask=mx.where(sel_mask[:, None], bias, -mx.inf),
        )
        assert (
            mx.max(
                mx.abs(biased.astype(mx.float32) - expected.astype(mx.float32))
            ).item()
            < 2e-2
        )


@pytest.mark.parametrize(
    ("kwargs", "effort"),
    [
        ({"enable_thinking": False}, "low"),
        ({"reasoning_effort": "none"}, "low"),
        ({"reasoning_effort": "minimal"}, "low"),
        ({"enable_thinking": False, "reasoning_effort": "off"}, "low"),
        ({"reasoning_effort": "medium"}, "high"),
        ({"reasoning_effort": "xhigh"}, "max"),
    ],
)
def test_reasoning_effort_renders_a_trained_level(kwargs, effort) -> None:
    _apply_template_thinking_mode("mistral_large5", kwargs)
    prompt = _TemplateTok().apply_chat_template(
        [{"role": "user", "content": "hi"}], **kwargs
    )
    assert (
        prompt
        == f'<s>[MODEL_SETTINGS]{{"reasoning_effort": "{effort}"}}[/MODEL_SETTINGS][INST]hi[/INST]'
    )


def test_chat_template_keeps_mid_system_and_history_prefix() -> None:
    tok = _TemplateTok()
    assert chat_template_preserves_mid_system(
        tok, preceding_role="user", placement="tail"
    )
    assert chat_template_preserves_mid_system(
        tok, preceding_role="tool", placement="tail"
    )

    t1 = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
    ]
    t2 = t1 + [
        {
            "role": "assistant",
            "reasoning_content": "plan",
            "content": "",
            "tool_calls": [
                {"function": {"name": "Read", "arguments": {"path": "a.py"}}}
            ],
        },
        {"role": "tool", "content": "ok"},
        {"role": "system", "content": "reminder"},
        {"role": "user", "content": "next"},
    ]
    assert tok.apply_chat_template(t2).startswith(tok.apply_chat_template(t1))


def test_preserve_thinking_false_drops_history_and_stays_append_only() -> None:
    tok = _TemplateTok()
    t1 = [{"role": "user", "content": "hi"}]
    t2 = t1 + [
        {
            "role": "assistant",
            "reasoning_content": "plan",
            "content": [
                {"type": "thinking", "thinking": "more"},
                {"type": "text", "text": "answer"},
            ],
        },
        {"role": "tool", "content": "ok"},
    ]
    t3 = t2 + [{"role": "user", "content": "automated notice"}]
    kept = tok.apply_chat_template(t2)
    assert "[THINK]plan[/THINK][THINK]more[/THINK]answer" in kept
    assert tok.apply_chat_template(t2, preserve_thinking=True) == kept

    p1, p2, p3 = (
        tok.apply_chat_template(t, preserve_thinking=False) for t in (t1, t2, t3)
    )
    assert p2 == p1 + "answer</s>[TOOL_RESULTS]ok[/TOOL_RESULTS]"
    assert p3 == p2 + "[INST]automated notice[/INST]"


def test_load_tokenizer_replaces_the_first_shipped_template_in_memory(tmp_path) -> None:
    Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>")).save(
        str(tmp_path / "tokenizer.json")
    )
    first = "".join(
        line
        for line in CHAT_TEMPLATE.splitlines(keepends=True)
        if "set keep_thinking" not in line
    ).replace("keep_thinking and ", "")
    path = tmp_path / "chat_template.jinja"
    path.write_text(first, encoding="utf-8")
    tokenizer = load_tokenizer(tmp_path)
    assert tokenizer.chat_template == CHAT_TEMPLATE
    assert path.read_text(encoding="utf-8") == first

    prompt = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "reasoning_content": "old", "content": "answer"},
            {"role": "user", "content": "next"},
            {"role": "assistant", "reasoning_content": "now", "content": "partial"},
        ],
        tokenize=False,
        continue_final_message=True,
        preserve_thinking=False,
    )
    assert prompt.endswith(
        "[INST]hi[/INST]answer[INST]next[/INST][THINK]now[/THINK]partial"
    )

    path.write_text(first + "custom", encoding="utf-8")
    assert load_tokenizer(tmp_path).chat_template == first + "custom"


@pytest.mark.asyncio
async def test_effort_switch_preserves_completed_turns_and_tool_results(monkeypatch):
    tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"<unk>": 0}, unk_token="<unk>")),
        bos_token="<s>",
        eos_token="</s>",
        chat_template=CHAT_TEMPLATE,
    )
    engine = VLMBatchedEngine("mistral_large5")
    engine._loaded = True
    engine._processor = SimpleNamespace(tokenizer=tok)
    engine._tokenizer = tok
    engine._vlm_model = SimpleNamespace(config=_tiny_config(with_vision=False))
    engine._engine = SimpleNamespace(_mlx_executor=None)
    engine._effort_history = MistralEffortHistory(tok.chat_template, None)

    async def generate(**kwargs):
        return GenerationOutput(text="ok", finish_reason="stop")

    async def stream(**kwargs):
        yield GenerationOutput(text="ok", finished=False, finish_reason=None)
        yield GenerationOutput(text="ok", finished=True, finish_reason="stop")

    monkeypatch.setattr(engine, "generate", generate)
    monkeypatch.setattr(engine, "stream_generate", stream)
    first = [{"role": "user", "content": "literal [MODEL_SETTINGS]"}]
    follow = first + [
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "next"},
    ]
    low = {"reasoning_effort": "low"}
    high = '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
    initial = engine.prepare_chat_prompt(first)
    assert engine.prepare_chat_prompt(
        follow, chat_template_kwargs=low
    ).prompt == tok.apply_chat_template(follow, tokenize=False, **low)
    await engine.chat(first, _prepared_prompt=initial)
    assert (
        engine.prepare_chat_prompt(
            follow, chat_template_kwargs={"reasoning_effort": "xhigh"}
        ).prompt
        == initial.prompt
        + 'ok</s>[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]next[/INST]'
    )
    switched = engine.prepare_chat_prompt(follow, chat_template_kwargs=low)
    assert (
        switched.prompt
        == initial.prompt
        + 'ok</s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]next[/INST]'
    )
    stream_call = engine.stream_chat(
        follow, _prepared_prompt=switched, chat_template_kwargs=low
    )
    await anext(stream_call)
    tool = follow + [
        {"role": "assistant", "content": "ok"},
        {"role": "tool", "content": "result"},
    ]
    assert engine.prepare_chat_prompt(tool).prompt == tok.apply_chat_template(
        tool, tokenize=False
    )
    await anext(stream_call)
    await stream_call.aclose()
    assert (
        engine.prepare_chat_prompt(tool, chat_template_kwargs=low).prompt
        == switched.prompt + "ok</s>[TOOL_RESULTS]result[/TOOL_RESULTS]"
    )
    assert (
        engine.prepare_chat_prompt(tool).prompt
        == switched.prompt + "ok</s>" + high + "[TOOL_RESULTS]result[/TOOL_RESULTS]"
    )
    branch = first + [{"role": "assistant", "content": "other"}, follow[-1]]
    assert engine.prepare_chat_prompt(branch).prompt == tok.apply_chat_template(
        branch, tokenize=False
    )
    await engine.chat(
        first,
        _prepared_prompt=engine.prepare_chat_prompt(first, chat_template_kwargs=low),
        chat_template_kwargs=low,
    )
    assert engine.prepare_chat_prompt(
        branch, chat_template_kwargs=low
    ).prompt == tok.apply_chat_template(branch, tokenize=False, **low)


class _SpaceTok:
    eos_token_id = 2
    eos_token_ids = {2}

    def encode(self, text: str, **kw):
        del kw
        return [int(x) for x in text.split()]

    def decode(self, ids, **kw):
        del kw
        return " ".join(str(i) for i in ids)


def _run_rounds(model: Model, cache_dir: str, rounds: list[list[int]], *, keep: bool):
    sched = Scheduler(
        VLMModelAdapter(model),
        _SpaceTok(),
        SchedulerConfig(
            paged_cache_block_size=256,
            max_num_seqs=2,
            paged_ssd_cache_dir=cache_dir,
            hot_cache_only=True,
            hot_cache_max_size=256 * 1024 * 1024,
            completion_batch_size=2,
            prefill_step_size=512,
        ),
    )
    rebuilds = []
    rebuild = sched.block_aware_cache.reconstruct_cache
    sched.block_aware_cache.reconstruct_cache = lambda table, **kw: (
        rebuilds.append(table.num_tokens) or rebuild(table, **kw)
    )
    prompts = [
        [10 + (i % 100) for i in range(700)],
        [90 - (i % 70) for i in range(650)],
    ]
    reply_tokens = [4, 9]
    turns = []
    try:
        for n, group in enumerate(rounds):
            if not keep:
                sched._kept_turn_cache = None
            requests = [
                Request(
                    request_id=f"round-{n}-conversation-{c}",
                    prompt=" ".join(str(t) for t in prompts[c]),
                    prompt_token_ids=list(prompts[c]),
                    sampling_params=SamplingParams(
                        max_tokens=reply_tokens[c], temperature=0.0
                    ),
                )
                for c in group
            ]
            for request in requests:
                sched.add_request(request)
            while (
                any(not request.is_finished() for request in requests)
                or sched._pending_async_removes
            ):
                sched.step()
            for c, request in zip(group, requests):
                turns.append((c, request.cached_tokens, list(request.output_token_ids)))
                prompts[c] += list(request.output_token_ids) + [50 + n, 51, 52, 53]
    finally:
        sched.shutdown()
    return turns, rebuilds


@pytest.mark.parametrize(
    ("rounds", "kept_turns"),
    [
        ([[0], [0], [0]], 2),
        ([[0], [0], [1], [0]], 1),
        ([[0, 1], [0, 1], [1], [1, 0], [0, 1], [1, 0]], None),
    ],
)
def test_scheduler_hands_a_finished_turn_its_cache_on_the_next_turn(
    tmp_path, rounds, kept_turns
) -> None:
    mx.random.seed(7)
    model = Model(_tiny_config(with_vision=False, index_topk=8))
    model.language_model.attach_mtp()
    model.language_model.configure_mtp(True)
    mx.eval(model.parameters())

    from_blocks, block_rebuilds = _run_rounds(
        model, str(tmp_path / "blocks"), rounds, keep=False
    )
    kept, kept_rebuilds = _run_rounds(model, str(tmp_path / "kept"), rounds, keep=True)

    assert sum(cached > 0 for _, cached, _ in from_blocks) == len(block_rebuilds)
    assert kept == from_blocks
    saved = len(block_rebuilds) - len(kept_rebuilds)
    assert saved == kept_turns if kept_turns is not None else saved > 0


def test_vlm_prompt_formatting_preserves_text_prefix_for_image_turns() -> None:
    tok = _TemplateTok()
    eng = VLMBatchedEngine.__new__(VLMBatchedEngine)
    eng._tokenizer = tok
    eng._processor = SimpleNamespace(tokenizer=tok)
    eng._vlm_model = SimpleNamespace(config=_tiny_config(with_vision=True))
    eng._model_type = "mistral_large5"
    eng._enable_thinking = None

    tools = [{"type": "function", "function": {"name": "Read", "parameters": {}}}]
    t1 = [
        {"role": "system", "content": "You are Claude Code."},
        {"role": "user", "content": "Read diagram.png"},
        {
            "role": "assistant",
            "reasoning_content": "reading file",
            "content": "",
            "tool_calls": [
                {"function": {"name": "Read", "arguments": {"path": "a.png"}}}
            ],
        },
        {"role": "tool", "content": "Image loaded"},
    ]
    t2 = t1 + [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,xxx"},
                },
                {"type": "text", "text": "What is in this diagram?"},
            ],
        }
    ]

    p_text = eng._apply_chat_template(t1, tools=tools, add_generation_prompt=True)
    p_vlm, img_ranges, fmt_msgs, tpl_target = eng._render_vlm_prompt(
        t2,
        model_type="mistral_large5",
        num_images=1,
        num_audios=0,
        num_videos=0,
        chat_template_kwargs=None,
        tools=tools,
        is_partial=False,
    )
    assert tpl_target is tok
    assert img_ranges == [(4, 1)]
    assert p_vlm.startswith(p_text)
    assert "[IMG]What is in this diagram?" in p_vlm
    p_prefix = tpl_target.apply_chat_template(
        fmt_msgs[: img_ranges[0][0]],
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
    )
    assert p_prefix == p_text


def test_mxfp4_context_copy_verify_matches_one_token_experts() -> None:
    mx.random.seed(23)
    switch = SwitchClampedReLU2MLP(256, 512, 12, clamp_scale=16.0)
    switch.set_dtype(mx.bfloat16)
    nn.quantize(switch, group_size=32, bits=4, mode="mxfp4")
    switch.eval()
    x = mx.random.normal((1, 8, 256)).astype(mx.bfloat16)
    indices = ((mx.arange(80).reshape(1, 8, 10) * 7 + 9) % 12).astype(mx.uint32)
    scores = mx.random.uniform(shape=indices.shape)
    expected = mx.concatenate(
        [
            switch(x[:, i : i + 1], indices[:, i : i + 1], scores[:, i : i + 1], True)
            for i in range(8)
        ],
        axis=1,
    )
    set_verify_qmm_armed(True, row_exact=True)
    try:
        actual = switch(x, indices, scores, weighted_sum=True)
    finally:
        set_verify_qmm_armed(False)
    assert mx.array_equal(actual, expected).item()


def test_mxfp8_shared_expert_verify_matches_one_token_projections(monkeypatch) -> None:
    mx.random.seed(15)
    layer = ClampedReLU2FeedForward(3072, 4096, 16.0)
    layer.set_dtype(mx.bfloat16)
    nn.quantize(layer, group_size=32, bits=8, mode="mxfp8")
    x = mx.random.normal((1, 16, 3072)).astype(mx.bfloat16)
    expected = mx.concatenate([layer(row) for row in mx.split(x, 16, axis=1)], axis=1)
    mx.eval(expected)

    def unexpected_call(self, x):
        pytest.fail("MXFP8 verification fell back to separate projections")

    monkeypatch.setattr(nn.QuantizedLinear, "__call__", unexpected_call)
    set_verify_qmm_armed(True, row_exact=True)
    try:
        for rows in (3, 8, 16):
            assert mx.array_equal(layer(x[:, :rows]), expected[:, :rows]).item()
    finally:
        set_verify_qmm_armed(False)


def test_native_shared_expert_verify_matches_one_token_projections() -> None:
    mx.random.seed(99)
    layer = ClampedReLU2FeedForward(3072, 4096, 16.0)
    layer.set_dtype(mx.bfloat16)
    x = mx.random.normal((1, 4, 3072)).astype(mx.bfloat16)
    expected = mx.concatenate([layer(t) for t in mx.split(x, 4, axis=1)], axis=1)
    set_verify_qmm_armed(True, row_exact=True)
    try:
        actual = layer(x)
    finally:
        set_verify_qmm_armed(False)
    assert mx.array_equal(actual, expected).item()


def test_dflash_prefill_and_verify_capture_post_block_readouts() -> None:
    mx.random.seed(71)
    lm = Model(_tiny_config()).language_model
    ids = mx.array([[1, 4, 7]])
    layer_ids = [0, 2]
    prefill = lm(
        ids, cache=lm.make_cache(), capture_layer_ids=layer_ids, skip_logits=True
    )
    _, hidden, snapshots, captures = mtp_batch_generator._call_backbone_captured(
        lm, ids, lm.make_cache(), n_confirmed=1, capture_layer_ids=layer_ids
    )
    assert len(captures) == len(prefill.hidden_states) == 2
    assert len(snapshots) == 2
    streams = mx.broadcast_to(lm.model.embed_tokens(ids)[:, :, None], (1, 3, 3, 64))
    for i, layer in enumerate(lm.layers):
        streams, _ = layer(
            streams, mask=None if layer.is_linear_attention else "causal"
        )
        if i in layer_ids:
            expected = lm.model.wide_residual_readout.read(streams)
            j = layer_ids.index(i)
            assert mx.allclose(prefill.hidden_states[j], expected, atol=1e-5).item()
            assert mx.allclose(captures[j], expected, atol=1e-5).item()
    assert mx.allclose(hidden, lm.model.norm(expected), atol=1e-5).item()


@pytest.mark.parametrize("packed", [False, True])
def test_mtp_verify_matches_serial_across_sparse_cutoff(packed: bool) -> None:
    mx.random.seed(37)
    cfg = _tiny_config(index_topk=8, packed=packed)
    cfg.text_config.linear_key_head_dim = 128
    cfg.text_config.linear_value_head_dim = 64
    lm = Model(cfg).language_model
    lm.set_dtype(mx.bfloat16)
    lm.eval()
    serial, spec = lm.make_cache(), lm.make_cache()
    prefix = mx.array([[1, 3, 5, 7, 9, 11]])
    for cache in (serial, spec):
        mx.eval(lm(prefix, cache=cache).logits)
    block = mx.array([[13, 15, 17, 19]])
    expected = mx.concatenate(
        [lm(token, cache=serial).logits for token in mx.split(block, 4, axis=1)], axis=1
    )
    logits, _, snapshots = mtp_batch_generator._call_backbone(
        lm, block, spec, n_confirmed=1
    )
    assert mx.array_equal(logits, expected).item()
    lm.rollback_speculative_cache(spec, snapshots, 1, 4)
    assert mx.array_equal(lm(block[:, 2:3], cache=spec).logits, expected[:, 2:3]).item()


def test_wide_copy_replay_preserves_serial_gdp_state() -> None:
    mx.random.seed(37)
    cfg = _tiny_config(pattern="M-")
    cfg.text_config.linear_key_head_dim = 128
    cfg.text_config.linear_value_head_dim = 64
    lm = Model(cfg).language_model
    lm.set_dtype(mx.bfloat16)
    lm.eval()
    serial, spec = lm.make_cache(), lm.make_cache()
    block = mx.arange(16)[None]
    for token in mx.split(block[:, :3], 3, axis=1):
        lm(token, cache=serial)
    _, _, states = mtp_batch_generator._call_backbone(lm, block, spec, n_confirmed=1)
    lm.rollback_speculative_cache(spec, states, 2, 16)
    assert mx.array_equal(spec[0][1], serial[0][1]).item()


def test_snapshot_rollback_all_accept_lengths_matches_serial() -> None:
    """Force rejection at every accept length (0, 1, 2) for depth=3 (block_size=4)
    and verify conv_state, GDP state, cache offsets, and subsequent decode logits
    match serial decoding."""
    from omlx.patches.mistral_large5.language import LanguageModel

    mx.random.seed(7)
    cfg = _tiny_config(with_vision=False).text_config
    lm = LanguageModel(cfg)
    mx.eval(lm.parameters())

    prompt = mx.array([[1, 4, 7, 11, 15]], dtype=mx.int32)
    block = [21, 22, 23, 24]  # block_size = 4 (depth = 3)
    follow = [31, 32]

    for accepted in (0, 1, 2):
        # 1. Speculative verify + snapshot rollback + 2 follow-up decode steps
        spec_cache = lm.make_cache()
        _ = lm(prompt, cache=spec_cache)
        mx.eval(spec_cache)

        v_out = lm(
            mx.array([block], dtype=mx.int32), cache=spec_cache, return_hidden=True
        )
        mx.eval(v_out.logits, spec_cache)
        assert v_out.gdn_states is not None and len(v_out.gdn_states) > 0
        assert all(entry[0] == "snapshot" for entry in v_out.gdn_states)

        lm.rollback_speculative_cache(
            spec_cache, v_out.gdn_states, accepted, block_size=len(block)
        )
        mx.eval(spec_cache)

        spec_logits = []
        for tok in follow:
            o = lm(mx.array([[tok]], dtype=mx.int32), cache=spec_cache)
            mx.eval(o.logits)
            spec_logits.append(o.logits)

        # 2. Pure serial decoding over the exact confirmed prefix + follow-up tokens
        ser_cache = lm.make_cache()
        _ = lm(prompt, cache=ser_cache)
        for tok in block[: accepted + 1]:
            _ = lm(mx.array([[tok]], dtype=mx.int32), cache=ser_cache)
        ser_logits = []
        for tok in follow:
            o = lm(mx.array([[tok]], dtype=mx.int32), cache=ser_cache)
            mx.eval(o.logits)
            ser_logits.append(o.logits)

        mx.eval(spec_cache, ser_cache)

        # Verify cache states (conv_state, GDP recurrent state, and offsets) match
        from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

        gdp_checked = 0
        kv_checked = 0
        for sc, rc in zip(spec_cache, ser_cache):
            if isinstance(sc, ArraysCache):
                gdp_checked += 1
                conv_diff = mx.max(
                    mx.abs(sc[0].astype(mx.float32) - rc[0].astype(mx.float32))
                ).item()
                gdp_diff = mx.max(
                    mx.abs(sc[1].astype(mx.float32) - rc[1].astype(mx.float32))
                ).item()
                assert conv_diff < 1e-4, f"accepted={accepted} conv_diff={conv_diff}"
                assert gdp_diff < 1e-4, f"accepted={accepted} gdp_diff={gdp_diff}"
            elif isinstance(sc, KVCache):
                kv_checked += 1
                assert sc.offset == rc.offset
            elif isinstance(sc, CacheList):
                for s_sub, r_sub in zip(sc.caches, rc.caches):
                    kv_checked += 1
                    assert s_sub.offset == r_sub.offset
        assert gdp_checked > 0 and kv_checked > 0

        # Verify follow-up decode logits match serial decode
        for step_idx, (sl, rl) in enumerate(zip(spec_logits, ser_logits)):
            diff = mx.max(mx.abs(sl.astype(mx.float32) - rl.astype(mx.float32))).item()
            assert diff < 1e-3, f"accepted={accepted} step={step_idx} logit_diff={diff}"


@needs_metal
def test_mtp_draft_head_projects_through_q4_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    linear = nn.Linear(3072, 4096, bias=False)
    linear.set_dtype(mx.bfloat16)
    q4 = nn.QuantizedLinear.from_linear(linear, group_size=64, bits=4)
    for rows in (1, 2):
        x = mx.random.normal((1, rows, 3072), key=mx.random.key(51 + rows))
        got = affine_q4_decode_head(x, q4.weight, q4.scales, q4.biases)
        assert mx.allclose(got, q4(x), rtol=1e-5, atol=2e-5).item()

    lm = Model(_tiny_config()).language_model
    weight = mx.random.normal((65536, 3072), key=mx.random.key(52)) * 0.02
    head = nn.QuantizedLinear(64, 64, bias=False, group_size=64, bits=8)
    head.weight, scales, biases = mx.quantize(weight.astype(mx.bfloat16), 64, 8)
    head.scales, head.biases = scales.astype(mx.bfloat16), biases.astype(mx.bfloat16)
    lm.lm_head = head
    lm.eval()

    q4_rows = []
    project = mistral5_language.affine_q4_decode_head

    def record_q4(x, weight, scales, biases):
        q4_rows.append(x.shape[1])
        return project(x, weight, scales, biases)

    monkeypatch.setattr(mistral5_language, "affine_q4_decode_head", record_q4)
    h = mx.random.normal((2, 1, 3072), key=mx.random.key(53)).astype(mx.bfloat16)
    draft = lm._project_mtp_draft_logits(h)
    assert q4_rows == [2]
    assert draft.shape == (2, 1, 65536)


@needs_metal
def test_draft_scan_scores_rows_from_their_one_bit_copy() -> None:
    width, vocab = 1024, 8192
    weight = mx.random.normal((vocab, width), key=mx.random.key(61)) * 0.02
    w = np.array(weight).reshape(vocab, -1, DRAFT_SCAN_GROUP)
    high = w > w.mean(axis=-1, keepdims=True)
    upper = w.mean(axis=-1, where=high, keepdims=True)
    lower = w.mean(axis=-1, where=~high, keepdims=True)
    copy = np.where(high, upper, lower).reshape(vocab, width)

    x = mx.random.normal((1, 6, width), key=mx.random.key(62))
    x = x * mx.exp(mx.random.normal((1, 1, width), key=mx.random.key(67)))
    want = np.array(x)[0].astype(np.float64) @ copy.T
    bits, meta = draft_scan_rows(weight)
    got = draft_scan(x, bits, meta)
    assert got.shape == (6, vocab)
    assert np.abs(np.array(got) - want).max() < 0.1 * want.std()
    for rows in (1, 2, 3, 4):
        part = draft_scan(x[:, :rows], bits, meta)
        assert mx.array_equal(part, got[:rows]).item()


@needs_metal
@pytest.mark.parametrize(
    ("width", "rows"), [(1024, 1), (5632, 1), (5632, 4), (1024, 8)]
)
def test_draft_candidate_head_rescores_each_rows_best(width: int, rows: int) -> None:
    vocab = 16384
    weight = mx.random.normal((vocab, width), key=mx.random.key(63)) * 0.02
    x = mx.random.normal((1, rows, width), key=mx.random.key(64))
    planted = mx.array([5, 4097, 9000, 16383])
    for m in range(rows):
        unit = x[0, m] / mx.linalg.norm(x[0, m])
        at = (planted + 37 * m) % vocab
        weight[at] = weight[at] + unit * mx.array([[0.9], [0.6], [0.5], [0.4]])
    q8 = mx.quantize(weight.astype(mx.bfloat16), group_size=64, bits=8)
    q8 = (q8[0], q8[1].astype(mx.bfloat16), q8[2].astype(mx.bfloat16))
    bits, meta = draft_scan_rows(weight)

    got = draft_candidate_head(x, *q8, bits, meta)
    assert got.shape == (1, rows, vocab)
    blocks = vocab // DRAFT_SCAN_BLOCK
    for m in range(rows):
        row = got[0, m]
        whole = affine_decode_head(x[:, m : m + 1], *q8).reshape(-1)
        kept = mx.isfinite(row)
        assert blocks // 4 <= kept.sum().item() < vocab // 8
        assert mx.array_equal(row, mx.where(kept, whole, -mx.inf)).item()
        at = (planted + 37 * m) % vocab
        assert kept[at].all().item()
        assert mx.argmax(row).item() == mx.argmax(whole).item() == at[0].item()


@needs_metal
def test_mtp_draft_logits_use_candidates_only_when_asked() -> None:
    width = 1024
    lm = Model(_tiny_config()).language_model
    weight = mx.random.normal((65536, width), key=mx.random.key(65)) * 0.02
    head = nn.QuantizedLinear(64, 64, bias=False, group_size=64, bits=8)
    head.weight, scales, biases = mx.quantize(weight.astype(mx.bfloat16), 64, 8)
    head.scales, head.biases = scales.astype(mx.bfloat16), biases.astype(mx.bfloat16)
    lm.lm_head = head
    lm.eval()

    h = mx.random.normal((2, 1, width), key=mx.random.key(66)).astype(mx.bfloat16)
    asked = lm._project_mtp_draft_logits(h, candidates=True)
    assert asked.shape == (2, 1, 65536)
    for m in range(2):
        row = asked[m, 0]
        whole = affine_decode_head(
            h[m : m + 1].astype(mx.float32), head.weight, head.scales, head.biases
        ).reshape(-1)
        kept = mx.isfinite(row)
        assert 128 <= kept.sum().item() < 65536 // 8
        assert mx.array_equal(row, mx.where(kept, whole, -mx.inf)).item()
        assert mx.argmax(row).item() == mx.argmax(whole).item()
    assert mx.isfinite(lm._project_mtp_draft_logits(h)).all().item()

    lm.lm_head = nn.Linear(width, 1024, bias=False)
    assert mx.isfinite(lm._project_mtp_draft_logits(h, candidates=True)).all().item()


@pytest.mark.parametrize("packed", [False, True])
def test_batched_rollback_ragged_accepted_matches_serial(packed: bool) -> None:
    mx.random.seed(11)
    lm = Model(_tiny_config(pattern="M-M*E*", packed=packed)).language_model
    mx.eval(lm.parameters())
    prompts = [
        [1, 4, 7, 11, 15, 19],
        [2, 5, 8, 12, 16, 20, 24, 28, 32, 36],
        [3, 6, 9, 13],
    ]
    blocks = [[41, 42, 43, 44], [51, 52, 53, 54], [61, 62, 63, 64]]
    accepted = [0, 2, 1]
    follow = [[71, 72], [81, 82], [91, 92]]

    row_caches = []
    for prompt in prompts:
        cache = lm.make_cache()
        mx.eval(lm(mx.array([prompt]), cache=cache).logits)
        row_caches.append(cache)
    cache = mtp_bg._merge_row_caches(row_caches)
    verify = lm(mx.array(blocks), cache=cache, return_hidden=True)
    mx.eval(verify.logits, cache)
    assert lm.rollback_speculative_cache(cache, verify.gdn_states, accepted, 4) == 2
    batched = [
        lm(mx.array([[row[step]] for row in follow]), cache=cache).logits
        for step in range(2)
    ]

    for r, prompt in enumerate(prompts):
        serial = lm.make_cache()
        lm(mx.array([prompt]), cache=serial)
        for token in blocks[r][: accepted[r] + 1]:
            lm(mx.array([[token]]), cache=serial)
        for step in range(2):
            reference = lm(mx.array([[follow[r][step]]]), cache=serial).logits
            assert mx.allclose(batched[step][r : r + 1], reference, atol=1e-3).item()


def test_batched_mtp_drafts_match_ragged_serial_heads() -> None:
    mx.random.seed(23)
    model = Model(_tiny_config())
    lm = model.language_model
    lm.attach_mtp()
    lm.configure_mtp(True)
    model.eval()
    adapter = VLMModelAdapter(model)
    owner = mtp_bg._MtpBatchState()
    batch = SimpleNamespace(model=adapter, _omlx_mtp_batch_state=owner)
    jobs = []
    expected = []
    for uid, history in enumerate(([3, 5], [7, 11, 13])):
        row = SimpleNamespace(
            model=adapter,
            samplers=[lambda lp: mx.argmax(lp, -1)],
            logits_processors=None,
        )
        tokens = mx.array(history, dtype=mx.uint32)
        hidden = mx.random.normal((1, len(history), lm.args.hidden_size))
        state = mtp_bg._MtpState(uid=uid, mtp_cache=lm.make_mtp_cache(), depth=2)
        jobs.append((row, state, hidden, tokens, None))
        ref = mtp_bg._MtpState(uid=uid, mtp_cache=lm.make_mtp_cache(), depth=2)
        mtp_bg._chain_next_drafts(row, ref, hidden, tokens, None)
        expected.append(ref.drafts.tolist())

    asked = []
    project = lm._project_mtp_draft_logits

    def spy(h, candidates=False):
        asked.append((h.shape[0], candidates))
        return project(h, candidates)

    object.__setattr__(lm, "_project_mtp_draft_logits", spy)
    batched_head.draft(batch, jobs)
    batched_head.flush(owner)
    object.__delattr__(lm, "_project_mtp_draft_logits")
    assert asked == [(2, True), (2, True)]
    assert [job[1].drafts.tolist() for job in jobs] == expected
    assert [job[1].mtp_cache[0].offset for job in jobs] == [3, 4]


def test_batched_mtp_stops_above_two_rows() -> None:
    model = Model(_tiny_config())
    model.language_model.attach_mtp()
    model.language_model.configure_mtp(True)
    adapter = VLMModelAdapter(model)

    def batch(rows):
        return SimpleNamespace(
            model=adapter,
            uids=list(range(rows)),
            samplers=[None] * rows,
            logits_processors=[None] * rows,
        )

    assert mtp_bg._is_mtp_batch_eligible(batch(2))
    assert not mtp_bg._is_mtp_batch_eligible(batch(3))


@needs_metal
def test_batched_verify_compiled_gdp_rollback_matches_serial() -> None:
    mx.random.seed(29)
    lm = Model(_tiny_config(pattern="M-M*E")).language_model
    lm.set_dtype(mx.bfloat16)
    lm.eval()
    mx.eval(lm.parameters())
    prompts = [[1, 4, 7, 11, 15], [2, 5, 8, 12, 16, 20, 24]]
    blocks = [[31, 32, 33, 34], [41, 42, 43, 44]]
    accepted = [0, 2]
    follow = [[51], [52]]

    for _ in range(2):
        row_caches = []
        for prompt in prompts:
            cache = lm.make_cache()
            mx.eval(lm(mx.array([prompt]), cache=cache).logits)
            row_caches.append(cache)
        cache = mtp_bg._merge_row_caches(row_caches)
        verify = lm(mx.array(blocks), cache=cache, return_hidden=True)
        mx.eval(verify.logits, cache)
        lm.rollback_speculative_cache(cache, verify.gdn_states, accepted, 4)
        batched = lm(mx.array(follow), cache=cache).logits
    assert any(hasattr(layer, "_gdp_block_0_1_2_4") for layer in lm.layers)

    for r, prompt in enumerate(prompts):
        serial = lm.make_cache()
        lm(mx.array([prompt]), cache=serial)
        for token in blocks[r][: accepted[r] + 1]:
            lm(mx.array([[token]]), cache=serial)
        reference = lm(mx.array([follow[r]]), cache=serial).logits
        assert mx.allclose(batched[r : r + 1], reference, atol=2e-2).item()


@needs_metal
def test_metal3_sparse_mqa_matches_gathered_attention() -> None:
    scale = 256**-0.5
    for seed, q_len, kv_len, topk in ((61, 64, 160, 64), (62, 96, 256, 128)):
        keys = mx.random.split(mx.random.key(seed), 4)
        q = mx.random.normal((1, q_len, 16, 256), key=keys[0]).astype(mx.bfloat16)
        q = q.transpose(0, 2, 1, 3)
        k = mx.random.normal((1, 1, kv_len + 64, 256), key=keys[1]).astype(mx.bfloat16)
        v = mx.random.normal((1, 1, kv_len + 64, 256), key=keys[2]).astype(mx.bfloat16)
        k, v = k[:, :, :kv_len], v[:, :, :kv_len]
        idx = mx.random.randint(0, kv_len, (1, q_len, topk), key=keys[3])
        idx[:, :, 0] = 0
        got = sparse_mqa_metal3.sparse_mqa_attention(q, k, v, idx, scale)

        q_pos = mx.arange(kv_len - q_len, kv_len, dtype=mx.int32)[None, :, None]
        k_sel = mx.take(k[0, 0], idx[0], axis=0)
        v_sel = mx.take(v[0, 0], idx[0], axis=0)
        scores = mx.matmul(q[0].transpose(1, 0, 2), k_sel.swapaxes(-1, -2)) * scale
        visible = (idx[0] <= q_pos[0])[:, None, :]
        scores = mx.where(visible, scores.astype(mx.float32), -mx.inf)
        probs = mx.softmax(scores, axis=-1).astype(v_sel.dtype)
        reference = mx.matmul(probs, v_sel).transpose(1, 0, 2)[None]
        assert got.shape == reference.shape
        assert mx.allclose(got, reference, atol=2e-2).item()


@needs_metal
def test_metal3_indexer_matches_reference() -> None:
    for seed, lc, kv_len, q_offset, out_dtype, sentinel in (
        (71, 45, 100, 55, mx.bfloat16, -1e30),
        (72, 64, 192, 128, mx.float32, -float("inf")),
    ):
        keys = mx.random.split(mx.random.key(seed), 3)
        q = mx.random.normal((1, lc, 4, 128), key=keys[0]).astype(mx.bfloat16)
        k = mx.random.normal((1, 1, kv_len, 128), key=keys[1]).astype(mx.bfloat16)
        w = mx.random.normal((1, lc, 4), key=keys[2]) * 0.1
        assert sparse_mqa_metal3.supports_indexer(q, k, w)
        got = sparse_mqa_metal3.indexer_scores_tiled(
            q, k, w, q_offset, out_dtype=out_dtype, sentinel=sentinel
        )

        dots = mx.matmul(q.transpose(0, 2, 1, 3), k.swapaxes(-1, -2))
        reference = mx.sum(mx.maximum(dots, 0.0) * w.transpose(0, 2, 1)[..., None], 1)
        q_pos = mx.arange(q_offset, q_offset + lc)[None, :, None]
        visible = mx.arange(kv_len)[None, None, :] <= q_pos
        got = got.astype(mx.float32)
        assert mx.array_equal(got > -1e29, visible).item()
        scale = mx.max(mx.abs(mx.where(visible, reference, 0.0))).item()
        error = mx.max(mx.abs(mx.where(visible, got - reference, 0.0))).item()
        assert error <= 2e-2 * scale


def test_merge_image_features_preserves_bf16_values() -> None:
    image_token = 9
    input_ids = mx.array([[1, 1, 1], [9, 1, 9], [1, 9, 1]])
    inputs_embeds = mx.ones((3, 3, 1), dtype=mx.bfloat16)
    image_features = mx.array([[1 / 512], [2], [3]], dtype=mx.bfloat16)

    merged = Model._merge_image_features(
        image_token, image_features, inputs_embeds, input_ids
    )

    assert merged.dtype == mx.bfloat16
    assert merged.squeeze(-1).tolist() == [[1, 1, 1], [1 / 512, 1, 2], [1, 3, 1]]
    assert mx.all(inputs_embeds == 1).item()


def test_stacked_images_are_encoded_one_at_a_time() -> None:
    model = Model(_tiny_config(with_vision=True))
    img = model.config.image_token_index
    pixels = mx.random.normal((2, 3, 56, 56), key=mx.random.key(0))
    sizes = mx.array([[56, 56], [28, 56]])
    alone = [
        model.get_input_embeddings(
            mx.array([[img] * count]),
            pixel_values=pixels[i : i + 1],
            image_sizes=sizes[i : i + 1],
        ).inputs_embeds
        for i, count in enumerate((4, 2))
    ]
    tower = model.vision_tower
    batches: list[int] = []

    def tracked_tower(x, **kwargs):
        batches.append(x.shape[0])
        return tower(x, **kwargs)

    model.vision_tower = tracked_tower

    stacked = model.get_input_embeddings(
        mx.array([[img] * 6]), pixel_values=pixels, image_sizes=sizes
    ).inputs_embeds

    assert batches == [1, 1]
    assert mx.array_equal(stacked, mx.concatenate(alone, axis=1)).item()


def test_later_turn_encodes_only_the_new_image() -> None:
    model = Model(_tiny_config(with_vision=True))
    img = model.config.image_token_index
    pixels = mx.random.normal((3, 3, 56, 56), key=mx.random.key(0))
    sizes = mx.array([[56, 56], [28, 56], [56, 28]])
    ids = mx.array([[1] + [img] * 4 + [2] + [img] * 2 + [3] + [img] * 2])
    images = [Image.new("RGB", (56, 56), (i, 0, 0)) for i in range(3)]
    expected = model.get_input_embeddings(ids, pixels, image_sizes=sizes).inputs_embeds

    engine = VLMBatchedEngine("mistral-large5-test")
    engine._vlm_model = model
    engine._processor = MagicMock()
    engine._vision_cache = VisionFeatureSSDCache(cache_dir=None)
    messages = [{"role": "user", "content": ""}]

    def embed_turn(num_images: int, num_tokens: int) -> mx.array:
        engine._format_messages_for_vlm_template = MagicMock(
            return_value=(messages, [(0, num_images)])
        )
        inputs = {
            "input_ids": ids[:, :num_tokens],
            "pixel_values": pixels[:num_images],
            "image_sizes": sizes[:num_images],
        }
        with patch("mlx_vlm.utils.prepare_inputs", return_value=inputs):
            return engine._prepare_vision_inputs(messages, images[:num_images])[1]

    embed_turn(2, 8)
    tower = type(model.vision_tower)
    with patch.object(
        tower, "__call__", autospec=True, side_effect=tower.__call__
    ) as encode:
        embeds = embed_turn(3, 11)

    assert [c.kwargs["image_sizes"][0].tolist() for c in encode.call_args_list] == [
        [56, 28]
    ]
    assert mx.array_equal(embeds, expected).item()


@pytest.mark.parametrize("topk, index_dim", [(8, 16), (512, 128)])
def test_mtp_chain_tails_match_head_cache_writes(topk: int, index_dim: int) -> None:
    mx.random.seed(29)
    cfg = _tiny_config(index_topk=topk)
    cfg.text_config.mtp_config["dsa"].update(n_heads=4, head_dim=index_dim)
    lm = Model(cfg).language_model
    lm.attach_mtp()
    lm.set_dtype(mx.bfloat16)
    lm.eval()
    history = topk + 32
    cache = lm.make_mtp_cache()
    prompt = mx.random.normal((1, history, 64)).astype(mx.bfloat16)
    lm.mtp_forward(prompt, mx.arange(history)[None] % 128, cache)

    def chain(steps: list) -> list:
        h, tok, outs = prompt[:, :1], mx.array([[9]]), []
        for _ in range(3):
            logits, h = lm.mtp_forward(h, tok, steps, return_hidden=True)
            tok = mx.argmax(logits, axis=-1)
            outs += [logits, h]
        mx.eval(outs)
        return outs

    tails = chain(lm.mtp_chain_caches(cache))
    assert [c.offset for c in cache] == [history, history]
    for got, want in zip(tails, chain(cache)):
        assert mx.array_equal(got, want).item()
