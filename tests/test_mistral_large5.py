# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Mistral Large 5 (NemoChonk) architecture and oMLX integration."""

import json
import tempfile
from dataclasses import replace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from jinja2 import Template
from mlx.utils import tree_flatten
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from omlx import oq
from omlx.adapter.output_parser import detect_output_parser
from omlx.api.utils import (
    cache_reasoning_output,
    chat_template_preserves_mid_system,
    uses_native_reasoning_content,
)
from omlx.model_discovery import VLM_MODEL_TYPES, VLM_NATIVE_TEXT_MODEL_TYPES
from omlx.models.vlm import VLMModelAdapter
from omlx.patches.mistral_large5 import loading
from omlx.patches.mistral_large5 import sparse_mqa as mistral5_sparse_mqa
from omlx.patches.mistral_large5.config import (
    ModelConfig,
    TextConfig,
    VisionConfig,
    blocks_of_sublayers,
    parse_hybrid_layer_pattern,
)
from omlx.patches.mistral_large5.convert import _CHAT_TEMPLATE
from omlx.patches.mistral_large5.gdp import (
    RMSNormGated,
    gdp_recurrence,
    gdp_recurrence_ref,
)
from omlx.patches.mistral_large5.kernels import (
    clamped_relu2_fast,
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
    SwitchClampedReLU2MLP,
    WideResidualConnection,
    clamped_relu2,
)
from omlx.patches.mistral_large5.processing import parse_mistral5_tool_calls
from omlx.patches.mistral_large5.vision import MistralLarge5PatchMerger
from omlx.patches.mlx_lm_mtp import batch_generator as mtp_batch_generator
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, SchedulerConfig
from omlx.utils.model_loading import _has_mtp_heads, _is_mtp_compatible

NEMOCHONK_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)


def _tiny_config(*, with_vision: bool = False, index_topk: int = 8) -> ModelConfig:
    text = TextConfig(
        vocab_size=128,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        intermediate_size=128,
        rms_norm_eps=1e-5,
        hybrid_layer_pattern="M-M*E",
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


def test_tool_parser_and_discovery_registration() -> None:
    assert "mistral_large5" in VLM_MODEL_TYPES
    assert "mistral_large5" in VLM_NATIVE_TEXT_MODEL_TYPES

    parsed = parse_mistral5_tool_calls(
        '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
        '[TOOL_CALLS]get_time[ARGS]{"tz": "CET"}'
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
    assert session.process_token(34).stream_text == "<think>\n"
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

    want = mlp(x, inds, weights)[:, :3]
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
    assert mlp(x[:, :0], inds[:, :0], weights[:, :0]).shape == (1, 0, dim)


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


def test_sparse_mqa_gathered_matches_dense_masked_sdpa() -> None:
    mx.random.seed(37)
    cfg = TextConfig(
        hidden_size=128,
        num_attention_heads=16,
        num_key_value_heads=1,
        head_dim=64,
        intermediate_size=256,
        hybrid_layer_pattern="*",
        index_topk=16,
    )
    attn = mistral5_sparse_mqa.MistralSparseMQAAttention(cfg, has_indexer=False)

    for batch in (1, 2):
        q_len, kv_len, topk = 20, 40, 16
        q = mx.random.normal((batch, 16, q_len, 64)).astype(mx.bfloat16)
        k = mx.random.normal((batch, 1, kv_len, 64)).astype(mx.bfloat16)
        v = mx.random.normal((batch, 1, kv_len, 64)).astype(mx.bfloat16)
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

    tpl = Template(_CHAT_TEMPLATE)

    class _TemplateTok:
        chat_template = _CHAT_TEMPLATE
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


def test_scheduler_hot_cache_only_prefix_hit_mistral_large5() -> None:
    cfg = _tiny_config(with_vision=False, index_topk=8)
    model = Model(cfg)
    adapter = VLMModelAdapter(model)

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

    reference, _ = loading.load(source, load_mtp=True)
    source_tensors = mx.load(str(source / "model.safetensors"))
    experts = "language_model.model.layers.2.mlp.switch_mlp.w1"
    kl = {}
    for level in (2, 4):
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
    assert 0 < kl[4] < kl[2] < 1.0, kl
