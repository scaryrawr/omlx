# SPDX-License-Identifier: Apache-2.0
"""Fish Audio Realtime1 Thinker (fish_omni) mlx-vlm compatibility tests.

Expected encoder and log-mel values were produced by Fish's PyTorch ATD
reference (``FishAtdAudioEncoder`` and ``LogMelSpectrogram``) from the same
seeded inputs.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

try:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    HAS_MLX = True
except ImportError:
    HAS_MLX = False

pytestmark = pytest.mark.skipif(not HAS_MLX, reason="MLX not available")

AUDIO_PAD_ID = 7
CONFIG = {
    "model_type": "fish_omni",
    "audio_decoder_config": None,
    "audio_pad_token_id": AUDIO_PAD_ID,
    "eos_token_id": 2,
    "text_config": {
        "model_type": "fish_omni_text",
        "hidden_size": 32,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "linear_num_value_heads": 2,
        "linear_num_key_heads": 1,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 4,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "shared_expert_intermediate_size": 16,
        "moe_intermediate_size": 8,
        "intermediate_size": 8,
        "rms_norm_eps": 1e-6,
        "vocab_size": 64,
        "max_position_embeddings": 1024,
        "tie_word_embeddings": False,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 1e7,
            "partial_rotary_factor": 0.25,
        },
        "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        "mlp_layer_types": ["moe"] * 4,
    },
    "audio_encoder_config": {
        "model_type": "fish_qwen3_audio_encoder",
        "num_mel_bins": 128,
        "d_model": 32,
        "encoder_layers": 2,
        "encoder_attention_heads": 4,
        "encoder_ffn_dim": 64,
        "downsample_hidden_size": 8,
        "output_dim": 32,
        "attention_window_size": [255, 0],
    },
}
NORM_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    "model.norm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
)


@pytest.fixture(scope="module")
def fish():
    from omlx.patches.mlx_vlm_fish_omni_compat import (
        apply_mlx_vlm_fish_omni_compat_patch,
        is_applied,
    )

    apply_mlx_vlm_fish_omni_compat_patch()
    assert is_applied()
    from mlx_vlm.models import fish_omni

    return fish_omni


def _tiny_model(fish):
    mx.random.seed(0)
    model = fish.Model(fish.ModelConfig.from_dict(json.loads(json.dumps(CONFIG))))
    mx.eval(model.parameters())
    return model


def _hf_checkpoint(params):
    """Invert mlx-vlm's Qwen3.5 MoE conversion to get Fish's published layout."""
    weights = {"mtp.fc.weight": mx.zeros((4, 4))}
    for name, value in params.items():
        if name.startswith("audio_tower."):
            if name.split(".")[1].startswith("conv2d") and name.endswith("weight"):
                value = value.transpose(0, 3, 1, 2)
            weights[name.replace("audio_tower.", "audio_encoder.", 1)] = value
        elif name == "language_model.lm_head.weight":
            weights["lm_head.weight"] = value
        elif "switch_mlp.up_proj" in name:
            continue
        else:
            hf_name = name.replace("language_model.model.", "model.language_model.")
            if "switch_mlp.gate_proj" in name:
                up = params[name.replace("gate_proj", "up_proj")]
                value = mx.concatenate([value, up], axis=-2)
                hf_name = hf_name.replace("switch_mlp.gate_proj.weight", "gate_up_proj")
                hf_name = hf_name.replace("mlp.", "mlp.experts.")
            elif "switch_mlp.down_proj" in name:
                hf_name = hf_name.replace("switch_mlp.down_proj.weight", "down_proj")
                hf_name = hf_name.replace("mlp.", "mlp.experts.")
            elif "conv1d.weight" in name:
                value = value.moveaxis(2, 1)
            elif name.endswith(NORM_SUFFIXES):
                value = value - 1.0
            weights[hf_name] = value
    return weights


@pytest.mark.parametrize("mtp_sanitize", [False, True], ids=["stock", "mtp-sanitize"])
def test_load_model_maps_published_checkpoint(
    fish, tmp_path, monkeypatch, mtp_sanitize
):
    from mlx_vlm.models.qwen3_5_moe import qwen3_5_moe
    from mlx_vlm.utils import load_model

    from omlx.patches.mlx_vlm_mtp import qwen35_moe_vlm_model

    if mtp_sanitize:
        # Loading any MTP-capable Qwen3.5 MoE VLM installs this process-wide,
        # and it keeps mtp.* weights that Fish has no module for.
        cls = qwen3_5_moe.Model
        monkeypatch.setattr(cls, "sanitize", cls.sanitize)
        monkeypatch.setattr(cls, "_omlx_mtp_vlm_patched", False, raising=False)
        monkeypatch.setattr(qwen35_moe_vlm_model, "_APPLIED", False)
        assert qwen35_moe_vlm_model.apply()
    model = _tiny_model(fish)
    params = dict(tree_flatten(model.parameters()))
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), _hf_checkpoint(params))

    loaded = load_model(tmp_path, strict=True)

    loaded_params = dict(tree_flatten(loaded.parameters()))
    assert isinstance(loaded, fish.Model)
    assert loaded_params.keys() == params.keys()
    for name, value in params.items():
        assert mx.array_equal(loaded_params[name], value).item(), name


def test_audio_encoder_matches_fish_reference(fish):
    config = fish.AudioEncoderConfig(
        num_mel_bins=16,
        d_model=16,
        encoder_layers=2,
        encoder_attention_heads=2,
        encoder_ffn_dim=32,
        output_dim=8,
        downsample_hidden_size=4,
        attention_window_size=[3, 0],
    )
    encoder = fish.audio.AudioEncoder(config)
    encoder.load_weights(
        [
            (name, mx.array(0.3 * np.random.default_rng(i).standard_normal(p.shape)))
            for i, (name, p) in enumerate(sorted(tree_flatten(encoder.parameters())))
        ],
        strict=True,
    )
    encoder.set_dtype(mx.float32)
    features = np.random.default_rng(100).standard_normal((130, 16))
    features = features.astype(np.float32)
    expected = {
        130: [
            -0.48099, -0.72744, -0.72189, -0.72417, -0.69436, -0.56783,
            -0.54673, -0.70615, -0.69873, -0.60168, -0.58704, -0.60202,
            -0.68585, -0.68981, -0.66202, -0.67678, -0.65885,
        ],
        58: [
            -0.48099, -0.72744, -0.72189, -0.72417, -0.69436, -0.56783,
            -0.54673, -0.817,
        ],
    }  # fmt: skip

    for frames, row_sums in expected.items():
        out = encoder(mx.array(features[:frames]))
        np.testing.assert_allclose(np.array(out.sum(-1)), row_sums, atol=1e-4)


def test_feature_extractor_matches_fish_reference(fish):
    t = np.arange(1000, dtype=np.float64) / 16000
    waveform = 0.3 * np.sin(2 * np.pi * (100 + 120000 * t) * t)

    mel = fish.processing_fish_omni.FishAudioFeatureExtractor()(waveform)

    assert mel.shape == (6, 128)
    np.testing.assert_allclose(
        mel[[0, 3, 5], ::16],
        [
            [-0.46757, 0.21119, 0.45887, 0.696, 0.8168, 0.92893, 0.92165, 0.48065],
            [-0.6396, -0.6396, -0.6396, -0.6396, -0.6396, -0.41385, 0.6427, 0.94213],
            [0.48449, 0.64952, 0.71681, 0.96374, 0.91943, 0.77839, 0.10534, -0.12522],
        ],
        atol=1e-4,
    )


def _processor(fish):
    words = ["[PAD]", "[UNK]", "hi", "there"]
    backend = Tokenizer(
        models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]"
    )
    tokenizer.add_special_tokens(
        {
            "additional_special_tokens": [
                "<|audio_start|>",
                "<|audio_pad|>",
                "<|audio_end|>",
            ]
        }
    )
    return fish.FishOmniProcessor(tokenizer)


def test_processor_expands_each_clip_into_one_second_blocks(fish):
    processor = _processor(fish)
    placeholder = "<|audio_start|><|audio_pad|><|audio_end|>"
    one_second = np.zeros(16000, dtype=np.float32)
    two_and_half_seconds = np.zeros(40000, dtype=np.float32)

    inputs = processor(
        text=[f"hi {placeholder} there {placeholder}"],
        audio=[one_second, two_and_half_seconds],
    )

    start, pad, end = 4, 5, 6
    expected = [2, start, *[pad] * 13, end, 3]
    for block in (13, 13, 7):
        expected += [start, *[pad] * block, end]
    assert inputs["input_ids"].tolist() == [expected]
    assert inputs["input_features"].shape == (2, 250, 128)
    assert inputs["input_features_mask"].sum(-1).tolist() == [98, 250]


def test_processor_rejects_placeholder_count_mismatch(fish):
    processor = _processor(fish)

    with pytest.raises(ValueError, match="1 audio placeholders for 2 audio inputs"):
        processor(
            text=["hi <|audio_start|><|audio_pad|><|audio_end|>"],
            audio=[np.zeros(16000), np.zeros(16000)],
        )


def test_input_embeddings_encode_each_clip_separately(fish):
    model = _tiny_model(fish)
    rng = np.random.default_rng(0)
    features = rng.standard_normal((2, 250, 128)).astype(np.float32)
    mask = np.zeros((2, 250), dtype=np.int32)
    mask[0, :98] = 1
    mask[1, :] = 1
    input_ids = mx.array([[1, 3, *[AUDIO_PAD_ID] * 13, 4, *[AUDIO_PAD_ID] * 33]])

    embeds = model.get_input_embeddings(
        input_ids,
        input_features=mx.array(features),
        input_features_mask=mx.array(mask),
    ).inputs_embeds

    first = model.audio_tower(mx.array(features[0, :98]))
    second = model.audio_tower(mx.array(features[1]))
    assert mx.array_equal(embeds[0, 2:15], first).item()
    assert mx.array_equal(embeds[0, 16:], second).item()
    with pytest.raises(ValueError, match=r"placeholders \(45\).*frames \(46\)"):
        model.get_input_embeddings(
            input_ids[:, :-1],
            input_features=mx.array(features),
            input_features_mask=mx.array(mask),
        )
