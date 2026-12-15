# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass
from typing import Dict, List, Optional, Union

from ..base import BaseModelConfig
from ..qwen3_5.config import sanitize_quantization_config
from ..qwen3_5_moe.config import TextConfig as Qwen3_5MoeTextConfig
from ..qwen3_vl.config import _config_kwargs


def _require(section: str, values: dict) -> None:
    for name, (value, expected) in values.items():
        if value != expected:
            raise ValueError(
                f"fish_omni {section}.{name}={value!r} is not supported; "
                f"expected {expected!r}"
            )


@dataclass
class TextConfig(Qwen3_5MoeTextConfig):
    layer_types: Optional[List[str]] = None
    mlp_layer_types: Optional[List[str]] = None
    rotary_interleaved: bool = False
    use_qk_norm: bool = True
    attn_output_gate: bool = True
    layernorm_zero_centered_gamma: bool = True
    shared_expert_gate: bool = True

    def __post_init__(self):
        _require(
            "text_config",
            {
                "rotary_interleaved": (self.rotary_interleaved, False),
                "use_qk_norm": (self.use_qk_norm, True),
                "attn_output_gate": (self.attn_output_gate, True),
                "layernorm_zero_centered_gamma": (
                    self.layernorm_zero_centered_gamma,
                    True,
                ),
                "shared_expert_gate": (self.shared_expert_gate, True),
            },
        )
        if self.mlp_layer_types is not None and set(self.mlp_layer_types) != {"moe"}:
            raise ValueError("fish_omni text_config.mlp_layer_types must all be moe")
        if self.layer_types is not None:
            interval = self.layer_types.index("full_attention") + 1
            expected = [
                "full_attention" if (i + 1) % interval == 0 else "linear_attention"
                for i in range(self.num_hidden_layers)
            ]
            if self.layer_types != expected:
                raise ValueError(
                    "fish_omni text_config.layer_types must repeat "
                    f"{interval - 1} linear_attention layers per full_attention layer"
                )
            self.full_attention_interval = interval
        if "mrope_section" not in self.rope_parameters:
            # Fish uses one position per token. Taking every rotary frequency
            # from the first MRoPE axis is exactly 1-D RoPE.
            rotary_dim = int(
                self.head_dim * self.rope_parameters["partial_rotary_factor"]
            )
            self.rope_parameters = {
                **self.rope_parameters,
                "mrope_section": [rotary_dim // 2, 0, 0],
            }
        super().__post_init__()


@dataclass
class AudioEncoderConfig(BaseModelConfig):
    model_type: str = "fish_qwen3_audio_encoder"
    num_mel_bins: int = 128
    d_model: int = 1280
    encoder_layers: int = 32
    encoder_attention_heads: int = 20
    encoder_ffn_dim: int = 5120
    downsample_hidden_size: int = 480
    output_dim: int = 2048
    proj_hidden_dim: Optional[int] = None
    n_window: int = 50
    conv_chunksize: int = 500
    rope_base: float = 10000.0
    attention_window_size: Optional[List[int]] = None
    first_layer_attention_window_size: Optional[List[int]] = None
    pe_mode: str = "rope"
    attention_segment_mode: str = "sample"
    activation_function: str = "gelu"
    scale_embedding: bool = False

    def __post_init__(self):
        _require(
            "audio_encoder_config",
            {
                "pe_mode": (self.pe_mode, "rope"),
                "attention_segment_mode": (self.attention_segment_mode, "sample"),
                "first_layer_attention_window_size": (
                    self.first_layer_attention_window_size,
                    None,
                ),
                "n_window": (self.n_window, 50),
                "activation_function": (self.activation_function, "gelu"),
                "scale_embedding": (self.scale_embedding, False),
            },
        )


@dataclass
class ModelConfig(BaseModelConfig):
    text_config: TextConfig
    audio_encoder_config: AudioEncoderConfig
    model_type: str = "fish_omni"
    audio_pad_token_id: int = 248076
    audio_decoder_config: Optional[Dict] = None
    eos_token_id: Optional[Union[int, List[int]]] = None
    vocab_size: int = 252288
    quantization: Optional[Dict] = None
    quantization_config: Optional[Dict] = None

    def __post_init__(self):
        if self.audio_decoder_config is not None:
            raise ValueError(
                "fish_omni checkpoints with an audio_decoder_config (speech "
                "output) are not supported; only the Realtime1 Thinker is"
            )
        if self.audio_encoder_config.output_dim != self.text_config.hidden_size:
            raise ValueError(
                "fish_omni audio_encoder_config.output_dim must equal "
                "text_config.hidden_size"
            )
        quantization = self.quantization
        self.quantization = sanitize_quantization_config(quantization)
        if self.quantization_config == quantization:
            self.quantization_config = self.quantization
        else:
            self.quantization_config = sanitize_quantization_config(
                self.quantization_config
            )

    @property
    def audio_token_id(self) -> int:
        return self.audio_pad_token_id

    @classmethod
    def from_dict(cls, params):
        params = dict(params)
        params["text_config"] = TextConfig.from_dict(params["text_config"])
        params["audio_encoder_config"] = AudioEncoderConfig.from_dict(
            params["audio_encoder_config"]
        )
        return cls(**_config_kwargs(cls, params))
