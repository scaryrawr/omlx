# SPDX-License-Identifier: Apache-2.0
"""Causal audio encoder of Fish Audio Realtime1 (``fish_qwen3_audio_encoder``).

The Qwen3-Omni audio tower with interleaved RoPE instead of sinusoidal position
embeddings, and causal sliding-window attention across each whole clip.
"""

from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from .config import AudioEncoderConfig

BLOCK_FRAMES = 100
TOKENS_PER_BLOCK = 13


def audio_token_count(frames: int) -> int:
    """Tokens the three stride-2 convolutions emit for ``frames`` mel frames."""
    tail = frames % BLOCK_FRAMES
    for _ in range(3):
        tail = (tail - 1) // 2 + 1
    return (frames // BLOCK_FRAMES) * TOKENS_PER_BLOCK + tail


def _rope_tables(length: int, head_dim: int, base: float):
    inv_freq = 1.0 / (base ** (mx.arange(0, head_dim, 2, dtype=mx.float32) / head_dim))
    angles = mx.arange(length, dtype=mx.float32)[:, None] * inv_freq[None, :]
    # The reference keeps its rotary table in bfloat16 and rotates in float32.
    cos = mx.cos(angles).astype(mx.bfloat16).astype(mx.float32)
    sin = mx.sin(angles).astype(mx.bfloat16).astype(mx.float32)
    return cos[:, None, :], sin[:, None, :]


def _apply_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    pairs = x.astype(mx.float32).reshape(*x.shape[:-1], -1, 2)
    real, imag = pairs[..., 0], pairs[..., 1]
    rotated = mx.stack([real * cos - imag * sin, imag * cos + real * sin], axis=-1)
    return rotated.reshape(x.shape).astype(x.dtype)


def _window_mask(length: int, window: Optional[list[int]]) -> Optional[mx.array]:
    if window is None or tuple(window) == (-1, -1):
        return None
    left, right = window
    index = mx.arange(length)
    offset = index[None, :] - index[:, None]
    mask = mx.ones((length, length), dtype=mx.bool_)
    if left >= 0:
        mask = mask & (offset >= -left)
    if right >= 0:
        mask = mask & (offset <= right)
    return mask


class Attention(nn.Module):
    def __init__(self, config: AudioEncoderConfig):
        super().__init__()
        self.num_heads = config.encoder_attention_heads
        self.head_dim = config.d_model // self.num_heads
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(config.d_model, config.d_model)
        self.k_proj = nn.Linear(config.d_model, config.d_model)
        self.v_proj = nn.Linear(config.d_model, config.d_model)
        self.out_proj = nn.Linear(config.d_model, config.d_model)

    def __call__(self, x, cos, sin, mask):
        length = x.shape[0]
        shape = (length, self.num_heads, self.head_dim)
        q = _apply_rope(self.q_proj(x).reshape(shape), cos, sin)
        k = _apply_rope(self.k_proj(x).reshape(shape), cos, sin)
        v = self.v_proj(x).reshape(shape)
        q, k, v = (t.transpose(1, 0, 2)[None] for t in (q, k, v))
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.out_proj(out[0].transpose(1, 0, 2).reshape(length, -1))


class EncoderLayer(nn.Module):
    def __init__(self, config: AudioEncoderConfig):
        super().__init__()
        self.self_attn = Attention(config)
        self.self_attn_layer_norm = nn.LayerNorm(config.d_model)
        self.fc1 = nn.Linear(config.d_model, config.encoder_ffn_dim)
        self.fc2 = nn.Linear(config.encoder_ffn_dim, config.d_model)
        self.final_layer_norm = nn.LayerNorm(config.d_model)

    def __call__(self, x, cos, sin, mask):
        x = x + self.self_attn(self.self_attn_layer_norm(x), cos, sin, mask)
        return x + self.fc2(nn.gelu(self.fc1(self.final_layer_norm(x))))


class AudioEncoder(nn.Module):
    def __init__(self, config: AudioEncoderConfig):
        super().__init__()
        self.config = config
        channels = config.downsample_hidden_size
        self.conv2d1 = nn.Conv2d(1, channels, 3, 2, padding=1)
        self.conv2d2 = nn.Conv2d(channels, channels, 3, 2, padding=1)
        self.conv2d3 = nn.Conv2d(channels, channels, 3, 2, padding=1)
        freq_bins = (((config.num_mel_bins + 1) // 2 + 1) // 2 + 1) // 2
        self.conv_out = nn.Linear(channels * freq_bins, config.d_model, bias=False)
        self.layers = [EncoderLayer(config) for _ in range(config.encoder_layers)]
        self.ln_post = nn.LayerNorm(config.d_model)
        hidden = config.proj_hidden_dim or config.d_model
        self.proj1 = nn.Linear(config.d_model, hidden)
        self.proj2 = nn.Linear(hidden, config.output_dim)

    def __call__(self, features: mx.array) -> mx.array:
        """Encode one clip of normalized log-mel ``features`` shaped (frames, mels)."""
        frames, mels = features.shape
        tokens = audio_token_count(frames)
        blocks = -(-frames // BLOCK_FRAMES)
        # Blocks are zero-padded only up to the longest block of the clip; the
        # padding width changes the convolution outputs at the clip boundary.
        width = min(frames, BLOCK_FRAMES)
        x = mx.pad(features, [(0, blocks * width - frames), (0, 0)])
        x = x.reshape(blocks, width, mels).transpose(0, 2, 1)[..., None]
        x = x.astype(self.conv2d1.weight.dtype)

        embeds = []
        for start in range(0, blocks, self.config.conv_chunksize):
            h = x[start : start + self.config.conv_chunksize]
            h = nn.gelu(self.conv2d1(h))
            h = nn.gelu(self.conv2d2(h))
            embeds.append(nn.gelu(self.conv2d3(h)))
        h = mx.concatenate(embeds)
        b, freq, time, channels = h.shape
        h = h.transpose(0, 2, 3, 1).reshape(b * time, channels * freq)
        h = self.conv_out(h)[:tokens]

        head_dim = self.config.d_model // self.config.encoder_attention_heads
        cos, sin = _rope_tables(tokens, head_dim, self.config.rope_base)
        mask = _window_mask(tokens, self.config.attention_window_size)
        for layer in self.layers:
            h = layer(h, cos, sin, mask)
        return self.proj2(nn.gelu(self.proj1(self.ln_post(h))))
