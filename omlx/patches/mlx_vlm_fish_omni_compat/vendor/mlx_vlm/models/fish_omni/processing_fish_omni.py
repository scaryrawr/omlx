# SPDX-License-Identifier: Apache-2.0
"""Prompt expansion and log-mel features for Fish Audio Realtime1 Thinker."""

import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer
from transformers.audio_utils import mel_filter_bank

from .audio import TOKENS_PER_BLOCK, audio_token_count

AUDIO_START = "<|audio_start|>"
AUDIO_PAD = "<|audio_pad|>"
AUDIO_END = "<|audio_end|>"
AUDIO_PLACEHOLDER = AUDIO_START + AUDIO_PAD + AUDIO_END

SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 128
PAD_MULTIPLE = 640
FRONTEND = {
    "schema": 1,
    "sample_rate": SAMPLE_RATE,
    "n_fft": N_FFT,
    "win_length": N_FFT,
    "hop_length": HOP_LENGTH,
    "n_mels": N_MELS,
    "pad_multiple": PAD_MULTIPLE,
    "mel_center": False,
}
# Log10-mel floor and affine normalization of the Fish Realtime1 frontend.
LOG_MEL_FLOOR = -6.558402478694916
LOG_MEL_OFFSET = 4.0
LOG_MEL_SCALE = 4.0


class FishAudioFeatureExtractor:
    """Whole-clip ``center=False`` log10-mel spectrogram, shaped (frames, mels)."""

    sampling_rate = SAMPLE_RATE

    def __init__(self):
        self.window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)
        self.mel_filters = mel_filter_bank(
            num_frequency_bins=N_FFT // 2 + 1,
            num_mel_filters=N_MELS,
            min_frequency=0.0,
            max_frequency=SAMPLE_RATE / 2,
            sampling_rate=SAMPLE_RATE,
            norm="slaney",
            mel_scale="slaney",
        )

    def __call__(self, waveform) -> np.ndarray:
        samples = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            raise ValueError("Fish audio input has no samples")
        samples = np.pad(samples, (0, -samples.size % PAD_MULTIPLE))
        frames = np.lib.stride_tricks.sliding_window_view(samples, N_FFT)
        spectrum = np.fft.rfft(frames[::HOP_LENGTH] * self.window, axis=-1)
        log_mel = np.log10(np.maximum(np.abs(spectrum) ** 2 @ self.mel_filters, 1e-10))
        log_mel = (np.maximum(log_mel, LOG_MEL_FLOOR) + LOG_MEL_OFFSET) / LOG_MEL_SCALE
        return log_mel.astype(np.float32)


def audio_placeholder_text(tokens: int) -> str:
    """Encoder rows wrapped in start/end markers, at most 13 rows per block."""
    return "".join(
        AUDIO_START + AUDIO_PAD * min(TOKENS_PER_BLOCK, tokens - start) + AUDIO_END
        for start in range(0, tokens, TOKENS_PER_BLOCK)
    )


class FishOmniProcessor:
    audio_token = AUDIO_PAD
    supports_multiple_audio = True

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.feature_extractor = FishAudioFeatureExtractor()

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        kwargs.pop("trust_remote_code", None)
        path = Path(pretrained_model_name_or_path)
        config = json.loads((path / "config.json").read_text())
        if config.get("fish_audio_frontend") != FRONTEND:
            raise ValueError(
                "Unsupported fish_audio_frontend "
                f"{config.get('fish_audio_frontend')!r}; expected {FRONTEND!r}"
            )
        return cls(AutoTokenizer.from_pretrained(path, **kwargs))

    def __call__(
        self,
        text=None,
        images=None,
        audio=None,
        padding=False,
        padding_side="left",
        add_special_tokens=False,
        return_tensors=None,
        **kwargs,
    ):
        if images:
            raise ValueError("Fish Audio Realtime1 does not accept image input")
        texts = [text] if isinstance(text, str) else list(text)
        clips = [self.feature_extractor(clip) for clip in audio or []]
        placeholders = sum(prompt.count(AUDIO_PLACEHOLDER) for prompt in texts)
        if placeholders != len(clips):
            raise ValueError(
                f"Prompt has {placeholders} audio placeholders for "
                f"{len(clips)} audio inputs"
            )

        blocks = iter(audio_placeholder_text(audio_token_count(len(c))) for c in clips)
        expanded = []
        for prompt in texts:
            pieces = prompt.split(AUDIO_PLACEHOLDER)
            expanded.append(
                pieces[0] + "".join(next(blocks) + piece for piece in pieces[1:])
            )

        encoded = self.tokenizer(
            expanded,
            padding=padding,
            padding_side=padding_side,
            add_special_tokens=add_special_tokens,
        )
        inputs = {
            "input_ids": np.asarray(encoded["input_ids"], dtype=np.int32),
            "attention_mask": np.asarray(encoded["attention_mask"], dtype=np.int32),
        }
        if clips:
            frames = max(len(c) for c in clips)
            features = np.zeros((len(clips), frames, N_MELS), dtype=np.float32)
            mask = np.zeros((len(clips), frames), dtype=np.int32)
            for i, clip in enumerate(clips):
                features[i, : len(clip)] = clip
                mask[i, : len(clip)] = 1
            inputs["input_features"] = features
            inputs["input_features_mask"] = mask
        return inputs
