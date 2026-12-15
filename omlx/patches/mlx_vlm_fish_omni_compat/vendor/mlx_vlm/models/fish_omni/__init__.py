# SPDX-License-Identifier: Apache-2.0
from ..base import install_auto_processor_patch
from .config import AudioEncoderConfig, ModelConfig, TextConfig
from .fish_omni import LanguageModel, Model
from .processing_fish_omni import FishOmniProcessor

install_auto_processor_patch("fish_omni", FishOmniProcessor)

__all__ = [
    "AudioEncoderConfig",
    "FishOmniProcessor",
    "LanguageModel",
    "Model",
    "ModelConfig",
    "TextConfig",
]
