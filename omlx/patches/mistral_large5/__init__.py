# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 5 (NemoChonk) architecture support for oMLX."""

import sys
from importlib import import_module

from . import config

MODEL_TYPE = "mistral_large5"


def apply_mistral_large5_patch() -> None:
    """Register mistral_large5 modules and multimodal message format."""
    # Discovery also imports config on text-only workers without mlx-vlm.
    prompt_utils = import_module("mlx_vlm.prompt_utils")
    model = import_module(".model", __name__)
    language = import_module(".language", __name__)
    sys.modules.setdefault(f"mlx_vlm.models.{MODEL_TYPE}", model)
    sys.modules.setdefault(f"mlx_lm.models.{MODEL_TYPE}", language)
    prompt_utils.MODEL_CONFIG.setdefault(
        MODEL_TYPE, prompt_utils.MessageFormat.LIST_WITH_IMAGE_FIRST
    )


__all__ = ["MODEL_TYPE", "apply_mistral_large5_patch", "config"]
