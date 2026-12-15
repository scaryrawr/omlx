# SPDX-License-Identifier: Apache-2.0
"""Register the vendored Fish Audio Realtime1 Thinker model with mlx-vlm."""

from __future__ import annotations

import importlib
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_VENDOR_MODELS = Path(__file__).resolve().parent / "vendor" / "mlx_vlm" / "models"

_APPLIED = False


def apply_mlx_vlm_fish_omni_compat_patch() -> bool:
    """Make ``mlx_vlm.models.fish_omni`` and its processor importable."""
    global _APPLIED
    if _APPLIED:
        return False

    import mlx_vlm.models

    mlx_vlm.models.__path__.insert(0, str(_VENDOR_MODELS))
    # Importing the package registers FishOmniProcessor with AutoProcessor.
    importlib.import_module("mlx_vlm.models.fish_omni")

    _APPLIED = True
    logger.info("Fish Realtime1 mlx-vlm compatibility patch applied")
    return True


def is_applied() -> bool:
    return _APPLIED


__all__ = ["apply_mlx_vlm_fish_omni_compat_patch", "is_applied"]
