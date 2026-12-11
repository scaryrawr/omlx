# SPDX-License-Identifier: Apache-2.0
"""Serve Ideogram 4.6 dev through mlx-vlm's image API as model type ``ideogram46``.

The pinned mlx-vlm only knows Ideogram 4, whose pipeline has no reference
images and runs a separate unconditional transformer.
"""

from __future__ import annotations

import sys

# mlx-vlm resolves image model types by importing ``mlx_vlm.models.<type>.model``.
_MODULE_NAMES = ("mlx_vlm.models.ideogram46", "mlx_vlm.models.ideogram46.model")


def register_ideogram46_image_model() -> None:
    """Make the oMLX Ideogram 4.6 model importable under mlx-vlm's namespace."""
    from . import model

    for name in _MODULE_NAMES:
        sys.modules[name] = model


__all__ = ["register_ideogram46_image_model"]
