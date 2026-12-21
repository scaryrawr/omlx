# SPDX-License-Identifier: Apache-2.0
"""Expose Muse Glimmer's vision encoder to the image feature cache."""

import importlib

_APPLIED = False


def apply_mlx_vlm_muse_glimmer_compat_patch() -> bool:
    """Adapt the shared image and video encoder to oMLX's image API."""
    global _APPLIED
    if _APPLIED:
        return False

    def encode_image(self, pixel_values, image_grid_thw):
        return self._encode_vision(pixel_values, image_grid_thw)

    module = importlib.import_module("mlx_vlm.models.muse_glimmer")
    module.Model.encode_image = encode_image
    _APPLIED = True
    return True


def is_applied() -> bool:
    return _APPLIED
