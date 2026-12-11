# SPDX-License-Identifier: Apache-2.0
# Adapted from ideogram-oss/ideogram4.6 src/ideogram4/snapback.py (Apache-2.0).
"""Restore the pixels an Ideogram 4.6 edit left unchanged."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

CHANGE_THRESHOLD = 15.0
BLUR = 8.0
FEATHER = 60.0


def diff_snapback(output: Image.Image, reference: Image.Image) -> Image.Image:
    """Blend ``output`` back onto a same-size ``reference`` outside the edit."""
    out = np.asarray(output.convert("RGB"), np.float32)
    ref = np.asarray(reference.convert("RGB"), np.float32)

    diff = cv2.GaussianBlur(np.abs(out - ref).mean(-1), (0, 0), BLUR)
    core = (diff >= CHANGE_THRESHOLD).astype(np.uint8)
    dist = cv2.distanceTransform(1 - core, cv2.DIST_L2, 5)
    alpha = np.clip(1.0 - dist / FEATHER, 0.0, 1.0)
    alpha = alpha * alpha * (3 - 2 * alpha)

    if core.any():
        kernel_size = 2 * round(FEATHER) + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        ring = cv2.dilate(core, kernel).astype(bool) & ~core.astype(bool)
        if ring.sum() > 50:
            out_lab = _to_lab(out)
            ref_lab = _to_lab(ref)
            for channel in range(3):
                out_lab[..., channel] += float(
                    ref_lab[..., channel][ring].mean()
                    - out_lab[..., channel][ring].mean()
                )
            out = _from_lab(out_lab).astype(np.float32)

    alpha = alpha[..., None]
    blended = ref * (1 - alpha) + out * alpha
    return Image.fromarray(blended.clip(0, 255).astype(np.uint8))


def _to_lab(rgb: NDArray[np.float32]) -> NDArray[np.float32]:
    return np.asarray(
        cv2.cvtColor(rgb.astype(np.uint8).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    )


def _from_lab(lab: NDArray[np.float32]) -> NDArray[np.uint8]:
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return np.asarray((rgb.clip(0, 1) * 255).round().astype(np.uint8))
