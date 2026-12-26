# SPDX-License-Identifier: Apache-2.0
"""Install native MLX affine experts before mlx-vlm's one-bit replacement."""

import mlx.nn as nn
from mlx_vlm.quantization.one_bit import _quantization_for_path, replace_one_bit_modules


def replace_one_bit_experts(model, quantization, weights=None):
    """Handle stacked expert weights that mlx-vlm's dense-only loader rejects."""
    if weights is None or quantization.get("bits") != 1:
        return replace_one_bit_modules(model, quantization, weights)

    def predicate(path, module):
        weight = weights.get(f"{path}.weight")
        if weight is None or weight.ndim != 3 or f"{path}.scales" not in weights:
            return False
        params = _quantization_for_path(quantization, path, model)
        if params.get("bits") == 1 and params.get("mode", "affine") == "affine":
            return params
        return False

    nn.quantize(model, class_predicate=predicate)
    return replace_one_bit_modules(model, quantization, weights)
