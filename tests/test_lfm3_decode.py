# SPDX-License-Identifier: Apache-2.0
"""LFM3 single-token decode with a populated convolution cache."""

import mlx.core as mx
import pytest
from mlx_vlm.models.lfm3.config import ModelConfig
from mlx_vlm.models.lfm3.language import LanguageModel

from omlx.patches.lfm3_decode import apply_lfm3_decode_patch


@pytest.fixture
def model():
    return LanguageModel(
        ModelConfig(
            num_hidden_layers=1,
            layer_types=["conv"],
            hidden_size=64,
            intermediate_size=128,
            vocab_size=64,
        )
    )


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_decode_matches_stock_after_prefill(model, dtype):
    model.set_dtype(dtype)
    prompts = mx.array([[1, 2, 3, 4], [5, 6, 7, 8]])

    def generate():
        cache = model.make_cache()
        logits = model(prompts, cache=cache).logits
        for _ in range(8):
            token = mx.argmax(logits[:, -1], axis=-1, keepdims=True)
            logits = model(token, cache=cache).logits
        mx.eval(logits, cache[0][0])
        return logits, cache[0][0]

    expected, state = generate()
    apply_lfm3_decode_patch(model)
    actual, next_state = generate()
    assert mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item()
    assert mx.array_equal(next_state.view(mx.uint16), state.view(mx.uint16)).item()


def test_masked_step_preserves_speculation_snapshot(model):
    model.set_dtype(mx.bfloat16)
    apply_lfm3_decode_patch(model)
    cache = model.make_cache()[0]
    state = mx.ones((2, 6, 64), dtype=mx.bfloat16)
    cache[0] = state
    cache.prepare(lengths=[1, 0])
    sink = []
    model.layers[0].conv(
        mx.ones((2, 1, 64), dtype=mx.bfloat16), cache.make_mask(1), cache, sink
    )
    [(layer, previous, padding, lengths, inputs)] = sink
    assert layer == 0 and padding is None
    assert lengths.tolist() == [1, 0]
    assert cache.lengths.tolist() == [0, -1]
    assert mx.array_equal(previous, state).item()
    assert mx.array_equal(cache[0][1], state[1]).item()
    assert mx.array_equal(cache[0][0, -1], inputs[0, 0]).item()
