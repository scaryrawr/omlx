# SPDX-License-Identifier: Apache-2.0
"""Checks for local weight compression and MLX streaming reads."""

import json
import os

import mlx.core as mx
import numpy as np
import pytest

from omlx.model_discovery import estimate_model_size
from omlx.patches.compressed_weights import BaseWeights, load
from omlx.patches.deepseek_v41.loading import _load_shard
from omlx.weight_storage import (
    change_storage,
    open_weights,
    require_standard_weights,
    storage_info,
)


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "model.safetensors"
    (tmp_path / "config.json").write_text('{"model_type":"llama"}')
    mx.save_safetensors(
        str(path),
        {
            "layer.weight": mx.arange(3072 * 2048)
            .reshape(3072, 2048)
            .astype(mx.bfloat16),
            "mtp.test": mx.array([2, 3, 4], mx.uint8),
        },
        metadata={"format": "mlx"},
    )
    return path


def test_shared_shard_keeps_load_filters_and_detects_replacement(checkpoint):
    folder = checkpoint.parent
    first = BaseWeights(folder, ())
    partial = first.run(lambda: _load_shard(checkpoint, ("mtp.",)))
    second = BaseWeights(folder, (), [first])
    full = second.run(lambda: _load_shard(checkpoint))
    assert list(partial) == ["layer.weight"]
    assert full["mtp.test"].tolist() == [2, 3, 4]
    assert np.shares_memory(
        np.asarray(partial["layer.weight"].view(mx.uint16)),
        np.asarray(full["layer.weight"].view(mx.uint16)),
    )
    full["layer.weight"][0, 0] = 17
    assert partial["layer.weight"][0, 0].item() == 0
    replacement = folder / "new.safetensors"
    mx.save_safetensors(str(replacement), {"layer.weight": mx.array([42])})
    replacement.replace(checkpoint)
    assert first.buffers(current=True) == {}
    third = BaseWeights(folder, (), [first, second])
    assert third.run(lambda: load(checkpoint))["layer.weight"].tolist() == [42]


def test_model_round_trip_and_partial_load(checkpoint):
    folder = checkpoint.parent
    original = checkpoint.read_bytes()
    estimate = estimate_model_size(folder)
    expected = mx.load(str(checkpoint))
    mx.eval(expected)
    result = change_storage(folder, "compress")
    assert result == dict(
        stored=checkpoint.stat().st_size, original=len(original), packed=1, shards=1
    )
    assert result["stored"] < len(original)
    assert estimate_model_size(folder) == estimate
    assert (
        change_storage(folder, "compress") == change_storage(folder, "verify") == result
    )
    with pytest.raises(ValueError, match="Decompress"):
        require_standard_weights(folder)
    with open_weights(checkpoint) as reader:
        reader.seek(-5, os.SEEK_END)
        assert reader.read(10) == original[-5:]
        reader.seek(12345)
        assert reader.read(7_000_000) == original[12345:7012345]
    loaded, metadata = load(checkpoint, return_metadata=True)
    assert metadata == {"format": "mlx"}
    assert loaded["mtp.test"].tolist() == [2, 3, 4]
    partial = _load_shard(checkpoint, ("mtp.",))
    assert list(partial) == ["layer.weight"]
    assert mx.array_equal(partial["layer.weight"], expected["layer.weight"]).item()
    change_storage(folder, "decompress")
    assert checkpoint.read_bytes() == original
    assert storage_info(folder)["packed"] == 0


@pytest.mark.parametrize("offset", [40, -1])
def test_damage_is_reported_without_replacing_shard(checkpoint, offset):
    change_storage(checkpoint.parent, "compress")
    damaged = bytearray(checkpoint.read_bytes())
    damaged[offset] ^= 1
    checkpoint.write_bytes(damaged)
    for action in ("verify", "decompress"):
        with pytest.raises(ValueError, match="index|block"):
            change_storage(checkpoint.parent, action)
        assert checkpoint.read_bytes() == damaged
        assert list(checkpoint.parent.glob(".omlx-*")) == []


def test_replace_failure_leaves_original_intact(checkpoint, monkeypatch):
    original = checkpoint.read_bytes()

    def fail(src, dst):
        raise OSError("read-only volume")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="read-only volume"):
        change_storage(checkpoint.parent, "compress")
    assert checkpoint.read_bytes() == original
    assert list(checkpoint.parent.glob(".omlx-*")) == []


def test_mixed_blocks_and_batch_boundaries(tmp_path, monkeypatch):
    monkeypatch.setattr("omlx.patches.compressed_weights._BATCH", 4096)
    (tmp_path / "config.json").write_text("{}")
    file = tmp_path / "model.safetensors"
    noise = np.random.default_rng(42).integers(0, 256, size=5 << 20, dtype=np.uint8)
    weights = {
        "a": mx.array(noise),
        "b": mx.zeros((2048, 1024), mx.bfloat16),
        "c": mx.array([6, 7, 8]),
        "d": mx.array([10]),
    }
    mx.save_safetensors(str(file), weights)
    assert change_storage(tmp_path, "compress")["packed"] == 1
    loaded = load(str(file))
    assert loaded.keys() == weights.keys()
    for key, original in weights.items():
        assert mx.array_equal(loaded[key], original).item()


def test_mmap_tables_links_and_incompressible_weights_are_preserved(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    table = tmp_path / "model-1.safetensors"
    dense = tmp_path / "model-2.safetensors"
    mx.save_safetensors(
        str(table), {"ple.ngram_embedding.shards.0.weight": mx.zeros((1024, 128))}
    )
    data = np.random.default_rng(12).integers(0, 256, size=(1024, 128), dtype=np.uint8)
    mx.save_safetensors(str(dense), {"packed": mx.array(data)})
    (tmp_path / "model-3.safetensors").symlink_to(table)
    before = [p.read_bytes() for p in (table, dense)]
    info = change_storage(tmp_path, "compress")
    assert (info["shards"], info["packed"]) == (2, 0)
    assert [p.read_bytes() for p in (table, dense)] == before


@pytest.mark.parametrize(
    "key",
    [
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.0.scales",
        "model.layers.0.engram_layer.multi_head_embedding.embedding.biases",
        "layers.0.engram.embed.0.weight",
    ],
)
def test_sparse_tables_protect_entire_shared_shard(checkpoint, key):
    path = checkpoint.parent / "model-2.safetensors"
    mx.save_safetensors(
        str(path), {key: mx.zeros((128, 64)), "proj.weight": mx.zeros((128, 64))}
    )
    before = path.read_bytes()
    result = change_storage(path.parent, "compress")
    assert result["packed"] == 1
    assert path.read_bytes() == before


def test_declared_engram_sidecars_stay_mappable(checkpoint):
    folder = checkpoint.parent
    spec = {
        "weight_file": "model-1.safetensors",
        "scale_file": "model-2.safetensors",
        "weight_key": "custom",
        "scale_key": "scale",
    }
    (folder / "config.json").write_text(
        json.dumps({"omlx_deepseek_v41": {"engram_tables": {"lookup": spec}}})
    )
    for name in ("weight", "scale"):
        mx.save_safetensors(
            str(folder / spec[name + "_file"]),
            {spec[name + "_key"]: mx.zeros((128, 64))},
        )
    result = change_storage(folder, "compress")
    assert result["packed"] == 1
    for name in ("weight", "scale"):
        assert mx.load(str(folder / spec[name + "_file"]))[
            spec[name + "_key"]
        ].shape == (128, 64)
