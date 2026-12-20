# SPDX-License-Identifier: Apache-2.0
"""Tests for PEFT LoRA adapter parsing, base resolution and discovery."""

import json
import math
import struct
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from omlx.exceptions import (
    AdapterError,
    ModelError,
    OMLXError,
    UnsupportedAdapterError,
)
from omlx.lora_adapter import (
    AdapterBinding,
    AdapterSource,
    BaseCandidate,
    BaseRef,
    IssueKind,
    LoraConfig,
    LoraModule,
    base_candidates,
    derive_entry,
    discover_adapters,
    match_bases,
    parse_adapter,
    parse_adapter_config,
    resolve_adapters,
)
from omlx.model_discovery import DiscoveredModel

CONFIG = "adapter_config.json"
WEIGHTS = "adapter_model.safetensors"
QWEN = "Qwen/Qwen3.8-27B"
REPO_ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def malformed():
    """Expect an AdapterError that is not the valid-but-unsupported subclass."""
    with pytest.raises(AdapterError) as caught:
        yield caught
    assert not isinstance(caught.value, UnsupportedAdapterError)


def config_bytes(drop=(), **fields):
    document = {
        "peft_type": "LORA",
        "base_model_name_or_path": QWEN,
        "r": 32,
        "lora_alpha": 64,
        **fields,
    }
    for key in drop:
        del document[key]
    return json.dumps(document).encode()


ITEMSIZE = {"F32": 4, "BF16": 2, "F16": 2}
HAND_MODULE = "model.layers.0.mlp.gate_proj"


def lora_tensors(hf_path, rank, in_features, out_features, dtype="F32"):
    """Tensor name -> (dtype, shape) for one module's lora_A and lora_B."""
    prefix = f"base_model.model.{hf_path}"
    return {
        f"{prefix}.lora_A.weight": (dtype, (rank, in_features)),
        f"{prefix}.lora_B.weight": (dtype, (out_features, rank)),
    }


def raw_header(tensors):
    """A safetensors header with contiguous offsets, and the payload size it needs."""
    header, offset = {}, 0
    for name, (dtype, shape) in tensors.items():
        size = ITEMSIZE[dtype] * math.prod(shape)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + size],
        }
        offset += size
    return header, offset


def write_raw_safetensors(path, header, payload=0):
    """Write a safetensors file by hand. ``header`` is a dict or raw header bytes."""
    blob = header if isinstance(header, bytes) else json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + bytes(payload))


def adapter_source(public_id, base_ref=QWEN, root="/adapters"):
    """A source for a directory that does not exist, so resolution can read no file."""
    path = Path(root) / public_id
    return AdapterSource(
        public_id=public_id,
        path=path,
        config=LoraConfig(base_ref, rank=4, alpha=8.0, rslora=False),
        modules=(LoraModule(HAND_MODULE, 8, 16),),
        weights_path=path / WEIGHTS,
        weight_bytes=1000,
    )


def base_candidate(model_id, *repo_ids):
    return BaseCandidate(model_id, Path("/models") / model_id, frozenset(repo_ids))


def discovered(model_id, **fields):
    fields.setdefault("model_type", "llm")
    fields.setdefault("engine_type", "batched")
    fields.setdefault("model_path", f"/models/{model_id}")
    fields.setdefault("estimated_size", 1000)
    return DiscoveredModel(model_id=model_id, **fields)


def resolve(sources, candidates, overrides=None, taken=()):
    return resolve_adapters(sources, candidates, overrides or {}, set(taken))


def bind(adapter, base_path="/models/tiny"):
    return AdapterBinding(parse_adapter(adapter), BaseRef("tiny", Path(base_path)))


BAD_FIELD_VALUES = [
    ("base_model_name_or_path", None),
    ("base_model_name_or_path", 7),
    ("base_model_name_or_path", ""),
    ("base_model_name_or_path", "  "),
    ("r", None),
    ("r", "4"),
    ("r", 4.0),
    ("r", True),
    ("r", 0),
    ("r", -1),
    ("lora_alpha", None),
    ("lora_alpha", "8"),
    ("lora_alpha", True),
    ("lora_alpha", 0),
    ("lora_alpha", -1),
    ("lora_alpha", float("nan")),
    ("lora_alpha", float("inf")),
    ("lora_alpha", float("-inf")),
    ("lora_alpha", 10**400),
]


class TestParseAdapterConfig:
    @pytest.mark.parametrize(
        ("rank", "alpha", "rslora", "scale"),
        [
            (32, 64, False, 2.0),
            (8, 4, False, 0.5),
            (64, 16, False, 0.25),
            (16, 16, True, 4.0),
            (4, 8, True, 4.0),
            (64, 16, True, 2.0),
        ],
    )
    def test_scale(self, rank, alpha, rslora, scale):
        config = parse_adapter_config(
            config_bytes(r=rank, lora_alpha=alpha, use_rslora=rslora)
        )
        assert (config.base_ref, config.rank, config.rslora) == (QWEN, rank, rslora)
        assert config.scale == pytest.approx(scale)

    def test_alpha_is_stored_as_float(self):
        config = parse_adapter_config(config_bytes(lora_alpha=64))
        assert isinstance(config.alpha, float)
        assert config.alpha == 64.0

    @pytest.mark.parametrize("bias", ["none", None])
    def test_minimal_and_explicitly_off_configs_are_the_same(self, bias):
        explicit = config_bytes(
            use_dora=False,
            use_qalora=False,
            use_rslora=False,
            fan_in_fan_out=False,
            modules_to_save=None,
            rank_pattern={},
            alpha_pattern={},
            target_parameters=None,
            bias=bias,
        )
        assert parse_adapter_config(explicit) == parse_adapter_config(config_bytes())

    def test_size_cap_is_one_mebibyte(self):
        limit = 1024 * 1024
        raw = config_bytes()
        parse_adapter_config(raw + b" " * (limit - len(raw)))
        with malformed():
            parse_adapter_config(raw + b" " * (limit + 1 - len(raw)))

    @pytest.mark.parametrize(
        ("feature", "value"),
        [
            ("use_dora", True),
            ("use_qalora", True),
            ("modules_to_save", ["lm_head"]),
            ("rank_pattern", {"q_proj": 8}),
            ("alpha_pattern", {"q_proj": 16}),
            ("layer_replication", [[0, 2]]),
            ("target_parameters", ["experts.gate_up_proj"]),
            ("fan_in_fan_out", True),
            ("bias", "all"),
            ("bias", "lora_only"),
        ],
    )
    def test_unsupported_feature(self, feature, value):
        with pytest.raises(UnsupportedAdapterError) as caught:
            parse_adapter_config(config_bytes(**{feature: value}))
        error = caught.value
        assert error.feature == feature
        assert error.details["feature"] == feature
        assert feature in error.message
        assert "merge" in error.message.lower()

    @pytest.mark.parametrize(
        "initializer",
        [
            "pissa",
            "pissa_niter_4",
            "olora",
            "loftq",
            "corda",
            "lora_ga",
            "astra",
            "unknown",
        ],
    )
    def test_base_changing_initializers_are_rejected(self, initializer):
        with pytest.raises(UnsupportedAdapterError) as caught:
            parse_adapter_config(config_bytes(init_lora_weights=initializer))
        assert caught.value.feature == "init_lora_weights"

    @pytest.mark.parametrize(
        "initializer", [True, False, "gaussian", "eva", "orthogonal", "mica", "nora"]
    )
    def test_portable_initializers_do_not_change_inference_config(self, initializer):
        assert parse_adapter_config(
            config_bytes(init_lora_weights=initializer)
        ) == parse_adapter_config(config_bytes())

    def test_alora_is_rejected_without_merge_advice(self):
        with pytest.raises(UnsupportedAdapterError) as caught:
            parse_adapter_config(config_bytes(alora_invocation_tokens=[42]))
        assert caught.value.feature == "alora_invocation_tokens"
        assert "merge" not in caught.value.message.lower()

    @pytest.mark.parametrize("peft_type", ["IA3", "LOHA", "lora"])
    def test_only_lora_peft_type_is_supported(self, peft_type):
        with pytest.raises(UnsupportedAdapterError) as caught:
            parse_adapter_config(config_bytes(peft_type=peft_type))
        assert caught.value.feature == "peft_type"

    def test_other_peft_types_need_no_lora_fields(self):
        raw = json.dumps({"peft_type": "IA3", "target_modules": ["q_proj"]}).encode()
        with pytest.raises(UnsupportedAdapterError):
            parse_adapter_config(raw)

    @pytest.mark.parametrize(
        "raw",
        [
            pytest.param(b"", id="empty"),
            pytest.param(b"{not json", id="not-json"),
            pytest.param(b'{"r": "\xff"}', id="invalid-utf8"),
            pytest.param(b"[" * 200_000, id="nested-too-deep"),
            pytest.param(b"[]", id="list"),
            pytest.param(b"null", id="null"),
            pytest.param(b'"LORA"', id="string"),
            pytest.param(config_bytes(drop=["peft_type"]), id="no-peft-type"),
            pytest.param(config_bytes(peft_type=None), id="null-peft-type"),
            pytest.param(config_bytes(peft_type=3), id="numeric-peft-type"),
            *(
                pytest.param(config_bytes(drop=[key]), id=f"no-{key}")
                for key in ("base_model_name_or_path", "r", "lora_alpha")
            ),
            *(
                pytest.param(
                    config_bytes(**{key: value}), id=f"{key}={str(value)[:12]}"
                )
                for key, value in BAD_FIELD_VALUES
            ),
        ],
    )
    def test_malformed_config(self, raw):
        with malformed():
            parse_adapter_config(raw)


class TestAdapterExceptions:
    def test_path_is_recorded_in_details(self):
        error = AdapterError("bad", Path("/adapters/pi"))
        assert error.message == "bad"
        assert error.details == {"adapter": "/adapters/pi"}

    def test_path_wins_and_the_callers_details_are_not_changed(self):
        details = {"adapter": "stale", "other": 1}
        error = AdapterError("bad", "/adapters/pi", details)
        assert error.details == {"adapter": "/adapters/pi", "other": 1}
        assert details == {"adapter": "stale", "other": 1}

    def test_no_path_leaves_the_adapter_key_out(self):
        assert "adapter" not in AdapterError("bad").details

    def test_unsupported_exposes_its_feature(self):
        error = UnsupportedAdapterError("no", "/adapters/pi", feature="use_dora")
        assert error.feature == "use_dora"
        assert error.details == {"adapter": "/adapters/pi", "feature": "use_dora"}

    def test_hierarchy(self):
        for kind in (AdapterError, UnsupportedAdapterError):
            assert issubclass(kind, AdapterError)
            assert issubclass(kind, ModelError)
            assert issubclass(kind, OMLXError)


class TestParseAdapter:
    def test_mlx_adapter_with_explicit_base(self, tmp_path):
        adapter = tmp_path / "tuned"
        adapter.mkdir()
        (adapter / CONFIG).write_text(
            json.dumps({"lora_parameters": {"rank": 3, "scale": 0.5}})
        )
        mx.save_safetensors(
            str(adapter / "adapters.safetensors"),
            {
                "model.layers.0.self_attn.o_proj.lora_a": mx.ones((8, 3)),
                "model.layers.0.self_attn.o_proj.lora_b": mx.ones((3, 6)),
            },
        )
        bases = {"base": discovered("base")}
        assert (
            discover_adapters([adapter], bases, {}).issues[0].kind
            == IssueKind.BASE_MISSING
        )
        result = discover_adapters([adapter], bases, {"tuned": "base"})
        binding = result.entries["tuned"].adapter
        assert binding.base.model_id == "base"
        assert binding.source.config.scale == 0.5
        assert binding.source.modules == (
            LoraModule("model.layers.0.self_attn.o_proj", 8, 6),
        )

    def test_reads_identity_config_and_modules(self, write_lora_adapter, tmp_path):
        adapter = write_lora_adapter(
            tmp_path / "LFM3-1.7B-pi",
            base_ref="LiquidAI/LFM3-1.7B",
            rank=4,
            alpha=16.0,
            modules={
                "model.layers.1.mlp.down_proj": (32, 8),
                "model.layers.0.mlp.gate_proj": (8, 32),
                "model.layers.0.self_attn.q_proj": (8, 6),
            },
        )

        source = parse_adapter(adapter)

        assert source.public_id == "LFM3-1.7B-pi"
        assert source.path == adapter
        assert source.weights_path == adapter / WEIGHTS
        assert source.weight_bytes == (adapter / WEIGHTS).stat().st_size
        assert source.config == LoraConfig("LiquidAI/LFM3-1.7B", 4, 16.0, False)
        assert source.modules == (
            LoraModule("model.layers.0.mlp.gate_proj", 8, 32),
            LoraModule("model.layers.0.self_attn.q_proj", 8, 6),
            LoraModule("model.layers.1.mlp.down_proj", 32, 8),
        )

    def test_modules_are_sorted_whatever_the_header_order(
        self, write_lora_adapter, tmp_path
    ):
        # safetensors.save_file sorts names itself, so the order is written by hand.
        adapter = write_lora_adapter(tmp_path / "ad", modules={})
        tensors = {}
        for layer in (2, 0, 1):
            tensors |= lora_tensors(f"model.layers.{layer}.mlp.up_proj", 4, 8, 16)
        header, payload = raw_header(tensors)
        write_raw_safetensors(adapter / WEIGHTS, header, payload)

        paths = [module.hf_path for module in parse_adapter(adapter).modules]

        assert paths == [f"model.layers.{layer}.mlp.up_proj" for layer in (0, 1, 2)]

    def test_hand_written_file_parses(self, write_lora_adapter, tmp_path):
        """The baseline the header-defect cases below are mutations of."""
        adapter = write_lora_adapter(tmp_path / "ad", modules={})
        header, payload = raw_header(lora_tensors(HAND_MODULE, 4, 8, 16))
        write_raw_safetensors(adapter / WEIGHTS, header, payload)

        assert parse_adapter(adapter).modules == (LoraModule(HAND_MODULE, 8, 16),)

    @pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
    def test_half_precision_weights_are_accepted(
        self, write_lora_adapter, tmp_path, dtype
    ):
        adapter = write_lora_adapter(tmp_path / "ad", modules={})
        tensors = {
            name: mx.zeros(shape, dtype=dtype)
            for name, (_, shape) in lora_tensors(HAND_MODULE, 4, 8, 16).items()
        }
        mx.save_safetensors(str(adapter / WEIGHTS), tensors)

        assert parse_adapter(adapter).modules == (LoraModule(HAND_MODULE, 8, 16),)

    def test_pickled_weights_beside_safetensors_are_ignored(
        self, write_lora_adapter, tmp_path
    ):
        adapter = write_lora_adapter(tmp_path / "ad")
        (adapter / "adapter_model.bin").write_bytes(b"never loaded")

        assert parse_adapter(adapter).modules

    @pytest.mark.parametrize("name", [CONFIG, WEIGHTS])
    def test_missing_file(self, write_lora_adapter, tmp_path, name):
        adapter = write_lora_adapter(tmp_path / "ad")
        (adapter / name).unlink()

        with malformed() as caught:
            parse_adapter(adapter)

        assert name in caught.value.message

    def test_pickled_weights_alone_are_unsupported(self, write_lora_adapter, tmp_path):
        adapter = write_lora_adapter(tmp_path / "ad")
        (adapter / WEIGHTS).unlink()
        (adapter / "adapter_model.bin").write_bytes(b"never loaded")

        with pytest.raises(UnsupportedAdapterError) as caught:
            parse_adapter(adapter)

        assert caught.value.feature == "weights_format"
        assert caught.value.details["adapter"] == str(adapter)

    @pytest.mark.parametrize("name", [CONFIG, WEIGHTS])
    def test_an_unreadable_file_is_an_adapter_error(
        self, write_lora_adapter, tmp_path, name
    ):
        adapter = write_lora_adapter(tmp_path / "ad")
        (adapter / name).unlink()
        (adapter / name).mkdir()

        with malformed():
            parse_adapter(adapter)

    def test_missing_directory_and_plain_file(self, tmp_path):
        plain_file = tmp_path / "file"
        plain_file.write_text("x")

        with malformed():
            parse_adapter(tmp_path / "nowhere")
        with malformed():
            parse_adapter(plain_file)

    def test_errors_name_the_adapter_directory(self, write_lora_adapter, tmp_path):
        adapter = write_lora_adapter(tmp_path / "ad", config={"r": 8})

        with malformed() as caught:
            parse_adapter(adapter)

        assert caught.value.details["adapter"] == str(adapter)

    @pytest.mark.parametrize(
        "name",
        [
            "lm_head.weight",
            "base_model.model.model.layers.0.mlp.gate_proj.lora_B.bias",
            "base_model.model.model.layers.0.mlp.gate_proj.lora_embedding_A",
            "model.layers.0.mlp.gate_proj.lora_A.weight",
        ],
    )
    def test_unexpected_tensor_name(self, write_lora_adapter, tmp_path, name):
        adapter = write_lora_adapter(
            tmp_path / "ad", tensors={name: np.zeros((4, 8), np.float32)}
        )

        with malformed() as caught:
            parse_adapter(adapter)

        assert name in caught.value.message

    @pytest.mark.parametrize(
        ("half", "shape"), [("A", (4, 8)), ("B", (16, 4))], ids=["only-A", "only-B"]
    )
    def test_a_lone_half(self, write_lora_adapter, tmp_path, half, shape):
        name = f"base_model.model.{HAND_MODULE}.lora_{half}.weight"
        adapter = write_lora_adapter(
            tmp_path / "ad", modules={}, tensors={name: np.zeros(shape, np.float32)}
        )

        with malformed():
            parse_adapter(adapter)

    def test_rank_must_match_the_config(self, write_lora_adapter, tmp_path):
        adapter = write_lora_adapter(tmp_path / "ad", rank=4, config={"r": 8})

        with malformed():
            parse_adapter(adapter)

    def test_a_and_b_must_agree_on_rank(self, write_lora_adapter, tmp_path):
        name = f"base_model.model.{HAND_MODULE}.lora_B.weight"
        adapter = write_lora_adapter(
            tmp_path / "ad",
            modules={HAND_MODULE: (8, 16)},
            tensors={name: np.zeros((16, 2), np.float32)},
        )

        with malformed():
            parse_adapter(adapter)

    @pytest.mark.parametrize("dtype", [np.float64, np.int8, np.uint8, np.int32])
    def test_unsupported_dtype(self, write_lora_adapter, tmp_path, dtype):
        name = f"base_model.model.{HAND_MODULE}.lora_A.weight"
        adapter = write_lora_adapter(
            tmp_path / "ad",
            modules={HAND_MODULE: (8, 16)},
            tensors={name: np.zeros((4, 8), dtype)},
        )

        with malformed():
            parse_adapter(adapter)

    @pytest.mark.parametrize("shape", [(4,), (1, 4, 8)], ids=["1-D", "3-D"])
    def test_weights_must_be_matrices(self, write_lora_adapter, tmp_path, shape):
        name = f"base_model.model.{HAND_MODULE}.lora_A.weight"
        adapter = write_lora_adapter(
            tmp_path / "ad",
            modules={HAND_MODULE: (8, 16)},
            tensors={name: np.zeros(shape, np.float32)},
        )

        with malformed():
            parse_adapter(adapter)

    def test_a_file_with_no_lora_weights(self, write_lora_adapter, tmp_path):
        adapter = write_lora_adapter(tmp_path / "ad", modules={})

        with malformed():
            parse_adapter(adapter)

    @pytest.mark.parametrize(
        "keep",
        [
            pytest.param(lambda size, header: 5, id="inside-the-length-prefix"),
            pytest.param(lambda size, header: 8 + header // 2, id="inside-the-header"),
            pytest.param(lambda size, header: size - 1, id="one-byte-short"),
        ],
    )
    def test_truncated_download(self, write_lora_adapter, tmp_path, keep):
        adapter = write_lora_adapter(tmp_path / "ad")
        data = (adapter / WEIGHTS).read_bytes()
        (header_len,) = struct.unpack("<Q", data[:8])
        (adapter / WEIGHTS).write_bytes(data[: keep(len(data), header_len)])

        with malformed() as caught:
            parse_adapter(adapter)

        assert "Download it again" in caught.value.message

    @pytest.mark.parametrize(
        "raw",
        [
            pytest.param(b"", id="empty-file"),
            pytest.param(struct.pack("<Q", 10_000) + b"{}", id="length-beyond-file"),
            pytest.param(struct.pack("<Q", 2**64 - 1), id="length-no-file-could-hold"),
            pytest.param(struct.pack("<Q", 15) + b"not json at all", id="not-json"),
            pytest.param(struct.pack("<Q", 2) + b"[]", id="not-an-object"),
        ],
    )
    def test_bad_safetensors_header(self, write_lora_adapter, tmp_path, raw):
        adapter = write_lora_adapter(tmp_path / "ad")
        (adapter / WEIGHTS).write_bytes(raw)

        with malformed():
            parse_adapter(adapter)

    @pytest.mark.parametrize(
        "entry",
        [
            pytest.param("not an object", id="entry-is-not-an-object"),
            pytest.param({"dtype": "F32", "shape": [4, 8]}, id="no-offsets"),
            pytest.param({"dtype": "F32", "data_offsets": [0, 128]}, id="no-shape"),
            pytest.param({"shape": [4, 8], "data_offsets": [0, 128]}, id="no-dtype"),
            pytest.param(
                {"dtype": "F32", "shape": [4, 8], "data_offsets": [0]}, id="one-offset"
            ),
            pytest.param(
                {"dtype": "F32", "shape": [4, 8], "data_offsets": [0, 10**9]},
                id="offsets-past-the-end",
            ),
            pytest.param(
                {"dtype": "F32", "shape": [4, 8], "data_offsets": [128, 0]},
                id="offsets-reversed",
            ),
            pytest.param(
                {"dtype": "F32", "shape": [4, 8], "data_offsets": [-4, 124]},
                id="negative-offset",
            ),
            pytest.param(
                {"dtype": "F32", "shape": [4, 8], "data_offsets": [0, 64]},
                id="size-does-not-fit-the-shape",
            ),
            pytest.param(
                {"dtype": "F32", "shape": [4, -8], "data_offsets": [0, 128]},
                id="negative-dimension",
            ),
            pytest.param(
                {"dtype": "F32", "shape": [4, "8"], "data_offsets": [0, 128]},
                id="string-dimension",
            ),
        ],
    )
    def test_malformed_tensor_entry(self, write_lora_adapter, tmp_path, entry):
        adapter = write_lora_adapter(tmp_path / "ad", modules={})
        header, payload = raw_header(lora_tensors(HAND_MODULE, 4, 8, 16))
        header[f"base_model.model.{HAND_MODULE}.lora_A.weight"] = entry
        write_raw_safetensors(adapter / WEIGHTS, header, payload)

        with malformed():
            parse_adapter(adapter)


class TestBinding:
    def test_status_row(self, write_lora_adapter, tmp_path):
        adapter = write_lora_adapter(tmp_path / "ad", rank=4, alpha=8.0)
        binding = AdapterBinding(
            parse_adapter(adapter), BaseRef("qwen-27b", Path("/models/qwen-27b"))
        )

        assert binding.as_status() == {
            "base_model_id": "qwen-27b",
            "rank": 4,
            "alpha": 8.0,
            "weight_bytes": (adapter / WEIGHTS).stat().st_size,
        }


class TestMatchBases:
    def test_exact_beats_family(self):
        exact = base_candidate("Qwen3.8-27B", "qwen/qwen3.8-27b")
        family = base_candidate("Qwen3.8-27B-oQ4e-mtp", "someone/qwen3.8-27b-oq4e-mtp")

        assert match_bases(QWEN, [family, exact]) == (exact,)

    def test_exact_tier_ignores_case(self):
        exact = base_candidate("anything", "qwen/qwen3.8-27b")

        assert match_bases("QWEN/qwen3.8-27B", [exact]) == (exact,)

    def test_family_tier_ignores_case(self):
        family = base_candidate("QWEN3.8-27B-OQ4E")

        assert match_bases(QWEN, [family]) == (family,)

    @pytest.mark.parametrize(
        ("model_id", "matches"),
        [
            ("Qwen3.8-27B", True),
            ("Qwen3.8-27B-oQ4e-mtp", True),
            ("qwen3.8-27b_x", True),
            ("Qwen3.8-270B", False),
            ("Qwen3.8-27Bx", False),
            ("Qwen3.8-27B.5", False),
            ("Qwen3.8-27", False),
            ("My-Qwen3.8-27B", False),
        ],
    )
    def test_family_tier_needs_a_separator_after_the_stem(self, model_id, matches):
        found = match_bases(QWEN, [base_candidate(model_id)])

        assert bool(found) is matches

    def test_a_ref_without_an_owner_still_matches_the_family(self):
        family = base_candidate("Qwen3.8-27B-4bit")

        assert match_bases("Qwen3.8-27B", [family]) == (family,)

    @pytest.mark.parametrize("base_ref", ["", "Qwen/"])
    def test_a_ref_with_no_name_matches_nothing(self, base_ref):
        odd = [base_candidate("-odd"), base_candidate("_odd"), base_candidate("odd")]

        assert match_bases(base_ref, odd) == ()

    def test_input_order_is_kept(self):
        later, earlier = (
            base_candidate("qwen3.8-27b-b"),
            base_candidate("qwen3.8-27b-a"),
        )

        assert match_bases(QWEN, [later, earlier]) == (later, earlier)


class TestResolveAdapters:
    """Sources here point at directories that do not exist."""

    def test_binds_the_single_match(self):
        pi = adapter_source("pi")
        base = base_candidate("Qwen3.8-27B", "qwen/qwen3.8-27b")

        bindings, issues = resolve([pi], [base, base_candidate("other")])

        assert issues == ()
        (binding,) = bindings
        assert binding.source is pi
        assert binding.base == BaseRef("Qwen3.8-27B", base.path)

    def test_no_match_is_base_missing(self):
        pi = adapter_source("pi")

        bindings, issues = resolve([pi], [base_candidate("Llama-3-8B", "meta/llama")])

        assert bindings == ()
        (issue,) = issues
        assert (issue.kind, issue.public_id, issue.path) == (
            IssueKind.BASE_MISSING,
            "pi",
            pi.path,
        )
        assert QWEN in issue.detail

    def test_several_matches_are_never_guessed(self):
        first, second = (
            base_candidate("qwen3.8-27b-mlx"),
            base_candidate("qwen3.8-27b-q4"),
        )

        bindings, issues = resolve([adapter_source("pi")], [first, second])

        assert bindings == ()
        (issue,) = issues
        assert issue.kind is IssueKind.BASE_AMBIGUOUS
        assert issue.candidates == ("qwen3.8-27b-mlx", "qwen3.8-27b-q4")
        assert all(name in issue.detail for name in issue.candidates)

    @pytest.mark.parametrize("base_ref", [QWEN, "Other/Unrelated-Model"])
    def test_a_valid_override_wins(self, base_ref):
        first, second = (
            base_candidate("qwen3.8-27b-mlx"),
            base_candidate("qwen3.8-27b-q4"),
        )
        overrides = {"pi": "qwen3.8-27b-q4", "someone-else": "ghost"}

        bindings, issues = resolve(
            [adapter_source("pi", base_ref)], [first, second], overrides
        )

        assert issues == ()
        assert [binding.base.model_id for binding in bindings] == ["qwen3.8-27b-q4"]

    def test_an_invalid_override_does_not_fall_back_to_matching(self):
        exact = base_candidate("Qwen3.8-27B", "qwen/qwen3.8-27b")

        bindings, issues = resolve([adapter_source("pi")], [exact], {"pi": "deleted"})

        assert bindings == ()
        (issue,) = issues
        assert issue.kind is IssueKind.OVERRIDE_INVALID
        assert "deleted" in issue.detail

    def test_an_id_held_by_a_real_model_is_a_collision(self):
        exact = base_candidate("Qwen3.8-27B", "qwen/qwen3.8-27b")

        bindings, issues = resolve(
            [adapter_source("Qwen3.8-27B")], [exact], taken={"Qwen3.8-27B"}
        )

        assert bindings == ()
        assert [issue.kind for issue in issues] == [IssueKind.ID_COLLISION]

    def test_a_colon_in_the_id_is_a_collision(self):
        exact = base_candidate("Qwen3.8-27B", "qwen/qwen3.8-27b")

        bindings, issues = resolve([adapter_source("pi:fast")], [exact])

        assert bindings == ()
        (issue,) = issues
        assert issue.kind is IssueKind.ID_COLLISION
        assert ":" in issue.detail

    def test_the_first_directory_wins_a_duplicate_basename(self):
        exact = base_candidate("Qwen3.8-27B", "qwen/qwen3.8-27b")
        first = adapter_source("pi", root="/adapters/a")
        second = adapter_source("pi", root="/adapters/b")

        bindings, issues = resolve([first, second], [exact])

        assert [binding.source for binding in bindings] == [first]
        (issue,) = issues
        assert (issue.kind, issue.path) == (IssueKind.ID_COLLISION, second.path)

    @pytest.mark.parametrize(
        ("first_ref", "first_kind", "second_ref", "candidates"),
        [
            (
                "Other/Missing-Base",
                IssueKind.BASE_MISSING,
                QWEN,
                [base_candidate("Qwen3.8-27B", "qwen/qwen3.8-27b")],
            ),
            (
                QWEN,
                IssueKind.BASE_AMBIGUOUS,
                "Other/Thing",
                [
                    base_candidate("qwen3.8-27b-mlx"),
                    base_candidate("qwen3.8-27b-q4"),
                    base_candidate("Other-Thing", "other/thing"),
                ],
            ),
        ],
        ids=["base-missing", "base-ambiguous"],
    )
    def test_an_unresolved_directory_still_holds_its_id(
        self, first_ref, first_kind, second_ref, candidates
    ):
        first = adapter_source("pi", first_ref, root="/adapters/a")
        second = adapter_source("pi", second_ref, root="/adapters/b")
        alone, _ = resolve([second], candidates)
        assert [binding.source for binding in alone] == [second]

        bindings, issues = resolve([first, second], candidates)

        assert bindings == ()
        assert [(issue.kind, issue.path) for issue in issues] == [
            (first_kind, first.path),
            (IssueKind.ID_COLLISION, second.path),
        ]

    def test_an_invalid_pin_holds_the_id_too(self):
        exact = base_candidate("Qwen3.8-27B", "qwen/qwen3.8-27b")
        first = adapter_source("pi", root="/adapters/a")
        second = adapter_source("pi", root="/adapters/b")

        bindings, issues = resolve([first, second], [exact], {"pi": "deleted"})

        assert bindings == ()
        assert [(issue.kind, issue.path) for issue in issues] == [
            (IssueKind.OVERRIDE_INVALID, first.path),
            (IssueKind.ID_COLLISION, second.path),
        ]

    def test_results_follow_source_order(self):
        exact = base_candidate("Qwen3.8-27B", "qwen/qwen3.8-27b")
        sources = [
            adapter_source("a-ok"),
            adapter_source("b-missing", "Other/Thing"),
            adapter_source("c-ok"),
            adapter_source("d-missing", "Other/Thing"),
        ]

        bindings, issues = resolve(sources, [exact])

        assert [binding.source.public_id for binding in bindings] == ["a-ok", "c-ok"]
        assert [issue.public_id for issue in issues] == ["b-missing", "d-missing"]


NON_BASES = {
    "helper": discovered("drafter", is_helper=True),
    "gguf": discovered("gguf-folder", model_format="gguf"),
    "embedding": discovered("emb", model_type="embedding", engine_type="embedding"),
    "reranker": discovered("rank", model_type="reranker", engine_type="reranker"),
    "speech-to-text": discovered(
        "stt", model_type="audio_stt", engine_type="audio_stt"
    ),
    "text-to-speech": discovered(
        "tts", model_type="audio_tts", engine_type="audio_tts"
    ),
    "image": discovered("img", model_type="image", engine_type="image"),
    "decision": discovered("dec", model_type="decision", engine_type="decision"),
    "chat-type-on-a-non-chat-engine": discovered(
        "odd-engine", model_type="llm", engine_type="embedding"
    ),
    "non-chat-type-on-a-chat-engine": discovered(
        "odd-type", model_type="embedding", engine_type="batched"
    ),
}


class TestBaseCandidates:
    def test_chat_models_in_input_order(self):
        models = [
            discovered("b-llm"),
            discovered("a-vlm", model_type="vlm", engine_type="vlm"),
        ]

        assert [c.model_id for c in base_candidates(models)] == ["b-llm", "a-vlm"]

    @pytest.mark.parametrize("excluded", NON_BASES.values(), ids=list(NON_BASES))
    def test_what_cannot_serve_chat_is_not_a_base(self, excluded):
        chat = discovered("chat")

        assert [c.model_id for c in base_candidates([excluded, chat])] == ["chat"]

    def test_adapter_entries_are_not_bases(self, write_lora_adapter, tmp_path):
        base = discovered("base")
        entry = derive_entry(base, bind(write_lora_adapter(tmp_path / "pi")))

        assert [c.model_id for c in base_candidates([base, entry])] == ["base"]

    def test_repo_ids_come_from_the_directory_and_the_hub_id(self):
        local = discovered("Qwen3.8-27B", model_path="/models/Qwen/Qwen3.8-27B")
        cached = discovered(
            "snapshot",
            model_path="/hub/models--Org--Name/snapshots/abc123",
            source_type="hf_cache",
            source_repo_id="Org/Name",
        )

        first, second = base_candidates([local, cached])

        assert first.path == Path("/models/Qwen/Qwen3.8-27B")
        assert first.repo_ids == frozenset({"qwen/qwen3.8-27b"})
        assert second.path == Path("/hub/models--Org--Name/snapshots/abc123")
        assert "org/name" in second.repo_ids

    def test_a_base_in_an_owner_directory_is_an_exact_match(self):
        models = [
            discovered("Qwen3.8-27B", model_path="/models/Qwen/Qwen3.8-27B"),
            discovered(
                "Qwen3.8-27B-oQ4e", model_path="/models/mlx-community/Qwen3.8-27B-oQ4e"
            ),
        ]

        found = match_bases(QWEN, base_candidates(models))

        assert [candidate.model_id for candidate in found] == ["Qwen3.8-27B"]


QWEN_DIR = "/models/Qwen/Qwen3.8-27B"


class TestDiscoverAdapters:
    def test_the_entry_serves_the_adapter_over_the_base(
        self, write_lora_adapter, tmp_path
    ):
        base = discovered(
            "qwen-base",
            model_path=QWEN_DIR,
            estimated_size=1000,
            text_only_size=600,
            thinking_default=True,
            source_type="hf_cache",
            source_repo_id="mlx-community/qwen-base",
            config_model_type="qwen3_5",
            model_context_length=262144,
        )
        adapter = write_lora_adapter(tmp_path / "qwen-pi")
        weight_bytes = (adapter / WEIGHTS).stat().st_size

        result = discover_adapters([adapter], {"qwen-base": base}, {})

        assert result.issues == ()
        entry = result.entries["qwen-pi"]
        assert entry.model_id == "qwen-pi"
        assert entry.model_path == QWEN_DIR
        assert entry.estimated_size == 1000 + weight_bytes
        assert entry.text_only_size == 600 + weight_bytes
        assert entry.source_repo_id is None
        assert entry.source_type == "local"
        assert entry.thinking_default is False
        assert entry.adapter is not None
        assert entry.adapter.base == BaseRef("qwen-base", Path(QWEN_DIR))
        assert (entry.model_type, entry.engine_type) == ("llm", "batched")
        assert (entry.config_model_type, entry.model_context_length) == (
            "qwen3_5",
            262144,
        )

    def test_the_entry_is_never_a_helper(self, write_lora_adapter, tmp_path):
        helper_base = discovered("drafter", is_helper=True)

        entry = derive_entry(helper_base, bind(write_lora_adapter(tmp_path / "pi")))

        assert entry.is_helper is False
        assert helper_base.is_helper is True

    def test_the_base_entry_is_left_alone(self, write_lora_adapter, tmp_path):
        base = discovered("qwen-base", model_path=QWEN_DIR, source_repo_id="a/b")

        discover_adapters(
            [write_lora_adapter(tmp_path / "pi")], {"qwen-base": base}, {}
        )

        assert base.model_id == "qwen-base"
        assert base.adapter is None
        assert base.estimated_size == 1000
        assert base.source_repo_id == "a/b"

    @pytest.mark.parametrize(
        ("base_value", "expected"), [(True, False), (False, False), (None, None)]
    )
    def test_thinking_default(self, write_lora_adapter, tmp_path, base_value, expected):
        base = discovered("qwen-base", model_path=QWEN_DIR, thinking_default=base_value)

        result = discover_adapters(
            [write_lora_adapter(tmp_path / "pi")], {"qwen-base": base}, {}
        )

        assert result.entries["pi"].thinking_default is expected

    def test_text_only_size_stays_zero_when_the_base_has_none(
        self, write_lora_adapter, tmp_path
    ):
        base = discovered("qwen-base", model_path=QWEN_DIR, text_only_size=0)

        result = discover_adapters(
            [write_lora_adapter(tmp_path / "pi")], {"qwen-base": base}, {}
        )

        assert result.entries["pi"].text_only_size == 0

    def test_an_adapter_never_replaces_a_real_model(self, write_lora_adapter, tmp_path):
        base = discovered("qwen-base", model_path=QWEN_DIR)

        result = discover_adapters(
            [write_lora_adapter(tmp_path / "qwen-base")], {"qwen-base": base}, {}
        )

        assert result.entries == {}
        assert [(i.kind, i.public_id) for i in result.issues] == [
            (IssueKind.ID_COLLISION, "qwen-base")
        ]
        assert base.adapter is None

    def test_downloading_a_base_does_not_hand_an_id_to_another_directory(
        self, write_lora_adapter, tmp_path
    ):
        first = write_lora_adapter(tmp_path / "a" / "pi", base_ref="Other/Thing")
        second = write_lora_adapter(tmp_path / "b" / "pi")
        models = {"qwen-base": discovered("qwen-base", model_path=QWEN_DIR)}

        before = discover_adapters([first, second], models, {})
        models["other-base"] = discovered(
            "other-base", model_path="/models/Other/Thing"
        )
        after = discover_adapters([first, second], models, {})

        assert before.entries == {}
        assert [(issue.path, issue.kind) for issue in before.issues] == [
            (first, IssueKind.BASE_MISSING),
            (second, IssueKind.ID_COLLISION),
        ]
        assert after.entries["pi"].adapter.source.path == first
        assert [(issue.path, issue.kind) for issue in after.issues] == [
            (second, IssueKind.ID_COLLISION)
        ]

    @pytest.mark.parametrize("unsupported", [False, True])
    def test_broken_adapter_does_not_hand_its_id_to_another_directory(
        self, write_lora_adapter, tmp_path, unsupported
    ):
        first = write_lora_adapter(tmp_path / "a" / "pi")
        second = write_lora_adapter(tmp_path / "b" / "pi")
        models = {"qwen-base": discovered("qwen-base", model_path=QWEN_DIR)}
        assert (
            discover_adapters([first, second], models, {})
            .entries["pi"]
            .adapter.source.path
            == first
        )

        if unsupported:
            write_lora_adapter(first, config={"use_dora": True})
        else:
            (first / WEIGHTS).write_bytes(b"truncated")

        result = discover_adapters([first, second], models, {})
        assert not result.entries
        assert [(issue.path, issue.kind) for issue in result.issues] == [
            (first, IssueKind.UNSUPPORTED if unsupported else IssueKind.MALFORMED),
            (second, IssueKind.ID_COLLISION),
        ]

    def test_an_override_pins_one_of_two_matching_bases(
        self, write_lora_adapter, tmp_path
    ):
        models = {
            "qwen3.8-27b-a": discovered("qwen3.8-27b-a", model_path="/models/a"),
            "qwen3.8-27b-b": discovered("qwen3.8-27b-b", model_path="/models/b"),
        }
        adapter = write_lora_adapter(tmp_path / "pi")

        ambiguous = discover_adapters([adapter], models, {})
        pinned = discover_adapters([adapter], models, {"pi": "qwen3.8-27b-b"})

        assert ambiguous.entries == {}
        assert [i.kind for i in ambiguous.issues] == [IssueKind.BASE_AMBIGUOUS]
        assert pinned.entries["pi"].model_path == "/models/b"

    def test_bad_directories_become_issues_and_never_raise(
        self, write_lora_adapter, tmp_path
    ):
        base = discovered("qwen-base", model_path=QWEN_DIR)
        good = write_lora_adapter(tmp_path / "a-good")
        no_config = write_lora_adapter(tmp_path / "b-no-config")
        (no_config / CONFIG).unlink()
        dora = write_lora_adapter(tmp_path / "c-dora", config={"use_dora": True})
        garbage = write_lora_adapter(tmp_path / "d-garbage")
        (garbage / WEIGHTS).write_bytes(b"garbage")
        pickled = write_lora_adapter(tmp_path / "e-pickled")
        (pickled / WEIGHTS).unlink()
        (pickled / "adapter_model.bin").write_bytes(b"never loaded")
        nowhere = tmp_path / "f-nowhere"
        directories = [good, no_config, dora, garbage, pickled, nowhere]

        result = discover_adapters(directories, {"qwen-base": base}, {})

        assert list(result.entries) == ["a-good"]
        assert {issue.public_id: issue.kind for issue in result.issues} == {
            "b-no-config": IssueKind.MALFORMED,
            "c-dora": IssueKind.UNSUPPORTED,
            "d-garbage": IssueKind.MALFORMED,
            "e-pickled": IssueKind.UNSUPPORTED,
            "f-nowhere": IssueKind.MALFORMED,
        }
        assert all(issue.path == tmp_path / issue.public_id for issue in result.issues)
        assert all(issue.detail for issue in result.issues)

    def test_the_detail_of_an_unsupported_adapter_names_the_feature(
        self, write_lora_adapter, tmp_path
    ):
        dora = write_lora_adapter(tmp_path / "dora", config={"use_dora": True})

        (issue,) = discover_adapters([dora], {}, {}).issues

        assert "use_dora" in issue.detail

    def test_parse_issues_come_before_resolution_issues(
        self, write_lora_adapter, tmp_path
    ):
        no_base = write_lora_adapter(tmp_path / "a-no-base", base_ref="Other/Thing")
        broken = write_lora_adapter(tmp_path / "b-broken")
        (broken / CONFIG).unlink()
        base = discovered("qwen-base", model_path=QWEN_DIR)

        result = discover_adapters([no_base, broken], {"qwen-base": base}, {})

        assert [(i.public_id, i.kind) for i in result.issues] == [
            ("b-broken", IssueKind.MALFORMED),
            ("a-no-base", IssueKind.BASE_MISSING),
        ]


@pytest.mark.parametrize(
    ("target", "forbidden"),
    [
        ("omlx.model_discovery", ("omlx.lora_adapter",)),
        (
            "omlx.lora_adapter",
            ("omlx.model_discovery", "mlx_vlm.trainer", "mlx_lm.tuner"),
        ),
    ],
)
def test_import_boundaries(target, forbidden):
    code = (
        "import sys\n"
        f"import {target}\n"
        f"loaded = sorted(n for n in sys.modules if n.startswith({forbidden!r}))\n"
        "print(loaded)\n"
        "sys.exit(bool(loaded))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr
