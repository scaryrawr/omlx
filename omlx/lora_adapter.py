# SPDX-License-Identifier: Apache-2.0
"""PEFT and MLX LoRA adapters served as extra model entries.

An adapter directory is read from its config and its safetensors header only and bound
to a local base model. The engine applies it with omlx.lora_adapters.apply_adapter.
Parsing and resolution are pure and never touch MLX arrays.

mlx_vlm.trainer and mlx_lm.tuner are not imported: each costs 1 to 2 s.
omlx.model_discovery is imported for typing only and never imports this module at
runtime, so the two cannot form an import cycle.
"""

from __future__ import annotations

import dataclasses
import enum
import json
import math
import os
import re
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Protocol, TypeGuard

from .exceptions import AdapterError, UnsupportedAdapterError

if TYPE_CHECKING:
    from .model_discovery import DiscoveredModel, HfCacheEntry

ADAPTER_CONFIG_NAME = "adapter_config.json"
ADAPTER_WEIGHTS_NAME = "adapter_model.safetensors"
MLX_WEIGHTS = "adapters.safetensors"
MLX_KEY = re.compile(r"^(?P<path>.+)\.lora_(?P<half>[ab])$")
_PICKLED_WEIGHTS_NAME = "adapter_model.bin"

_MAX_CONFIG_BYTES = 1 << 20
_MAX_HEADER_BYTES = 100 << 20
_DTYPE_BYTES = {"F32": 4, "BF16": 2, "F16": 2}
_TENSOR_KEY = re.compile(
    r"base_model\.model\.(?P<path>.+)\.lora_(?P<half>[AB])\.weight"
)
_LANGUAGE_PREFIX = r"(?:model\.)?(?:language_model\.(?:model\.)?)?"
ROUTED_DOWN = re.compile(
    rf"{_LANGUAGE_PREFIX}layers\.\d+\.(?:mlp\.)?experts\.down_proj"
)
_UNSUPPORTED_WHEN_TRUTHY = (
    "use_dora",
    "use_qalora",
    "modules_to_save",
    "rank_pattern",
    "alpha_pattern",
    "layer_replication",
    "fan_in_fan_out",
)
_BASE_MODEL_TYPES = frozenset({"llm", "vlm"})
_BASE_ENGINE_TYPES = frozenset({"batched", "vlm"})
_MERGE_FIX = "Merge it with peft merge_and_unload and serve the merged model."


@dataclass(frozen=True)
class LoraConfig:
    base_ref: str  # adapter_config.base_model_name_or_path. A match key only.
    rank: int
    alpha: float
    rslora: bool
    target_parameters: tuple[str, ...] = ()
    mlx_format: bool = False

    @property
    def weights_name(self) -> str:
        return MLX_WEIGHTS if self.mlx_format else ADAPTER_WEIGHTS_NAME

    @property
    def scale(self) -> float:
        """alpha / sqrt(rank) when rslora else alpha / rank (PEFT)."""
        return self.alpha / (math.sqrt(self.rank) if self.rslora else self.rank)


@dataclass(frozen=True)
class LoraModule:
    """One targeted module, read from the safetensors header only."""

    hf_path: str  # "model.language_model.layers.3.mlp.gate_proj"
    in_features: int  # lora_A.weight shape [r, in]
    out_features: int  # lora_B.weight shape [out, r]


@dataclass(frozen=True)
class _RoutedModule(LoraModule):
    experts: int


@dataclass(frozen=True)
class AdapterSource:
    """A structurally valid adapter directory. Not yet bound to a base."""

    public_id: str  # directory basename; never contains ":" (profiles own ":")
    path: Path
    config: LoraConfig
    modules: tuple[LoraModule, ...]
    weights_path: Path
    weight_bytes: int  # file size == resident bytes (tensors stay as shipped)


@dataclass(frozen=True)
class BaseRef:
    model_id: str
    path: Path  # physical weights directory of the base


@dataclass(frozen=True)
class AdapterBinding:
    """Adapter plus resolved base. The only adapter type an engine ever receives.

    There is no Optional base. An unresolved adapter is an AdapterIssue and never
    becomes an entry, so no engine can see a half-bound adapter.
    """

    source: AdapterSource
    base: BaseRef

    def as_status(self) -> dict[str, Any]:
        """{"base_model_id", "rank", "alpha", "weight_bytes"} for get_status() rows."""
        return {
            "base_model_id": self.base.model_id,
            "rank": self.source.config.rank,
            "alpha": self.source.config.alpha,
            "weight_bytes": self.source.weight_bytes,
        }


class IssueKind(enum.Enum):
    UNSUPPORTED = "unsupported"  # valid PEFT, feature we do not apply
    MALFORMED = "malformed"  # unreadable, missing weights, bad tensors or shapes
    BASE_MISSING = "base_missing"
    BASE_AMBIGUOUS = "base_ambiguous"
    OVERRIDE_INVALID = "override_invalid"  # persisted override names no usable base
    ID_COLLISION = "id_collision"  # id taken by a real model or an earlier adapter


@dataclass(frozen=True)
class AdapterIssue:
    """Why an adapter directory is not served. It never becomes an entry."""

    public_id: str
    path: Path
    kind: IssueKind
    detail: str  # operator-facing: says what to download, pin or merge
    candidates: tuple[str, ...] = ()  # BASE_AMBIGUOUS: the model ids to choose from


class ModelLike(Protocol):
    """The slice of DiscoveredModel and EngineEntry that base matching reads."""

    @property
    def model_id(self) -> str: ...
    @property
    def model_path(self) -> str: ...
    @property
    def source_repo_id(self) -> str | None: ...
    @property
    def is_helper(self) -> bool: ...
    @property
    def model_type(self) -> str: ...
    @property
    def engine_type(self) -> str: ...
    @property
    def model_format(self) -> str | None: ...
    @property
    def adapter(self) -> object | None: ...


@dataclass(frozen=True)
class BaseCandidate:
    """What resolution needs to know about a local base, nothing more."""

    model_id: str
    path: Path
    repo_ids: frozenset[str]  # lowercased: source_repo_id and "<parent>/<name>" of path


@dataclass(frozen=True)
class AdapterDiscovery:
    """Derived entries by public id, plus the adapters that could not be served."""

    entries: dict[str, DiscoveredModel]
    issues: tuple[AdapterIssue, ...]


def _clip(value: object, limit: int = 120) -> str:
    text = repr(value)
    return text if len(text) <= limit else f"{text[: limit - 3]}..."


def _is_int(value: object) -> TypeGuard[int]:
    """True for an int that is not a bool; JSON true must not pass as a count."""
    return isinstance(value, int) and not isinstance(value, bool)


def _unsupported(feature: str, problem: str | None = None) -> UnsupportedAdapterError:
    problem = problem or f"The adapter uses {feature}, which oMLX does not apply."
    return UnsupportedAdapterError(f"{problem} {_MERGE_FIX}", feature=feature)


def _positive_float(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        alpha = math.nan
    else:
        try:
            alpha = float(value)
        except OverflowError:
            alpha = math.inf
    if not math.isfinite(alpha) or alpha <= 0:
        raise AdapterError(
            f"{ADAPTER_CONFIG_NAME} needs {field} to be a positive finite number."
        )
    return alpha


def parse_adapter_config(raw: bytes) -> LoraConfig:
    """adapter_config.json bytes -> LoraConfig. Shared with the downloader card.

    Raises UnsupportedAdapterError for a valid config oMLX does not apply, and
    AdapterError for one that is malformed. base_model_name_or_path is a match key
    only. It is never opened or fetched.
    """
    if len(raw) > _MAX_CONFIG_BYTES:
        raise AdapterError(f"{ADAPTER_CONFIG_NAME} is larger than 1 MiB.")
    try:
        document = json.loads(raw)
    except (ValueError, RecursionError) as error:
        raise AdapterError(f"{ADAPTER_CONFIG_NAME} is not valid JSON.") from error
    if not isinstance(document, dict):
        raise AdapterError(f"{ADAPTER_CONFIG_NAME} must hold a JSON object.")

    if "peft_type" not in document and "lora_parameters" in document:
        if document.get("fine_tune_type", "lora") != "lora":
            raise _unsupported("fine_tune_type")
        params = document["lora_parameters"]
        if not isinstance(params, dict):
            raise AdapterError("lora_parameters must be an object.")
        rank = params.get("rank")
        if not _is_int(rank) or rank <= 0:
            raise AdapterError("lora_parameters.rank must be a positive integer.")
        base = document.get("model") or document.get("base_model_name_or_path") or ""
        if not isinstance(base, str):
            raise AdapterError("The MLX base model must be a string.")
        scale = _positive_float(params.get("scale"), "lora_parameters.scale")
        return LoraConfig(base, rank, scale * rank, False, mlx_format=True)

    peft_type = document.get("peft_type")
    if not isinstance(peft_type, str):
        raise AdapterError(f"{ADAPTER_CONFIG_NAME} has no peft_type.")
    if peft_type != "LORA":
        raise _unsupported(
            "peft_type",
            f"The adapter has peft_type {_clip(peft_type)}, "
            "and oMLX applies only LORA.",
        )
    for key in _UNSUPPORTED_WHEN_TRUTHY:
        if document.get(key):
            raise _unsupported(key)
    if document.get("alora_invocation_tokens") is not None:
        raise UnsupportedAdapterError(
            "oMLX does not support aLoRA's token-triggered activation.",
            feature="alora_invocation_tokens",
        )
    if document.get("bias") not in (None, "none"):
        raise _unsupported("bias")

    initializer = document.get("init_lora_weights", True)
    if not isinstance(initializer, bool) and initializer not in (
        "gaussian",
        "eva",
        "orthogonal",
        "mica",
        "nora",
    ):
        raise UnsupportedAdapterError(
            f"oMLX cannot apply init_lora_weights={_clip(initializer)} "
            "as a standalone delta on the original base. Use a standard "
            "LoRA export that does not require changing the base weights.",
            feature="init_lora_weights",
        )

    targets = document.get("target_parameters")
    if targets is None:
        targets = []
    if not isinstance(targets, list) or not all(
        isinstance(path, str) and ROUTED_DOWN.fullmatch(path) for path in targets
    ):
        raise _unsupported("target_parameters")
    if len(set(targets)) != len(targets):
        raise AdapterError("target_parameters contains duplicate expert projections.")

    base_ref = document.get("base_model_name_or_path")
    if not isinstance(base_ref, str) or not base_ref.strip():
        raise AdapterError(
            f"{ADAPTER_CONFIG_NAME} needs base_model_name_or_path "
            "to be a non-empty string."
        )
    rank = document.get("r")
    if not _is_int(rank) or rank <= 0:
        raise AdapterError(f"{ADAPTER_CONFIG_NAME} needs r to be a positive integer.")
    return LoraConfig(
        base_ref=base_ref,
        rank=rank,
        alpha=_positive_float(document.get("lora_alpha"), "lora_alpha"),
        rslora=bool(document.get("use_rslora")),
        target_parameters=tuple(targets),
    )


def _read_config(path: Path) -> bytes:
    try:
        with path.open("rb") as handle:
            return handle.read(_MAX_CONFIG_BYTES + 1)
    except FileNotFoundError as error:
        raise AdapterError(f"{path.name} is missing.") from error
    except OSError as error:
        raise AdapterError(
            f"Cannot read {path.name}: {error.strerror or error}."
        ) from error


def _read_header(handle: BinaryIO) -> tuple[dict[str, Any], int]:
    """The safetensors JSON header and the offset where tensor data starts."""
    prefix = handle.read(8)
    header_len = int.from_bytes(prefix, "little")
    if len(prefix) < 8 or header_len > _MAX_HEADER_BYTES:
        raise AdapterError(
            f"{ADAPTER_WEIGHTS_NAME} is truncated or has an invalid header. "
            "Download it again."
        )
    raw = handle.read(header_len)
    if len(raw) < header_len:
        raise AdapterError(f"{ADAPTER_WEIGHTS_NAME} is truncated. Download it again.")
    try:
        header = json.loads(raw)
    except (ValueError, RecursionError) as error:
        raise AdapterError(
            f"{ADAPTER_WEIGHTS_NAME} has an unreadable header."
        ) from error
    if not isinstance(header, dict):
        raise AdapterError(f"{ADAPTER_WEIGHTS_NAME} has an unreadable header.")
    return header, 8 + header_len


def _read_weights_header(path: Path) -> tuple[dict[str, Any], int, int]:
    """(header, data offset, file size), all from one open handle."""
    try:
        with path.open("rb") as handle:
            stat = os.fstat(handle.fileno())
            header, data_start = _read_header(handle)
    except FileNotFoundError as error:
        if os.path.isfile(path.with_name(_PICKLED_WEIGHTS_NAME)):
            raise UnsupportedAdapterError(
                f"The adapter ships {_PICKLED_WEIGHTS_NAME}, and oMLX never loads "
                f"pickled weights. Re-save it as {ADAPTER_WEIGHTS_NAME}.",
                feature="weights_format",
            ) from error
        raise AdapterError(f"{path.name} is missing.") from error
    except OSError as error:
        raise AdapterError(
            f"Cannot read {path.name}: {error.strerror or error}."
        ) from error
    return header, data_start, stat.st_size


def _tensor_shape(
    name: str, entry: object, data_start: int, file_size: int
) -> tuple[int, ...]:
    if not isinstance(entry, dict):
        raise AdapterError(f"Tensor {_clip(name)} has no description.")
    dtype = entry.get("dtype")
    if not isinstance(dtype, str) or dtype not in _DTYPE_BYTES:
        raise AdapterError(
            f"Tensor {_clip(name)} has dtype {_clip(dtype)}. Use F32, BF16 or F16."
        )
    shape = entry.get("shape")
    offsets = entry.get("data_offsets")
    if (
        not isinstance(shape, list)
        or not all(_is_int(dim) and dim >= 0 for dim in shape)
        or not isinstance(offsets, list)
        or len(offsets) != 2
        or not all(_is_int(offset) for offset in offsets)
    ):
        raise AdapterError(f"Tensor {_clip(name)} has a malformed shape or offsets.")
    begin, end = offsets
    # A truncated download must fail here, not when the engine loads the weights.
    if not 0 <= begin <= end or data_start + end > file_size:
        raise AdapterError(
            f"Tensor {_clip(name)} reaches past the end of {ADAPTER_WEIGHTS_NAME}. "
            "Download it again."
        )
    if end - begin != _DTYPE_BYTES[dtype] * math.prod(shape):
        raise AdapterError(
            f"Tensor {_clip(name)} holds data that does not fit its shape."
        )
    return tuple(shape)


def _modules_from_header(
    header: dict[str, Any], data_start: int, file_size: int, config: LoraConfig
) -> tuple[LoraModule, ...]:
    halves: dict[str, dict[str, tuple[int, ...]]] = {}
    tensor_key = MLX_KEY if config.mlx_format else _TENSOR_KEY
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        match = tensor_key.fullmatch(name)
        if match is None:
            raise AdapterError(
                f"Unexpected tensor {_clip(name)}. "
                "Only LoRA A and B weights are supported."
            )
        shape = _tensor_shape(name, entry, data_start, file_size)
        if config.mlx_format:
            shape = shape[::-1]
        halves.setdefault(match["path"], {})[match["half"].upper()] = shape

    routed = {
        path.removesuffix(".down_proj"): path for path in config.target_parameters
    }
    for stem, path in routed.items():
        if stem not in halves:
            raise AdapterError(
                f"Expert projection {_clip(path)} needs lora_A and lora_B."
            )

    rank = config.rank
    modules: list[LoraModule] = []
    for hf_path in sorted(halves):
        pair = halves[hf_path]
        if pair.keys() != {"A", "B"}:
            raise AdapterError(f"Module {_clip(hf_path)} needs both lora_A and lora_B.")
        shape_a, shape_b = pair["A"], pair["B"]
        if len(shape_a) != 2 or len(shape_b) != 2:
            raise AdapterError(f"Module {_clip(hf_path)} needs 2-D LoRA weights.")
        if hf_path in routed:
            experts, remainder = divmod(shape_a[0], rank)
            if not experts or remainder or shape_b[1] != experts * rank:
                raise AdapterError(
                    f"Expert projection {_clip(routed[hf_path])} needs matching "
                    f"expert counts in lora_A and lora_B at rank {rank}."
                )
            modules.append(
                _RoutedModule(routed[hf_path], shape_a[1], shape_b[0], experts)
            )
            continue
        if ROUTED_DOWN.fullmatch(hf_path + ".down_proj"):
            raise AdapterError(
                f"Expert container {_clip(hf_path)} has no declared target."
            )
        if shape_a[0] != rank or shape_b[1] != rank:
            raise AdapterError(
                f"Module {_clip(hf_path)} has rank {shape_a[0]} and {shape_b[1]}, "
                f"but {ADAPTER_CONFIG_NAME} says r={rank}."
            )
        modules.append(
            LoraModule(hf_path, in_features=shape_a[1], out_features=shape_b[0])
        )
    if not modules:
        raise AdapterError(f"{config.weights_name} holds no LoRA weights.")
    return tuple(modules)


def _parse_adapter(adapter_dir: Path) -> AdapterSource:
    config_bytes = _read_config(adapter_dir / ADAPTER_CONFIG_NAME)
    config = parse_adapter_config(config_bytes)
    weights_path = adapter_dir / config.weights_name
    header, data_start, weight_bytes = _read_weights_header(weights_path)
    modules = _modules_from_header(header, data_start, weight_bytes, config)
    return AdapterSource(
        public_id=adapter_dir.name,
        path=adapter_dir,
        config=config,
        modules=modules,
        weights_path=weights_path,
        weight_bytes=weight_bytes,
    )


def parse_adapter(adapter_dir: Path) -> AdapterSource:
    """Read the config and the safetensors header. No tensor data, no pickle, no code.

    Raises UnsupportedAdapterError for a PEFT feature or weights format oMLX does not
    apply, and AdapterError for anything unreadable, missing, truncated or misshapen.
    """
    try:
        return _parse_adapter(adapter_dir)
    except AdapterError as error:
        error.details.setdefault("adapter", str(adapter_dir))
        raise


def base_candidates(models: Iterable[ModelLike]) -> tuple[BaseCandidate, ...]:
    """Chat-capable local bases, in input order.

    A base is model_type llm or vlm on the batched or vlm engine, not a helper, not a
    GGUF folder (an external engine serves those) and not itself an adapter entry.
    repo_ids holds the lowercased source_repo_id (when set) and "<parent>/<name>" of
    the model directory, so a base downloaded as owner/name matches an adapter's
    base_model_name_or_path exactly.
    """
    candidates = []
    for model in models:
        if (
            model.model_type not in _BASE_MODEL_TYPES
            or model.engine_type not in _BASE_ENGINE_TYPES
            or model.is_helper
            or model.model_format is not None
            or model.adapter is not None
        ):
            continue
        path = Path(model.model_path)
        repo_ids = {f"{path.parent.name}/{path.name}".lower()}
        if model.source_repo_id:
            repo_ids.add(model.source_repo_id.lower())
        candidates.append(BaseCandidate(model.model_id, path, frozenset(repo_ids)))
    return tuple(candidates)


def match_bases(
    base_ref: str, candidates: Iterable[BaseCandidate]
) -> tuple[BaseCandidate, ...]:
    """Exact tier first, family tier second. Shared by resolution and the downloader.

    Exact: candidates whose repo_ids contain base_ref, ignoring case. Any exact hit
    wins outright.
    Family: the last path segment of base_ref is the stem, and a candidate's model id
    must equal it or continue it after a "-" or "_".
    """
    candidates = tuple(candidates)
    wanted = base_ref.lower()
    exact = tuple(c for c in candidates if wanted in c.repo_ids)
    if exact:
        return exact
    stem = wanted.rsplit("/", 1)[-1]
    if not stem:
        return ()
    # The separator keeps "qwen3.8-27b" from matching "qwen3.8-270b".
    continuations = (f"{stem}-", f"{stem}_")
    return tuple(
        c
        for c in candidates
        if c.model_id.lower() == stem or c.model_id.lower().startswith(continuations)
    )


def resolve_adapters(
    sources: Iterable[AdapterSource | AdapterIssue],
    candidates: Iterable[BaseCandidate],
    overrides: Mapping[str, str],
    taken_ids: Collection[str],
) -> tuple[tuple[AdapterBinding, ...], tuple[AdapterIssue, ...]]:
    candidates = tuple(candidates)
    by_id = {candidate.model_id: candidate for candidate in candidates}
    reserved: set[str] = set()
    bindings: list[AdapterBinding] = []
    issues: list[AdapterIssue] = []

    def reject(
        source: AdapterSource,
        kind: IssueKind,
        detail: str,
        choices: tuple[str, ...] = (),
    ) -> None:
        issues.append(
            AdapterIssue(source.public_id, source.path, kind, detail, choices)
        )

    for source in sources:
        public_id = source.public_id
        if isinstance(source, AdapterIssue):
            reserved.add(public_id)
            continue
        pin = f"PUT /admin/api/adapters/{public_id}/base"
        if ":" in public_id:
            reject(
                source,
                IssueKind.ID_COLLISION,
                f"Adapter id {public_id!r} contains ':', which model profiles use. "
                "Rename the adapter directory.",
            )
            continue
        if public_id in taken_ids or public_id in reserved:
            reject(
                source,
                IssueKind.ID_COLLISION,
                f"Adapter id {public_id!r} is already used by a model or an adapter. "
                "Rename the adapter directory.",
            )
            continue
        reserved.add(public_id)

        pinned = overrides.get(public_id)
        if pinned is not None:
            base = by_id.get(pinned)
            if base is None:
                reject(
                    source,
                    IssueKind.OVERRIDE_INVALID,
                    f"The pinned base {pinned!r} is not a local chat model. "
                    f"Pin another base or clear the pin with {pin}.",
                )
                continue
            matches: tuple[BaseCandidate, ...] = (base,)
        else:
            matches = match_bases(source.config.base_ref, candidates)

        if len(matches) == 1:
            base = matches[0]
            bindings.append(AdapterBinding(source, BaseRef(base.model_id, base.path)))
        elif not matches:
            reject(
                source,
                IssueKind.BASE_MISSING,
                f"No local model matches the base {source.config.base_ref!r}. "
                f"Download it, or pin a local base with {pin}."
                if source.config.base_ref
                else f"The adapter does not specify a base. Pin a local base with {pin}.",
            )
        else:
            names = tuple(match.model_id for match in matches)
            reject(
                source,
                IssueKind.BASE_AMBIGUOUS,
                f"Several local models match the base {source.config.base_ref!r}: "
                f"{', '.join(names)}. Pin one with {pin}.",
                names,
            )
    return tuple(bindings), tuple(issues)


def derive_entry(base: DiscoveredModel, binding: AdapterBinding) -> DiscoveredModel:
    """The model entry an adapter adds, copied from its base.

    model_path stays the base directory, so the physical read sites need no edit. The
    adapter's weights add to the size estimates. thinking_default becomes False when the
    base knows it, because an adapter tuned for a harness does not think by default.
    """
    weight_bytes = binding.source.weight_bytes
    return dataclasses.replace(
        base,
        model_id=binding.source.public_id,
        adapter=binding,
        source_type="local",
        source_repo_id=None,
        is_helper=False,
        estimated_size=base.estimated_size + weight_bytes,
        text_only_size=base.text_only_size + weight_bytes if base.text_only_size else 0,
        thinking_default=False if base.thinking_default is not None else None,
    )


def discover_adapters(
    adapter_dirs: Iterable[Path | HfCacheEntry],
    discovered: Mapping[str, DiscoveredModel],
    base_overrides: Mapping[str, str],
) -> AdapterDiscovery:
    """Parse each directory, bind it to a discovered base, and derive its entry.

    A directory that cannot be served becomes an issue, never an exception. Parse
    issues come first, then resolution issues. Entries never override a real model id.
    """
    sources: list[AdapterSource | AdapterIssue] = []
    parse_issues: list[AdapterIssue] = []
    for folder in adapter_dirs:
        if isinstance(folder, Path):
            adapter_dir, public_id = folder, folder.name
        else:
            adapter_dir, public_id = folder.snapshot_path, folder.model_id
        try:
            source = parse_adapter(adapter_dir)
            sources.append(dataclasses.replace(source, public_id=public_id))
        except AdapterError as error:
            kind = (
                IssueKind.UNSUPPORTED
                if isinstance(error, UnsupportedAdapterError)
                else IssueKind.MALFORMED
            )
            issue = AdapterIssue(public_id, adapter_dir, kind, error.message)
            parse_issues.append(issue)
            sources.append(issue)

    bindings, resolve_issues = resolve_adapters(
        sources, base_candidates(discovered.values()), base_overrides, set(discovered)
    )
    bases = {model.model_id: model for model in discovered.values()}
    entries = {
        binding.source.public_id: derive_entry(bases[binding.base.model_id], binding)
        for binding in bindings
    }
    return AdapterDiscovery(entries, (*parse_issues, *resolve_issues))
