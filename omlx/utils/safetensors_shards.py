# SPDX-License-Identifier: Apache-2.0
"""Helpers for selecting model safetensors shards."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_MODEL_SHARD_RE = re.compile(r"^model-(\d+)-of-(\d+)\.safetensors$")


def engram_tables(config: dict[str, Any]) -> tuple[frozenset[str], tuple[str, ...]]:
    """DeepSeek V4.1 table names and files, including out-of-index sidecars."""
    spec = config.get("omlx_deepseek_v41")
    tables = spec.get("engram_tables") if isinstance(spec, dict) else None
    names: set[str] = set()
    files: set[str] = set()
    for table in (tables or {}).values():
        if not isinstance(table, dict):
            continue
        for key, into in (
            ("weight_key", names),
            ("scale_key", names),
            ("bias_key", names),
            ("weight_file", files),
            ("scale_file", files),
        ):
            if isinstance(table.get(key), str):
                into.add(table[key])
    return frozenset(names), tuple(sorted(files))


def select_safetensors_weight_files(model_path: Path) -> list[Path]:
    """Return safetensors files, choosing one complete numbered shard set.

    Some interrupted downloads can leave multiple concurrent
    ``model-NNNNN-of-MMMMM.safetensors`` sets in the same directory. When a
    complete numbered set exists, this helper returns only the largest complete
    set so header scans and size estimates do not mix stale and current shards.
    Non-numbered single-file checkpoints are returned unchanged.
    """

    files = sorted(path for path in model_path.glob("*.safetensors") if path.is_file())
    numbered: dict[int, dict[int, Path]] = {}
    for path in files:
        match = _MODEL_SHARD_RE.match(path.name)
        if match is None:
            continue
        index = int(match.group(1))
        total = int(match.group(2))
        numbered.setdefault(total, {})[index] = path

    if not numbered:
        return files

    complete_sets: list[tuple[int, list[Path]]] = []
    for total, by_index in numbered.items():
        expected = set(range(1, total + 1))
        if set(by_index) == expected:
            complete_sets.append(
                (total, [by_index[index] for index in sorted(by_index)])
            )

    if not complete_sets:
        return files

    total, selected = max(complete_sets, key=lambda item: item[0])
    selected_names = {path.name for path in selected}
    if len(numbered) > 1 or any(
        _MODEL_SHARD_RE.match(path.name) and path.name not in selected_names
        for path in files
    ):
        logger.warning(
            "Multiple safetensors shard sets found in %s; using complete "
            "model-*-of-%05d set (%d file(s)) and ignoring stale/incomplete shards",
            model_path,
            total,
            len(selected),
        )
    return selected
