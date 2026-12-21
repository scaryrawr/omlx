# SPDX-License-Identifier: Apache-2.0
"""Read and share local weights through MLX's safetensors parser."""

from __future__ import annotations

import io
import json
import os
import struct
import weakref
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from functools import partial, wraps
from pathlib import Path
from typing import TypeVar

import mlx.core as mx

from ..weight_storage import PackedReader, is_compressed, open_weights, read_header

_load = mx.load
_BATCH = 64 << 20
_active: ContextVar[BaseWeights | None] = ContextVar("base_weights", default=None)
_Result = TypeVar("_Result")


def _revision(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class BaseWeights:
    """Share checkpoint buffers between independent MLX model instances."""

    def __init__(self, folder: Path, variant: tuple, peers: Sequence[BaseWeights] = ()):
        self.folder = folder
        self.variant = variant
        self._peers = peers
        self._shards: dict[
            tuple[Path, tuple[int, ...]],
            tuple[tuple[str, ...], int, dict[str, mx.array]],
        ] = {}
        self._views: list[weakref.ReferenceType[mx.array]] = []

    def run(self, loader: Callable[[], _Result]) -> _Result:
        """Scope sharing to the loader thread, excluding adapter application."""
        token = _active.set(self)
        try:
            return loader()
        finally:
            _active.reset(token)
            self._peers = ()

    def buffers(self, *, current: bool = False) -> dict[int, int]:
        """Return unique live checkpoint buffers, optionally checking disk identity."""
        result: dict[int, int] = {}
        for (path, revision), (_, _, values) in self._shards.items():
            if current and (not path.is_file() or _revision(path) != revision):
                continue
            result.update((id(v), v.nbytes) for v in values.copy().values())
        return result

    def _load(self, path, skip, read):
        key = path, _revision(path)
        values = {}
        for peer in self._peers:
            if key in peer._shards:
                omitted, count, resident = peer._shards[key]
                values.update(
                    (k, v) for k, v in resident.copy().items() if not k.startswith(skip)
                )
                if omitted == skip and len(values) == count:
                    break
        else:
            values.update(read(values))
        self._shards[key] = skip, len(values), values
        result = {}
        for name, source in values.items():
            # MLX views share storage but indexed assignment rebinds only the view.
            view = source.view(source.dtype)
            result[name] = view
            # Release source tensors as soon as sanitization replaces or drops them.
            self._views.append(weakref.ref(view, partial(values.pop, name)))
        return result


def load_base_shard(path, skip, read):
    """Apply the active base-model scope to a safetensors reader."""
    active = _active.get()
    if active is None or path.parent != active.folder:
        return read({})
    return active._load(path, skip, read)


class _Batch(io.RawIOBase):
    def __init__(self, source, entries, offset, size):
        self.name = source.name
        self.source = source
        header = json.dumps(entries, separators=(",", ":")).encode()
        self.prefix = struct.pack("<Q", len(header)) + header
        self.offset = offset
        self.size = size
        self.position = 0
        self.payload = None
        # MLX visits keys in hash order. Read adjacent small tensors in one
        # parallel pass, but decode a large tensor directly into MLX's buffer.
        if len(entries) > 1:
            source.seek(offset)
            self.payload = memoryview(bytearray(size))
            if source.readinto(self.payload) != size:
                raise ValueError(f"Truncated tensor: {self.name}")

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        self.position = (0, self.position, len(self.prefix) + self.size)[
            whence
        ] + offset
        return self.position

    def readinto(self, buffer):
        start = self.position - len(self.prefix)
        if start < 0:
            data = self.prefix[self.position : self.position + len(buffer)]
            buffer[: len(data)] = data
            count = len(data)
        elif self.payload is not None:
            data = self.payload[start : start + len(buffer)]
            buffer[: len(data)] = data
            count = len(data)
        else:
            self.source.seek(self.offset + start)
            count = self.source.readinto(buffer[: self.size - start])
        self.position += count
        return count


def load_packed(
    reader: PackedReader, *, skip=(), return_metadata=False, stream=None, resident=()
):
    """Group adjacent tensors without assembling an uncompressed shard."""
    header = read_header(reader)
    offset = reader.tell()
    metadata = header.pop("__metadata__", {})
    weights = {}
    batch: dict[str, dict] = {}
    start = end = 0

    def flush():
        with _Batch(reader, batch, offset + start, end - start) as buf:
            values = _load(buf, format="safetensors", stream=stream)
            mx.eval(values)
            weights.update(values)
        batch.clear()

    for key, spec in sorted(
        header.items(), key=lambda item: item[1]["data_offsets"][0]
    ):
        left, right = spec["data_offsets"]
        if not 0 <= left <= right <= reader.size - offset:
            raise ValueError(f"Invalid tensor offsets: {key}")
        if key.startswith(skip) or key in resident:
            continue
        if batch and (left != end or right - start > _BATCH):
            flush()
        if not batch:
            start = left
        end = right
        batch[key] = {**spec, "data_offsets": [left - start, end - start]}
    if batch:
        flush()
    return (weights, metadata) if return_metadata else weights


@wraps(_load)
def load(file, /, format=None, return_metadata=False, *, stream=None):
    if (
        format in (None, "safetensors")
        and isinstance(file, (str, os.PathLike))
        and str(file).endswith(".safetensors")
    ):
        path = Path(file)

        def read(resident):
            if path.is_file() and is_compressed(path):
                with open_weights(path) as reader:
                    if isinstance(reader, PackedReader):
                        return load_packed(
                            reader,
                            return_metadata=return_metadata,
                            stream=stream,
                            resident=resident,
                        )
            values = _load(file, format, return_metadata, stream=stream)
            # MLX path loads are lazy. Drop duplicates before their first evaluation.
            for name in resident:
                del values[name]
            return values

        if not return_metadata and stream is None:
            return load_base_shard(path, (), read)
        return read({})
    return _load(file, format, return_metadata, stream=stream)


def install_compressed_weights() -> None:
    """Install once for the server's shared MLX runtime."""
    if mx.load is _load:
        mx.load = load
