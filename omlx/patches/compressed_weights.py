# SPDX-License-Identifier: Apache-2.0
"""Read compressed local weights through MLX's safetensors parser."""

import io
import json
import os
import struct
from functools import wraps
from pathlib import Path

import mlx.core as mx

from ..weight_storage import PackedReader, is_compressed, open_weights, read_header

_load = mx.load
_BATCH = 64 << 20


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


def load_packed(reader: PackedReader, *, skip=(), return_metadata=False, stream=None):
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
        if key.startswith(skip):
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
        if path.is_file() and is_compressed(path):
            with open_weights(path) as reader:
                if isinstance(reader, PackedReader):
                    return load_packed(
                        reader, return_metadata=return_metadata, stream=stream
                    )
    return _load(file, format, return_metadata, stream=stream)


def install_compressed_weights() -> None:
    """Install once for the server's shared MLX runtime."""
    if mx.load is _load:
        mx.load = load
