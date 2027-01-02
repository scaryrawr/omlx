# SPDX-License-Identifier: Apache-2.0
"""Lossless, independently readable Zstandard blocks for local MLX weights."""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import shutil
import stat
import struct
import tempfile
import zlib
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import safetensors
import zstandard as zstd

from .utils.safetensors_shards import engram_tables

# A zero header length makes ordinary safetensors readers reject the container.
_MAGIC = b"\0" * 8 + b"OMLXZST1"
_HEADER = struct.Struct("<16sQ32s32s")
_ENTRY = struct.Struct("<II")
_BLOCK = 2 << 20
_WORKERS = 8
_MAX_SIZE = 1 << 40
active_operations: set[Path] = set()


def _header(file):
    data = file.read(_HEADER.size)
    file.seek(0)
    if not data.startswith(_MAGIC):
        return None
    if len(data) != _HEADER.size:
        raise ValueError(f"Truncated compressed header: {file.name}")
    _, size, digest, checksum = _HEADER.unpack(data)
    if not 0 < size <= _MAX_SIZE:
        raise ValueError(f"Invalid original size: {file.name}")
    return size, digest, checksum


def original_size(path: Path) -> int:
    """Return the logical size used for memory admission."""
    with path.open("rb", buffering=0) as file:
        header = _header(file)
        return header[0] if header else os.fstat(file.fileno()).st_size


def is_compressed(path: Path) -> bool:
    with path.open("rb", buffering=0) as file:
        return file.read(len(_MAGIC)) == _MAGIC


def require_standard_weights(folder: Path) -> None:
    if folder in active_operations:
        raise ValueError("Wait for the storage operation to finish.")
    if any(is_compressed(path) for path in weight_files(folder)):
        raise ValueError(
            "Decompress the model in Model Manager before using it outside the MLX loader."
        )


def supports_compression(folder: Path) -> bool:
    if (
        folder.is_symlink()
        or folder.parent.name == "snapshots"
        or (folder / "adapter_config.json").exists()
    ):
        return False
    return (folder / "config.json").is_file() or (folder / "model_index.json").is_file()


def _pack(data: bytes) -> tuple[bytes, int]:
    width = len(data) // 2
    buffer = bytearray(len(data))
    shuffled = np.frombuffer(buffer, dtype=np.uint8)
    src = np.frombuffer(data, dtype=np.uint8)
    shuffled[:width] = src[1::2]
    shuffled[width:] = src[::2]
    compressed = zstd.ZstdCompressor(level=1, write_content_size=False).compress(buffer)
    return (compressed if len(compressed) < len(data) else data), zlib.crc32(data)


def _encode(source, dest, size: int) -> bytes:
    if not 0 < size <= _MAX_SIZE:
        raise ValueError(f"Unsupported file size: {source.name}")
    count = (size + _BLOCK - 1) // _BLOCK
    dest.seek(_HEADER.size + count * _ENTRY.size)
    table = bytearray()
    digest = hashlib.sha256()
    with ThreadPoolExecutor(_WORKERS) as pool:
        for first in range(0, count, _WORKERS):
            jobs = []
            for index in range(first, min(first + _WORKERS, count)):
                data = source.read(_BLOCK)
                if len(data) != min(_BLOCK, size - index * _BLOCK):
                    raise ValueError(f"Short read: {source.name}")
                jobs.append(pool.submit(_pack, data))
                digest.update(data)
            for job in jobs:
                block, crc = job.result()
                table.extend(_ENTRY.pack(len(block), crc))
                dest.write(block)
    dest.seek(0)
    sha = digest.digest()
    checksum = hashlib.sha256(struct.pack("<Q", size) + sha + table).digest()
    dest.write(_HEADER.pack(_MAGIC, size, sha, checksum))
    dest.write(table)
    return sha


class PackedReader(io.RawIOBase):
    """A seekable view of the original file, with checked block reads."""

    def __init__(self, file, header):
        self.pool = ThreadPoolExecutor(_WORKERS)
        self.cached = {}
        self.name = str(file.name)
        self.fd = file.fileno()
        self.size, self.digest, checksum = header
        count = (self.size + _BLOCK - 1) // _BLOCK
        table = os.pread(self.fd, count * _ENTRY.size, _HEADER.size)
        prefix = struct.pack("<Q", self.size) + self.digest
        if (
            len(table) != count * _ENTRY.size
            or hashlib.sha256(prefix + table).digest() != checksum
        ):
            raise ValueError(f"Invalid compressed index: {self.name}")
        offset = _HEADER.size + len(table)
        self.blocks = []
        for index, (length, crc) in enumerate(_ENTRY.iter_unpack(table)):
            expected = min(_BLOCK, self.size - index * _BLOCK)
            if not 0 < length <= expected:
                raise ValueError(f"Invalid compressed block length: {self.name}")
            self.blocks.append((offset, length, expected, crc))
            offset += length
        if offset != os.fstat(self.fd).st_size:
            raise ValueError(f"Incorrect compressed file size: {self.name}")
        self.position = 0

    def close(self):
        if not self.closed:
            self.pool.shutdown()
            self.cached.clear()
            super().close()

    def tell(self):
        return self.position

    def fileno(self):
        return self.fd

    def seek(self, offset, whence=os.SEEK_SET):
        start = {os.SEEK_SET: 0, os.SEEK_CUR: self.position, os.SEEK_END: self.size}[
            whence
        ]
        if start + offset < 0:
            raise ValueError("Negative seek position")
        self.position = start + offset
        return self.position

    def readable(self):
        return True

    def seekable(self):
        return True

    def _decode(self, index, target):
        offset, length, expected, crc = self.blocks[index]
        if length == expected:
            if os.preadv(self.fd, [target], offset) != length:
                raise ValueError(f"Short read of block {index}: {self.name}")
        else:
            data = os.pread(self.fd, length, offset)
            if len(data) != length:
                raise ValueError(f"Short read of block {index}: {self.name}")
            try:
                if zstd.frame_content_size(data) != -1:
                    raise ValueError(f"Unexpected frame size: {self.name}")
                raw = zstd.ZstdDecompressor(max_window_size=_BLOCK).decompress(
                    data, max_output_size=expected, allow_extra_data=False
                )
            except zstd.ZstdError as exc:
                raise ValueError(
                    f"Invalid compressed block {index}: {self.name}"
                ) from exc
            if len(raw) != expected:
                raise ValueError(f"Incorrect block size: {self.name}")
            values = np.frombuffer(raw, dtype=np.uint8)
            dest = np.frombuffer(target, dtype=np.uint8)
            dest[1::2] = values[: expected // 2]
            dest[::2] = values[expected // 2 :]
        if zlib.crc32(target) != crc:
            raise ValueError(f"Checksum mismatch in block {index}: {self.name}")

    def readinto(self, buffer):
        view = memoryview(buffer).cast("B")
        end = min(self.position + len(view), self.size)
        if end <= self.position:
            return 0
        jobs = []
        try:
            for index in range(self.position // _BLOCK, (end - 1) // _BLOCK + 1):
                start = index * _BLOCK
                left = max(start - self.position, 0)
                right = min(start + _BLOCK, end) - self.position
                part = view[left:right]
                expected = self.blocks[index][2]
                if len(part) == expected:
                    jobs.append(self.pool.submit(self._decode, index, part))
                else:
                    if index not in self.cached:
                        block = bytearray(expected)
                        self._decode(index, block)
                        if len(self.cached) == 4:
                            self.cached.pop(next(iter(self.cached)))
                        self.cached[index] = block
                    skip = max(0, self.position - start)
                    part[:] = memoryview(self.cached[index])[skip : skip + len(part)]
        finally:
            # MLX owns the destination; no worker may retain it after readinto returns.
            if jobs:
                wait(jobs)
                for job in jobs:
                    job.result()
        count = end - self.position
        self.position = end
        return count


@contextmanager
def open_weights(
    path: Path, *, nocache: bool = False
) -> Iterator[io.BufferedReader | PackedReader]:
    """Open a raw or packed shard as seekable safetensors bytes."""
    with path.open("rb") as file:
        if nocache:
            fcntl.fcntl(file.fileno(), fcntl.F_NOCACHE, 1)
        header = _header(file)
        if header is None:
            yield file
            return
        with PackedReader(file, header) as reader:
            yield reader


def read_header(reader) -> dict:
    size = int.from_bytes(reader.read(8), "little")
    if not 0 < size <= 100_000_000:
        raise ValueError(f"Invalid safetensors header: {reader.name}")
    header = json.loads(reader.read(size))
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors header: {reader.name}")
    return header


def tensor_keys(path: Path) -> list[str]:
    if not is_compressed(path):
        with safetensors.safe_open(str(path), framework="numpy") as shard:
            return list(shard.keys())
    with open_weights(path) as reader:
        return [key for key in read_header(reader) if key != "__metadata__"]


def _copy_and_hash(source, dest=None) -> bytes:
    digest = hashlib.sha256()
    buf = bytearray(_BLOCK * _WORKERS)
    while count := source.readinto(buf):
        data = memoryview(buf)[:count]
        digest.update(data)
        if dest is not None:
            dest.write(data)
    return digest.digest()


def _mapped_shards(folder: Path, files: list[Path]) -> set[Path]:
    config = folder / "config.json"
    names, declared = engram_tables(
        json.loads(config.read_text()) if config.exists() else {}
    )
    protected = {folder / filename for filename in declared}

    def mapped(key: str) -> bool:
        # Sparse readers map the whole shard, including any co-located projections.
        return key in names or any(
            part
            in {
                "ngram",
                "ngram_embedding",
                "ngram_embeddings",
                "ngram_table",
                "engram",
                "engram_layer",
            }
            for part in key.split(".")
        )

    index = folder / "model.safetensors.index.json"
    if index.is_file():
        mapping = json.loads(index.read_text()).get("weight_map", {})
        protected.update(folder / file for key, file in mapping.items() if mapped(key))
    for file in files:
        if file not in protected and any(mapped(key) for key in tensor_keys(file)):
            protected.add(file)
    return protected


def _transform(path: Path, action: str) -> None:
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        raise ValueError(f"Expected a standalone regular file: {path}")
    with open_weights(path) as source:
        packed = source if isinstance(source, PackedReader) else None
        if action == "verify":
            if not packed:
                tensor_keys(path)
            elif _copy_and_hash(source) != packed.digest:
                raise ValueError(f"Original SHA-256 mismatch: {path}")
            return
        if (packed is not None) == (action == "compress"):
            return
        size = packed.size if packed else before.st_size
        if shutil.disk_usage(path.parent).free < size + (64 << 20):
            raise OSError(f"Need space for a {size}-byte temporary shard: {path}")
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".omlx-", delete=False
        ) as dest:
            temp = Path(dest.name)
            try:
                if packed:
                    sha = packed.digest
                    if _copy_and_hash(source, dest) != sha:
                        raise ValueError(f"Original SHA-256 mismatch: {path}")
                else:
                    sha = _encode(source, dest, size)
                dest.flush()
                if not packed and temp.stat().st_size >= size * 0.95:
                    return
                os.fsync(dest.fileno())
                dest.close()
                with open_weights(temp) as check:
                    if _copy_and_hash(check) != sha:
                        raise ValueError(f"Verification failed: {path}")
                after = path.lstat()
                if (
                    not os.path.samestat(before, after)
                    or before.st_ctime_ns != after.st_ctime_ns
                ):
                    raise ValueError(f"File changed during conversion: {path}")
                shutil.copystat(path, temp)
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)


def weight_files(folder: Path) -> list[Path]:
    """Select local MLX weights, excluding adapters, caches and native release shards."""
    return sorted(
        p
        for p in folder.rglob("*.safetensors")
        if not any(part.startswith(".") for part in p.relative_to(folder).parts)
        and p.name.startswith(
            ("model.", "model-", "diffusion_pytorch_model", "lm_head.", "kokoro-v")
        )
        and not p.is_symlink()
        and p.is_file()
    )


def storage_info(folder: Path) -> dict[str, int]:
    files = weight_files(folder)
    original = stored = packed = 0
    for path in files:
        size = path.stat().st_size
        logical = original_size(path)
        original += logical
        stored += size
        packed += logical != size
    return dict(original=original, stored=stored, packed=packed, shards=len(files))


def change_storage(folder: Path, action: str) -> dict[str, int]:
    """Convert or verify one local model. Each shard commits independently."""
    if action not in ("compress", "decompress", "verify"):
        raise ValueError(f"Unknown storage action: {action}")
    if action == "compress" and not supports_compression(folder):
        raise ValueError("Select a local base model directory")
    files = weight_files(folder)
    if not files:
        raise ValueError(f"No supported weight files: {folder}")
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protected = _mapped_shards(folder, files) if action == "compress" else set()
        for path in files:
            if path not in protected:
                _transform(path, action)
        return storage_info(folder)
    finally:
        os.close(fd)
