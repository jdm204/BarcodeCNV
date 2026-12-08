"""Low-level filesystem, locking, hashing, JSON, and array primitives.

Leaf utility module (stdlib + NumPy only) shared across ``io``, ``prep``,
``cells``, and ``api`` to avoid duplicated ad-hoc file and array helpers.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

import numpy as np


def package_version(distribution: str = "barcodecnv") -> str:
    """Return installed package version, or ``0+unknown`` in uninstalled checkouts."""
    try:
        return version(distribution)
    except PackageNotFoundError:
        return "0+unknown"


def file_digest(path: str | Path, algorithm: str = "sha256") -> str:
    """Compute the hex digest of a file using streaming stdlib ``file_digest``."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def sampled_file_digest(
    path: str | Path,
    *,
    sample_count: int = 8,
    chunk_bytes: int = 1024 * 1024,
    algorithm: str = "sha256",
) -> str:
    """Fingerprint a large file from its byte size and evenly spaced windows."""
    if sample_count < 2:
        raise ValueError("sample_count must be at least 2")
    if chunk_bytes < 1:
        raise ValueError("chunk_bytes must be positive")
    with Path(path).open("rb") as stream:
        size = stream.seek(0, os.SEEK_END)
        hasher = hashlib.new(algorithm)
        hasher.update(f"sampled-v1:{size}:{sample_count}:{chunk_bytes}:".encode())
        if size <= sample_count * chunk_bytes:
            stream.seek(0)
            while chunk := stream.read(chunk_bytes):
                hasher.update(chunk)
        else:
            max_offset = size - chunk_bytes
            for idx in range(sample_count):
                offset = int(round(idx * max_offset / (sample_count - 1)))
                stream.seek(offset)
                hasher.update(f"{offset}:".encode())
                hasher.update(stream.read(chunk_bytes))
        return hasher.hexdigest()


def atomic_json(
    path: str | Path,
    value,
    *,
    indent: int | None = 2,
    sort_keys: bool = False,
    allow_nan: bool = False,
    fsync: bool = False,
) -> Path:
    """Atomically write JSON via a sibling temp file + ``Path.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(
                value,
                handle,
                indent=indent,
                sort_keys=sort_keys,
                allow_nan=allow_nan,
            )
            if indent is not None:
                handle.write("\n")
            if fsync:
                handle.flush()
                os.fsync(handle.fileno())
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


@contextmanager
def file_lock(lock_path: str | Path, message: str | None = None):
    """Acquire an exclusive non-blocking ``flock`` on ``lock_path``."""
    target = Path(lock_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                message or f"resource is already locked: {target}"
            ) from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def readonly_array(values, dtype=None) -> np.ndarray:
    """Return an owned, C-contiguous, read-only NumPy array copy."""
    array = np.array(values, dtype=dtype, copy=True, order="C")
    array.flags.writeable = False
    return array


def publish_staged_file(
    staged: str | Path,
    target: str | Path,
    *,
    label: str = "file",
    fsync: bool = True,
) -> Path:
    """Atomically publish a staged file beside ``target`` without overwriting."""
    staged_path = Path(staged)
    target_path = Path(target)
    if fsync:
        with staged_path.open("rb") as stream:
            os.fsync(stream.fileno())
    try:
        os.link(staged_path, target_path)
    except FileExistsError as exc:
        raise FileExistsError(f"{label} already exists: {target_path}") from exc
    except OSError as exc:
        if exc.errno not in (
            errno.EPERM,
            errno.EOPNOTSUPP,
            errno.EXDEV,
            errno.ENOSYS,
        ):
            raise
        if target_path.exists() or target_path.is_symlink():
            raise FileExistsError(f"{label} already exists: {target_path}") from exc
        staged_path.replace(target_path)
    else:
        staged_path.unlink(missing_ok=True)
    if fsync:
        directory = os.open(target_path.parent, os.O_RDONLY)
        try:
            try:
                os.fsync(directory)
            except OSError as exc:
                if exc.errno not in (
                    errno.EINVAL,
                    errno.EBADF,
                    errno.EPERM,
                    errno.EOPNOTSUPP,
                    errno.EROFS,
                ):
                    raise
        finally:
            os.close(directory)
    return target_path


def find_bam_index(bam: str | Path) -> Path | None:
    """Locate an existing ``.bam.bai``, ``.bai``, or ``.bam.csi`` index for ``bam``."""
    bam_path = Path(bam)
    for candidate in (
        Path(f"{bam_path}.bai"),
        bam_path.with_suffix(".bai"),
        Path(f"{bam_path}.csi"),
    ):
        if candidate.is_file():
            return candidate
    return None
