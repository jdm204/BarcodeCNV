"""Locked, content-validated checkpoints for expensive preprocessing operations."""

import fcntl
import hashlib
import json
import logging
import os
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from uuid import uuid4

LOG = logging.getLogger(__name__)

# Bump only the affected contract when previously produced outputs are unsafe to
# reuse (changed counting semantics, genotype filtering or phasing interpretation).
# Source/comment/refactor edits that preserve outputs do not require a bump.
STAGE_COMPATIBILITY = {
    "counting": 1,
    "pooled-genotypes": 1,
    "phasing": 1,
    "combined-phasing": 1,
}


def stage_key(stage, **settings):
    return {"algorithm": STAGE_COMPATIBILITY[stage], **settings}


_held = ContextVar("preprocessing_locks", default=frozenset())


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x") as f:
            json.dump(value, f, sort_keys=True, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def workspace_lock(function):
    @wraps(function)
    def locked(*args, **kwargs):
        out = kwargs.get("out")
        if out is None:
            return function(*args, **kwargs)
        out = Path(out).expanduser().resolve()
        if out in _held.get():
            return function(*args, **kwargs)
        out.parent.mkdir(parents=True, exist_ok=True)
        with (out.parent / f".{out.name}.preprocess.lock").open("a") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(
                    f"preprocessing workspace is already in use: {out}"
                ) from exc
            token = _held.set(_held.get() | {out})
            try:
                return function(*args, **kwargs)
            finally:
                _held.reset(token)
                fcntl.flock(stream, fcntl.LOCK_UN)

    return locked


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Checkpoints:
    """Completed products are immutable; incomplete attempts retain their work files.

    Input SHA-256 digests are cached only while resolved path, device, inode,
    size, mtime and ctime agree. This avoids rescanning a large unchanged BAM on
    every restart. Completed output checksums are always recomputed on reuse.
    """

    def __init__(self, out, *, resume):
        self.root = Path(out) / "checkpoints"
        if resume and not (self.root / "run.json").is_file():
            raise ValueError("workspace has no validated preprocessing checkpoints")
        self.root.mkdir(exist_ok=True)
        self.resume = resume
        self.cache_path = self.root / "input-digests.json"
        self.cache = (
            json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        )
        self.events = []
        self.producers = {}
        self.software = None

    def identity(self, path):
        path = Path(path).resolve()
        stat = path.stat()
        signature = [
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        ]
        previous = self.cache.get(str(path), {})
        if previous.get("stat") != signature:
            LOG.info("Hashing preprocessing input: %s (%s bytes)", path, stat.st_size)
            value = digest(path)
            after = path.stat()
            if signature != [
                after.st_dev,
                after.st_ino,
                after.st_size,
                after.st_mtime_ns,
                after.st_ctime_ns,
            ]:
                raise ValueError(f"input changed while hashing: {path}")
            previous = {"stat": signature, "sha256": value}
            self.cache[str(path)] = previous
            atomic_json(self.cache_path, self.cache)
        return {"sha256": previous["sha256"], "bytes": stat.st_size}

    def directory_identity(self, path):
        path = Path(path)
        return {
            str(p.relative_to(path)): self.identity(p)
            for p in sorted(path.rglob("*"))
            if p.is_file()
        }

    def begin(self, identity, *, software=None):
        self.software = software
        path = self.root / "run.json"
        expected = dict(
            schema="barcodecnv-preprocessing-checkpoints", version=1, identity=identity
        )
        expected = json.loads(json.dumps(expected, allow_nan=False))
        if path.exists():
            if not self.resume:
                raise FileExistsError("existing checkpoints require resume=True")
            recorded = json.loads(path.read_text())
            if {k: recorded.get(k) for k in expected} != expected:
                raise ValueError(
                    "preprocessing inputs, resources or scientific settings changed; use a new output directory"
                )
        elif self.resume:
            raise ValueError("workspace has no validated preprocessing checkpoints")
        else:
            atomic_json(path, {**expected, "software": software})

    def run(self, name, key, build):
        destination = self.root / name
        if destination.is_symlink():
            raise ValueError("checkpoint products must be self-contained")
        if destination.exists():
            if not (destination / "checkpoint.json").is_file():
                raise ValueError(f"incomplete checkpoint: {name}")
            manifest = json.loads((destination / "checkpoint.json").read_text())
            if manifest.get("schema") != 1 or manifest.get("key") != key:
                raise ValueError(f"checkpoint settings changed: {name}")
            products = self._products(destination)
            if manifest.get("products") != products:
                raise ValueError(f"checkpoint integrity check failed: {name}")
            self.producers[name] = manifest.get("software")
            LOG.info("Reusing validated preprocessing checkpoint: %s", name)
            self.events.append(dict(stage=name, action="reused"))
            return destination, manifest.get("metadata", {})
        work = self.root / f".{name}-attempt-{uuid4().hex}"
        work.mkdir()
        LOG.info("Running preprocessing checkpoint: %s", name)
        metadata = build(work) or {}
        products = self._products(work)
        if not products:
            raise ValueError(f"checkpoint produced no files: {name}")
        atomic_json(
            work / "checkpoint.json",
            dict(
                schema=1,
                key=key,
                products=products,
                metadata=metadata,
                software=self.software,
            ),
        )
        work.rename(destination)
        self.producers[name] = self.software
        self.events.append(dict(stage=name, action="completed"))
        return destination, metadata

    @staticmethod
    def _products(root):
        products = {}
        for p in sorted(root.rglob("*")):
            if p.is_symlink():
                raise ValueError("checkpoint products must be self-contained")
            if p.is_file() and p != root / "checkpoint.json":
                products[str(p.relative_to(root))] = digest(p)
        return products
