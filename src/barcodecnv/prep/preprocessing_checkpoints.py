"""Locked, content-validated checkpoints for expensive preprocessing operations."""

import json
import logging
import threading
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from uuid import uuid4

from ..io.fs import atomic_json as _atomic_json
from ..io.fs import file_digest as digest
from ..io.fs import file_lock, sampled_file_digest

LOG = logging.getLogger(__name__)
FULL_DIGEST_MAX_BYTES = 64 * 1024 * 1024

# Bump only the affected contract when previously produced outputs are unsafe to
# reuse (changed counting semantics, genotype filtering or phasing interpretation).
# Source/comment/refactor edits that preserve outputs do not require a bump.
STAGE_COMPATIBILITY = {
    "counting": 1,
    "pooled-genotypes": 1,
    "phasing": 2,
    "combined-phasing": 1,
}


def stage_key(stage, **settings):
    return {"algorithm": STAGE_COMPATIBILITY[stage], **settings}


_held = ContextVar("preprocessing_locks", default=frozenset())


def atomic_json(path, value):
    _atomic_json(path, value, indent=None, sort_keys=True, allow_nan=False, fsync=True)


def workspace_lock(function):
    @wraps(function)
    def locked(*args, **kwargs):
        out = kwargs.get("out")
        if out is None:
            return function(*args, **kwargs)
        out = Path(out).expanduser().resolve()
        if out in _held.get():
            return function(*args, **kwargs)
        with file_lock(
            out.parent / f".{out.name}.preprocess.lock",
            f"preprocessing workspace is already in use: {out}",
        ):
            token = _held.set(_held.get() | {out})
            try:
                return function(*args, **kwargs)
            finally:
                _held.reset(token)

    return locked


_RETIRED_NOOP_SETTINGS = (
    ("allele_settings", "cellsnp_max_pileup", 0),
    ("preparation_context", "cellsnp_max_pileup", 0),
    ("options", "cellsnp_max_pileup", 0),
)


def _normalize_identity(identity):
    """Normalize retired no-op / execution-only settings so checkpoints can resume."""
    if not isinstance(identity, dict):
        return identity
    normalized = dict(identity)
    # Thread count is an execution-only setting (Beagle is pinned to nthreads=1).
    normalized.pop("threads", None)
    for section in ("preparation_context", "options"):
        sub = normalized.get(section)
        if isinstance(sub, dict) and "threads" in sub:
            sub_copy = dict(sub)
            sub_copy.pop("threads")
            normalized[section] = sub_copy
    for section, key, noop_value in _RETIRED_NOOP_SETTINGS:
        sub = normalized.get(section)
        if (
            isinstance(sub, dict)
            and key in sub
            and not isinstance(sub[key], bool)
            and sub[key] == noop_value
        ):
            sub_copy = dict(sub)
            sub_copy.pop(key)
            normalized[section] = sub_copy
    return normalized


class Checkpoints:
    """Completed products are immutable; incomplete attempts retain their work files.

    Inputs <=64 MiB use full SHA-256 and larger inputs use an 8x1 MiB sampled
    SHA-256 fingerprint, cached while resolved path, device, inode, size, mtime
    and ctime agree. Completed output checksums are always recomputed on reuse.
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
        self._lock = threading.Lock()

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
        if previous.get("stat") == signature:
            if "sha256" in previous:
                return {"sha256": previous["sha256"], "bytes": stat.st_size}
            if "sampled_sha256" in previous:
                return {
                    "sampled_sha256": previous["sampled_sha256"],
                    "bytes": stat.st_size,
                }
        if stat.st_size > FULL_DIGEST_MAX_BYTES:
            LOG.info(
                "Fingerprinting large preprocessing input: %s (%s bytes)",
                path,
                stat.st_size,
            )
            key = "sampled_sha256"
            value = sampled_file_digest(path)
        else:
            LOG.info("Hashing preprocessing input: %s (%s bytes)", path, stat.st_size)
            key = "sha256"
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
        previous = {"stat": signature, key: value}
        self.cache[str(path)] = previous
        atomic_json(self.cache_path, self.cache)
        return {key: value, "bytes": stat.st_size}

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
            recorded_cmp = {
                k: _normalize_identity(recorded.get(k))
                if k == "identity"
                else recorded.get(k)
                for k in expected
            }
            expected_cmp = {
                k: _normalize_identity(v) if k == "identity" else v
                for k, v in expected.items()
            }
            if recorded_cmp != expected_cmp:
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
            with self._lock:
                self.producers[name] = manifest.get("software")
                self.events.append(dict(stage=name, action="reused"))
            LOG.info("Reusing validated preprocessing checkpoint: %s", name)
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
        with self._lock:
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
