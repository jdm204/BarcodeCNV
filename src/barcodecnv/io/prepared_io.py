"""Integrity envelope and atomic publication for complete prepared evidence."""

import hashlib
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from .fs import file_digest
from .software_identity import software_identity

LOG = logging.getLogger("barcodecnv")

SCHEMA = "barcodecnv-prepared"
SCHEMA_VERSION = 1
MANIFEST = "prepared_manifest"


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _plain(value):
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _dataset_digest(dataset):
    digest = hashlib.sha256()
    if dataset.ndim == 0:
        chunks = [dataset[()]]
    else:
        row_bytes = max(1, int(np.prod(dataset.shape[1:])) * dataset.dtype.itemsize)
        step = max(1, 4_194_304 // row_bytes)
        chunks = (dataset[i : i + step] for i in range(0, dataset.shape[0], step))
    for chunk in chunks:
        a = np.asarray(chunk)
        if a.dtype.kind in "OUS":
            for item in a.ravel():
                encoded = item if isinstance(item, bytes) else str(item).encode()
                digest.update(len(encoded).to_bytes(8, "little"))
                digest.update(encoded)
        else:
            digest.update(a.tobytes(order="C"))
    return digest.hexdigest()


def _inventory(handle):
    objects = {}

    def visit(name, obj):
        if name and not isinstance(handle.get(name, getlink=True), h5py.HardLink):
            raise ValueError("prepared artifacts must be self-contained")
        entry = {
            "attrs": {
                k: _plain(v)
                for k, v in obj.attrs.items()
                if not (name == "" and k == MANIFEST)
            }
        }
        if isinstance(obj, h5py.Dataset):
            entry.update(
                kind="dataset",
                shape=list(obj.shape),
                dtype=str(obj.dtype),
                sha256=_dataset_digest(obj),
            )
        else:
            entry["kind"] = "group"
        objects[name] = entry

    seen = set()

    def walk(name, obj):
        if hash(obj.id) in seen:
            raise ValueError("prepared artifacts cannot contain aliased objects")
        seen.add(hash(obj.id))
        visit(name, obj)
        if isinstance(obj, h5py.Group):
            for key in obj:
                child = f"{name}/{key}" if name else key
                if not isinstance(obj.get(key, getlink=True), h5py.HardLink):
                    raise ValueError("prepared artifacts must be self-contained")
                walk(child, obj[key])

    walk("", handle)
    return objects


def _validate_prepared_evidence(handle):
    if "preparation_provenance" not in handle or handle.attrs.get(
        "evidence_kind"
    ) not in ("counts", "dual"):
        raise ValueError("cannot seal an incomplete prepared artifact")


def seal(path, *, schema=SCHEMA, validate=None):
    """Seal only after the scientific payload and all optional context are written."""
    with h5py.File(path, "a") as handle:
        if validate is not None:
            validate(handle)
        elif schema in (SCHEMA, "barcodecnv-cell-evidence"):
            _validate_prepared_evidence(handle)
        elif not len(handle):
            raise ValueError("cannot seal an empty artifact")
        handle.attrs["prepared_schema"] = schema
        handle.attrs["prepared_schema_version"] = SCHEMA_VERSION
        handle.attrs["prepared_status"] = "complete"
        handle.attrs["producer"] = "barcodecnv"
        software = software_identity()
        handle.attrs["producer_version"] = software["package_version"] or "unknown"
        handle.attrs["producer_software_identity"] = _json(software)
        handle.attrs[MANIFEST] = _json(_inventory(handle))
        handle.flush()


def verify(handle, *, schema=SCHEMA):
    """Verify the full envelope; legacy bundles remain on their existing reader."""
    fields = {"prepared_schema", "prepared_schema_version", "prepared_status", MANIFEST}
    if not fields.intersection(handle.attrs):
        return False
    if not fields.issubset(handle.attrs):
        raise ValueError("incomplete prepared artifact envelope")
    if (
        handle.attrs["prepared_schema"] != schema
        or handle.attrs["prepared_schema_version"] != SCHEMA_VERSION
    ):
        raise ValueError("unsupported prepared artifact schema/version")
    if handle.attrs["prepared_status"] != "complete":
        raise ValueError("prepared artifact is not complete")
    try:
        expected = json.loads(handle.attrs[MANIFEST])
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid prepared artifact integrity manifest") from exc
    if not isinstance(expected, dict):
        raise ValueError("invalid prepared artifact integrity manifest")
    actual = _inventory(handle)
    if expected != actual:
        changed = sorted(
            k for k in set(expected) | set(actual) if expected.get(k) != actual.get(k)
        )
        raise ValueError(
            f"prepared artifact integrity check failed: {', '.join(changed[:5])}"
        )
    return True


def publish(path, write_payload, *, schema=SCHEMA, validate=None):
    """Build beside the destination, then publish without replacing existing data."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"prepared artifact already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{path.name}-", dir=path.parent) as workspace:
        temporary = Path(workspace) / "payload.h5"
        write_payload(temporary)
        seal(temporary, schema=schema, validate=validate)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        # Hard-link publication is atomic and fails if another writer won the name.
        # On FUSE/CIFS/NFS mounts that disallow hard links, fall back to atomic replace.
        try:
            os.link(temporary, path)
        except OSError as exc:
            import errno

            if exc.errno not in (
                errno.EPERM,
                errno.EOPNOTSUPP,
                errno.EXDEV,
                errno.ENOSYS,
            ):
                raise
            if path.exists():
                raise FileExistsError(
                    f"prepared artifact already exists: {path}"
                ) from exc
            temporary.replace(path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            try:
                os.fsync(directory)
            except OSError as exc:
                import errno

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
    return path


def verified_provenance_genes_path(prepared) -> Path | None:
    """Return the provenance gene-annotation path only after SHA-256 verification.

    Raises ``ValueError`` if the file at the recorded path was modified after
    preparation (requiring an explicit ``genes=...`` override). Returns ``None``
    if no path is recorded, the file is absent, or no SHA-256 digest was stored.
    """
    if prepared is None:
        return None
    prov = getattr(prepared, "provenance", None)
    counts_obj = getattr(prepared, "counts", None)
    counts_prov = getattr(counts_obj, "provenance", None)
    sources = [
        src
        for src in (
            prov,
            prov.get("counts") if isinstance(prov, dict) else None,
            counts_prov,
        )
        if isinstance(src, dict)
    ]
    entries = []
    for source in sources:
        entry = (source.get("inputs") or {}).get("genes")
        if isinstance(entry, dict) and entry.get("path"):
            entries.append(entry)
    if not entries:
        return None
    chosen = next((e for e in entries if e.get("sha256")), entries[0])
    path = Path(chosen["path"]).resolve()
    recorded_sha = chosen.get("sha256")
    if not path.is_file():
        LOG.warning(
            "Recorded gene annotation %s is unavailable; falling back to "
            "embedded coordinates. Pass genes=... to supply the matching annotation.",
            path,
        )
        return None
    if not recorded_sha:
        LOG.warning(
            "Recorded gene annotation %s has no SHA-256 digest in provenance; "
            "refusing to load unverified spans. Pass genes=... explicitly to "
            "use external gene spans.",
            path,
        )
        return None
    actual_sha = file_digest(path)
    if actual_sha != recorded_sha:
        raise ValueError(
            f"Gene annotation file at provenance path {path} changed since "
            f"preparation (expected sha256 {recorded_sha}, got {actual_sha}). "
            "Refusing to silently load altered gene spans; "
            "pass the matching annotation explicitly via genes=..."
        )
    return path
