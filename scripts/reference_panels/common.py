"""Shared download, metadata, verification, and archive helpers for reference panels."""

from __future__ import annotations

import gzip
import hashlib
import logging
import shutil
import tarfile
import tempfile
import urllib.request
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from barcodecnv.io.loading import read_gene_coordinates
from barcodecnv.prep.reference import (
    ReferencePanel,
    _dump_toml,
    read_panel,
    write_panel,
)

LOG = logging.getLogger(__name__)

DEFAULT_GTF = Path.home() / ".local/share/barcodecnv/hg38/gencode.v44.annotation.gtf.gz"
DEFAULT_BCELLS_V1 = (
    Path.home() / ".local/share/barcodecnv/hg38/expression_panels/b-cells-v1"
)
DEFAULT_GTF_URL = (
    "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_44/"
    "gencode.v44.annotation.gtf.gz"
)
DEFAULT_GTF_SHA256 = "01f817afed65feee863361b4baf30a95e722ee5c5d508ff77b04106ef7ba20d3"


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a local file."""
    with Path(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def download_file(
    url: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    chunk_bytes: int = 4 * 1024 * 1024,
) -> tuple[Path, str]:
    """Stream ``url`` to ``dest`` atomically while computing SHA-256."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        digest = sha256_file(dest)
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError(
                f"existing file checksum mismatch for {dest}: "
                f"expected {expected_sha256}, got {digest}"
            )
        LOG.info("Reusing existing download %s (sha256=%s)", dest, digest[:12])
        return dest, digest

    part = dest.with_name(dest.name + ".part")
    if part.exists():
        part.unlink()

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "barcodecnv-panel-builder/1.0"},
    )
    LOG.info("Downloading %s -> %s", url, dest)
    hasher = hashlib.sha256()
    total_read = 0
    next_report = 512 * 1024 * 1024
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            content_len = resp.headers.get("Content-Length")
            total_bytes = (
                int(content_len) if content_len and content_len.isdigit() else 0
            )
            with part.open("wb") as out:
                while True:
                    chunk = resp.read(chunk_bytes)
                    if not chunk:
                        break
                    out.write(chunk)
                    hasher.update(chunk)
                    total_read += len(chunk)
                    if total_read >= next_report:
                        if total_bytes > 0:
                            pct = 100.0 * total_read / total_bytes
                            LOG.info(
                                "  downloaded %.2f / %.2f GiB (%.1f%%)",
                                total_read / (1024**3),
                                total_bytes / (1024**3),
                                pct,
                            )
                        else:
                            LOG.info("  downloaded %.2f GiB", total_read / (1024**3))
                        next_report += 512 * 1024 * 1024
        if total_bytes > 0 and total_read != total_bytes:
            part.unlink(missing_ok=True)
            raise ValueError(
                f"truncated download for {url}: expected {total_bytes} bytes, got {total_read}"
            )
        digest = hasher.hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            part.unlink(missing_ok=True)
            raise ValueError(
                f"downloaded checksum mismatch for {url}: "
                f"expected {expected_sha256}, got {digest}"
            )
        part.replace(dest)
    except Exception:
        part.unlink(missing_ok=True)
        raise
    LOG.info(
        "Completed download %s (%.2f GiB, sha256=%s)",
        dest.name,
        total_read / (1024**3),
        digest,
    )
    return dest, digest


def load_nuclear_gtf(gtf_path: Path) -> pd.DataFrame:
    """Load GENCODE hg38 nuclear genes (excluding chrMT) for panel building."""
    coords = read_gene_coordinates(gtf_path)
    nuclear = coords[~coords["chromosome"].isin(["chrMT", "MT"])].copy()
    nuclear = nuclear.reset_index(drop=True)
    LOG.info(
        "Loaded %d nuclear GTF gene entries from %s",
        len(nuclear),
        gtf_path,
    )
    return nuclear


def prefix_panel_profiles(panel: ReferencePanel, prefix: str) -> ReferencePanel:
    """Return a copy of ``panel`` with profile IDs prefixed by ``<prefix>:``."""
    new_ids = [f"{prefix}:{pid}" for pid in panel.profiles]
    new_meta = panel.metadata.copy()
    if "id" in new_meta.columns:
        new_meta["id"] = new_ids
    return replace(panel, profiles=tuple(new_ids), metadata=new_meta)


def strip_donor_prefix(panel: ReferencePanel, prefix: str) -> ReferencePanel:
    """Strip a repeated donor boilerplate ``prefix`` from profile IDs and donor metadata."""
    new_ids = []
    for pid in panel.profiles:
        if ":" in pid:
            tag, rest = pid.split(":", 1)
            new_ids.append(
                f"{tag}:{rest.removeprefix(prefix)}" if rest.startswith(prefix) else pid
            )
        else:
            new_ids.append(pid.removeprefix(prefix) if pid.startswith(prefix) else pid)
    if any(not x.strip() for x in new_ids) or len(set(new_ids)) != len(new_ids):
        raise ValueError(
            f"stripping prefix {prefix!r} produced empty or duplicate profile IDs"
        )
    new_meta = panel.metadata.copy()
    if "id" in new_meta.columns:
        new_meta["id"] = new_ids
    if "donor" in new_meta.columns:
        new_meta["donor"] = [
            d.removeprefix(prefix) if isinstance(d, str) and d.startswith(prefix) else d
            for d in new_meta["donor"]
        ]
    return replace(panel, profiles=tuple(new_ids), metadata=new_meta)


def verify_panel_tarball(tar_path: Path, *, expected_id: str) -> ReferencePanel:
    """Verify a panel tarball using ensure_expression_panel safety & hash checks."""
    tar_path = Path(tar_path)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / expected_id
        stage.mkdir()
        with tarfile.open(tar_path, "r:gz") as source:
            for member in source.getmembers():
                mpath = Path(member.name)
                if (
                    mpath.is_absolute()
                    or ".." in mpath.parts
                    or not (member.isfile() or member.isdir())
                ):
                    raise ValueError(
                        f"unsafe expression-panel archive member: {member.name!r}"
                    )
            source.extractall(stage, filter="data")
        reloaded = read_panel(stage)
        if reloaded.id != expected_id or reloaded.genome != "hg38":
            raise ValueError(
                f"expression panel identity/build mismatch: "
                f"{reloaded.id!r}/{reloaded.genome!r} != {expected_id!r}/'hg38'"
            )
        return reloaded


def finalize_release_panel(
    panel: ReferencePanel,
    out_dir: Path,
    *,
    sources_md: str,
    tar_path: Path,
) -> dict:
    """Write schema-1 bundle + SOURCES.md, update manifest, pack & verify .tar.gz."""
    out_dir = Path(out_dir)
    tar_path = Path(tar_path)
    if out_dir.exists():
        if any(out_dir.iterdir()):
            raise FileExistsError(f"output panel directory is not empty: {out_dir}")
        out_dir.rmdir()

    write_panel(out_dir, panel, compression="gzip")
    (out_dir / "SOURCES.md").write_text(sources_md.rstrip() + "\n", encoding="utf-8")

    # Recompute dataset.toml so SOURCES.md is integrity-checked alongside schema-1 members.
    members = sorted(["SOURCES.md", "expression.h5", "panel.toml", "profiles.tsv"])
    file_hashes = {name: sha256_file(out_dir / name) for name in members}
    manifest = {"complete": True, "version": 1, "files": file_hashes}
    (out_dir / "dataset.toml").write_text(_dump_toml(manifest), encoding="utf-8")

    reloaded = read_panel(out_dir)
    if reloaded.id != panel.id or reloaded.genome != "hg38":
        raise ValueError("written panel metadata mismatch after reload")
    syms = reloaded.provenance.get("gene_symbols")
    if syms is None or len(syms) != len(reloaded.genes):
        raise ValueError("gene_symbols missing or length mismatch after reload")
    if len(set(reloaded.profiles)) != len(reloaded.profiles):
        raise ValueError("duplicate profile IDs after reload")
    if not np.isfinite(reloaded.expression).all() or np.any(reloaded.expression < 0):
        raise ValueError("non-finite or negative expression values after reload")
    if not np.allclose(reloaded.expression.sum(axis=0), 1.0, atol=1e-8, rtol=1e-6):
        raise ValueError("profile columns do not sum to 1.0 after reload")

    # Pack deterministic flat .tar.gz
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = tar_path.with_name(tar_path.name + ".part")
    tmp_tar.unlink(missing_ok=True)
    archive_files = sorted([*members, "dataset.toml"])
    try:
        with gzip.GzipFile(tmp_tar, "wb", mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w") as tf:
                for name in archive_files:
                    fpath = out_dir / name
                    ti = tf.gettarinfo(fpath, arcname=name)
                    ti.mtime = 0
                    ti.uid = 0
                    ti.gid = 0
                    ti.uname = ""
                    ti.gname = ""
                    ti.mode = 0o644
                    with fpath.open("rb") as fh:
                        tf.addfile(ti, fh)
        tmp_tar.replace(tar_path)
    except Exception:
        tmp_tar.unlink(missing_ok=True)
        raise

    verified = verify_panel_tarball(tar_path, expected_id=panel.id)
    if verified.profiles != reloaded.profiles or verified.genes != reloaded.genes:
        raise ValueError("tarball roundtrip mismatch")

    tar_sha256 = sha256_file(tar_path)
    tar_bytes = tar_path.stat().st_size
    return {
        "id": reloaded.id,
        "genome": reloaded.genome,
        "annotation": reloaded.annotation,
        "n_genes": len(reloaded.genes),
        "n_profiles": len(reloaded.profiles),
        "dir_path": str(out_dir.resolve()),
        "tar_path": str(tar_path.resolve()),
        "tar_bytes": int(tar_bytes),
        "tar_sha256": tar_sha256,
    }


def clean_dir(path: Path) -> None:
    """Remove a staging directory if present."""
    if path.exists():
        shutil.rmtree(path)
