"""External tool resolution, command logging, config discovery, and JSON/file provenance."""

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import threading
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter

import pandas as pd

from ..io.expression import ExpressionInput
from .reference import FittedReference, ReferencePanel


def resolve_outs_paths(outs) -> tuple[Path, Path]:
    """Return ``(matrix_path, bam_path)`` for a Cell Ranger ``outs`` directory."""
    outs = Path(outs)
    matrix_path = outs / "filtered_feature_bc_matrix.h5"
    if not matrix_path.is_file():
        matrix_path = outs / "filtered_feature_bc_matrix"
    return matrix_path, outs / "possorted_genome_bam.bam"


def resolve_tools(needed, configured=None) -> dict[str, str]:
    """Resolve executable paths for required external CLI tools."""
    configured = configured or {}
    tools: dict[str, str] = {}
    for name in set(needed):
        executable = configured.get(name)
        if not (executable and os.access(executable, os.X_OK)):
            executable = shutil.which(name)
        if not executable or not os.access(executable, os.X_OK):
            raise ValueError(
                f"{name} unavailable; configure preprocessing tools or add to PATH"
            )
        tools[name] = str(Path(executable).absolute())
    return tools


def resolve_resource(directory, chrom, kind, *, genome=None):
    import re

    from ..core.genome import (
        DEFAULT_GENOME,
        canonical_genome_build,
        get_genome,
        is_supported_genome,
    )

    directory = Path(directory)
    bare = chrom.removeprefix("chr")
    if kind == "panel":
        names = [
            f"1kGP_HC_{chrom}.bref3",
            f"1kGP_HC_{bare}.bref3",
            f"{chrom}.bref3",
            f"{bare}.bref3",
        ]
        if chrom == "chrX":
            names.append("1kGP_HC_chrX_nonPAR.bref3")
        for name in names:
            if (directory / name).is_file():
                return directory / name
        raise FileNotFoundError(f"no {kind} for {chrom} in {directory}")

    eff_genome = DEFAULT_GENOME if genome is None else genome
    target_build = canonical_genome_build(eff_genome)
    if is_supported_genome(eff_genome):
        spec = get_genome(eff_genome)
        valid_tokens = {spec.name.lower(), *(a.lower() for a in spec.aliases)}
    else:
        valid_tokens = {target_build.lower(), str(eff_genome).strip().lower()}

    # Match build-labelled PLINK genetic maps for the requested genome build
    # (preferring plink.chr{chrom}.<build>.map over plink.{chrom}.<build>.map),
    # without substring matching (chr1 never matches chr10).
    pat = re.compile(rf"^plink\.(chr)?{re.escape(chrom)}\.([^.]+)\.map$")
    matching: list[tuple[int, str, Path]] = []
    conflicting: list[Path] = []
    if directory.is_dir():
        for entry in sorted(directory.iterdir()):
            if not entry.is_file():
                continue
            m = pat.match(entry.name)
            if m is None:
                continue
            build_token = m.group(2)
            is_match = (
                build_token.lower() in valid_tokens
                or canonical_genome_build(build_token) == target_build
            )
            if is_match:
                # Prefer plink.chr{chrom}.<build>.map (rank 0) over plink.{chrom}.<build>.map (rank 1).
                rank = 0 if m.group(1) else 1
                matching.append((rank, entry.name, entry))
            else:
                conflicting.append(entry)
    if matching:
        matching.sort(key=lambda item: (item[0], item[1]))
        return matching[0][2]
    for name in (f"{chrom}.map", f"{bare}.map"):
        if (directory / name).is_file():
            return directory / name
    if conflicting:
        raise ValueError(
            f"genetic map {conflicting[0].name!r} for {chrom} does not match "
            f"requested genome {target_build!r}"
        )
    # Deliberately no substring fallback: chr1 must never accidentally select chr10.
    raise FileNotFoundError(f"no {kind} for {chrom} in {directory}")


def provenance(path, *, digest=False):
    if isinstance(path, ExpressionInput):
        return path.provenance()
    if isinstance(path, FittedReference):
        return dict(
            kind="fitted_reference", profile=provenance(path.profile), audit=path.audit
        )
    if isinstance(path, ReferencePanel):
        return dict(
            kind="reference_panel",
            id=path.id,
            genome=path.genome,
            sha256=hashlib.sha256(path.expression.tobytes()).hexdigest(),
        )
    if isinstance(path, Mapping):
        return dict(
            kind="reference_profile",
            sha256=hashlib.sha256(
                json.dumps(dict(path), sort_keys=True).encode()
            ).hexdigest(),
        )
    if isinstance(path, pd.DataFrame):
        return dict(
            kind="table",
            rows=len(path),
            sha256=hashlib.sha256(path.to_csv(index=False).encode()).hexdigest(),
        )
    path = Path(path).resolve()
    stat = path.stat()
    result = dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    if digest and path.is_file():
        from ..io.fs import file_digest

        result["sha256"] = file_digest(path)
    return result


def write_json(path, value):
    from ..io.fs import atomic_json

    return atomic_json(path, value, allow_nan=True)


class CommandError(RuntimeError):
    """Subprocess failure carrying the exact argv and log path of the failed call."""

    def __init__(self, message, *, argv, log):
        super().__init__(message)
        self.argv = list(argv)
        self.log = Path(log)


class Commands:
    def __init__(self, tools, out):
        self.tools = tools
        self.out = out
        self.history = []
        self._lock = threading.Lock()

    def __call__(self, name, *args):
        argv = [self.tools[name], *map(str, args)]
        with self._lock:
            idx = len(self.history)
            log = self.out / f"{idx:02d}-{name}.log"
            entry = dict(argv=argv, log=str(log))
            self.history.append(entry)
        t0 = perf_counter()
        with log.open("x", encoding="utf-8") as handle:
            handle.write("$ " + shlex.join(argv) + "\n\n")
            handle.flush()
            try:
                subprocess.run(
                    argv, stdout=handle, stderr=subprocess.STDOUT, check=True
                )
            except subprocess.CalledProcessError as exc:
                handle.write(f"\nExit status: {exc.returncode}\n")
                raise CommandError(
                    f"{name} failed (exit status {exc.returncode}); see {log}",
                    argv=argv,
                    log=log,
                ) from exc
            except OSError as exc:
                handle.write(f"Could not start command: {exc}\n")
                raise CommandError(
                    f"Could not start {name}; see {log}", argv=argv, log=log
                ) from exc
            finally:
                elapsed = round(perf_counter() - t0, 3)
                with self._lock:
                    entry["elapsed_seconds"] = elapsed


def discover_config(explicit=None, *, genome=None):
    """Explicit path, environment, working directory, then source checkout."""
    if explicit is not None:
        return Path(explicit)
    if value := os.environ.get("BARCODECNV_PREPROCESS_CONFIG"):
        return Path(value)
    from ..core.genome import DEFAULT_GENOME
    from .resources import default_config

    checkout = Path(__file__).resolve().parents[3]
    for candidate in (
        Path.cwd() / ".preprocessing/config.json",
        checkout / ".preprocessing/config.json",
        default_config(DEFAULT_GENOME if genome is None else genome),
    ):
        if candidate.is_file():
            return candidate
    return None
