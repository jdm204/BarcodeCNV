"""Repeat a saved regional run using its frozen runner, package, input files and options.

Usage: python benchmarks/replay_native_phase.py ORIGINAL NEW_DIRECTORY
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def replay(original, destination):
    original, destination = original.resolve(), destination.resolve()
    meta = json.loads((original / "summary.json").read_text())
    if meta["status"] != "complete" or not meta["converged"]:
        raise ValueError("select a completed and converged run")
    # The genome coordinator publishes completed prefetched domains by renaming
    # them. Identify only that known move, then verify the original checksums.
    domains = {}
    for name in meta.get("domains", []):
        folder = Path(name)
        actual = folder
        if not folder.exists() and folder.parent.name == ".prefetch":
            actual = folder.parent.parent / folder.name
        domains[folder] = actual

    def actual_input(name):
        path = Path(name)
        return domains.get(path.parent, path.parent) / path.name

    for name, digest in meta["input_sha256"].items():
        with actual_input(name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"input changed: {name}")
    # Historical runners resolve the input-run directory relative to the script.
    # Run the exact saved script in its original directory layout.
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        results = root / "benchmarks/results"
        results.mkdir(parents=True)
        (root / "src").symlink_to(original / "source")
        grouping = "domains" in meta
        if grouping:
            runner = root / "benchmarks/validate_joint_grouping.py"
            arguments = [str(destination), *map(str, domains.values())]
            if meta.get("profile_strength") is not None:
                arguments.extend(["--profile-strength", str(meta["profile_strength"])])
            if meta.get("common_clone_start"):
                arguments.append("--common-clone-start")
            if meta.get("save_native", (original / "native").is_dir()):
                arguments.append("--save-native")
            if meta.get("comparison"):
                path = Path(meta["comparison"])
                with path.open("rb") as stream:
                    if (
                        hashlib.file_digest(stream, "sha256").hexdigest()
                        != meta["comparison_sha256"]
                    ):
                        raise ValueError(f"comparison labels changed: {path}")
                arguments.extend(
                    ["--comparison", str(path), "--column", meta["comparison_column"]]
                )
        else:
            run = Path(meta["input_run"])
            (results / run.name).symlink_to(run)
            runner = root / "benchmarks/validate_native_phase.py"
            arguments = [*meta["arguments"], "--out", str(destination)]
        shutil.copyfile(original / "runner.py", runner)
        env = dict(os.environ, PYTHONPATH=str(root / "src"), OPENBLAS_NUM_THREADS="1")
        subprocess.run(
            [sys.executable, str(runner), *arguments],
            cwd=root,
            env=env,
            check=True,
        )
        manifest = destination / "summary.json"
        repeat = json.loads(manifest.read_text())
        if not grouping:
            repeat["input_run"] = str(Path(repeat["input_run"]).resolve())
        repeat["input_sha256"] = {
            str(Path(k).resolve()): v for k, v in repeat["input_sha256"].items()
        }
        manifest.write_text(json.dumps(repeat, indent=2) + "\n")
    expected = dict(
        meta,
        input_sha256={str(actual_input(k)): v for k, v in meta["input_sha256"].items()},
    )
    keys = ["software", "input_sha256", "converged"]
    if grouping:
        expected["domains"] = list(map(str, domains.values()))
        keys.extend(("domains", "groups", "options"))
        if "common_clone_start" in meta:
            keys.append("common_clone_start")
        if (original / "native").is_dir() != (destination / "native").is_dir():
            raise ValueError("replayed native archive is missing or unexpected")
        if meta.get("comparison"):
            keys.extend(("comparison_sha256", "comparison_column"))
            if (original / "overlap.tsv").read_bytes() != (
                destination / "overlap.tsv"
            ).read_bytes():
                raise ValueError("replayed group overlap differs")
        if (original / "groups.tsv").read_bytes() != (
            destination / "groups.tsv"
        ).read_bytes():
            raise ValueError("replayed barcode assignments differ")
    else:
        keys.extend(("cuts", "phase_component_anchors"))
    for key in keys:
        if repeat[key] != expected[key]:
            raise ValueError(f"replay differs in {key}")
    np.testing.assert_allclose(repeat["score"], meta["score"], atol=1e-8, rtol=0)
    files = (
        [f"domain-{i + 1}.npz" for i in range(len(meta["domains"]))]
        if grouping
        else ["posterior.npz"]
    )
    if grouping and (original / "native").is_dir():
        native_arrays = sorted(p.name for p in (original / "native").glob("*.npz"))
        if native_arrays != sorted(
            p.name for p in (destination / "native").glob("*.npz")
        ):
            raise ValueError("replayed native domain set differs")
        files.extend(f"native/{name}" for name in native_arrays)
    fields = {}
    for filename in files:
        with np.load(original / filename) as a, np.load(destination / filename) as b:
            if set(a.files) != set(b.files):
                raise ValueError("posterior fields changed")
            for field in a.files:
                np.testing.assert_allclose(
                    a[field],
                    b[field],
                    rtol=1e-10,
                    atol=1e-10,
                    err_msg=f"{filename}: {field}",
                )
            fields[filename] = a.files
    tables = sorted(p.name for p in original.glob("*cohort_evidence.tsv"))
    if tables != sorted(p.name for p in destination.glob("*cohort_evidence.tsv")):
        raise ValueError("replayed cohort evidence table set differs")
    if tables:
        import pandas as pd

        for name in tables:
            pd.testing.assert_frame_equal(
                pd.read_csv(original / name, sep="\t"),
                pd.read_csv(destination / name, sep="\t"),
                check_exact=False,
                rtol=1e-9,
                atol=1e-9,
            )
    record = dict(
        original=str(original),
        replay=str(destination),
        verified=True,
        cohort_evidence_tables=tables,
        fields=fields if grouping else fields["posterior.npz"],
    )
    (destination / "replay.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    replay(args.original, args.destination)
