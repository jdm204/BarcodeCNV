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
    for name, digest in meta["input_sha256"].items():
        with Path(name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"input changed: {name}")
    # Historical runners resolve the input-run directory relative to the script.
    # Run the exact saved script in its original directory layout.
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        results = root / "benchmarks/results"
        results.mkdir(parents=True)
        run = Path(meta["input_run"])
        (results / run.name).symlink_to(run)
        (root / "src").symlink_to(original / "source")
        runner = root / "benchmarks/validate_native_phase.py"
        shutil.copyfile(original / "runner.py", runner)
        env = dict(os.environ, PYTHONPATH=str(root / "src"), OPENBLAS_NUM_THREADS="1")
        subprocess.run(
            [
                sys.executable,
                str(runner),
                *meta["arguments"],
                "--out",
                str(destination),
            ],
            cwd=root,
            env=env,
            check=True,
        )
        manifest = destination / "summary.json"
        repeat = json.loads(manifest.read_text())
        repeat["input_run"] = str(Path(repeat["input_run"]).resolve())
        repeat["input_sha256"] = {
            str(Path(k).resolve()): v for k, v in repeat["input_sha256"].items()
        }
        manifest.write_text(json.dumps(repeat, indent=2) + "\n")
    for key in (
        "software",
        "input_sha256",
        "cuts",
        "converged",
        "phase_component_anchors",
    ):
        if repeat[key] != meta[key]:
            raise ValueError(f"replay differs in {key}")
    np.testing.assert_allclose(repeat["score"], meta["score"], atol=1e-8, rtol=0)
    with (
        np.load(original / "posterior.npz") as a,
        np.load(destination / "posterior.npz") as b,
    ):
        if set(a.files) != set(b.files):
            raise ValueError("posterior fields changed")
        for field in a.files:
            np.testing.assert_allclose(
                a[field], b[field], rtol=1e-10, atol=1e-10, err_msg=field
            )
    record = dict(
        original=str(original), replay=str(destination), verified=True, fields=a.files
    )
    (destination / "replay.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    replay(args.original, args.destination)
