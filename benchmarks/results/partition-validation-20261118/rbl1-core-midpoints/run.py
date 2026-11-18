"""Discover and group the middle 500 kb of every archived RBL1 core locus.

The core union was assembled from historical preferred runs. This is a regional
diagnostic conditional on that panel. Discovery uses no internal seeds and all
observed markers in each window. Comparison labels enter after grouping.
"""

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

archive = Path(__file__).resolve().parent
here = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else archive / "replay"
here.mkdir(parents=True, exist_ok=True)
repo = archive.parents[3]
review = repo / "benchmarks/results/rbl1-preferred-region-union-20261116"
source = here / "code"
if not source.exists():
    with tempfile.TemporaryDirectory(dir=here) as tmp:
        snapshot = Path(tmp) / "code"
        shutil.copytree(
            repo / "src/barcodecnv",
            snapshot / "src/barcodecnv",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        programs = snapshot / "benchmarks"
        programs.mkdir()
        for name in ["validate_native_phase.py", "validate_joint_grouping.py"]:
            shutil.copyfile(repo / "benchmarks" / name, programs / name)
        (programs / "results").symlink_to(
            repo / "benchmarks/results", target_is_directory=True
        )
        snapshot.rename(source)
env = dict(
    os.environ,
    PYTHONPATH=str(source / "src"),
    OMP_NUM_THREADS="1",
    NUMBA_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
control = archive.parent / "rbl1-native-X-pair-discovery/summary.json"
m = json.loads(control.read_text())
annotation = m["arguments"][m["arguments"].index("--ase-annotation") + 1]
union = review / "core_review_regions.tsv"
tasks = []
with union.open() as f:
    for row in csv.DictReader(f, delimiter="\t"):
        a, z = int(row["start"]) - 1, int(row["end"])
        length = min(500_000, z - a)
        left = a + (z - a - length) // 2
        tasks.append((row["core_locus"], row["chromosome"], left, left + length))
manifest = dict(
    core_table=str(union),
    core_sha256=hashlib.sha256(union.read_bytes()).hexdigest(),
    width_bp=500_000,
    windows=tasks,
    ase_probability=m["ase_probability"],
    annotation=annotation,
    redraw_strength=m["redraw_strength"],
    workers=2,
)
(here / "windows.json").write_text(json.dumps(manifest, indent=2) + "\n")


def discover(task):
    name, chrom, a, z = task
    out = here / name
    if (out / "posterior.npz").is_file() and json.loads(
        (out / "summary.json").read_text()
    )["converged"]:
        return
    with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=here) as tmp:
        pending = Path(tmp) / "fit"
        cmd = [
            sys.executable,
            str(source / "benchmarks/validate_native_phase.py"),
            "rbl1",
            chrom,
            str(a),
            str(z),
            "--search",
            "--shared-reference",
            "--focal-candidates",
            "12",
            "--redraw-strength",
            str(m["redraw_strength"]),
            "--ase-annotation",
            annotation,
            "--ase-probability",
            str(m["ase_probability"]),
            "--out",
            str(pending),
        ]
        with (here / (name + ".log")).open("w") as log:
            subprocess.run(
                cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
            )
        summary = json.loads((pending / "summary.json").read_text())
        if not summary["converged"]:
            pending.rename(here / (name + "-unconverged"))
            raise RuntimeError(f"{name} did not converge")
        pending.rename(out)
        print(name, summary["markers"], summary["cut_coordinates"], flush=True)


with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(discover, tasks))
for name in ("grouping", "grouping-multistart"):
    grouping = here / name
    if not grouping.exists():
        with tempfile.TemporaryDirectory(dir=here) as tmp:
            pending = Path(tmp) / "grouping"
            cmd = [
                sys.executable,
                str(source / "benchmarks/validate_joint_grouping.py"),
                str(pending),
                *[str(here / t[0]) for t in tasks],
                "--comparison",
                str(review / "preferred_barcode_partition.tsv"),
            ]
            if name == "grouping-multistart":
                cmd.append("--common-clone-start")
            with (here / (name + ".log")).open("w") as log:
                subprocess.run(
                    cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
                )
            pending.rename(grouping)
    print((grouping / "overlap.tsv").read_text(), flush=True)
for script in ("partition_scores.py", "chr2_g4.py", "chr2_flanks.py"):
    subprocess.run(
        [sys.executable, str(archive / script), str(here)], env=env, check=True
    )
