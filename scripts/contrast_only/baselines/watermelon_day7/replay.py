"""Verify Watermelon controls, or run a fresh genomic fit from saved discovery."""

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTROL = "watermelon-day7-baseline-20261122"
ARCHIVES = {
    "counts": "watermelon-genome-counts-20261122",
    "dual": "watermelon-genome-unified-dual-20261117",
    "molecule": "watermelon-molecule-dual-20261122",
}
FIELDS = {
    "boundaries": (
        "boundary_id",
        "chromosome",
        "coordinate",
        "kind",
        "gap_start",
        "gap_end",
    ),
    "segments": ("segment_id", "chromosome", "start", "end", "marker_indices"),
    "events": (
        "event_id",
        "chromosome",
        "start",
        "end",
        "state_label",
        "copy_number",
        "left_censored",
        "right_censored",
    ),
    "assignments": ("event_id", "barcode", "status"),
}


def read_table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def table_digest(rows, fields):
    values = sorted(tuple(row[field] for field in fields) for row in rows)
    payload = json.dumps(values, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def call_controls(archive):
    return {
        name: table_digest(read_table(archive / "result" / f"{name}.tsv"), fields)
        for name, fields in FIELDS.items()
    }


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_equal(actual, expected, message):
    if actual != expected:
        raise ValueError(f"{message}: got {actual!r}, expected {expected!r}")


def partition(rows, column):
    groups = {}
    barcodes = set()
    for row in rows:
        barcode = row["barcode"]
        if barcode in barcodes:
            raise ValueError(f"duplicate barcode {barcode}")
        groups.setdefault(row[column], set()).add(barcode)
        barcodes.add(barcode)
    return {frozenset(members) for members in groups.values()}


def verify_fit(directory, mode, expected):
    observed = read_table(directory / "groups.tsv")
    require_equal(
        partition(observed, "group"),
        partition(read_table(HERE / "memberships.tsv"), mode),
        f"{mode} genomic partition",
    )
    summary = json.loads((directory / "summary.json").read_text())
    for key in ("groups", "segments", "local_status", "search_budget_exhausted"):
        require_equal(summary[key], expected["fit"][key], f"{mode} {key}")
    verification = json.loads((directory / "verification.json").read_text())
    if not math.isclose(verification["score_difference"], 0, abs_tol=1e-6):
        raise ValueError(f"{mode} log-space objective verification failed")
    if not math.isclose(
        verification["reference_log_space_objective"],
        expected["log_space_objective"],
        rel_tol=0,
        abs_tol=1e-6,
    ):
        raise ValueError(f"{mode} objective differs from control")
    raw = json.loads((directory / "raw-fit.json").read_text())
    order = raw["metadata"]["diagnostic_barcode_order"]
    require_equal(order, [r["barcode"] for r in observed], f"{mode} barcode order")
    edges = [
        {"left": min(order[i], order[j]), "right": max(order[i], order[j])}
        for i, j in raw["metadata"]["incompatible_pairs"]
    ]
    require_equal(
        table_digest(edges, ("left", "right")),
        expected["local_edge_digest"],
        f"{mode} accepted local incompatibilities",
    )
    groups = {r["barcode"]: r["group"] for r in observed}
    if any(groups[p["left"]] == groups[p["right"]] for p in edges):
        raise ValueError(f"{mode} fit violates a local incompatibility")


def check_archive(archives, mode, expected):
    source = archives / ARCHIVES[mode]
    require_equal(call_controls(source), expected["call_digests"], f"{mode} calls")
    for name, digest in expected["inputs_sha256"].items():
        require_equal(file_digest(source / name), digest, f"{mode} {name}")
    return source


def replay_molecules(archives, output, expected):
    """Rebuild dosage and phase from the saved, BAM-derived read catalogue."""
    import h5py
    import numpy as np

    source = archives / ARCHIVES["molecule"]
    output.mkdir(parents=True, exist_ok=False)
    export_source(output / "source", expected["source_commit"])
    cfg = json.loads((HERE / "molecule-settings.json").read_text())
    cfg["prepared"] = str(source / "matched-sites.h5")
    (output / "input-settings.json").write_text(json.dumps(cfg))
    env = dict(os.environ, PYTHONPATH=str(output / "source"), OPENBLAS_NUM_THREADS="1")
    for name in ("make_input.py", "physical_phase.py"):
        shutil.copy2(HERE.parent / "molecule_dual" / name, output)
        subprocess.run([sys.executable, str(output / name)], env=env, check=True)
    for name in ("count-audit.json", "physical-phase-audit.json"):
        require_equal(
            json.loads((output / name).read_text()),
            json.loads((source / name).read_text()),
            name,
        )
    for name in ("physical-factors.jsonl", "physical-transitions.npy"):
        require_equal(file_digest(output / name), file_digest(source / name), name)
    with (
        h5py.File(source / "molecule-input.h5") as ref,
        h5py.File(output / "molecule-input.h5") as fresh,
    ):
        for allele in ("h1", "h2"):
            for field in ("data", "indices", "indptr", "shape"):
                key = f"counts/{allele}/{field}"
                np.testing.assert_array_equal(ref[key][:], fresh[key][:], err_msg=key)


def verify_constraints(directory, expected):
    contrasts = [
        row
        for row in read_table(directory / "contrasts.tsv")
        if row["accepted"] == "True"
    ]
    fields = ("region", "barcode1", "barcode2", *expected["constraint_state_fields"])
    require_equal(
        table_digest(contrasts, fields),
        expected["constraint_digest"],
        f"{directory.name} strict regional constraints",
    )
    report = json.loads((directory / "constraint-summary.json").read_text())
    require_equal(report, expected["constraint_summary"], f"{directory.name} graph")


def replay_constraints(archives, output, mode, expected):
    source = check_archive(archives, mode, expected)
    repo = HERE.parents[3]
    output.mkdir(parents=True, exist_ok=False)
    (output / "scripts").symlink_to(repo / "scripts")
    (output / ".preprocessing").symlink_to(repo / ".preprocessing")
    results = output / "benchmarks/results"
    control = results / CONTROL
    work = control / mode
    work.mkdir(parents=True)
    for name in {ARCHIVES[mode], ARCHIVES["dual"]}:
        (results / name).symlink_to(archives / name)
    for path in (HERE / "constraints").glob("*.py"):
        shutil.copy2(path, control)
    env = dict(
        os.environ,
        PYTHONPATH=str(repo / "src"),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    if mode == "counts":
        subprocess.run(
            [sys.executable, str(control / "counts_constraints.py")],
            env=env,
            check=True,
        )
    else:
        for name in (
            "result",
            "site-emissions.npy",
            "region-evidence.npz",
            "phase-transitions.npy",
            "phase-initial.npy",
        ):
            (work / name).symlink_to(source / name)
        cfg = json.loads((HERE / "molecule-settings.json").read_text())
        (work / "settings.json").write_text(json.dumps({"model": cfg["model"]}))
        calibration = "prepared.json" if mode == "dual" else "calibration.json"
        (work / "calibration.json").symlink_to(source / calibration)
        for script in ("dual_constraints.py", "report.py"):
            subprocess.run(
                [sys.executable, str(control / script), mode], env=env, check=True
            )
    verify_constraints(work, expected)


def export_source(directory, commit):
    directory.mkdir()
    repo = subprocess.check_output(
        ["git", "-C", str(HERE), "rev-parse", "--show-toplevel"], text=True
    ).strip()
    with subprocess.Popen(
        ["git", "-C", repo, "archive", commit + ":src", "barcodecnv"],
        stdout=subprocess.PIPE,
    ) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tree:
            tree.extractall(directory, filter="data")
        if proc.wait() != 0:
            raise RuntimeError("could not export the pinned package")


def stage(archives, output, mode, expected):
    source = check_archive(archives, mode, expected)
    output.mkdir(parents=True, exist_ok=False)
    archive = output / ARCHIVES[mode]
    archive.mkdir()
    for name in ("result", "region-evidence.npz"):
        (archive / name).symlink_to(source / name)
    if mode == "molecule":
        for name in ("molecule-input.h5", "physical-transitions.npy"):
            (archive / name).symlink_to(source / name)
        shutil.copy2(HERE.parent / "molecule_dual/apply_physical.py", archive)
    adapter = (
        HERE / "runner/counts_adapter.py"
        if mode == "counts"
        else HERE.parent / "molecule_dual/dual_adapter.py"
    )
    shutil.copy2(adapter, archive / "group.py")
    export_source(archive / "source", expected["source_commit"])
    helpers = output / "rbl1-local-eligibility-20261116"
    helpers.mkdir()
    shutil.copy2(HERE / "runner/factorized_integration.py", helpers)
    cfg = output / "rbl1-molecule-cold-20261121"
    cfg.mkdir()
    shutil.copy2(HERE / "runner/settings.json", cfg)
    runner = output / CONTROL
    (runner / mode).mkdir(parents=True)
    for name in ("genomic.py", "local_forward.py", "check_group_result.py"):
        shutil.copy2(HERE / "runner" / name, runner)
    return runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("check", "stage", "fit", "constraints", "molecules")
    )
    parser.add_argument("mode", choices=tuple(ARCHIVES))
    parser.add_argument(
        "archives", type=Path, help="parent of the local Watermelon data archives"
    )
    parser.add_argument(
        "--output", type=Path, help="new working directory for stage or fit"
    )
    parser.add_argument(
        "--control",
        type=Path,
        help="completed run to check; defaults to the baseline archive",
    )
    args = parser.parse_args()
    archives = args.archives.resolve()
    expected = json.loads((HERE / "expected.json").read_text())["modes"][args.mode]
    if args.action == "check":
        check_archive(archives, args.mode, expected)
        control = args.control or archives / CONTROL
        verify_fit(control / args.mode / "genomic", args.mode, expected)
        verify_constraints(control / args.mode, expected)
        for design, stats in expected["clone_sharing"].items():
            path = control / "clone-sharing" / args.mode / design / "summary.json"
            observed = json.loads(path.read_text())
            require_equal(
                {k: observed[k] for k in stats},
                stats,
                f"{args.mode} {design} borrowing",
            )
    else:
        if not args.output:
            parser.error(f"{args.action} requires --output")
        if args.action == "molecules":
            if args.mode != "molecule":
                parser.error("molecules requires the molecule input")
            replay_molecules(archives, args.output.resolve(), expected)
            print("molecule dosage and physical phase reproduced", flush=True)
            return
        if args.action == "constraints":
            replay_constraints(archives, args.output.resolve(), args.mode, expected)
            print(f"constraints passed for {args.mode}", flush=True)
            return
        runner = stage(archives, args.output.resolve(), args.mode, expected)
        if args.action == "fit":
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
            for name in ("genomic.py", "check_group_result.py"):
                subprocess.run(
                    [sys.executable, "-u", str(runner / name), args.mode],
                    env=env,
                    check=True,
                )
            verify_fit(runner / args.mode / "genomic", args.mode, expected)
    print(f"{args.action} passed for {args.mode}", flush=True)


if __name__ == "__main__":
    main()
