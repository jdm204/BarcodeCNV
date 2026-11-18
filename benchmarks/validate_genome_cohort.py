"""Run reproducible chromosome-domain validation on frozen benchmark cohorts.

Default geometry is the earlier shared-boundary catalogue. --discover fits new
cuts within each assessment domain. Both modes refit gene scales and native
phase, then search for one joint clone partition across all assessed domains.
Rerunning the same command uses the saved code and resumes completed domains.
"""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

RUNS = dict(
    rbl1="rbl1-genome-include-dual-20261117",
    watermelon="watermelon-genome-unified-dual-20261117",
)
RUNS["rbl1-counts"] = "rbl1-genome-include-counts-20261117"
SCRIPTS = ("validate_native_phase.py", "validate_joint_grouping.py")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def record(path, data):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", choices=RUNS)
    ap.add_argument("out", type=Path)
    ap.add_argument("--annotation", type=Path)
    ap.add_argument("--discover", action="store_true")
    args = ap.parse_args()
    if args.dataset == "rbl1-counts" and args.annotation:
        ap.error("--annotation supplies SNP hosts for dual evidence")
    root = Path(__file__).resolve().parents[1]
    out = args.out.resolve()
    run = root / "benchmarks/results" / RUNS[args.dataset]
    out.mkdir(exist_ok=True, parents=True)
    with (out / "coordinator.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        code = out / "code"
        settings = dict(
            dataset=args.dataset,
            input_run=str(run),
            discover=args.discover,
            allele_annotation=str(args.annotation.resolve())
            if args.annotation
            else None,
            annotation_sha256=sha(args.annotation) if args.annotation else None,
            domains_sha256=sha(run / "domains.tsv"),
        )
        if code.is_dir():
            if json.loads((code / "settings.json").read_text()) != settings:
                raise ValueError("resume settings differ from the frozen run")
        else:
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                tree = Path(tmp) / "code"
                (tree / "benchmarks/results").mkdir(parents=True)
                (tree / "benchmarks/results" / run.name).symlink_to(run)
                shutil.copytree(
                    root / "src/barcodecnv",
                    tree / "src/barcodecnv",
                    ignore=shutil.ignore_patterns("__pycache__"),
                )
                for name in SCRIPTS:
                    shutil.copyfile(
                        root / "benchmarks" / name, tree / "benchmarks" / name
                    )
                record(tree / "settings.json", settings)
                tree.rename(code)
        env = dict(
            os.environ,
            PYTHONPATH=str(code / "src"),
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            NUMBA_NUM_THREADS="1",
            MPLCONFIGDIR="/tmp/bcnv-genome-check-mpl",
        )
        with (run / "domains.tsv").open() as f:
            domains = list(csv.DictReader(f, delimiter="\t"))
        state = dict(
            settings=settings,
            total_domains=len(domains),
            complete_domains=[],
            status="running",
        )

        def stage(name, command):
            dest = out / name
            if dest.is_dir():
                summary = json.loads((dest / "summary.json").read_text())
                if summary["status"] != "complete":
                    raise ValueError(f"incomplete published stage {name}")
                return summary
            attempt = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=out))
            # Incomplete attempts remain inspectable; only successful outputs
            # acquire their stable directory name.
            tmpout = attempt / "fit"
            command = [str(tmpout) if x == "{out}" else str(x) for x in command]
            state["current"] = name
            state["attempt"] = str(attempt)
            record(out / "progress.json", state)
            with (attempt / "run.log").open("w") as log:
                subprocess.run(
                    [sys.executable, *command],
                    env=env,
                    cwd=code,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            summary = json.loads((tmpout / "summary.json").read_text())
            if summary["status"] != "complete":
                raise RuntimeError(f"{name}: no completed fit")
            (attempt / "run.log").rename(tmpout / "run.log")
            tmpout.rename(dest)
            attempt.rmdir()
            return summary

        try:
            # Short domains yield early checks; all domains enter grouping
            # in the input's genomic order.
            for d in sorted(domains, key=lambda r: int(r["markers"])):
                cmd = [
                    code / "benchmarks" / SCRIPTS[0],
                    args.dataset,
                    d["chrom"],
                    d["start"],
                    d["end"],
                    "--shared-reference",
                    "--out",
                    "{out}",
                ]
                if args.annotation:
                    cmd += [
                        "--ase-annotation",
                        args.annotation.resolve(),
                        "--ase-probability",
                        "0.03",
                    ]
                if args.discover:
                    cmd += ["--search"]
                else:
                    cmd += [
                        "--fixed-boundaries",
                        run / "blocks" / d["name"] / "boundaries.tsv",
                    ]
                summary = stage(d["name"], cmd)
                state["complete_domains"].append(d["name"])
                if not summary["converged"]:
                    state.setdefault("unconverged_domains", []).append(d["name"])
                record(out / "progress.json", state)
            if state.get("unconverged_domains"):
                raise RuntimeError(
                    "domain fits exhausted their iteration budgets; see progress.json"
                )
            label = "previous_group" if args.dataset == "watermelon" else "clone"
            grouped = stage(
                "grouping",
                [
                    code / "benchmarks" / SCRIPTS[1],
                    "{out}",
                    *[out / d["name"] for d in domains],
                    "--comparison",
                    run / "event_filters-clone_profile/groups-labelled.tsv",
                    "--column",
                    label,
                ],
            )
            state.update(
                status="complete",
                converged=grouped["converged"],
                groups=grouped["groups"],
            )
        except Exception as e:
            state.update(status="failed", error=str(e))
            raise
        finally:
            record(out / "progress.json", state)


if __name__ == "__main__":
    main()
