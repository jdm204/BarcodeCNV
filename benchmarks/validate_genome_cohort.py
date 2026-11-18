"""Run reproducible chromosome-domain validation on frozen benchmark cohorts.

Default geometry is the earlier shared-boundary catalogue. New --discover runs
derive domains from the full usable marker grid and fit cuts within each.
--catalogue-domains restricts discovery to the earlier assessment spans.
Both modes refit gene scales and native
phase, then search for one joint clone partition across all assessed domains.
Rerunning the same command uses the saved code and resumes completed domains.
Add --precompute-domain NAME to the same command to fit one pending domain
in another process. Domain workers share one lock per stage. The coordinator
collects completed fits in its scheduled order and groups in genomic order.
"""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from time import perf_counter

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


def comparison_reference(run, dataset):
    if dataset == "rbl1-counts":
        return run / "event_filters-genomic_profile/groups.tsv", "group"
    column = "previous_group" if dataset == "watermelon" else "clone"
    return run / "event_filters-clone_profile/groups-labelled.tsv", column


def compare_groups(fitted, reference, column):
    """Compare partitions by barcode identity, allowing arbitrary numeric group IDs."""

    def load(path, field):
        labels = {}
        with path.open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                barcode, label = row["barcode"], row[field]
                if not barcode or not label or barcode in labels:
                    raise ValueError(
                        f"invalid or duplicate barcode assignment in {path}"
                    )
                labels[barcode] = label
        return labels

    observed, expected = load(fitted, "group"), load(reference, column)
    if not expected or observed.keys() != expected.keys():
        raise ValueError("comparison requires identical nonempty barcode sets")
    overlap = {}
    assigned = []
    for barcode in sorted(expected):
        old, new = expected[barcode], observed[barcode]
        overlap.setdefault(old, Counter())[new] += 1
        if old != "0" and new != "0":
            assigned.append(barcode)
    # Zero marks an unassigned barcode. Pairs involving one carry no claim
    # about shared clone identity. Compare their assignment status separately.
    split = merged = 0
    for i, a in enumerate(assigned):
        for b in assigned[:i]:
            before, after = expected[a] == expected[b], observed[a] == observed[b]
            split += before and not after
            merged += after and not before
    unassigned_changed = sorted(
        b for b in expected if (expected[b] == "0") != (observed[b] == "0")
    )
    return dict(
        fitted=str(fitted.resolve()),
        fitted_sha256=sha(fitted),
        reference=str(reference.resolve()),
        reference_sha256=sha(reference),
        reference_column=column,
        barcodes=len(expected),
        jointly_assigned=len(assigned),
        reference_groups=len(set(expected.values()) - {"0"}),
        fitted_groups=len(set(observed.values()) - {"0"}),
        overlap_by_reference=overlap,
        split_pairs=split,
        merged_pairs=merged,
        changed_assignment_status=unassigned_changed,
        identical_memberships=not (split or merged or unassigned_changed),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", choices=RUNS)
    ap.add_argument("out", type=Path)
    ap.add_argument(
        "--compare-only",
        action="store_true",
        help="write the membership comparison for an existing converged genome run",
    )
    ap.add_argument("--annotation", type=Path)
    ap.add_argument("--discover", action="store_true")
    ap.add_argument(
        "--catalogue-domains",
        action="store_true",
        help="restrict cut discovery to the earlier assessment intervals",
    )
    ap.add_argument("--redraw-strength", type=float)
    ap.add_argument("--focal-candidates", type=int, default=0)
    ap.add_argument(
        "--prepare-only",
        action="store_true",
        help="freeze the validation inputs and source before scheduling domains",
    )
    ap.add_argument("--common-counts-start", action="store_true")
    ap.add_argument("--accelerate-profiles", action="store_true")
    ap.add_argument("--phase-inner-iterations", type=int, default=0)
    ap.add_argument(
        "--common-clone-start",
        action="store_true",
        help="compare pooled and barcode initializations in joint grouping",
    )
    ap.add_argument(
        "--precompute-domain",
        metavar="NAME",
        help="fit one queued domain with the frozen run's settings and source for the coordinator to collect",
    )
    ap.add_argument(
        "--first-domain",
        action="append",
        default=[],
        metavar="NAME",
        help="schedule this domain before the remaining genome (repeatable, in order)",
    )
    ap.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="maximum simultaneous independent domain workers",
    )
    args = ap.parse_args()
    if args.focal_candidates < 0 or (args.focal_candidates and not args.discover):
        ap.error(
            "--focal-candidates requires a nonnegative budget and de novo discovery"
        )
    if args.jobs < 1:
        ap.error("--jobs must be a positive integer")
    if args.accelerate_profiles and (args.redraw_strength is None or not args.discover):
        ap.error("--accelerate-profiles requires frequency-profiled boundary discovery")
    if args.phase_inner_iterations < 0 or (
        args.phase_inner_iterations
        and (args.redraw_strength is None or args.dataset == "rbl1-counts")
    ):
        ap.error("extra phase iterations require a dual frequency fit")
    if len(set(args.first_domain)) != len(args.first_domain):
        ap.error("each priority domain may be supplied once")
    if args.catalogue_domains and not args.discover:
        ap.error("--catalogue-domains applies to discovery runs")
    if args.redraw_strength is not None and (
        not math.isfinite(args.redraw_strength) or args.redraw_strength <= 0
    ):
        ap.error("--redraw-strength must be positive")
    if args.common_counts_start and args.dataset != "rbl1-counts":
        ap.error("--common-counts-start requires counts-only data")
    if args.dataset == "rbl1-counts" and args.annotation:
        ap.error("--annotation supplies SNP hosts for dual evidence")
    root = Path(__file__).resolve().parents[1]
    out = args.out.resolve()
    if args.prepare_only and (args.precompute_domain or args.compare_only):
        ap.error("use --prepare-only separately from fitting or comparison")
    if args.precompute_domain and (
        args.compare_only or not (out / "code/settings.json").is_file()
    ):
        ap.error("--precompute-domain needs an existing frozen genome run")
    run = (root / "benchmarks/results" / RUNS[args.dataset]).resolve()
    reference, label = comparison_reference(run, args.dataset)
    if args.compare_only:
        published = json.loads((out / "progress.json").read_text())
        if (
            published["settings"]["dataset"] != args.dataset
            or published["status"] != "complete"
            or not published["converged"]
        ):
            ap.error(
                "comparison requires a completed, converged genome run for this dataset"
            )
        record(
            out / "membership-comparison.json",
            compare_groups(out / "grouping/groups.tsv", reference, label),
        )
        return
    out.mkdir(exist_ok=True, parents=True)
    with (out / "coordinator.lock").open("a+") as lock:
        if not args.precompute_domain:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        code = out / "code"
        saved = (
            json.loads((code / "settings.json").read_text()) if code.is_dir() else None
        )
        native_domains = (
            args.discover
            and not args.catalogue_domains
            and (saved is None or saved.get("domain_policy") == "eligible_genome")
        )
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
        if args.redraw_strength is not None:
            settings["redraw_strength"] = args.redraw_strength
        if args.focal_candidates:
            settings["focal_candidates"] = args.focal_candidates
        if args.common_counts_start:
            settings["common_counts_start"] = True
        if args.accelerate_profiles:
            settings["accelerate_profiles"] = True
        if args.phase_inner_iterations:
            settings["phase_inner_iterations"] = args.phase_inner_iterations
        if args.common_clone_start:
            settings["common_clone_start"] = True
        if code.is_dir():
            if native_domains:
                settings.update(
                    domain_policy="eligible_genome",
                    native_domains_sha256=sha(code / "domains.tsv"),
                )
                coverage = json.loads((code / "domain-coverage.json").read_text())
                if sha(Path(coverage["prepared"])) != coverage["prepared_sha256"]:
                    raise ValueError(
                        "prepared evidence changed since the native domains were frozen"
                    )
            if saved != settings:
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
                if native_domains:
                    helper = tree / "benchmarks/prepare_genome_domains.py"
                    shutil.copyfile(root / "benchmarks" / helper.name, helper)
                    subprocess.run(
                        [sys.executable, str(helper), str(run), str(tree)],
                        env=dict(os.environ, PYTHONPATH=str(tree / "src")),
                        check=True,
                    )
                    settings.update(
                        domain_policy="eligible_genome",
                        native_domains_sha256=sha(tree / "domains.tsv"),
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
        with ((code if native_domains else run) / "domains.tsv").open() as f:
            domains = list(csv.DictReader(f, delimiter="\t"))
        priority = {name: i for i, name in enumerate(args.first_domain)}
        unknown = priority.keys() - {d["name"] for d in domains}
        if unknown:
            ap.error(f"unknown priority domains: {sorted(unknown)}")
        state = dict(
            settings=settings,
            total_domains=len(domains),
            complete_domains=[],
            active_attempts={},
            jobs=args.jobs,
            first_domains=args.first_domain,
            status="running",
        )

        if args.prepare_only:
            if not (out / "progress.json").exists():
                record(out / "progress.json", dict(state, status="prepared"))
            return

        progress_lock = Lock()
        started = perf_counter()

        def checkpoint():
            if args.precompute_domain:
                return
            state["elapsed_seconds_this_invocation"] = perf_counter() - started
            if args.jobs == 1:
                active = next(iter(state["active_attempts"].items()), (None, None))
                state["current"], state["attempt"] = active
            record(out / "progress.json", state)

        def stage(name, command):
            # A helper can prepare a future domain while an older coordinator
            # drains its current jobs. Only the coordinator publishes to out/name.
            prefetch = out / ".prefetch"
            prefetch.mkdir(exist_ok=True)
            with (prefetch / f"{name}.lock").open("a+") as claim:
                fcntl.flock(claim, fcntl.LOCK_EX)
                return fit_or_collect(name, command, prefetch)

        def fit_or_collect(name, command, prefetch):
            dest = out / name
            ready = prefetch / name
            for completed in (dest, ready):
                if not completed.is_dir():
                    continue
                summary = json.loads((completed / "summary.json").read_text())
                if summary["status"] != "complete":
                    raise ValueError(f"incomplete published stage {name}")
                if completed == ready and not args.precompute_domain:
                    ready.rename(dest)
                return summary
            if args.precompute_domain:
                dest = ready
            attempt = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=dest.parent))
            # Incomplete attempts remain inspectable; only successful outputs
            # acquire their stable directory name.
            tmpout = attempt / "fit"
            command = [str(tmpout) if x == "{out}" else str(x) for x in command]
            with progress_lock:
                state["active_attempts"][name] = str(attempt)
                checkpoint()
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

        def fit_domain(d):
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
            if args.redraw_strength is not None:
                cmd += ["--redraw-strength", str(args.redraw_strength)]
            if args.common_counts_start:
                cmd += ["--common-counts-start"]
            if args.accelerate_profiles:
                cmd.append("--accelerate-profiles")
            if args.phase_inner_iterations:
                cmd += ["--phase-inner-iterations", str(args.phase_inner_iterations)]
            if args.discover:
                cmd += ["--search"]
                if args.focal_candidates:
                    cmd += ["--focal-candidates", str(args.focal_candidates)]
            else:
                cmd += [
                    "--fixed-boundaries",
                    run / "blocks" / d["name"] / "boundaries.tsv",
                ]
            return stage(d["name"], cmd)

        if args.precompute_domain:
            row = next(
                (d for d in domains if d["name"] == args.precompute_domain), None
            )
            if row is None:
                ap.error(f"unknown domain: {args.precompute_domain}")
            summary = fit_domain(row)
            if not summary["converged"]:
                raise RuntimeError(f"domain {row['name']} did not converge")
            return

        try:
            # Publish successful fits independently; downstream grouping always
            # consumes all domains once in the original input order.
            ordered = sorted(
                domains,
                key=lambda d: (
                    priority.get(d["name"], len(priority)),
                    int(d["markers"]),
                ),
            )
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                futures = {pool.submit(fit_domain, d): d["name"] for d in ordered}
                try:
                    for future in as_completed(futures):
                        name = futures[future]
                        try:
                            summary = future.result()
                        except Exception as exc:
                            with progress_lock:
                                attempt = state["active_attempts"].pop(name, None)
                                failure = dict(error=str(exc), attempt=attempt)
                                if attempt:
                                    manifest = Path(attempt) / "fit/summary.json"
                                    if manifest.is_file():
                                        try:
                                            report = json.loads(manifest.read_text())
                                            failure["worker_error"] = report.get(
                                                "error"
                                            )
                                            if report.get("detail"):
                                                failure["worker_detail"] = report[
                                                    "detail"
                                                ]
                                        except (OSError, ValueError):
                                            pass  # Keep the original failure and its log.
                                state.setdefault("failed_domains", {})[name] = failure
                                checkpoint()
                            continue
                        with progress_lock:
                            state["active_attempts"].pop(name, None)
                            state["complete_domains"].append(name)
                            if not summary["converged"]:
                                state.setdefault("unconverged_domains", []).append(name)
                            checkpoint()
                except BaseException:
                    for other in futures:
                        other.cancel()
                    raise
            if state.get("failed_domains") or state.get("unconverged_domains"):
                raise RuntimeError(
                    "domain errors or unconverged fits prevent grouping; see progress.json"
                )
            grouped = stage(
                "grouping",
                [
                    code / "benchmarks" / SCRIPTS[1],
                    "{out}",
                    *[out / d["name"] for d in domains],
                    *(["--common-clone-start"] if args.common_clone_start else []),
                    "--comparison",
                    reference,
                    "--column",
                    label,
                ],
            )
            state["active_attempts"].pop("grouping", None)
            if not grouped["converged"]:
                raise RuntimeError("whole-genome clone grouping did not converge")
            record(
                out / "membership-comparison.json",
                compare_groups(out / "grouping/groups.tsv", reference, label),
            )
            state.update(
                status="complete",
                converged=grouped["converged"],
                groups=grouped["groups"],
            )
        except Exception as e:
            state.update(status="failed", error=str(e))
            if "grouping" in state["active_attempts"]:
                state["failed_grouping_attempt"] = state["active_attempts"].pop(
                    "grouping"
                )
            raise
        finally:
            checkpoint()


if __name__ == "__main__":
    main()
