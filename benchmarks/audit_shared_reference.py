"""Measure shared-reference approximation errors against small joint enumeration."""

import argparse
import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from barcodecnv import DepthOptions, api
from barcodecnv.cohort_boundary import ExactCohortEvidence
from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
from barcodecnv.data import AlleleCounts, GeneCounts, Grid, Loci, PreparedCounts
from barcodecnv.software_identity import software_identity
from barcodecnv.workspaces import DepthParameters


def prepared(counts, exposures, referenced):
    b, g = counts.shape
    return PreparedCounts(
        Grid(("chr1",) * g, np.arange(g) * 1000 + 1, np.arange(g) * 1000 + 100),
        tuple(f"B{j}" for j in range(b)),
        GeneCounts(
            np.repeat(np.arange(b), g),
            np.tile(np.arange(g), b),
            counts.ravel(),
            np.repeat(exposures * (0.001 if referenced else 0), g),
            np.ones(b * g),
            np.tile(np.arange(g), b),
        ),
        AlleleCounts([], [], [], [], []),
        Loci([], [], []),
        exposures,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cases", type=int, default=6)
    parser.add_argument("--refine-dosage", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copytree(
        Path(__file__).resolve().parents[1] / "src/barcodecnv",
        args.out / "source/barcodecnv",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    model, parameters = (
        api.TotalCNModel3States(depth_family="nb"),
        DepthParameters(0.08),
    )
    options = DepthOptions.cohort_robust(likelihood_threads=1)
    report = dict(
        software=software_identity(),
        depth_options=asdict(options),
        parameters=asdict(parameters),
        outlier_center="dosage",
        cases=[],
    )
    for seed in range(args.cases):
        rng = np.random.default_rng(seed + 482)
        exposures = np.array([80_000.0, 8_000.0 if seed % 2 else 80_000.0])
        states = np.array([[1, 1, 2, 2], [1, 1, 1, 1]])
        if seed % 3 == 1:
            states[1, :2] = 0
        if seed % 3 == 2:
            states[:, :2] = 2
        mean = (
            exposures[:, None]
            * 0.001
            * model.depth_folds[states]
            * np.exp(rng.normal(-(0.35**2) / 2, 0.35, 4))
        )
        y = rng.negative_binomial(
            1 / parameters.alpha, 1 / (1 + mean * parameters.alpha)
        )
        for referenced in (True, False):
            data = prepared(y, exposures, referenced)
            cuts, resets = (0, 2, 4), [0.3]
            start = perf_counter()
            work = SharedReferenceCohortEvidence.from_data(
                data, model, parameters, options
            )
            posterior, trace, converged = work.infer(cuts, resets, max_iterations=100)
            diagnostics = ()
            if args.refine_dosage:
                posterior, diagnostics = work.refine_dosage(posterior, resets)
                converged = converged and all(d["converged"] for d in diagnostics)
            approximate_seconds = perf_counter() - start
            start = perf_counter()
            truth = ExactCohortEvidence.from_data(
                data, model, parameters, options, outlier_center="dosage"
            ).posterior(cuts, resets)
            row = dict(
                dosage_sectors=diagnostics,
                seed=seed,
                referenced=referenced,
                counts=y.tolist(),
                exposures=exposures.tolist(),
                converged=converged,
                iterations=len(trace) - 1,
                starts=posterior.initialization_scores,
                elbo=posterior.log_evidence_lower_bound,
                exact_log_evidence=truth.log_evidence,
                gap=truth.log_evidence - posterior.log_evidence_lower_bound,
                cn_error=float(
                    np.max(
                        np.abs(
                            posterior.barcode_probabilities
                            - truth.barcode_probabilities
                        )
                    )
                ),
                change_error=float(
                    np.max(
                        np.abs(
                            posterior.change_probabilities()[0]
                            - truth.change_probabilities()[0]
                        )
                    )
                ),
                event_error=abs(
                    posterior.event_probability(0, 1, 2, [2])
                    - truth.event_probability(0, 2, 4, [2])
                ),
                approximate_seconds=approximate_seconds,
                exact_seconds=perf_counter() - start,
            )
            assert row["gap"] >= -1e-7
            report["cases"].append(row)
            (args.out / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
            print(
                json.dumps(
                    {
                        k: row[k]
                        for k in (
                            "seed",
                            "referenced",
                            "converged",
                            "gap",
                            "cn_error",
                            "event_error",
                            "approximate_seconds",
                        )
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
