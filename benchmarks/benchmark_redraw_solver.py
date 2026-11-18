"""Compare ordinary and extrapolated frequency EM on the same real candidate cuts.

Draw label-free partitions on the archived marker grid. Both optimizers start
from the same frequencies and resets and use the discovery tolerances. Refit
one partition of each tested size from both solutions with tighter ordinary
EM to distinguish early stopping from genuinely different local solutions.
"""

import argparse
import json
import os
import pickle
import shutil
from pathlib import Path
from time import process_time

import numpy as np
from validate_joint_grouping import digest, restore_domain

from barcodecnv import api
from barcodecnv.segment_frequencies import (
    _ConditionalRedrawSearch,
    profile_redraws,
    refit_frequencies,
)
from barcodecnv.shared_boundaries import _BoundarySearch
from barcodecnv.software_identity import software_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--initialization",
        default="saved",
        choices=("saved", "reference", "cohort", "relative_median"),
    )
    parser.add_argument("--phase-inner-iterations", type=int, default=0)
    parser.add_argument(
        "--around",
        nargs="+",
        type=int,
        metavar="INTERIOR_CUT",
        help="also sample moves around a geometry from the search trace",
    )
    args = parser.parse_args()
    folder = args.domain.resolve()
    meta = json.loads((folder / "summary.json").read_text())
    if meta.get("redraw_strength") is None:
        parser.error("a frequency-profiled domain is required")
    prepared = api.load_prepared(
        next(p for p in meta["input_sha256"] if p.endswith("/prepared.h5"))
    )
    with (Path(meta["input_run"]) / "worker-meta.pkl").open("rb") as stream:
        model = pickle.load(stream)["model"]
    work, source, _ = restore_domain(folder, meta, prepared, model, {})
    if args.initialization != "saved":
        work = dict(work._starts())[args.initialization]
        phase = work._initial_phase()
        source = work._posterior(
            work._conditional(phase, work.initial_weights), phase, (0, work.n), []
        )
        source, _, _, converged = refit_frequencies(
            work,
            source,
            [],
            strength=meta["redraw_strength"],
            reset_prior=meta["reset_prior"],
            phase_inner_iterations=args.phase_inner_iterations,
            tolerance=1e-6,
        )
        if not converged:
            raise RuntimeError("initial fixed-geometry nuisance fit did not converge")
    elif args.phase_inner_iterations:
        parser.error("supply an initialization when refitting phase")
    current = work._restore(source)
    phase = source.phase_chains
    conditional = current._conditional(phase, current._phase_constants(phase))
    opts = api.SharedBoundaryOptions(focal_candidates=12)
    rng = np.random.default_rng(301)
    cases = {(0, work.n), tuple(map(int, source.cuts))}
    for k in range(1, min(5, work.n - 1) + 1):
        for _ in range(6):
            interior = sorted(rng.choice(np.arange(1, work.n), k, replace=False))
            cases.add((0, *map(int, interior), work.n))
    neighbors = set()
    if args.around:
        geometry = work._cuts((0, *args.around, work.n))
        adapter = _ConditionalRedrawSearch(
            conditional, meta["redraw_strength"], (), None
        )
        search = _BoundarySearch(adapter, work.prior, opts)
        for propose in (
            search.refine_neighbors,
            search.focal_neighbors,
            search.neighbors,
            search.single_marker_pairs,
        ):
            moves = list(propose(geometry))
            for index in np.linspace(0, len(moves) - 1, min(12, len(moves)), dtype=int):
                neighbors.add(tuple(map(int, moves[index][0])))
        cases.update(neighbors)
    rows = []
    checked = set()
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, args.out / "runner.py")
    for i, cuts in enumerate(sorted(cases, key=lambda c: (len(c), c))):
        e = conditional.segment_emissions(cuts)
        q = np.broadcast_to(work.prior, e.shape[2:])
        r = np.full(len(cuts) - 2, opts.reset_probability)
        options = dict(
            reset_prior=meta["reset_prior"], strength=meta["redraw_strength"]
        )
        row = dict(
            cuts=cuts, kernel_warmup=(i == 0), sampled_neighbor=cuts in neighbors
        )
        # Alternate the order for timing. Exclude the first, compile-bearing pair.
        for fast in (False, True) if i % 2 == 0 else (True, False):
            tick = process_time()
            fit = profile_redraws(
                e,
                conditional.constants,
                work.prior,
                q,
                r,
                **options,
                tolerance=opts.reset_score_tolerance,
                max_iterations=opts.reset_max_iterations,
                accelerate=fast,
            )
            result = dict(
                cpu=process_time() - tick,
                score=fit.score,
                steps=len(fit.trace) - 1,
                converged=fit.converged,
            )
            if len(cuts) not in checked:
                replay = profile_redraws(
                    e,
                    conditional.constants,
                    work.prior,
                    fit.frequencies,
                    fit.resets,
                    **options,
                    tolerance=1e-11,
                    max_iterations=3000,
                )
                result.update(
                    replay_score=replay.score, replay_converged=replay.converged
                )
            row["accelerated" if fast else "ordinary"] = result
        checked.add(len(cuts))
        rows.append(row)
    summary = dict(
        software=software_identity(),
        domain=str(folder),
        input_sha256={
            name: digest(folder / name) for name in ("posterior.npz", "summary.json")
        },
        thread_environment={
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")
        },
        tolerance=opts.reset_score_tolerance,
        max_iterations=opts.reset_max_iterations,
        seed=301,
        initialization=args.initialization,
        phase_inner_iterations=args.phase_inner_iterations,
        around=args.around,
        cases=rows,
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
