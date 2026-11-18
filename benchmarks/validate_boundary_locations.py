"""Replay a saved native domain and compare fixed and uncertain gene calls."""

import argparse
import json
import pickle
import shutil
from dataclasses import replace
from itertools import combinations
from math import comb
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from validate_joint_grouping import digest, restore_domain

from barcodecnv import api
from barcodecnv.cohort_partition import ConditionalPartitionDomain
from barcodecnv.count_boundary_transitions import state_evidence
from barcodecnv.gene_annotation import gene_spans
from barcodecnv.software_identity import software_identity

PROBABILITY_COLUMNS = [
    "p_one_segment",
    "p_whole_gene_altered",
    "p_wholly_baseline",
    "p_mixed_within_gene",
]


def check_all_placements(conditioned, genes, genome, folder, max_layouts):
    """Stream every geometry and check the mass omitted by the bounded analysis."""
    loc = conditioned.locations
    post, work = loc.source_posterior, loc.workspace
    n, k = post.cuts[-1], len(post.cuts) - 2
    if comb(n - 1, k) > max_layouts:
        raise ValueError("complete domain exceeds the requested scan budget")
    # Group emissions first, then sum independent clone chains within each shared phase.
    cur = work.with_partition(conditioned.membership + 1)._restore(post)
    phase = post.phase_chains
    scorer = cur._conditional(phase, cur._phase_constants(phase))
    ix, grid = work.marker_indices, work.reference.depth.data.grid
    widths = np.log(grid.start[ix[1:]] - grid.end[ix[:-1]])
    layouts, priors, scores = [], [], []

    def layout_score(cuts):
        score = scorer.constants.copy()
        for h, component in enumerate(scorer.segment_emissions(cuts)):
            score[h] += state_evidence(
                component, loc.factor.prior, loc.factor.resets
            ).sum()
        return logsumexp(score)

    point = api.cohort_boundary_locations(
        work, post, loc.factor.resets, radius=0
    ).condition(conditioned.groups)
    np.testing.assert_allclose(
        layout_score(post.cuts), point.log_evidence_lower_bound, atol=1e-7, rtol=0
    )
    for gaps in combinations(range(1, n), k):
        cuts = (0, *gaps, n)
        layouts.append(cuts)
        priors.append(
            sum(widths[g - 1] for g in gaps) if loc.location_prior == "base" else 0.0
        )
        scores.append(layout_score(cuts))
    indexes = {layout: i for i, layout in enumerate(layouts)}
    priors = np.asarray(priors)
    terms = priors + scores
    masses = np.exp(terms - logsumexp(terms))
    local = [indexes[layout] for layout in loc.layouts]
    np.testing.assert_allclose(
        masses[local] / masses[local].sum(), conditioned.probabilities, atol=1e-9
    )
    pairs = np.asarray(layouts)
    pd.DataFrame(
        dict(
            marker_cuts=[",".join(map(str, row)) for row in layouts], probability=masses
        )
    ).to_csv(folder / "all-layouts.tsv.gz", index=False, sep="\t")
    gap_frames = []
    cut_summaries = []
    for j in range(1, k + 1):
        probabilities = np.bincount(pairs[:, j], weights=masses, minlength=n)[1:]
        gaps = np.arange(1, n)
        frame = pd.DataFrame(
            dict(
                cut=j,
                gap=gaps,
                start=grid.end[ix[gaps - 1]],
                end=grid.start[ix[gaps]] - 1,
                probability=probabilities,
            )
        )
        gap_frames.append(frame)
        lo, hi = np.searchsorted(probabilities.cumsum(), [0.025, 0.975])
        mode = np.argmax(probabilities)
        cut_summaries.append(
            dict(
                cut=j,
                mode_gap=int(gaps[mode]),
                mode_probability=float(probabilities[mode]),
                central_95_bp=[int(frame.start.iloc[lo]), int(frame.end.iloc[hi])],
            )
        )
    if gap_frames:
        pd.concat(gap_frames).to_csv(folder / "all-gaps.tsv", index=False, sep="\t")

    # Discarding mass delta changes any conditional gene probability by at most delta.
    order = np.argsort(-masses)
    take = order[: np.searchsorted(masses[order].cumsum(), 1 - 1e-6) + 1]
    kept = masses[take].sum()
    full = None
    for start in range(0, len(take), 32):
        subset = take[start : start + 32]
        choices = tuple(layouts[i] for i in subset)
        logs = priors[subset] - logsumexp(priors[subset])
        factor = ConditionalPartitionDomain.from_posterior(
            work, post, loc.factor.resets, layouts=choices, log_location_prior=logs
        )
        local_fit = replace(
            loc, layouts=choices, log_prior=logs, factor=factor
        ).condition(conditioned.groups)
        block_mass = masses[subset].sum()
        np.testing.assert_allclose(
            local_fit.probabilities, masses[subset] / block_mass, atol=1e-9
        )
        batch = local_fit.gene_probabilities(genes, genome=genome)
        batch[PROBABILITY_COLUMNS] *= block_mass / kept
        if full is None:
            full = batch
        else:
            full[PROBABILITY_COLUMNS] += batch[PROBABILITY_COLUMNS]
    return full, dict(
        layouts=len(layouts),
        requested_window_probability=float(masses[local].sum()),
        cut_summaries=cut_summaries,
        source_layout_probability=float(masses[indexes[post.cuts]]),
        retained_layouts=len(take),
        omitted_gene_probability_mass=float(max(0, 1 - kept)),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("domain", type=Path)
    ap.add_argument("annotation", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--radius", type=int)
    ap.add_argument("--prior", choices=("gap", "base"), default="gap")
    ap.add_argument(
        "--group", action="store_true", help="refit conditional regional membership"
    )
    ap.add_argument(
        "--scan-all",
        type=int,
        metavar="MAX_LAYOUTS",
        help="independently evaluate every placement and bound the error in whole-gene probabilities",
    )
    args = ap.parse_args()
    domain = args.domain.resolve()
    meta = json.loads((domain / "summary.json").read_text())
    inputs = {name: digest(name) for name in meta["input_sha256"]}
    if inputs != meta["input_sha256"]:
        raise ValueError("frozen input digest differs")
    for path in (domain / "summary.json", domain / "posterior.npz", args.annotation):
        inputs[str(path.resolve())] = digest(path)
    prepared = api.load_prepared(
        next(name for name in inputs if name.endswith("/discovery/prepared.h5"))
    )
    with (Path(meta["input_run"]) / "worker-meta.pkl").open("rb") as file:
        model = pickle.load(file)["model"]
    work, post, resets = restore_domain(domain, meta, prepared, model, {})
    genes = gene_spans(args.annotation)
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, args.out / "runner.py")
    info = dict(
        source=software_identity(),
        inputs=inputs,
        domain=str(domain),
        radius=args.radius,
        location_prior=args.prior,
        conditional_grouping=args.group,
    )
    wall, cpu = perf_counter(), process_time()
    loc = api.cohort_boundary_locations(
        work, post, resets, radius=args.radius, location_prior=args.prior
    )
    if args.group:
        group = api.group_cohort_locations(prepared, [loc])
        group.memberships.to_csv(args.out / "memberships.tsv", sep="\t", index=False)
        (result,) = group.domains
        info.update(
            group_score=group.score, group_budget_exhausted=bool(group.budget_exhausted)
        )
    else:
        result = loc.condition()
    fixed = api.cohort_boundary_locations(work, post, resets, radius=0).condition(
        result.groups
    )
    gaps = result.gaps_table()
    gaps.to_csv(args.out / "gaps.tsv", sep="\t", index=False)
    masses = result.probabilities
    with (args.out / "layouts.tsv").open("w") as file:
        print("marker_cuts\tprior\tprobability", file=file)
        for layout, prior, mass in zip(loc.layouts, np.exp(loc.log_prior), masses):
            print(",".join(map(str, layout)), prior, mass, sep="\t", file=file)
    tab = result.gene_probabilities(genes, genome=prepared.genome)
    point = fixed.gene_probabilities(genes, genome=prepared.genome)
    if not tab[["gene", "barcode"]].equals(point[["gene", "barcode"]]):
        raise ValueError("gene axes differ")
    for name in (
        "p_one_segment",
        "p_whole_gene_altered",
        "p_wholly_baseline",
        "p_mixed_within_gene",
    ):
        tab["fixed_" + name] = point[name]
    if args.scan_all is not None:
        full, stats = check_all_placements(
            result, genes, prepared.genome, args.out, args.scan_all
        )
        if not full[["gene", "barcode"]].equals(point[["gene", "barcode"]]):
            raise ValueError("full scan gene axes differ")
        delta = (full.p_whole_gene_altered - point.p_whole_gene_altered).abs()
        stats.update(
            gene_barcode_changes_over_0_1=int((delta > 0.1).sum()),
            max_gene_barcode_change=float(delta.max()),
        )
        for name in PROBABILITY_COLUMNS:
            tab["full_" + name] = full[name]
        info["full_scan"] = stats
    tab.to_csv(args.out / "genes.tsv.gz", index=False, sep="\t")
    diff = (tab.p_whole_gene_altered - tab.fixed_p_whole_gene_altered).abs()
    per_cut = []
    for j, rows in gaps.groupby("cut"):
        ordered = rows.sort_values("gap").reset_index(drop=True)
        cdf = ordered.probability.cumsum().to_numpy()
        lo, hi = np.searchsorted(cdf, [0.025, 0.975])
        mode = ordered.loc[ordered.probability.idxmax()]
        entry = dict(
            cut=int(j),
            mode_gap=int(mode.gap),
            mode_probability=float(mode.probability),
            central_95_bp=[int(ordered.start.iloc[lo]), int(ordered.end.iloc[hi])],
        )
        if args.radius is not None:
            g = post.cuts[j]
            entry["mass_at_radius"] = float(
                rows.loc[(rows.gap - g).abs() == args.radius, "probability"].sum()
            )
        per_cut.append(entry)
    info.update(
        layouts=len(loc.layouts),
        source_layout=list(map(int, post.cuts)),
        source_layout_probability=float(masses[loc.layouts.index(post.cuts)]),
        mode_layout=list(map(int, loc.layouts[int(masses.argmax())])),
        cuts=per_cut,
        genes=int(tab.gene.nunique()),
        barcodes=len(result.groups),
        gene_barcode_changes_over_0_1=int((diff > 0.1).sum()),
        max_gene_barcode_change=float(diff.max()) if diff.notna().any() else None,
        elapsed_seconds=perf_counter() - wall,
        cpu_seconds=process_time() - cpu,
    )
    (args.out / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps({k: v for k, v in info.items() if k not in ("inputs", "source")}))


if __name__ == "__main__":
    main()
