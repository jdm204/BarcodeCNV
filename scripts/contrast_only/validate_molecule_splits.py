"""Validate fixed regional proposals using whole cells and independent gene blocks."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from run import write_json
from try_regional_states import color, membership


def balanced_panels(mass):
    """Assign high-coverage blocks first. Lineage and allele identities play no role."""
    side = np.zeros(len(mass), int)
    load = np.zeros(2)
    for j in np.argsort(-mass, kind="stable"):
        k = np.argmin(load)
        side[j] = k
        load[k] += mass[j]
    return side


def panel_scores(values, cells, lib):
    expr, h, d, units, sides = values
    x = expr[cells]
    library = lib[cells]
    residual = x - library[:, None] * (x.sum(0) / library.sum())
    scale = np.sqrt(np.maximum(1, x.sum(0)))
    rna = residual / scale
    h, d = h[cells], d[cells]
    # Within-site centering compares barcodes on matched sites. Each tagged
    # molecule is represented at one site, whichever it covers first.
    hf = h - d * (h.sum(0) / np.maximum(d.sum(0), 1))
    block_depth = np.bincount(units, weights=d.sum(0), minlength=x.shape[1])
    hf /= np.sqrt(np.maximum(1, block_depth[units]))
    return np.column_stack(
        [rna[:, sides[0] == k].sum(1) for k in (0, 1)]
        + [hf[:, sides[1][units] == k].sum(1) for k in (0, 1)]
    )


def shuffled_null(library, focal, reps, rng, scores):
    order = np.argsort(library, kind="stable")
    strata = np.array_split(order, max(1, min(8, len(order) // 12)))
    centered = scores.copy()
    for group in strata:
        centered[group] -= centered[group].mean(axis=0)
    observed = focal @ centered
    high = np.ones(len(observed))
    low = np.ones(len(observed))
    tol = 1e-10 * (1 + np.max(np.abs(centered), axis=0))
    # A permutation moves the whole cell, including its RNA and allelic data.
    for offset in range(0, reps, 2048):
        size = min(2048, reps - offset)
        chosen = np.zeros((size, len(focal)), np.float32)
        for group in strata:
            n = int(focal[group].sum())
            if n == len(group):
                chosen[:, group] = 1
            elif n:
                ranks = np.argpartition(rng.random((size, len(group))), n - 1, axis=1)[
                    :, :n
                ]
                chosen[np.arange(size)[:, None], group[ranks]] = 1
        null = chosen @ centered
        high += (null >= observed - tol).sum(0)
        low += (null <= observed + tol).sum(0)
    return observed, high / (reps + 1), low / (reps + 1)


def replicated_p(high, low):
    # For either direction, the less supportive panel bounds replication.
    return min(1.0, 2 * min(max(high), max(low)))


def multiplicity(p, n):
    order = np.argsort(p)
    adj = np.empty(len(p))
    adj[order] = np.minimum(
        1,
        np.minimum.accumulate(
            (np.array(p)[order] * n / np.arange(1, len(p) + 1))[::-1]
        )[::-1],
    )
    return adj


def run(root, results, reps):
    start = perf_counter()
    source = root / "site-evidence"
    proposal = pd.read_csv(
        results / "block-deletion-20261120/rbl1-dual/block-deletion.tsv", sep="\t"
    ).query("survives")
    baseline = (
        pd.read_csv(
            results / "rbl1-joint-cuts-all-segments-20261119/groups.tsv", sep="\t"
        )
        .set_index("barcode")
        .group
    )
    segment_table = pd.read_csv(
        results / "multistate-20261119/ase-rbl1-dual/direct-regions.tsv", sep="\t"
    ).set_index("segment")
    cell_data = np.load(source / "cells.npz")
    barcodes, lib = cell_data["barcodes"], cell_data["library"]
    ids = sorted(set(barcodes))
    assert set(ids) == set(baseline.index)
    evidence = {}
    for seg in sorted(set(proposal.segment)):
        arrays = np.load(source / (seg + ".npz"))
        x = arrays["expression"]
        h = arrays["hap"]
        d = arrays["depth"]
        u = arrays["site_units"]
        mass = np.bincount(u, weights=d.sum(0), minlength=x.shape[1])
        evidence[seg] = (x, h, d, u, (balanced_panels(x.sum(0)), balanced_panels(mass)))
    tests = {}
    for row in proposal.itertuples():
        i, j = sorted([row.first, row.second])
        tests.setdefault(("pair", i, (j,)), set()).add(row.segment)
        if baseline.loc[i] == baseline.loc[j]:
            peers = sorted(baseline[baseline == baseline.loc[i]].index)
            for focal in [i, j]:
                other = tuple(x for x in peers if x != focal)
                if len(other) == 1 and other[0] < focal:
                    continue
                tests.setdefault(("baseline_refinement", focal, other), set()).add(
                    row.segment
                )
    records = []
    for key, regions in sorted(tests.items()):
        method, first, others = key
        take = np.flatnonzero(np.isin(barcodes, (first, *others)))
        focal = (barcodes[take] == first).astype(float)
        segments = sorted(regions)
        scores = np.hstack([panel_scores(evidence[seg], take, lib) for seg in segments])
        rng = np.random.default_rng(
            [7401, ids.index(first), *(ids.index(i) for i in others)]
        )
        obs, hi, lo = shuffled_null(lib[take], focal, reps, rng, scores)
        for j, seg in enumerate(segments):
            pvals = []
            for channel in (0, 1):
                k = slice(4 * j + 2 * channel, 4 * j + 2 * channel + 2)
                pvals.append(replicated_p(hi[k], lo[k]))
            records.append(
                dict(
                    method=method,
                    segment=seg,
                    first=first,
                    others=",".join(others),
                    p_expression=pvals[0],
                    p_hf=pvals[1],
                    p=min(1.0, 2 * min(pvals)),
                )
            )
    rows = pd.DataFrame(records)
    # Count unscreened hypotheses as p=1. These are conditional diagnostics
    # because cuts, phase and the baseline grouping were learned on these cells.
    ncontrast = len(ids) * (len(ids) - 1) // 2
    nsingle = sum(1 if n == 2 else n for n in baseline.value_counts() if n > 1)
    for method, n in [("pair", ncontrast), ("baseline_refinement", nsingle)]:
        loc = rows.method == method
        rows.loc[loc, "q_all"] = multiplicity(
            rows.loc[loc, "p"], len(segment_table) * n
        )
    ref = pd.read_csv(
        results
        / "rbl1-preferred-region-union-20261116/preferred_barcode_partition.tsv",
        sep="\t",
    ).set_index("lineage_barcode")
    rows["focal"] = rows["first"].map(ref.barcode_alias)
    rows["comparators"] = rows.others.map(
        lambda v: ",".join(ref.loc[v.split(","), "barcode_alias"])
    )
    rows.to_csv(root / "validation.tsv", sep="\t", index=False)
    target = ref.loc[ids, "clone"].copy()
    target.loc[ref.barcode_alias == "B07"] = "G2-B07"
    truth = target.to_numpy()[:, None] != target.to_numpy()
    summary = {}
    for mode, threshold in [
        ("proposed", None),
        ("local", "p"),
        ("scan_adjusted", "q_all"),
    ]:
        accepted = rows[rows.method == "pair"]
        if threshold:
            accepted = accepted[accepted[threshold] <= 0.05]
        graph = np.zeros((len(ids), len(ids)), bool)
        for row in accepted.itertuples():
            i, j = ids.index(row.first), ids.index(row.others)
            graph[i, j] = graph[j, i] = True
        fit = color(graph)
        summary[mode] = dict(
            groups=fit["minimum"],
            certified=fit["certified"],
            placed=int(np.count_nonzero(membership(fit))),
            between=int(np.triu(graph & truth, 1).sum()),
            within=int(np.triu(graph & ~truth, 1).sum()),
            regions=int(accepted.segment.nunique()),
            regional_pairs=len(accepted),
        )
    write_json(
        root / "summary.json",
        dict(
            graph=summary,
            seconds=perf_counter() - start,
            reps=reps,
            targets_between=int(np.triu(truth, 1).sum()),
            candidate_regions=len(evidence),
            regions_scanned=len(segment_table),
            pair_hypotheses=ncontrast * len(segment_table),
            singleton_hypotheses=nsingle * len(segment_table),
        ),
    )
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--results", type=Path, default=Path("benchmarks/results"))
    p.add_argument("--permutations", type=int, default=65535)
    args = p.parse_args()
    run(args.out, args.results, args.permutations)
