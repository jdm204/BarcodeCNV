"""Test regional allelic heterogeneity without learning or using haplotype orientations."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from validate_joint_omission import shuffles


def test_site_differences(h, depth, units, focal, strata, assignments):
    total = depth.sum(0)
    residual = h - depth * (h.sum(0) / np.maximum(1, total))
    variance = np.zeros(len(total))
    for g in strata:
        residual[g] -= residual[g].mean(0)
        n = len(g)
        k = focal[g].sum()
        if 0 < k < n:
            variance += (k * (n - k) / (n * (n - 1))) * (residual[g] ** 2).sum(0)
    use = variance > 1e-10
    if not use.any():
        return 1.0, 1.0, 0, 0
    scores = residual[:, use] / np.sqrt(variance[use])
    block, which = np.unique(units[use], return_inverse=True)
    pool = csr_matrix(
        (np.ones(use.sum()), (which, np.arange(use.sum()))),
        shape=(len(block), use.sum()),
    )

    def statistic(contrasts):
        per_block = (pool @ (contrasts**2).T).T
        total = per_block.sum(1)[:, None]
        return np.column_stack([total, total - per_block])

    observed = statistic(focal[None, :] @ scores)[0]
    count = np.ones(len(observed))
    for j in range(0, len(assignments), 256):
        score = statistic(assignments[j : j + 256] @ scores)
        count += (score >= observed - 1e-9 * (1 + abs(observed))).sum(0)
    p = count / (1 + len(assignments))
    return p[0], p.max(), len(block), int(use.sum())


def main(root, reps):
    arch = root / "unphased"
    c = np.load(arch / "cells.npz")
    bc = c["barcodes"]
    lib = c["library"]
    ids = sorted(set(bc))
    plan = pd.read_csv(root / "joint-omission.tsv", sep="\t")
    subset = plan[plan.method == "baseline_refinement"]
    # Also test the direct pair isolated by the short chr6 region, independently
    # of the larger peer set. Include every within-baseline direct pair.
    group_members = set(
        (s.first, peer) for s in subset.itertuples() for peer in s.others.split(",")
    )
    peers = plan[
        (plan.method == "pair")
        & np.array(
            [
                ((a, b) in group_members or (b, a) in group_members)
                for a, b in zip(plan["first"], plan.others)
            ]
        )
    ]
    records = []
    for (first, others), group in pd.concat([subset, peers]).groupby(
        ["first", "others"]
    ):
        peer = others.split(",")
        take = np.flatnonzero(np.isin(bc, [first, *peer]))
        focal = (bc[take] == first).astype(float)
        strata = np.array_split(
            np.argsort(lib[take], kind="stable"), max(1, min(8, len(take) // 12))
        )
        rng = np.random.default_rng(
            [7401, ids.index(first), *(ids.index(k) for k in peer)]
        )
        perm = shuffles(strata, focal, reps, rng)
        for row in group.itertuples():
            with np.load(arch / (row.segment + ".npz")) as s:
                full, worst, blocks, sites = test_site_differences(
                    s["hap"][take],
                    s["depth"][take],
                    s["site_units"],
                    focal,
                    strata,
                    perm,
                )
            records.append(
                dict(
                    segment=row.segment,
                    method=row.method,
                    focal=row.focal,
                    comparators=row.comparators,
                    p_full=full,
                    p_worst=worst,
                    units=blocks,
                    sites=sites,
                )
            )
    pd.DataFrame(records).to_csv(
        root / "unphased-refinements.tsv", sep="\t", index=False
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--permutations", type=int, default=65535)
    args = p.parse_args()
    main(args.out, args.permutations)
