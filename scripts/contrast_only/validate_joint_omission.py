"""Whole-cell randomization test of regional differences beyond any one RNA locus."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from numba import njit
from run import write_json
from scipy.sparse import csr_matrix
from try_regional_states import color, membership
from validate_molecule_splits import multiplicity


def unit_scores(expr, hap, depth, site_units, library):
    """Site-matched HF and library-adjusted RNA scores. Each molecule contributes once."""
    x = expr - library[:, None] * (expr.sum(0) / library.sum())
    allele = hap - depth * (hap.sum(0) / np.maximum(depth.sum(0), 1))
    pool = csr_matrix(
        (np.ones(len(site_units)), (site_units, np.arange(len(site_units)))),
        shape=(expr.shape[1], len(site_units)),
    )
    return x, (pool @ allele.T).T


def designs(x, h, focal, strata):
    active = np.any(x != 0, axis=0) | np.any(h != 0, axis=0)

    def omissions(scores):
        total = scores.sum(1)[:, None]
        return np.column_stack([total, total - scores[:, active]])

    rna, af = omissions(x), omissions(h)
    covariance = np.zeros((rna.shape[1], 2, 2))
    for ix in strata:
        rna[ix] -= rna[ix].mean(0)
        af[ix] -= af[ix].mean(0)
        n = len(ix)
        k = focal[ix].sum()
        if n > 1 and 0 < k < n:
            factor = k * (n - k) / (n * (n - 1))
            covariance[:, 0, 0] += factor * (rna[ix] ** 2).sum(0)
            covariance[:, 1, 1] += factor * (af[ix] ** 2).sum(0)
            covariance[:, 1, 0] += factor * (rna[ix] * af[ix]).sum(0)
    covariance[:, 0, 1] = covariance[:, 1, 0]
    # Work in standardized units; exact rank-one and absent channels are allowed.
    sd = np.sqrt(np.maximum(0, covariance.diagonal(axis1=1, axis2=2)))
    sd[sd < 1e-9] = 1
    w = np.linalg.pinv(
        covariance / sd[:, None, :] / sd[:, :, None], hermitian=True, rcond=1e-12
    )
    return rna / sd[:, 0], af / sd[:, 1], w, active


@njit(cache=True)
def exceedances(rna, af, w, threshold, count):
    for i in range(len(rna)):
        for j in range(len(w)):
            a, b = rna[i, j], af[i, j]
            stat = w[j, 0, 0] * a * a + 2 * w[j, 0, 1] * a * b + w[j, 1, 1] * b * b
            if stat >= threshold[j]:
                count[j] += 1


def test_design(rna, af, weights, assignments, focal):
    observed = np.stack([focal @ rna, focal @ af], axis=1)
    statistic = np.einsum("ij,ijk,ik->i", observed, weights, observed)
    count = np.ones(len(weights), int)
    for i in range(0, len(assignments), 256):
        perm = assignments[i : i + 256]
        exceedances(
            perm @ rna,
            perm @ af,
            weights,
            statistic - 1e-9 * (1 + abs(statistic)),
            count,
        )
    return count / (1 + len(assignments))


def shuffles(strata, focal, reps, rng):
    out = np.zeros((reps, len(focal)), dtype=float)
    for ix in strata:
        k = int(focal[ix].sum())
        if k == len(ix):
            out[:, ix] = 1
        elif k:
            idx = np.argpartition(rng.random((reps, len(ix))), k - 1, axis=1)[:, :k]
            out[np.arange(reps)[:, None], ix[idx]] = 1
    return out


def main(root, results, reps):
    start = perf_counter()
    source = root / "site-evidence"
    cells = np.load(source / "cells.npz")
    bc = cells["barcodes"]
    lib = cells["library"]
    ids = sorted(set(bc))
    plan = pd.read_csv(root / "validation.tsv", sep="\t")[
        ["method", "segment", "first", "others"]
    ].copy()
    evidence = {}
    for seg in plan.segment.unique():
        with np.load(source / (seg + ".npz")) as data:
            evidence[seg] = {k: data[k] for k in data}
    records = []
    for (first, others), group in plan.groupby(["first", "others"]):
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
        for seg, tests in group.groupby("segment"):
            data = evidence[seg]
            x, h = unit_scores(
                data["expression"][take],
                data["hap"][take],
                data["depth"][take],
                data["site_units"],
                lib[take],
            )
            rna, af, w, active = designs(x, h, focal, strata)
            pp = test_design(rna, af, w, perm, focal)
            worst = np.argmax(pp)
            for row in tests.itertuples():
                records.append(
                    dict(
                        method=row.method,
                        first=first,
                        others=others,
                        segment=seg,
                        full_p=pp[0],
                        robust_p=pp[worst],
                        active_units=int(active.sum()),
                        omitted_unit=data["units"][active][worst - 1]
                        if worst
                        else None,
                    )
                )
    frame = pd.DataFrame(records)
    benchmark = pd.read_csv(
        results
        / "rbl1-preferred-region-union-20261116/preferred_barcode_partition.tsv",
        sep="\t",
    ).set_index("lineage_barcode")
    frame["focal"] = frame["first"].map(benchmark.barcode_alias)
    frame["comparators"] = frame.others.map(
        lambda s: ",".join(benchmark.loc[s.split(","), "barcode_alias"])
    )
    groups = (
        pd.read_csv(
            results / "rbl1-joint-cuts-all-segments-20261119/groups.tsv", sep="\t"
        )
        .set_index("barcode")
        .group
    )
    nseg = len(
        pd.read_csv(
            results / "multistate-20261119/ase-rbl1-dual/direct-regions.tsv", sep="\t"
        )
    )
    for method, n in [
        ("pair", len(ids) * (len(ids) - 1) // 2),
        (
            "baseline_refinement",
            sum(1 if n == 2 else n for n in groups.value_counts() if n > 1),
        ),
    ]:
        which = frame.method == method
        frame.loc[which, "q_all"] = multiplicity(frame.loc[which, "robust_p"], n * nseg)
    frame.to_csv(root / "joint-omission.tsv", sep="\t", index=False)
    target = benchmark.loc[ids, "clone"].copy()
    target.loc[benchmark.barcode_alias == "B07"] = "G2-B07"
    truth = target.to_numpy()[:, None] != target.to_numpy()
    summaries = {}
    for name, col in [("local", "robust_p"), ("scan_adjusted", "q_all")]:
        accept = frame[frame[col] <= 0.05]
        g = np.zeros((len(ids), len(ids)), bool)
        for row in accept[accept.method == "pair"].itertuples():
            i, j = ids.index(row.first), ids.index(row.others)
            g[i, j] = g[j, i] = True
        fit = color(g)
        summaries[name] = dict(
            groups=fit["minimum"],
            certified=fit["certified"],
            placed=int(np.count_nonzero(membership(fit))),
            between=int(np.triu(g & truth, 1).sum()),
            within=int(np.triu(g & ~truth, 1).sum()),
            regional_pairs=int(sum(accept.method == "pair")),
            singleton_proposals=int(sum(accept.method == "baseline_refinement")),
        )
    write_json(
        root / "joint-omission.json",
        dict(seconds=perf_counter() - start, permutations=reps, summary=summaries),
    )
    print(summaries, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--results", type=Path, default=Path("benchmarks/results"))
    p.add_argument("--permutations", type=int, default=16383)
    args = p.parse_args()
    main(args.out, args.results, args.permutations)
