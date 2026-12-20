"""Counts-only negative control on the sorted BCP9 tonsil prepared_counts file.

Supply the path to prepared.h5. Both tails are tested because SVD signs are
arbitrary. Seeds reshuffle the same cells. An exact split recovers a known
confound, so it is a failure. No fitted parameters depend on this benchmark.
"""

import argparse
from dataclasses import replace

import numpy as np

import barcodecnv as bc
from barcodecnv.prep.evidence import prepared_from_bundle


def pc2_order(bundle):
    counts = bundle.expression.toarray().astype(float)
    x = np.log1p(counts / np.maximum(counts.sum(axis=0), 1.0) * 1e4)
    top = x[np.argsort(-x.var(axis=1))[:2000]]
    top -= top.mean(axis=1, keepdims=True)
    return np.argsort(np.linalg.svd(top, full_matrices=False)[2][1])


def allocate(bundle, order, mode, seed):
    rng = np.random.default_rng(seed)
    if mode == "redistribute":
        target = np.flatnonzero(np.asarray(bundle.barcode_labels) == "SYNBC20")
        rest = np.setdiff1d(order, target)
        blocks = np.array_split(rng.permutation(target), 5) + np.array_split(
            rng.permutation(rest), 15
        )
        n = 5
    else:
        n = 3
        sizes = np.array([len(v) for v in np.array_split(order, 20)])
        cells = (
            rng.permutation(order)
            if mode == "shuffle"
            else order[:: 1 if mode == "low" else -1]
        )
        cut = sizes[:n].sum()
        cells = np.r_[rng.permutation(cells[:cut]), rng.permutation(cells[cut:])]
        blocks = np.split(cells, sizes.cumsum()[:-1])
    labels = np.empty(len(order), dtype=object)
    for barcode, block in zip(bundle.barcodes, blocks, strict=True):
        labels[block] = barcode
    return prepared_from_bundle(replace(bundle, barcode_labels=labels)), n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    bundle = bc.load_prepared(args.prepared).bundle
    if len(bundle.barcodes) != 20 or "SYNBC20" not in bundle.barcodes:
        parser.error("Expected tonsil_negctrl_sorted_s42/prepared_counts/prepared.h5")
    order = pc2_order(bundle)
    opts = bc.InferenceOptions(
        search_threads=args.threads, likelihood_threads=args.threads
    )
    grouping = opts.resolved_grouping_options()
    print("case", "seed", "adaptive", "K", "assigned", "exact_confound", sep="\t")
    for mode in ("low", "high", "shuffle", "redistribute"):
        for seed in (42, 43):
            prep, n = allocate(bundle, order, mode, seed)
            calls = bc.call_boundaries(
                prep, options=opts, model=bc.TotalCNModel3States()
            )
            for adaptive in (False, True):
                nuisance = replace(grouping.nuisance, adaptive_rna_drift=adaptive)
                fit = bc.group_clones(
                    calls, options=replace(grouping, nuisance=nuisance)
                )
                table = (
                    fit.groups_table().set_index("barcode").loc[list(bundle.barcodes)]
                )
                groups = table.fit_group.to_numpy()
                k = len(np.unique(groups))
                exact = k == 2 and np.array_equal(
                    groups == groups[0], np.arange(len(groups)) < n
                )
                print(
                    mode,
                    seed,
                    adaptive,
                    k,
                    (table.group > 0).sum(),
                    exact,
                    sep="\t",
                    flush=True,
                )


if __name__ == "__main__":
    main()
