"""Measure support for reviewed barcode distinctions in label-free discovery fits.

For each segment and reviewed group pair, report the probability that every
barcode within each group agrees and that the two groups differ. The second
column gives the probability that all barcodes in both groups agree. The
remaining probability describes disagreement within at least one group.
This evaluation conditions on the saved cut geometry and nuisance fits.
"""

import argparse
import json
import pickle
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from validate_joint_grouping import digest

from barcodecnv.hmm import HMMEngine


def agreement_pairs(laws, weights, codes, labels):
    # laws are conditional on a shared phase sector. Apply the sector weights
    # after multiplying barcode probabilities within and across groups.
    states, codes = np.unique(codes, axis=0, return_inverse=True)
    collapsed = np.stack(
        [laws[..., codes.ravel() == i].sum(-1) for i in range(len(states))], axis=-1
    )
    groups = {
        label: collapsed[:, labels == label].prod(axis=1)
        for label in sorted(set(labels) - {"0"})
    }
    for left, right in combinations(groups, 2):
        a, b = groups[left], groups[right]
        # Exclude equal genotypes directly to retain small differences near 0.
        different = sum(
            a[..., i] * b[..., np.arange(len(states)) != i].sum(-1)
            for i in range(len(states))
        )
        yield left, right, weights @ different, weights @ (a * b).sum(-1)


def compare(domains, review, column):
    metadata = [json.loads((p / "summary.json").read_text()) for p in domains]
    if any(
        m["status"] != "complete"
        or not m["converged"]
        or not m["search"]
        or "partition_column" in m
        or m["input_run"] != metadata[0]["input_run"]
        for m in metadata
    ):
        raise ValueError("supply converged label-free discovery from one assay")
    worker_path = Path(metadata[0]["input_run"]) / "worker-meta.pkl"
    checksum = digest(worker_path)
    if any(m["input_sha256"][str(worker_path)] != checksum for m in metadata):
        raise ValueError("saved barcode, state or marker axes have changed")
    with worker_path.open("rb") as stream:
        worker = pickle.load(stream)
    model, data = worker["model"], worker["data"]
    review_table = pd.read_csv(review, sep="\t", dtype=str).set_index("barcode")
    if (
        not review_table.index.is_unique
        or set(review_table.index) != set(data.group_ids)
        or review_table[column].isna().any()
    ):
        raise ValueError("review labels must cover the fitted barcodes")
    labels = review_table.loc[list(data.group_ids), column].to_numpy()
    measures = {"total_cn": np.array([[s.total_cn] for s in model.states])}
    if model.evidence_kind == "dual":
        measures["ordered_haplotype_cn"] = np.array(
            [[s.h1, s.h2] for s in model.states]
        )
    grid = data.grid
    rows = []
    for folder in domains:
        with np.load(folder / "posterior.npz") as saved:
            ix, cuts = saved["marker_indices"], saved["cuts"]
            weights = saved["component_weights"]
            engine = HMMEngine(saved["cn_transitions"], saved["cn_initial"])
            laws = np.array(
                [
                    [engine.infer(e).probabilities for e in sector]
                    for sector in saved["component_cn_emissions"]
                ]
            )
            # This also rejects grouped archives with fewer independent chains.
            np.testing.assert_allclose(
                np.einsum("k,kbjs->bjs", weights, laws),
                saved["cn"][:, cuts[:-1]],
                atol=1e-9,
                rtol=0,
            )
        for measure, codes in measures.items():
            for left, right, distinct, common in agreement_pairs(
                laws, weights, codes, labels
            ):
                for j, (a, z) in enumerate(zip(cuts, cuts[1:])):
                    rows.append(
                        dict(
                            domain=folder.name,
                            chromosome=grid.chrom[ix[a]],
                            start=int(grid.start[ix[a]] - 1),
                            end=int(grid.end[ix[z - 1]]),
                            measure=measure,
                            left=left,
                            right=right,
                            p_coherent_distinct=distinct[j],
                            p_all_agree=common[j],
                        )
                    )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domains", nargs="+", type=Path)
    parser.add_argument("--review", required=True, type=Path)
    parser.add_argument("--column", default="clone")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = compare(args.domains, args.review, args.column)
    result.to_csv(args.out, sep="\t", index=False, mode="x")
