"""Test a counts-only local breakpoint contrast on frozen fast joint-cuts calls.

The fixed flanking barcode dosage patterns come from the input partition. Each
gene votes according to the allocation of its reads across barcodes, conditional
on its total. A Dirichlet-multinomial allows extra variation between genes.
Only moves within the original boundary profile support are retained.
"""

import argparse
import json
import pickle
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.special import gammaln

from barcodecnv import api


def prepare_counts(bundle):
    membership = bundle.membership
    indicator = csr_matrix(
        (np.ones(len(membership)), (np.arange(len(membership)), membership)),
        shape=(len(membership), len(bundle.barcodes)),
    )
    counts = (bundle.expression @ indicator).toarray()
    exposure = np.asarray(indicator.T @ bundle.libraries).ravel()
    if np.any(exposure <= 0):
        raise ValueError("Each barcode must have a positive whole-assay library.")
    p = exposure / exposure.sum()
    n = counts.sum(axis=1)
    enough = (n >= 2) & (bundle.reference_fractions > 0)
    if not np.any(enough) or len(exposure) < 2:
        raise ValueError(
            "Relative expression requires two barcodes and informative gene counts."
        )
    same = (counts[enough] * (counts[enough] - 1)).sum(axis=1)
    same /= n[enough] * (n[enough] - 1)
    random_match = p @ p
    rho = np.clip((same.mean() - random_match) / (1 - random_match), 0, 1)
    return counts, exposure, rho


def allocation_scores(counts, p, rho):
    if rho == 0:
        return counts @ np.log(p)
    if rho == 1:
        raise ValueError(
            "A shared concentration cannot be estimated from these counts."
        )
    alpha = p * ((1 - rho) / rho)
    return (gammaln(counts + alpha) - gammaln(alpha)).sum(axis=1)


def refine(folder, bundle, model, counts, exposure, rho):
    with np.load(folder / "arrays.npz") as data:
        ix = data["ix"]
        cuts = np.array(json.loads((folder / "partition.json").read_text())["cuts"])
        if len(cuts) == 2:
            return []
        posterior = data["posterior"][:, cuts[:-1], :]
    grid = bundle.grid
    doses = posterior @ model.depth_folds
    folds = np.unique(model.depth_folds)
    mass = np.stack(
        [posterior[:, :, model.depth_folds == fold].sum(axis=2) for fold in folds],
        axis=2,
    )
    modes = folds[mass.argmax(axis=2)]
    profiles = pd.read_csv(folder / "profiles.tsv", sep="\t")
    use = (
        (bundle.gene_markers >= ix[0])
        & (bundle.gene_markers <= ix[-1])
        & (counts.sum(1) > 0)
        & (bundle.reference_fractions > 0)
    )
    genes = np.flatnonzero(use)
    marker = bundle.gene_markers[genes]
    # Multiple observed genes at one coordinate contribute to one side together.
    markers, inverse = np.unique(marker, return_inverse=True)
    rows = []
    for j, cut in enumerate(cuts[1:-1], 1):
        left, right = map(int, (grid.end[ix[cut - 1]], grid.start[ix[cut]] - 1))
        row = dict(
            domain=folder.name,
            chromosome=grid.chrom[ix[0]],
            edge=j,
            old_left=left,
            old_right=right,
            new_left=left,
            new_right=right,
            gain=0.0,
            genes=0,
            beats_original_after_any_one_gene_omission=False,
        )
        rows.append(row)
        ratio = modes[:, j] / modes[:, j - 1]
        if np.allclose(ratio, ratio[0]):
            row["status"] = "common dosage pattern"
            continue
        lo = ix[(cuts[j - 1] + cut) // 2]
        hi = ix[(cut + cuts[j + 1]) // 2]
        tested = np.flatnonzero((markers >= lo) & (markers <= hi))
        if len(tested) < 2:
            row["status"] = "insufficient genes"
            continue
        sub = (marker >= lo) & (marker <= hi)
        vals = []
        for index in (j - 1, j):
            prob = exposure * doses[:, index]
            vals.append(allocation_scores(counts[genes[sub]], prob / prob.sum(), rho))
        differences = vals[0] - vals[1]
        by_marker = np.bincount(
            inverse[sub] - tested[0], weights=differences, minlength=len(tested)
        )
        scores = np.cumsum(by_marker)[:-1]
        # Compare against the actual old assignment, also when it lies at an end.
        old_score = differences[marker[sub] <= ix[cut - 1]].sum()
        best = int(np.argmax(scores))
        row["gain"] = max(0.0, float(scores[best] - old_score))
        row["genes"] = int(sub.sum())
        if row["gain"] <= 1e-9:
            row["status"] = "original allocation"
            continue
        row["new_left"] = int(grid.end[markers[tested[best]]])
        row["new_right"] = int(grid.start[markers[tested[best + 1]]] - 1)
        swapped = (marker[sub] <= ix[cut - 1]) != (marker[sub] <= markers[tested[best]])
        votes = differences[swapped] * (
            1 if markers[tested[best]] > ix[cut - 1] else -1
        )
        row["beats_original_after_any_one_gene_omission"] = bool(
            len(votes) and row["gain"] > votes.max() + 1e-9
        )
        profile = profiles.loc[profiles.boundary_id == f"{folder.name}.B{j:03d}"]
        overlap = profile[
            (profile.gap_start <= row["new_right"])
            & (profile.gap_end >= row["new_left"])
        ]
        row["profile_drop"] = (
            float(overlap.score_drop.min()) if len(overlap) else np.nan
        )
        supported = overlap[overlap.in_support]
        # An allele inside an RNA gap may distinguish the underlying marker gaps.
        # Keep the proposal only when a single admissible original gap contains it.
        contained = supported[
            (supported.gap_start <= row["new_left"])
            & (supported.gap_end >= row["new_right"])
        ]
        row["status"] = (
            "within original support" if len(contained) else "outside original support"
        )
    for row in rows:
        for side in ("left", "right"):
            row["selected_" + side] = row[
                ("new_" if row["status"] == "within original support" else "old_")
                + side
            ]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--domain")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    info = json.loads((args.run / "prepared.json").read_text())
    bundle = api.load_prepared(Path(info["source"]) / "discovery/prepared.h5").bundle
    with (args.run / "worker-meta.pkl").open("rb") as stream:
        meta = pickle.load(stream)
    model = meta["model"]
    if tuple(meta["data"].group_ids) != tuple(bundle.barcodes):
        raise ValueError("The frozen and prepared barcode orders differ.")
    for field in ("chrom", "start", "end"):
        np.testing.assert_array_equal(
            getattr(meta["data"].grid, field), getattr(bundle.grid, field)
        )
    wall, cpu = perf_counter(), process_time()
    counts, exposure, rho = prepare_counts(bundle)
    setup = perf_counter() - wall
    rows = []
    for block in sorted((args.run / "blocks").glob(args.domain or "D*")):
        rows.extend(refine(block, bundle, model, counts, exposure, rho))
    pd.DataFrame(rows).to_csv(args.out / "edges.tsv", sep="\t", index=False)
    summary = dict(
        rho=rho,
        gene_policy="positive external reference",
        allocation_setup_seconds=setup,
        seconds=perf_counter() - wall,
        cpu_seconds=process_time() - cpu,
        edges=len(rows),
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
