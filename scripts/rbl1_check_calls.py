"""Run with the historical shared-boundary reporting implementation (1b22d61)."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from barcodecnv import api
from barcodecnv.region_states import RegionStateEvidence
from barcodecnv.stages import DualCloneGroupingResult


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    archive = args.results / "rbl1-genome-include-dual-20261117"
    gold = args.results / "rbl1-joint-cuts-all-segments-20261119"
    calls = api.load_result(archive / "result")
    segments = list(calls.segments.itertuples())
    labels = tuple(
        dict.fromkeys(
            f"{max(s.h1, s.h2)}+{min(s.h1, s.h2)}" for s in calls.model.states
        )
    )
    with np.load(archive / "region-evidence.npz") as f:
        evidence = RegionStateEvidence(
            barcodes=calls.barcodes,
            state_labels=labels,
            chromosomes=[s.chromosome for s in segments],
            starts=[s.start for s in segments],
            ends=[s.end for s in segments],
            marker_starts=[s.marker_indices[0] for s in segments],
            marker_stops=[s.marker_indices[-1] + 1 for s in segments],
            log_likelihoods=f["likelihoods"],
        )
    calls = replace(calls, state_evidence=evidence)
    observed = (
        pd.read_csv(args.output / "groups.tsv", sep="\t")
        .set_index("barcode")
        .group.loc[list(calls.barcodes)]
    )
    grouped = DualCloneGroupingResult(
        calls=calls,
        groups=observed.to_numpy(),
        method="genomic_profile",
        support=np.full(len(observed), np.nan),
    )
    clones = api.call_clone_states(grouped)
    states = clones.table()
    members = clones.members_table()
    states.to_csv(args.output / "clone-states.tsv", sep="\t", index=False)
    members.to_csv(args.output / "barcode-states.tsv.gz", sep="\t", index=False)
    # Compare the serialized report under the same TSV missing-value conventions.
    states = pd.read_csv(args.output / "clone-states.tsv", sep="\t")
    members = pd.read_csv(args.output / "barcode-states.tsv.gz", sep="\t")
    # Compare clone states by member set so equivalent group label permutations pass.
    expected_states = pd.read_csv(gold / "clone-states.tsv", sep="\t")
    expected_groups = (
        pd.read_csv(gold / "groups.tsv", sep="\t").set_index("barcode").group
    )
    for frame, assignments in [(states, observed), (expected_states, expected_groups)]:
        names = {
            g: ",".join(sorted(part.index))
            for g, part in assignments.groupby(assignments)
        }
        frame["membership"] = frame.group.map(names)
        frame["conflicting_barcodes"] = frame.conflicting_barcodes.fillna("")
    key = ["membership", "region_id"]
    states = states.drop(columns="group").set_index(key).sort_index()
    expected_states = expected_states.drop(columns="group").set_index(key).sort_index()
    pd.testing.assert_frame_equal(
        states, expected_states, check_dtype=False, rtol=0, atol=1e-9
    )
    baseline_members = pd.read_csv(
        args.results / "baseline-gates-20261119/rbl1-dual-calls/barcode-states.tsv.gz",
        sep="\t",
    )
    key = ["barcode", "region_id"]
    pd.testing.assert_frame_equal(
        members.drop(columns="group").set_index(key).sort_index(),
        baseline_members.drop(columns="group").set_index(key).sort_index(),
        check_dtype=False,
        rtol=0,
        atol=1e-9,
    )
    from barcodecnv.loading import read_gene_coordinates

    prior_calls = args.results / "baseline-gates-20261119/rbl1-dual-calls"
    annotation = json.loads((prior_calls / "summary.json").read_text())["gtf"]
    genes = calls.region_genes_table(read_gene_coordinates(annotation))
    expected_genes = pd.read_csv(
        prior_calls / "genes-by-region.tsv.gz", sep="\t", keep_default_na=False
    )
    key = ["region_id", "gene"]
    pd.testing.assert_frame_equal(
        genes.fillna("").set_index(key).sort_index(),
        expected_genes.set_index(key).sort_index(),
        check_dtype=False,
        rtol=0,
        atol=1e-12,
    )
    report = dict(
        clone_region_rows=len(states),
        barcode_region_rows=len(members),
        gene_overlaps=len(genes),
        stable_gene_overlaps=int(genes.fully_contained_across_profile.sum()),
    )
    (args.output / "call-check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
