"""Verify the unfiltered RBL1 dual baseline, with optional cold genomic grouping."""

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import gammaln

from barcodecnv import api
from barcodecnv.grouping_genomic import genomic_inputs, group_genomic
from barcodecnv.grouping_profile import fit
from barcodecnv.local_clone_evidence import qualify
from barcodecnv.region_states import RegionStateEvidence


def make_calls(archive, prepared):
    boundary = api.load_result(archive / "result")
    segments = list(boundary.segments.itertuples())
    labels = tuple(
        dict.fromkeys(
            f"{max(s.h1, s.h2)}+{min(s.h1, s.h2)}" for s in boundary.model.states
        )
    )
    with np.load(archive / "region-evidence.npz") as f:
        evidence = RegionStateEvidence(
            barcodes=boundary.barcodes,
            state_labels=labels,
            chromosomes=[s.chromosome for s in segments],
            starts=[s.start for s in segments],
            ends=[s.end for s in segments],
            marker_starts=[s.marker_indices[0] for s in segments],
            marker_stops=[s.marker_indices[-1] + 1 for s in segments],
            log_likelihoods=f["likelihoods"],
        )
    # The original genomic grouper uses full contiguous segment spans, including
    # neutral markers between the informative markers passed to joint cuts.
    mask = evidence.marker_mask(len(prepared.bundle.grid), region_filter="all")
    depth = boundary.metadata["depth_options"]
    return SimpleNamespace(
        discovery=SimpleNamespace(
            prepared=prepared,
            shared_phase=boundary.shared_phase,
            phase_paths=boundary.phase_paths,
        ),
        model=boundary.model,
        parameters=boundary.parameters,
        kind=boundary.kind,
        barcodes=boundary.barcodes,
        assessed=mask,
        state_evidence=evidence,
        assess_regions=lambda: evidence,
        metadata=dict(
            depth_outlier_probability=depth["outlier_probability"],
            depth_outlier_log_sd=depth["outlier_log_sd"],
            absolute_phase="shared_discovery_paths_v1",
        ),
    )


def stored_contrast_refit(calls, selected, options, original):
    table = pd.DataFrame(original["metadata"]["local_proposals"])
    assert table["round"].eq(1).all()
    for col in ("left", "right"):
        table[col] = table[col].map(tuple)
    accepted = qualify(table, options.local_threshold, options.local_overlap)
    np.testing.assert_array_equal(table.index.isin(accepted), table.accepted)
    edges = sorted(
        {
            tuple(sorted((i, j)))
            for row in table.loc[accepted].itertuples()
            for i in row.left
            for j in row.right
        }
    )
    assert edges == [tuple(pair) for pair in original["metadata"]["incompatible_pairs"]]
    scorer, windows = genomic_inputs(calls, selected, options)
    n = len(calls.barcodes)
    initial = (
        scorer.score_members(tuple(range(n)))
        + options.size_prior_weight * gammaln(n)
        + np.log(options.alpha)
    )
    np.testing.assert_allclose(
        initial,
        original["metadata"]["local_history"][0]["objective"],
        rtol=0,
        atol=1e-7,
    )
    result = fit(
        windows,
        calls.model.initial,
        options,
        cluster_evidence=scorer.score_members,
        incompatible=edges,
    )
    assert not result["budget_exhausted"]
    return result["z"] + 1, result["score"], len(accepted), len(edges)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--cold-grouping",
        action="store_true",
        help="Repeat the initial genomic search and local contrast discovery as well",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO)
    start = perf_counter()
    archive = args.results / "rbl1-genome-include-dual-20261117"
    gold = args.results / "rbl1-joint-cuts-all-segments-20261119"
    reference = (
        args.results
        / "rbl1-preferred-region-union-20261116/preferred_barcode_partition.tsv"
    )
    config = json.loads((gold / "settings.json").read_text())
    assert config["event_selection"] is None and config["region_filter"] == "all"
    options = api.GenomicProfileOptions(**config["options"])
    assert options.local_region_filter == "all"
    calls = make_calls(archive, api.load_prepared(args.prepared))
    selected = calls.assessed
    assert len(calls.state_evidence.starts) == config["segments"] == 170
    assert selected.sum() == config["markers"] == 139827
    original = json.loads((gold / "raw-fit.json").read_text())
    if args.cold_grouping:
        groups, meta = group_genomic(calls, selected, options)
        assert (
            not meta["search_budget_exhausted"] and meta["local_status"] == "converged"
        )
        score, accepted, edges = (
            meta["objective"],
            sum(p["accepted"] for p in meta["local_proposals"]),
            len(meta["incompatible_pairs"]),
        )
    else:
        groups, score, accepted, edges = stored_contrast_refit(
            calls, selected, options, original
        )
    np.testing.assert_allclose(
        score, original["metadata"]["objective"], rtol=0, atol=1e-7
    )
    assert accepted == 18 and edges == 103
    observed = pd.Series(groups, index=calls.barcodes, name="group")
    observed.rename_axis("barcode").to_csv(args.output / "groups.tsv", sep="\t")
    expected = pd.read_csv(reference, sep="\t").set_index("lineage_barcode").clone
    assert (
        observed.index.is_unique
        and expected.index.is_unique
        and set(expected.index) == set(observed.index)
    )
    labels = expected.loc[observed.index].to_numpy()
    np.testing.assert_array_equal(groups[:, None] == groups, labels[:, None] == labels)
    assert (groups > 0).all()
    report = dict(
        cold_grouping=args.cold_grouping,
        segments=len(calls.state_evidence.starts),
        barcodes=len(groups),
        groups=len(set(groups)),
        discordant_pairs=0,
        objective=score,
        accepted_contrasts=accepted,
        incompatible_pairs=edges,
        elapsed_seconds=perf_counter() - start,
    )
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
