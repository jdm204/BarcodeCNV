"""Existing groupers applied to the new boundary segments via a review adapter.

Unconditioned regional likelihoods, not boundary-fit posterior probabilities,
enter grouping. The old successful genomic settings are reused without tuning.
Preferred labels are read only after the new grouping has been saved.
"""

# ruff: noqa: E402 -- the experiment must select its frozen package before import.

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

os.environ.setdefault("MPLCONFIGDIR", "/tmp/rbl1-review-matplotlib")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT / "source"))
import numpy as np
import pandas as pd
from barcodecnv.grouping_genomic import group_genomic
from scipy.special import logsumexp

from barcodecnv import api
from barcodecnv.clone_grouping import _profile
from barcodecnv.region_states import RegionStateEvidence


def write_json(path, value):
    path.write_text(
        json.dumps(
            value,
            indent=2,
            default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item(),
        )
        + "\n"
    )


@dataclass
class BoundaryGroupingView:
    result: object
    evidence: object
    allowed: object = None

    @property
    def discovery(self):
        return SimpleNamespace(
            prepared=self.result.prepared,
            shared_phase=self.result.shared_phase,
            phase_paths=self.result.phase_paths,
        )

    @property
    def kind(self):
        return self.result.kind

    @property
    def barcodes(self):
        return self.result.barcodes

    @property
    def model(self):
        return self.result.model

    @property
    def parameters(self):
        return self.result.parameters

    @property
    def assessed(self):
        mask = self.evidence.marker_mask(len(self.result.assessed), region_filter="all")
        return mask if self.allowed is None else mask & self.allowed

    @property
    def metadata(self):
        depth = self.result.metadata["depth_options"]
        return dict(
            depth_outlier_probability=depth["outlier_probability"],
            depth_outlier_log_sd=depth["outlier_log_sd"],
            absolute_phase="none",
        )

    def assess_regions(self):
        return self.evidence

    def region_mask(self, region_filter="supported"):
        return (
            self.evidence.marker_mask(
                len(self.result.assessed), region_filter=region_filter
            )
            & self.assessed
        )


def build_evidence(result):
    dest = OUT / "region-evidence.npz"
    segments = list(result.segments.itertuples())
    labels = [str(s.total_cn) for s in result.model.states]
    unique = tuple(dict.fromkeys(labels))
    states = [np.flatnonzero(np.asarray(labels) == label) for label in unique]
    prior = np.asarray(result.model.initial)

    def collapse(raw):
        values = np.stack(
            [
                logsumexp(
                    raw[..., ids] + np.log(prior[ids] / prior[ids].sum()), axis=-1
                )
                for ids in states
            ],
            axis=-1,
        )
        return values - values.max(-1, keepdims=True)

    if dest.exists():
        values = np.load(dest)["likelihoods"]
    else:
        local = np.load(OUT / "segment-state-log-likelihoods.npy")
        values = collapse(local)
        # Independently sum the ORIGINAL full marker spans, including neutral
        # markers omitted from boundary search. This checks prefix normalization
        # and segment ordering without reusing the scorer's prefix sums.
        raw = np.load(OUT / "site-emissions.npy", mmap_mode="r")
        error = 0.0
        for j, segment in enumerate(segments):
            a, z = segment.marker_indices[0], segment.marker_indices[-1] + 1
            independent = raw[:, a:z].sum(axis=1)
            delta = np.max(np.abs(collapse(independent) - values[:, j]))
            error = max(error, float(delta))
            np.testing.assert_allclose(
                collapse(independent), values[:, j], rtol=0, atol=2e-7
            )
        np.savez_compressed(dest, likelihoods=values)
        write_json(
            OUT / "adapter-checks.json",
            dict(
                all_segments_verified=True,
                segments=len(segments),
                maximum_log_likelihood_difference=error,
                validation="Independent original-marker count sum versus normalized segment prefix sums",
                posterior_probabilities_used_for_grouping=False,
            ),
        )
    evidence = RegionStateEvidence(
        barcodes=result.barcodes,
        state_labels=unique,
        chromosomes=tuple(s.chromosome for s in segments),
        starts=[s.start for s in segments],
        ends=[s.end for s in segments],
        marker_starts=[s.marker_indices[0] for s in segments],
        marker_stops=[s.marker_indices[-1] + 1 for s in segments],
        log_likelihoods=values,
    )
    return evidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["clone_profile", "genomic_profile"])
    parser.add_argument("--selection", choices=["event_filters", "expression_plus_hf"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    dest = OUT / (f"{args.selection}-{args.method}" if args.selection else args.method)
    dest.mkdir(exist_ok=True)
    if (dest / "summary.json").exists():
        return
    start = perf_counter()
    result = api.load_result(OUT / "result")
    evidence = build_evidence(result)
    evidence.metrics_table().to_csv(OUT / "segment-evidence.tsv", sep="\t", index=False)
    allowed = (
        np.load(OUT / "event-assessment" / f"{args.selection}-mask.npy")
        if args.selection
        else None
    )
    view = BoundaryGroupingView(result, evidence, allowed)
    settings = json.loads(
        (
            OUT.parent
            / "rbl1-genomic-common-span-20261117/event_filters-genomic_profile/raw-fit.json"
        ).read_text()
    )
    region_filter = settings["region_filter"]
    selected = view.region_mask(region_filter=region_filter)
    if args.method == "clone_profile":
        options = api.CloneProfileOptions()
        group, metadata = _profile(view, selected, options)
    else:
        options = api.GenomicProfileOptions(**{**settings["options"], "threads": 2})
        group, metadata = group_genomic(view, selected, options)
    write_json(
        dest / "raw-fit.json",
        dict(
            groups=group,
            metadata=metadata,
            options=vars(options),
            region_filter=region_filter,
            event_selection=args.selection,
        ),
    )
    # The fitted partition is saved before inspecting the preferred labels.
    assignments = pd.DataFrame(dict(barcode=result.barcodes, group=group))
    assignments.to_csv(dest / "groups.tsv", sep="\t", index=False)
    preferred = (
        pd.read_csv(
            OUT.parent
            / "rbl1-preferred-region-union-20261116/preferred_barcode_partition.tsv",
            sep="\t",
        )
        .set_index("lineage_barcode")
        .loc[list(result.barcodes)]
    )
    assignments = assignments.join(preferred.reset_index(drop=True))
    assignments.to_csv(dest / "groups-labelled.tsv", sep="\t", index=False)
    expected = preferred.clone.to_numpy()
    matches = np.array_equal(
        group[:, None] == group[None, :], expected[:, None] == expected[None, :]
    )
    local = pd.DataFrame(metadata.get("local_proposals", []))
    local.to_csv(dest / "local-contrasts.tsv", sep="\t", index=False)
    summary = dict(
        method=args.method,
        event_selection=args.selection,
        groups=len(set(group) - {0}),
        matches_preferred=matches,
        seconds=perf_counter() - start,
        selected_marker_slots=int(selected.sum()),
        region_filter=region_filter,
        options=vars(options),
        search_budget_exhausted=metadata.get("search_budget_exhausted"),
        local_status=metadata.get("local_status"),
        accepted_local_rows=int(local.accepted.sum()) if "accepted" in local else 0,
        clone_labels_supplied_to_fit=False,
        number_of_groups_fixed=False,
    )
    write_json(dest / "summary.json", summary)
    logging.info("Grouping complete: %s", json.dumps(summary))


if __name__ == "__main__":
    main()
