"""Existing groupers applied to the new boundary segments via a review adapter.

Unconditioned regional likelihoods, not boundary-fit posterior probabilities,
enter grouping. The old successful genomic settings are reused without tuning.
Preferred labels are read only after the new grouping has been saved.
"""

# ruff: noqa: E402 -- the experiment must select its frozen package before import.

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MPLCONFIGDIR", "/tmp/rbl1-review-matplotlib")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT / "source"))
import numpy as np
from scipy.special import logsumexp

from barcodecnv.region_states import RegionStateEvidence, _phase_scores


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
            absolute_phase="shared_discovery_paths_v1",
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
    labels = [f"{max(s.h1, s.h2)}+{min(s.h1, s.h2)}" for s in result.model.states]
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
        # Independent forward integration on the ORIGINAL full marker spans.
        # This checks omitted neutral markers, phase compression, segment order,
        # initial phase and homolog collapse, without using segment operators.
        raw = np.load(OUT / "site-emissions.npy", mmap_mode="r")
        phase = np.load(OUT / "phase-transitions.npy", mmap_mode="r")
        initial = np.load(OUT / "phase-initial.npy", mmap_mode="r")
        error = 0.0
        for j, segment in enumerate(segments):
            a, z = segment.marker_indices[0], segment.marker_indices[-1] + 1
            independent = np.stack(
                [
                    _phase_scores(raw[b, a:z], phase[a : z - 1], initial[a])
                    for b in range(len(result.barcodes))
                ]
            )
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
                validation="Independent original-marker phase forward versus compressed shared-boundary segment operators",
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
