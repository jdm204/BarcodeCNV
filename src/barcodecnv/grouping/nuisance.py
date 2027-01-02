"""Estimate RNA shifts on fitted segments without using clone assignments."""

import numpy as np

from ..core.numerics.rna_nuisance import segment_shifts
from ..prep.evidence import is_self_referenced_prepared
from .segment_evidence import replay_evidence_channels


def estimate_nuisance(result) -> np.ndarray | None:
    """Average over each barcode's possible dosages using its RNA evidence."""
    calls = result.calls
    bundle = calls._require_prepared("plot_signals").bundle
    if result.segment_log_likelihoods is None:
        return None
    included = np.flatnonzero(
        np.isfinite(result.segment_log_likelihoods).all(axis=(0, 2))
    )
    if not len(included):
        return None
    spec = result.model_spec()
    channels = replay_evidence_channels(
        result, spec, calls, included, collect_phase=False, rna_only=True
    )
    grid = channels.grid_for(spec.baseline_ploidy)
    prior = channels.prior_for(spec.baseline_ploidy)
    effect = segment_shifts(grid, prior, channels.offset_log_weights)
    effect += calls.parameters.mu + channels.bc_offset[:, None]
    marker_segment = np.full(len(bundle.grid), -1, dtype=int)
    for local, segment in enumerate(calls.segments.iloc[included].itertuples()):
        marker_segment[np.asarray(segment.marker_indices, dtype=int)] = local
    segment_ids = marker_segment[bundle.gene_markers]
    valid = (segment_ids >= 0) & (bundle.reference_fractions > 0)
    gene_effect = np.full((len(segment_ids), len(bundle.barcodes)), np.nan)
    gene_effect[valid] = effect[:, segment_ids[valid]].T
    return gene_effect


def external_fractions(prepared) -> np.ndarray | None:
    """Retain a supplied comparison even when inference used self-reference."""
    bundle = prepared.bundle
    if not is_self_referenced_prepared(prepared):
        fractions = bundle.reference_fractions
    else:
        saved = prepared.original_external_reference
        if saved is None or not saved.profile:
            return None
        fractions = np.array([saved.profile.get(g, 0.0) for g in bundle.gene_ids])
    return fractions if np.any(fractions > 0) else None
