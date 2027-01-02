"""Reconstruct reported clone dosages and fitted RNA effects on aligned intervals."""

import numpy as np
import pandas as pd

from ..core.cn_states import parse_cn_state
from ..core.genome import normalize_chromosome
from ..core.numerics.rna_nuisance import condition_dosage, segment_shifts
from .segment_evidence import replay_evidence_channels


def _pieces(result, included, table, ploidy):
    """Partition assessed segments at clone calls and fitted reference changes."""
    grid = result.calls.prepared.bundle.grid
    starts = np.asarray(grid.start) - 1
    intervals = {}
    if table is not None:
        for row in table.itertuples():
            cn, _ = parse_cn_state(row.state, baseline_ploidy=int(ploidy))
            if cn is not None:
                key = normalize_chromosome(row.chromosome)
                intervals.setdefault(key, []).append(
                    (row.start, row.end, row.group, cn)
                )
    for anchor in result.metadata.get("self_reference_clonal_anchors", []):
        key = normalize_chromosome(anchor["chromosome"])
        intervals.setdefault(key, []).append(
            (anchor["start"], anchor["end"], None, None)
        )

    pieces, fixed = [], []
    for parent in result.calls.segments.iloc[included].itertuples():
        local = intervals.get(normalize_chromosome(parent.chromosome), [])
        cuts = {parent.start, parent.end}
        for left, right, _, _ in local:
            cuts.update(x for x in (left, right) if parent.start < x < parent.end)
        markers = np.asarray(parent.marker_indices, dtype=int)
        # Match the zero-based gene starts used to apply clonal anchors.
        # Retain markers spanning a parent edge exactly once.
        edges = sorted(cuts)
        bins = np.searchsorted(edges[1:-1], starts[markers], side="right")
        for i, (left, right) in enumerate(zip(edges, edges[1:])):
            selected = markers[bins == i]
            if not len(selected):
                continue
            cn = np.full(len(result.groups), -1, dtype=int)
            for lo, hi, group, total in local:
                if group is not None and lo <= left and right <= hi:
                    cn[result.groups == group] = total
            pieces.append(
                dict(
                    chromosome=parent.chromosome,
                    start=left,
                    end=right,
                    marker_indices=tuple(selected),
                )
            )
            fixed.append(cn)
    return pd.DataFrame(pieces), np.stack(fixed, axis=1)


def estimate_nuisance(result) -> np.ndarray | None:
    """Hold reported dosages fixed and integrate missing calls using RNA alone."""
    calls = result.calls
    bundle = calls._require_prepared("plot_signals").bundle
    if result.segment_log_likelihoods is None:
        return None
    spec = result.model_spec()
    labels, _, prior = result.effective_segment_log_likelihoods()
    included = np.flatnonzero(
        np.isfinite(result.segment_log_likelihoods).all(axis=(0, 2))
    )
    if not len(included):
        return None
    derived = result._resolve_derived_states()
    table = None
    if derived.composed is not None:
        table = derived.composed.composed
    elif derived.subclonal_states is not None:
        table = derived.subclonal_states.clone_metrics
    pieces, fixed = _pieces(result, included, table, spec.baseline_ploidy)
    channels = replay_evidence_channels(
        result,
        spec,
        calls,
        np.arange(len(pieces)),
        collect_phase=False,
        rna_only=True,
        segment_rows=pieces,
        extra_copy_numbers=np.unique(fixed[fixed >= 0]),
    ).aligned(labels)
    if channels is None:
        raise ValueError("Stage-2 state labels disagree with the fitted model")
    grid = channels.grid_for(spec.baseline_ploidy)
    grid, prior = condition_dosage(grid, prior, fixed, spec.baseline_ploidy)
    effect = segment_shifts(grid, prior, channels.offset_log_weights)
    effect += calls.parameters.mu + channels.bc_offset[:, None]
    marker_segment = np.full(len(bundle.grid), -1, dtype=int)
    for local, segment in enumerate(pieces.itertuples()):
        marker_segment[np.asarray(segment.marker_indices, dtype=int)] = local
    segment_ids = marker_segment[bundle.gene_markers]
    valid = (segment_ids >= 0) & (bundle.reference_fractions > 0)
    gene_effect = np.full((len(segment_ids), len(result.groups)), np.nan)
    gene_effect[valid] = effect[:, segment_ids[valid]].T
    return gene_effect
