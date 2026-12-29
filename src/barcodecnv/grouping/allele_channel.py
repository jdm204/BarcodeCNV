"""Stage 2 allele likelihoods, optional unit omission and shared-phase records."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from ..calling.joint import JointWorkspace
from ..calling.model import allele_terms
from ..core.genome import allele_intervals, locus_unit_spans, normalize_chromosome
from ..core.numerics import quadrature_rules
from ..core.numerics.logmath import compress_phase
from ..core.numerics.segment_evidence_kernels import (
    allele_batch_chunk_size,
    robust_allele_segment,
    robust_allele_segment_loio,
)
from ..core.numerics.segment_grid import (
    ase_terms,
    marginalize_orientations,
    minimum_omission_support,
)
from ..core.numerics.shared_phase import PhaseEvidence
from .options import SegmentNuisanceOptions
from .segment_inputs import SegmentInputs
from .shared_phase import PhaseCollector

if TYPE_CHECKING:
    from .subclonal_mixture import GroupingModelSpec


@dataclass(frozen=True)
class OmissionContrast:
    """Barcode indices per clone and the common baseline for allele log-BFs."""

    groups: Sequence[np.ndarray]
    baseline: str


@dataclass(frozen=True)
class AlleleChannel:
    labels: tuple[str, ...]
    log_likelihoods: np.ndarray  # barcode x segment x unordered state
    omission_min: np.ndarray | None  # clone x segment x unordered state
    phase_records: tuple[PhaseEvidence, ...] = ()

    @cached_property
    def label_index(self):
        return {label: i for i, label in enumerate(self.labels)}


def clone_allele_support(
    calls, indices, spec: GroupingModelSpec, groups, baseline, *, phase_members=None
):
    """Rescore whole or clipped segments with the fitted nuisance model."""
    inputs = SegmentInputs.build(calls, indices, spec.options.threads)
    return compute_allele_channel(
        inputs,
        spec.gene_islands,
        spec.options.nuisance,
        omission=OmissionContrast(groups, baseline),
        collect_phase=phase_members is not None,
        phase_members=phase_members,
    )


def _observed_islands(data, islands, flank_bp):
    """Attach SNPs before slicing segments so RNA-only markers cannot bridge gaps."""
    if not islands or not flank_bp:
        return islands
    extended = islands.copy()
    chroms = np.asarray(data.grid.chrom)[data.loci.marker]
    positions = np.asarray(data.loci.position)
    for raw in np.unique(chroms):
        chrom = normalize_chromosome(raw)
        starts, ends = islands.get(chrom, ([], []))
        _, left, right = allele_intervals(
            starts, ends, positions[chroms == raw], flank_bp=flank_bp
        )
        order = np.argsort(left)
        extended[chrom] = left[order], right[order]
    return extended


def compute_allele_channel(
    inputs: SegmentInputs,
    islands,
    nuisance: SegmentNuisanceOptions,
    *,
    omission: OmissionContrast | None = None,
    collect_phase=False,
    phase_members=None,
) -> AlleleChannel:
    """Integrate orientations and optionally omit each active locus unit in turn.

    The membership mask restricts shared-phase observations only. Per-barcode
    likelihoods retain every barcode for reporting and conflict diagnostics.
    """
    calls = inputs.calls
    bundle = calls.prepared.bundle
    model = calls.model
    params = calls.parameters
    b_count = len(bundle.barcodes)
    r_count = len(inputs.rows)
    state_labels, state_groups = inputs.labels, inputs.state_groups
    k_un = len(state_labels)
    af_ll = np.zeros((b_count, r_count, k_un), dtype=np.float64)
    af_loio_min = None
    want_loio = omission is not None
    if want_loio:
        af_loio_min = np.zeros((len(omission.groups), r_count, k_un), dtype=np.float64)
        base_u = (
            state_labels.index(omission.baseline)
            if omission.baseline in state_labels
            else 0
        )
    if calls.kind != "dual" or r_count == 0:
        return AlleleChannel(state_labels, af_ll, af_loio_min)

    phase_records = []
    data = inputs.data
    orient_prior = np.asarray(model.initial, dtype=np.float64)
    ase_outlier_probability = nuisance.ase_outlier_probability
    pos = bundle.grid.start
    seg_rows, seg_markers = inputs.rows, inputs.markers
    marker_to_seg, marker_to_local = inputs.marker_to_segment, inputs.marker_to_local
    work = JointWorkspace(
        data,
        model,
        params,
        depth_options=inputs.depth_options,
        shared_phase=calls.shared_phase,
        phase_paths=calls.phase_paths,
    )
    a_terms = allele_terms(data, model, params)
    p_ase, ase_log_w = quadrature_rules.ase_quadrature(nuisance.ase_nodes)
    ase_t = ase_terms(
        data.alleles.h1,
        data.alleles.h2,
        data.alleles.het,
        p_ase,
        model.allele_concentration,
        params.allele_logit_bias,
    )
    obs_markers = data.loci.marker[data.alleles.locus]
    obs_groups = data.alleles.group
    obs_seg = marker_to_seg[obs_markers]
    valid_obs = obs_seg >= 0
    obs_idx = np.flatnonzero(valid_obs)
    order = obs_idx[np.argsort(obs_seg[obs_idx], kind="stable")]
    seg_sorted = obs_seg[order]
    seg_starts = np.searchsorted(seg_sorted, np.arange(r_count), side="left")
    seg_ends = np.searchsorted(seg_sorted, np.arange(r_count), side="right")

    shared_markers = data.loci.marker[work.shared_loci]
    has_shared_pot = bool(np.any(work.shared_potential != 0))
    if has_shared_pot:
        shared_seg = marker_to_seg[shared_markers]

    k_or = len(model.states)
    ident = np.array([[[0.0, -np.inf], [-np.inf, 0.0]]])

    islands = _observed_islands(data, islands, int(nuisance.gene_island_pad_bp))
    last_pos = None
    if islands and np.any(pos[data.loci.marker] != data.loci.position):
        # The grid edge can be far from the first observed SNP on interval grids.
        pos = pos.copy()
        last_pos = pos.copy()
        pos[data.loci.marker] = bundle.grid.end[data.loci.marker]
        np.minimum.at(pos, data.loci.marker, data.loci.position)
        np.maximum.at(last_pos, data.loci.marker, data.loci.position)
    for r, (row, ix) in enumerate(zip(seg_rows, seg_markers)):
        m_len = len(ix)
        if m_len == 0:
            if collect_phase:
                phase_records.append(PhaseEvidence.empty(k_or, ase_outlier_probability))
            continue
        chrom = normalize_chromosome(row.chromosome)
        u_starts, u_ends = locus_unit_spans(
            pos[ix],
            chrom,
            islands,
            last_positions=None if last_pos is None else last_pos[ix],
        )
        seg_ph = compress_phase(work.phase_transitions, ix)
        ph = np.concatenate([ident, seg_ph], axis=0)
        collector = (
            PhaseCollector(ph, u_starts, u_ends, ase_outlier_probability)
            if collect_phase
            else None
        )
        seg_obs = order[seg_starts[r] : seg_ends[r]]
        sp_idx = (
            np.flatnonzero(shared_seg == r)
            if has_shared_pot
            else np.empty(0, dtype=np.int64)
        )
        lm_sp = (
            marker_to_local[shared_markers[sp_idx]]
            if len(sp_idx)
            else np.empty(0, dtype=np.int64)
        )

        # Group segment observations by barcode once so barcode chunking is O(nnz).
        if len(seg_obs):
            gb_all = obs_groups[seg_obs]
            bc_order = np.argsort(gb_all, kind="mergesort")
            seg_obs_sorted = seg_obs[bc_order]
            gb_sorted = gb_all[bc_order]
            bc_bounds = np.searchsorted(gb_sorted, np.arange(b_count + 1))
        else:
            seg_obs_sorted = seg_obs
            gb_sorted = np.empty(0, dtype=np.int64)
            bc_bounds = np.zeros(b_count + 1, dtype=np.int64)

        chunk_size = allele_batch_chunk_size(b_count, m_len, k_or + len(p_ase))

        af_or = np.empty((b_count, k_or), dtype=np.float64)
        u_count = len(u_starts)
        loio_or = (
            np.empty((b_count, u_count, k_or), dtype=np.float64) if want_loio else None
        )

        for b0 in range(0, b_count, chunk_size):
            b1 = min(b_count, b0 + chunk_size)
            c_len = b1 - b0
            al_em = np.zeros((c_len, m_len, k_or, 2), dtype=np.float64)
            as_em = np.zeros((c_len, m_len, len(p_ase), 2), dtype=np.float64)
            o0, o1 = int(bc_bounds[b0]), int(bc_bounds[b1])
            if o1 > o0:
                chunk_obs = seg_obs_sorted[o0:o1]
                gb_local = gb_sorted[o0:o1] - b0
                lm = marker_to_local[obs_markers[chunk_obs]]
                np.add.at(al_em, (gb_local, lm), a_terms[chunk_obs])
                np.add.at(as_em, (gb_local, lm), ase_t[chunk_obs])
            if len(sp_idx):
                al_em[:, lm_sp] += work.shared_potential[sp_idx][None, :, None, :]
            if collector is not None:
                if phase_members is None:
                    collector.add(b0, al_em, as_em, ase_log_w)
                else:
                    # Select before pooling the shared ASE flag as well as
                    # the inlier emissions. Compact indices match assigned RNA.
                    keep = phase_members[b0:b1]
                    collector.add(
                        int(phase_members[:b0].sum()),
                        al_em[keep],
                        as_em[keep],
                        ase_log_w,
                    )
            if want_loio:
                af_c, loio_c = robust_allele_segment_loio(
                    al_em,
                    as_em,
                    ase_log_w,
                    ph,
                    work.phase_initial[ix[0]],
                    u_starts,
                    u_ends,
                    ase_outlier_probability,
                )
                af_or[b0:b1] = af_c
                loio_or[b0:b1] = loio_c
            else:
                af_or[b0:b1] = robust_allele_segment(
                    al_em,
                    as_em,
                    ase_log_w,
                    ph,
                    work.phase_initial[ix[0]],
                    u_starts,
                    u_ends,
                    ase_outlier_probability,
                )

        if collector is not None:
            phase_records.append(collector.finish())
        af_ll[:, r] = marginalize_orientations(af_or, state_groups, orient_prior)
        if want_loio:
            loio_un = marginalize_orientations(loio_or, state_groups, orient_prior)
            # Active gene islands per barcode from actual allele observations
            obs_u = np.zeros((b_count, u_count), dtype=bool)
            if len(seg_obs):
                gb = obs_groups[seg_obs]
                lm = marker_to_local[obs_markers[seg_obs]]
                u_ids = np.searchsorted(u_ends, lm, side="right")
                valid_u = u_ids < u_count
                if np.any(valid_u):
                    obs_u[gb[valid_u], u_ids[valid_u]] = True

            af_loio_min[:, r] = minimum_omission_support(
                loio_un, obs_u, omission.groups, base_u
            )

    return AlleleChannel(state_labels, af_ll, af_loio_min, tuple(phase_records))
