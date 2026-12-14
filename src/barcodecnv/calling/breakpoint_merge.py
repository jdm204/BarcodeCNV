"""Decoupled Stage-1 RNA + allele breakpoint merging and SNP-desert LOGO guard."""

from __future__ import annotations

import logging
from copy import deepcopy
from dataclasses import replace

import numpy as np
from scipy.special import logsumexp

from ..prep.evidence import PreparedDualEvidence
from .allele_genes import AlleleGenes
from .boundary_evidence import _range_op_omitting, select_flank_logo_candidates
from .depth_controls import DepthOptions
from .fitting import FitOptions
from .model import Parameters
from .region_states import _state_configuration_groups
from .total_cn import TotalCNModel3States

LOG = logging.getLogger("barcodecnv")


def _make_logo_audit_entry(
    *,
    source: str,
    chromosome: str,
    block: str,
    coordinate: int,
    gap_start: int,
    gap_end: int,
    removal_gain: float | None,
    logo_status: str,
    logo_removal_gain: float | None,
    dominant_flank_gene: str,
    dominant_flank_obs_fraction: float | None,
    dominant_flank_ambiguous_snps: int,
    decision: str,
    stage1b_boundary_id: str | None = None,
) -> dict:
    """Build a canonical Stage-1 allele LOGO audit record."""
    return {
        "source": source,
        "chromosome": str(chromosome),
        "block": str(block),
        "stage1b_boundary_id": stage1b_boundary_id,
        "coordinate": int(coordinate),
        "gap_start": int(gap_start),
        "gap_end": int(gap_end),
        "removal_gain": removal_gain,
        "logo_status": str(logo_status),
        "logo_removal_gain": logo_removal_gain,
        "dominant_flank_gene": str(dominant_flank_gene),
        "dominant_flank_obs_fraction": dominant_flank_obs_fraction,
        "dominant_flank_ambiguous_snps": int(dominant_flank_ambiguous_snps),
        "decision": decision,
        "joint_boundary_id": None,
        "joint_coordinate": None,
    }


def _match_rna_and_allele_cuts(
    rna_calls,
    allele_by_chrom: dict[str, list[int]],
    by_chrom: dict[str, list[int]],
    merge_window_bp: int,
    sources_out: dict[tuple[str, int], str] | None,
    gaps_out: dict[tuple[str, int], tuple[int, int]] | None,
) -> None:
    """Match nearby RNA and allele cuts 1-to-1 per chromosome within merge_window_bp."""
    if rna_calls.boundaries.empty:
        return
    from scipy.optimize import linear_sum_assignment

    inner_rna = rna_calls.boundaries[rna_calls.boundaries["kind"] == "inferred_change"]
    has_rna_gaps = {"gap_start", "gap_end"}.issubset(inner_rna.columns)
    rna_by_chrom: dict[str, list[int]] = {}
    rna_gaps: dict[tuple[str, int], tuple[int, int]] = {}
    for row in inner_rna.itertuples():
        chrom = str(row.chromosome)
        coord = int(row.coordinate)
        rna_by_chrom.setdefault(chrom, []).append(coord)
        if has_rna_gaps:
            rna_gaps[(chrom, coord)] = (int(row.gap_start), int(row.gap_end))
    # Match nearby RNA and allele cuts one-to-one (maximum cardinality,
    # minimum total distance within merge_window_bp) so corroborating one
    # boundary of a narrow focal RNA event never erases its opposite end.
    for chrom, raw_rna in rna_by_chrom.items():
        rna_coords = sorted(set(raw_rna))
        al_coords = sorted(set(allele_by_chrom.get(chrom, ())))
        if not al_coords:
            by_chrom.setdefault(chrom, []).extend(rna_coords)
            for r_bp in rna_coords:
                if sources_out is not None:
                    sources_out.setdefault((chrom, r_bp), "rna")
                if gaps_out is not None and (chrom, r_bp) in rna_gaps:
                    gaps_out.setdefault((chrom, r_bp), rna_gaps[(chrom, r_bp)])
            continue
        n_rna, n_al = len(rna_coords), len(al_coords)
        k_max = min(n_rna, n_al)
        scale = float(merge_window_bp + 1)
        unmatch_cost = float(k_max + 1)
        forbidden_cost = float((k_max + 2) * (k_max + 1))
        cost = np.full((n_rna, n_al + n_rna), forbidden_cost, dtype=np.float64)
        for i, r_bp in enumerate(rna_coords):
            for j, a_bp in enumerate(al_coords):
                dist = abs(r_bp - a_bp)
                if dist <= merge_window_bp:
                    cost[i, j] = float(dist) / scale
            cost[i, n_al + i] = unmatch_cost
        row_ind, col_ind = linear_sum_assignment(cost)
        for i, j in zip(row_ind, col_ind):
            if j >= n_al:
                r_bp = rna_coords[i]
                by_chrom.setdefault(chrom, []).append(r_bp)
                if sources_out is not None:
                    sources_out.setdefault((chrom, r_bp), "rna")
                if gaps_out is not None and (chrom, r_bp) in rna_gaps:
                    gaps_out.setdefault((chrom, r_bp), rna_gaps[(chrom, r_bp)])
            elif sources_out is not None:
                sources_out[(chrom, al_coords[j])] = "rna+allele"


def _collect_snp_desert_candidates(allele_calls, min_gap_block_markers: int):
    """Collect consecutive allele-block transitions across SNP deserts with confident switches."""
    al_model = allele_calls.model
    al_probs = allele_calls.probabilities
    _, key_groups = _state_configuration_groups(al_model, dual=True)

    def _seg_map_and_conf(seg_row):
        ix_s = np.asarray(seg_row.marker_indices, dtype=int)
        p_mean = np.nanmean(al_probs[:, ix_s, :], axis=1)  # (B, S)
        q = np.stack([p_mean[:, ids].sum(axis=1) for ids in key_groups], axis=1)
        return q.argmax(axis=1), q.max(axis=1)

    al_prepared = getattr(allele_calls, "prepared", None)
    al_bundle = getattr(al_prepared, "bundle", None)
    al_meta = getattr(allele_calls, "metadata", None) or {}
    guard_meta = al_meta.get("allele_gene_guard") or {}
    has_gene_spans = bool(
        al_bundle is not None
        and getattr(al_bundle, "gene_starts", None) is not None
        and getattr(al_bundle, "gene_ends", None) is not None
        and getattr(al_bundle, "gene_ids", None) is not None
        and len(al_bundle.gene_ids) > 0
    )
    desert_guard_active = bool(
        has_gene_spans
        and guard_meta.get("effective_prune_single_gene_allele_cuts", True)
    )
    respect_gene_spans = bool(
        has_gene_spans and guard_meta.get("effective_allele_gene_units", True)
    )

    block_spans: dict[str, list[tuple[int, int, object, object]]] = {}
    for _, grp in allele_calls.segments.groupby("block", sort=False):
        chrom = str(grp.iloc[0]["chromosome"])
        start = int(grp["start"].min())
        end = int(grp["end"].max())
        n_markers = sum(len(ix) for ix in grp["marker_indices"])
        if n_markers >= min_gap_block_markers:
            first_row = grp.iloc[0]
            last_row = grp.iloc[-1]
            block_spans.setdefault(chrom, []).append((start, end, first_row, last_row))

    desert_candidates = []
    for chrom, spans in block_spans.items():
        spans.sort(key=lambda item: item[0])
        for (_, end_prev, _, last_prev), (start_next, _, first_next, _) in zip(
            spans, spans[1:]
        ):
            # end_prev and start_next are inclusive zero-based cut bounds;
            # equal bounds represent a valid single-base cut position.
            if start_next < end_prev:
                continue
            st_prev, cf_prev = _seg_map_and_conf(last_prev)
            st_next, cf_next = _seg_map_and_conf(first_next)
            changed = (st_prev != st_next) & (cf_prev >= 0.80) & (cf_next >= 0.80)
            if np.any(changed):
                desert_candidates.append(
                    (
                        chrom,
                        end_prev,
                        start_next,
                        last_prev,
                        first_next,
                        st_prev,
                        st_next,
                        changed,
                    )
                )
    return desert_candidates, desert_guard_active, respect_gene_spans


class _DesertGuardEvaluator:
    """Lazy LOGO evaluator for candidate SNP-desert cuts between allele blocks."""

    def __init__(self, allele_calls, desert_candidates, options, depth_options):
        from .shared_boundaries import (
            SharedBoundaryOptions,
            _allele_marker_depths,
            _block_snp_positions,
            _engine,
            _individual_gene_spans,
        )

        al_prepared = getattr(allele_calls, "prepared", None)
        self.allele_calls = allele_calls
        self.al_bundle = getattr(al_prepared, "bundle", None)
        self.al_meta = getattr(allele_calls, "metadata", None) or {}
        self.al_model = allele_calls.model
        self.desert_candidates = desert_candidates
        self.depth_options = depth_options
        self.eff_opts = SharedBoundaryOptions() if options is None else options
        self.prior_arr = np.asarray(self.al_model.initial, dtype=np.float64)
        self.log_prior = np.log(self.prior_arr)

        self._allele_marker_depths = _allele_marker_depths
        self._block_snp_positions = _block_snp_positions
        self._engine = _engine
        self._individual_gene_spans = _individual_gene_spans

        self.al_data = None
        self.al_marker_depth = None
        self.annotations = None
        self.al_workspace = None
        self.al_emissions = None
        self.al_active = None

    def ensure_workspace(self, *, need_emissions: bool = False) -> None:
        if self.al_data is None:
            from ..core.provenance import SexProvenance

            sex_prov = SexProvenance.from_dict(self.al_meta.get("sex"))
            sex_karyotype = sex_prov.karyotype if sex_prov is not None else None
            self.al_data = self.al_bundle.prepared(
                sex_karyotype=sex_karyotype,
                genome=getattr(self.allele_calls, "genome", None),
            )
            self.al_marker_depth = self._allele_marker_depths(self.al_data)
            self.annotations = AlleleGenes.from_prepared(self.allele_calls.prepared)
        if need_emissions and self.al_emissions is None:
            from .joint import JointWorkspace

            needed = np.sort(
                np.unique(
                    np.concatenate(
                        [
                            np.asarray(c[3].marker_indices, dtype=int)
                            for c in self.desert_candidates
                        ]
                        + [
                            np.asarray(c[4].marker_indices, dtype=int)
                            for c in self.desert_candidates
                        ]
                    )
                )
            )
            self.al_active = needed
            self.al_workspace = JointWorkspace(
                self.al_data,
                self.al_model,
                self.allele_calls.parameters,
                depth_options=(
                    DepthOptions() if self.depth_options is None else self.depth_options
                ),
                shared_phase=getattr(self.allele_calls, "shared_phase", None),
                phase_paths=getattr(self.allele_calls, "phase_paths", None),
            )
            self.al_emissions = np.stack(
                [
                    e[needed]
                    for e in self.al_workspace.emissions(self.allele_calls.parameters)
                ]
            )

    def _flank_candidates(self, ix_s, chrom: str, edge_bp: int, side: int):
        pos_s = np.asarray(self.al_data.grid.start[ix_s], dtype=np.int64)
        ends_s = np.asarray(self.al_data.grid.end[ix_s], dtype=np.int64)
        coords_s = np.column_stack((pos_s, ends_s))
        depth_s = self.al_marker_depth[ix_s]
        snp_pos_s, snp_midx_s = self._block_snp_positions(self.al_data, ix_s)
        spans_s = self._individual_gene_spans(
            self.annotations.on_chromosome(chrom), snp_pos_s, snp_midx_s, depth_s
        )
        _, cands = select_flank_logo_candidates(
            spans_s,
            depth_s,
            coords_s,
            0,
            len(ix_s),
            edge_bp,
            side,
            local_window_bp=2_000_000,
        )
        return spans_s, cands

    def _seg_ll(self, ix_s, omit_lo: int = 0, omit_hi: int = 0):
        from .phase_paths import compress_phase

        loc_idx = np.searchsorted(self.al_active, ix_s)
        em_seg = np.ascontiguousarray(self.al_emissions[:, loc_idx])
        em_seg = em_seg - em_seg.max(axis=(2, 3), keepdims=True)
        phase_seg = compress_phase(self.al_workspace.phase_transitions, ix_s)
        entry_seg = np.ascontiguousarray(
            np.concatenate((np.array([[[0.0, -np.inf], [-np.inf, 0.0]]]), phase_seg))
        )
        op = _range_op_omitting(em_seg, entry_seg, 0, len(ix_s), omit_lo, omit_hi)
        pi0 = self.al_workspace.phase_initial[ix_s[0]]
        return logsumexp(pi0[None, None, :, None] + op, axis=(2, 3))

    def _split_gain(self, ll_left, ll_right) -> float:
        from ..core.numerics.boundary_transitions import fit_transitions

        em2 = np.stack([ll_left, ll_right], axis=1)
        s1 = float(
            logsumexp(self.log_prior[None, :] + ll_left + ll_right, axis=1).sum()
        )
        if self.eff_opts.learn_reset_probabilities:
            fit2 = fit_transitions(em2, self.prior_arr, self.eff_opts)
            s2 = (
                float(fit2.evidence.sum())
                + float(fit2.log_prior)
                - float(self.eff_opts.boundary_penalty)
            )
        else:
            eng = self._engine(2, self.prior_arr, self.eff_opts.reset_probability)
            s2 = sum(
                float(eng.infer(em2[bi], marginals=False)) for bi in range(len(em2))
            ) - float(self.eff_opts.boundary_penalty)
        return s2 - s1

    def evaluate_candidate(
        self,
        chrom: str,
        gap_lo: int,
        gap_hi: int,
        last_prev,
        first_next,
        *,
        desert_guard_active: bool,
        respect_gene_spans: bool,
    ):
        rem_gain = None
        logo_gain = None
        dom_gene = ""
        dom_frac = None
        dom_ambig = 0
        cut_logo_status = ""
        passed_desert_guard = True

        if desert_guard_active or respect_gene_spans:
            self.ensure_workspace(need_emissions=False)
            ix_prev = np.asarray(last_prev.marker_indices, dtype=int)
            ix_next = np.asarray(first_next.marker_indices, dtype=int)
            spans_prev, cands_prev = self._flank_candidates(ix_prev, chrom, gap_lo, 0)
            spans_next, cands_next = self._flank_candidates(ix_next, chrom, gap_hi, 1)
            if respect_gene_spans:
                last_m = len(ix_prev) - 1
                for g in spans_prev:
                    if g.m_lo <= last_m < g.m_hi:
                        gap_lo = max(gap_lo, int(g.end_bp))
                for g in spans_next:
                    if g.m_lo <= 0 < g.m_hi:
                        gap_hi = min(gap_hi, int(g.start_bp) - 1)
                if gap_lo > gap_hi:
                    return True, gap_lo, gap_hi, False, {}
            if desert_guard_active:
                # Fast reject: a single individual gene covers all markers on a flank.
                single_gene_fail = None
                for g, d_cand, denom in cands_prev:
                    if g.m_lo == 0 and g.m_hi == len(ix_prev):
                        single_gene_fail = (g, d_cand, denom)
                        break
                if single_gene_fail is None:
                    for g, d_cand, denom in cands_next:
                        if g.m_lo == 0 and g.m_hi == len(ix_next):
                            single_gene_fail = (g, d_cand, denom)
                            break
                if single_gene_fail is not None:
                    g_fail, d_fail, denom_fail = single_gene_fail
                    passed_desert_guard = False
                    cut_logo_status = "tested"
                    logo_gain = -float(self.eff_opts.boundary_penalty)
                    dom_gene = g_fail.name
                    dom_frac = (
                        min(1.0, float(d_fail / denom_fail))
                        if denom_fail > 0.0
                        else 1.0
                    )
                    dom_ambig = int(g_fail.ambiguous_snps)
                else:
                    self.ensure_workspace(need_emissions=True)
                    ll_prev = self._seg_ll(ix_prev)
                    ll_next = self._seg_ll(ix_next)
                    full_g = self._split_gain(ll_prev, ll_next)
                    rem_gain = float(full_g)
                    if not cands_prev and not cands_next:
                        cut_logo_status = "no_overlapping_gene"
                        logo_gain = None
                        dom_gene = ""
                        dom_frac = None
                        dom_ambig = 0
                        passed_desert_guard = full_g > 0.0
                    else:
                        cut_logo_status = "tested"
                        best_g = np.inf
                        for g, d_cand, denom in cands_prev:
                            g_val = self._split_gain(
                                self._seg_ll(ix_prev, g.m_lo, g.m_hi), ll_next
                            )
                            if g_val < best_g:
                                best_g = float(g_val)
                                dom_gene = g.name
                                dom_frac = (
                                    min(1.0, float(d_cand / denom))
                                    if denom > 0.0
                                    else 0.0
                                )
                                dom_ambig = int(g.ambiguous_snps)
                        for g, d_cand, denom in cands_next:
                            g_val = self._split_gain(
                                ll_prev, self._seg_ll(ix_next, g.m_lo, g.m_hi)
                            )
                            if g_val < best_g:
                                best_g = float(g_val)
                                dom_gene = g.name
                                dom_frac = (
                                    min(1.0, float(d_cand / denom))
                                    if denom > 0.0
                                    else 0.0
                                )
                                dom_ambig = int(g.ambiguous_snps)
                        logo_gain = best_g
                        passed_desert_guard = best_g > 0.0

        mid = (gap_lo + gap_hi) // 2
        audit_fields = dict(
            source="snp_desert",
            chromosome=chrom,
            block=last_prev.block,
            coordinate=mid,
            gap_start=gap_lo,
            gap_end=gap_hi,
            removal_gain=rem_gain,
            logo_status=cut_logo_status,
            logo_removal_gain=logo_gain,
            dominant_flank_gene=dom_gene,
            dominant_flank_obs_fraction=dom_frac,
            dominant_flank_ambiguous_snps=dom_ambig,
        )
        return False, gap_lo, gap_hi, passed_desert_guard, audit_fields


def _merge_breakpoint_coordinates(
    rna_calls,
    allele_calls,
    *,
    merge_window_bp: int = 500_000,
    min_gap_block_markers: int = 10,
    options=None,
    depth_options: DepthOptions | None = None,
    sources_out: dict[tuple[str, int], str] | None = None,
    gaps_out: dict[tuple[str, int], tuple[int, int]] | None = None,
    audit_out: list[dict] | None = None,
) -> dict[str, list[int]]:
    """Merge interior RNA and allele breakpoint coordinates per chromosome.

    Allele cuts take precedence when an RNA cut lies within ``merge_window_bp``
    so a single physical breakpoint is not split into a sliver segment.
    When allele-only search splits a chromosome across a large SNP desert
    (``> max_gap_bp``), the gap midpoint between consecutive multi-marker
    allele blocks is retained only when at least one barcode switches
    confidently between distinct unordered haplotype states AND — when the
    allele gene guard is active with gene spans — the two-segment penalized
    Bayesian log-evidence gain across the desert remains positive after
    omitting any top-depth individual gene on either flank.
    """
    allele_by_chrom: dict[str, list[int]] = {}
    if not allele_calls.boundaries.empty:
        inner_al = allele_calls.boundaries[
            allele_calls.boundaries["kind"] == "inferred_change"
        ]
        has_al_gaps = {"gap_start", "gap_end"}.issubset(inner_al.columns)
        for row in inner_al.itertuples():
            chrom = str(row.chromosome)
            coord = int(row.coordinate)
            allele_by_chrom.setdefault(chrom, []).append(coord)
            if sources_out is not None:
                sources_out[(chrom, coord)] = "allele"
            if gaps_out is not None and has_al_gaps:
                gaps_out[(chrom, coord)] = (int(row.gap_start), int(row.gap_end))

    by_chrom: dict[str, list[int]] = {
        chrom: list(coords) for chrom, coords in allele_by_chrom.items()
    }
    _match_rna_and_allele_cuts(
        rna_calls,
        allele_by_chrom,
        by_chrom,
        merge_window_bp,
        sources_out,
        gaps_out,
    )

    if not allele_calls.segments.empty:
        desert_candidates, desert_guard_active, respect_gene_spans = (
            _collect_snp_desert_candidates(allele_calls, min_gap_block_markers)
        )
        evaluator = _DesertGuardEvaluator(
            allele_calls, desert_candidates, options, depth_options
        )
        for (
            chrom,
            end_prev,
            start_next,
            last_prev,
            first_next,
            _st_prev,
            _st_next,
            _changed,
        ) in desert_candidates:
            skip, gap_lo, gap_hi, passed_desert_guard, audit_fields = (
                evaluator.evaluate_candidate(
                    chrom,
                    int(end_prev),
                    int(start_next),
                    last_prev,
                    first_next,
                    desert_guard_active=desert_guard_active,
                    respect_gene_spans=respect_gene_spans,
                )
            )
            if skip:
                continue
            mid = audit_fields["coordinate"]
            if not passed_desert_guard:
                logo_gain = audit_fields["logo_removal_gain"]
                dom_gene = audit_fields["dominant_flank_gene"]
                LOG.info(
                    "Pruned single-gene SNP-desert allele cut on %s:%d (logo_gain=%.2f, dominant=%s)",
                    chrom,
                    mid,
                    logo_gain if logo_gain is not None else float("nan"),
                    dom_gene or "unknown",
                )
                if audit_out is not None:
                    audit_out.append(
                        _make_logo_audit_entry(**audit_fields, decision="pruned")
                    )
                continue

            existing = by_chrom.setdefault(chrom, [])
            if all(abs(mid - prev) > merge_window_bp for prev in existing):
                existing.append(mid)
                if sources_out is not None:
                    sources_out[(chrom, mid)] = "snp_desert"
                if gaps_out is not None:
                    gaps_out[(chrom, mid)] = (int(gap_lo), int(gap_hi))
                if audit_out is not None:
                    audit_out.append(
                        _make_logo_audit_entry(**audit_fields, decision="kept")
                    )

    for chrom in by_chrom:
        by_chrom[chrom] = sorted(set(by_chrom[chrom]))
    return by_chrom


def _annotate_joint_boundaries_and_audit(
    boundaries,
    segments,
    grid_starts,
    cut_sources: dict[tuple[str, int], str],
    audit_rows: list[dict],
) -> None:
    """Map Stage-1a/1b/desert sources and kept LOGO audit stats onto Stage-1c boundaries."""
    if boundaries.empty or segments.empty:
        return
    right_by_left_b = {}
    left_by_right_b = {}
    for seg in segments.itertuples():
        ix_seg = seg.marker_indices
        right_by_left_b[str(seg.left_boundary)] = int(grid_starts[ix_seg[0]])
        left_by_right_b[str(seg.right_boundary)] = int(grid_starts[ix_seg[-1]])

    # Index Stage-1c interior boundaries per chromosome with their exact
    # right-sided searchsorted interval [left_start, right_start).
    joint_by_chrom: dict[str, list[tuple[int, str, int, int, int]]] = {}
    for idx, row in boundaries.iterrows():
        if row["kind"] != "inferred_change":
            continue
        bid = str(row["boundary_id"])
        l_st = left_by_right_b.get(bid)
        r_st = right_by_left_b.get(bid)
        if l_st is not None and r_st is not None:
            joint_by_chrom.setdefault(str(row["chromosome"]), []).append(
                (idx, bid, int(row["coordinate"]), l_st, r_st)
            )

    def _match_joint(chrom_name: str, bp: int):
        for idx, bid, coord, l_st, r_st in joint_by_chrom.get(chrom_name, ()):
            if l_st <= bp < r_st:
                return idx, bid, coord
        return None

    for (chrom_name, bp), src in cut_sources.items():
        matched = _match_joint(chrom_name, bp)
        if matched is not None:
            idx, _, _ = matched
            prev_src = str(boundaries.at[idx, "boundary_source"] or "")
            if not prev_src or prev_src == src:
                boundaries.at[idx, "boundary_source"] = src
            elif {prev_src, src} <= {"rna", "allele", "rna+allele"}:
                boundaries.at[idx, "boundary_source"] = "rna+allele"

    for entry in audit_rows:
        if entry["decision"] != "kept":
            continue
        matched = _match_joint(entry["chromosome"], int(entry["coordinate"]))
        if matched is None:
            continue
        idx, bid, coord = matched
        entry["joint_boundary_id"] = bid
        entry["joint_coordinate"] = int(coord)
        if entry.get("logo_status"):
            boundaries.at[idx, "logo_status"] = str(entry["logo_status"])
        if entry["logo_removal_gain"] is not None:
            boundaries.at[idx, "logo_removal_gain"] = float(entry["logo_removal_gain"])
            boundaries.at[idx, "dominant_flank_gene"] = str(
                entry["dominant_flank_gene"]
            )
            if entry["dominant_flank_obs_fraction"] is not None:
                boundaries.at[idx, "dominant_flank_obs_fraction"] = float(
                    entry["dominant_flank_obs_fraction"]
                )


def fit_decoupled_dual_boundaries(
    prepared,
    *,
    model,
    options=None,
    depth_options=None,
    fit_options=FitOptions(),
    shared_phase=None,
    phase_paths=None,
    min_alpha: float = 0.0,
    merge_window_bp: int = 500_000,
    stage1_mode: str = "decoupled_dual",
    out=None,
    _fit_fn=None,
):
    """Decoupled Stage-1 breakpoint discovery for dual evidence.

    Discovers RNA dosage breakpoints (counts-only) and haplotype allele
    breakpoints (allele-only) separately, then merges their union into a single
    joint dual ``SharedBoundaryResult`` evaluated at the calibrated depth
    parameters. Separating RNA and allele search prevents RNA-vs-allele boundary
    oscillation (both under cohort self-references and under noisy external
    references) while retaining full joint RNA + allele evidence on every
    resulting segment.
    """
    from . import shared_boundaries as _sb

    if not isinstance(prepared, PreparedDualEvidence):
        raise TypeError("decoupled Stage 1 requires dual evidence")
    fit_fn = _sb.fit_shared_boundaries if _fit_fn is None else _fit_fn
    depth_options = DepthOptions() if depth_options is None else depth_options
    rna_model = TotalCNModel3States(
        correlation_length_bp=float(
            getattr(model, "correlation_length_bp", 30_000_000.0)
        ),
        baseline_probability=float(getattr(model, "baseline_probability", 0.8)),
        depth_family=str(getattr(model, "depth_family", "pln")),
        baseline_ploidy=int(getattr(model, "baseline_ploidy", 2)),
    )
    LOG.info(
        "[infer 1a/2] Discovering RNA breakpoints (counts, p_out=%.2f)",
        depth_options.outlier_probability,
    )
    rna_calls = fit_fn(
        prepared.counts,
        model=rna_model,
        options=options,
        depth_options=depth_options,
        fit_options=fit_options,
        min_alpha=min_alpha,
    )
    alpha_fitted = rna_calls.metadata.get("stage1_alpha_fitted")
    alpha_use = max(float(rna_calls.parameters.alpha), float(min_alpha))
    mu_use = float(rna_calls.parameters.mu)
    dual_params = Parameters(mu=mu_use, alpha=alpha_use, allele_logit_bias=0.0)

    LOG.info("[infer 1b/2] Discovering haplotype allele breakpoints (allele-only)")
    # Disable expression without losing counts-side gene span provenance.
    al_bundle = replace(
        prepared.counts.bundle,
        reference_fractions=np.zeros_like(prepared.bundle.reference_fractions),
    )
    al_prepared = PreparedDualEvidence(
        replace(
            prepared.counts, bundle=al_bundle, reference_fit=None, output_directory=None
        ),
        prepared.alleles,
        prepared.provenance,
    )
    allele_calls = fit_fn(
        al_prepared,
        model=model,
        parameters=dual_params,
        options=options,
        depth_options=depth_options,
        shared_phase=shared_phase,
        phase_paths=phase_paths,
    )

    cut_sources: dict[tuple[str, int], str] = {}
    cut_gaps: dict[tuple[str, int], tuple[int, int]] = {}
    desert_audit: list[dict] = []
    merged_cuts = _merge_breakpoint_coordinates(
        rna_calls,
        allele_calls,
        merge_window_bp=merge_window_bp,
        options=options,
        depth_options=depth_options,
        sources_out=cut_sources,
        gaps_out=cut_gaps,
        audit_out=desert_audit,
    )
    fixed_cut_gaps_by_chrom: dict[str, dict[int, tuple[int, int]]] = {}
    for (chrom_name, bp), gap_pair in cut_gaps.items():
        fixed_cut_gaps_by_chrom.setdefault(chrom_name, {})[int(bp)] = gap_pair
    n_rna = (
        int((rna_calls.boundaries["kind"] == "inferred_change").sum())
        if not rna_calls.boundaries.empty
        else 0
    )
    n_al = (
        int((allele_calls.boundaries["kind"] == "inferred_change").sum())
        if not allele_calls.boundaries.empty
        else 0
    )
    n_merged = sum(len(v) for v in merged_cuts.values())
    LOG.info(
        "[infer 1c/2] Merging Stage-1 breakpoints (%d RNA + %d allele -> %d merged cuts)",
        n_rna,
        n_al,
        n_merged,
    )
    result = fit_fn(
        prepared,
        model=model,
        parameters=dual_params,
        options=options,
        depth_options=depth_options,
        shared_phase=shared_phase,
        phase_paths=phase_paths,
        fixed_cuts_by_chrom=merged_cuts,
        fixed_cut_gaps_by_chrom=fixed_cut_gaps_by_chrom or None,
        out=None,
    )

    # Map Stage-1b kept allele cuts, RNA cuts, and SNP-desert cuts onto the
    # final joint boundaries using the exact segment-boundary marker brackets.
    audit_rows = deepcopy(allele_calls.metadata.get("stage1_allele_logo_audit", []))
    audit_rows.extend(desert_audit)
    boundaries = result.boundaries.copy()
    _annotate_joint_boundaries_and_audit(
        boundaries,
        result.segments,
        prepared.bundle.grid.start,
        cut_sources,
        audit_rows,
    )

    meta = deepcopy(result.metadata)
    meta["stage1_alpha_fitted"] = alpha_fitted
    meta["stage1_alpha_used"] = alpha_use
    meta["stage1_mu_used"] = mu_use
    meta["stage1_mode"] = stage1_mode
    meta["stage1_rna_cuts"] = n_rna
    meta["stage1_allele_cuts"] = n_al
    meta["stage1_merged_cuts"] = n_merged
    meta["allele_gene_guard"] = deepcopy(
        allele_calls.metadata.get("allele_gene_guard", {})
    )
    meta["stage1_allele_logo_audit"] = audit_rows
    result = replace(result, boundaries=boundaries, metadata=meta)
    if out is not None:
        result.save(out)
    return result
