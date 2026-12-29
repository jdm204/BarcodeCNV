"""Explicit composition of clonal HMM segments with subclonal clone states.

Owns ``ComposedCloneStatesResult`` and ``compose_clone_states()`` inside
``grouping/`` so ``calling/clonal_hmm.py`` has no upward dependency on clone
grouping or clone-state calling.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..calling.clonal_hmm import (
    ClonalHMMOptions,
    ClonalProfileResult,
    infer_clonal_profile,
)
from ..core.cn_states import is_loh_label as _is_loh_label
from ..core.genome import normalize_chromosome
from ..core.haploid import aggregate_haploid_posterior, is_haploid_sex_region
from ..stage_io import LoadableStage, write_snapshot
from .allele_channel import AlleleChannel, clone_allele_support
from .clonal_anchors import (
    _anchor_key as _anchor_key,
)
from .clonal_anchors import (
    _debiased_self_ref_calls as _debiased_self_ref_calls,
)
from .clonal_anchors import (
    _has_expression_baseline_caveat as _has_expression_baseline_caveat,
)
from .clonal_anchors import (
    _is_expression_only_clonal_state as _is_expression_only_clonal_state,
)
from .clonal_anchors import (
    _map_clonal_state_label as _map_clonal_state_label,
)
from .clonal_anchors import (
    _segment_anchor_mode as _segment_anchor_mode,
)
from .clonal_anchors import (
    apply_clonal_self_ref_anchors as apply_clonal_self_ref_anchors,
)
from .clonal_anchors import (
    extract_clonal_anchors as extract_clonal_anchors,
)
from .segment_evidence import (
    compute_state_allele_support as _compute_allele_support_metrics,
)
from .segment_evidence import (
    marginalize_offset_grid,
)


@dataclass(frozen=True)
class ComposedCloneStatesResult(LoadableStage):
    """Composed clone × region states combining clonal HMM and subclonal calls."""

    composed: pd.DataFrame
    clonal_profile: ClonalProfileResult
    clone_states: object
    metadata: dict

    def __post_init__(self):
        from .clone_states import _OLD_ALLELE_COLUMNS

        if "allele_log_bf" in self.composed:
            object.__setattr__(
                self, "composed", self.composed.rename(columns=_OLD_ALLELE_COLUMNS)
            )

        if "segment_region_id" not in self.composed:
            table = self.composed.copy(deep=False)
            table.insert(
                table.columns.get_loc("region_id") + 1,
                "segment_region_id",
                table["region_id"].map(lambda rid: rid.split(".", 1)[0]),
            )
            object.__setattr__(self, "composed", table)

    @property
    def kind(self) -> str:
        return self.clonal_profile.kind

    @property
    def ploidy(self) -> float:
        return self.clonal_profile.ploidy

    def table(self) -> pd.DataFrame:
        return self.composed.copy(deep=True)

    def events(self, *, include_sex: bool = False) -> pd.DataFrame:
        df = self.composed
        if df.empty:
            return df.copy(deep=True)
        base_ploidy = int(round(self.ploidy))
        base_label = (
            ("1+1" if abs(self.ploidy - 2.0) < 1e-6 else "2+1")
            if self.kind == "dual"
            else str(base_ploidy)
        )
        norm_chroms = df["chromosome"].map(lambda c: normalize_chromosome(str(c)))
        mask = df["state"].notna()
        if not include_sex:
            mask &= ~norm_chroms.isin(["chrX", "chrY"])
            mask &= df["state"] != base_label
        else:
            from ..core.provenance import SexProvenance, resolve_calls_sex_karyotype

            karyotype = None
            genome = None
            if self.clone_states is not None:
                orig = getattr(self.clone_states, "original", None)
                calls = getattr(orig, "calls", None)
                if calls is not None:
                    karyotype = resolve_calls_sex_karyotype(calls)
                    genome = getattr(calls, "genome", None)
            if karyotype is None and self.clonal_profile is not None:
                cp_sex = SexProvenance.from_dict(
                    self.clonal_profile.metadata.get("sex")
                )
                karyotype = cp_sex.karyotype if cp_sex is not None else None
            if karyotype is None and (norm_chroms == "chrY").any():
                karyotype = "XY"
            row_base = [
                "1"
                if is_haploid_sex_region(
                    ch,
                    float(st),
                    float(en),
                    karyotype,
                    baseline_ploidy=base_ploidy,
                    genome=genome,
                )
                else base_label
                for ch, st, en in zip(norm_chroms, df["start"], df["end"])
            ]
            mask &= df["state"].to_numpy() != np.asarray(row_base, dtype=object)
        return df[mask].reset_index(drop=True).copy(deep=True)

    def save(self, out, *, snapshot=True) -> Path:
        """Persist versioned snapshot and TSV reports without refitting on load."""
        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
        self.table().to_csv(out / "clone_states.tsv", sep="\t", index=False)
        self.clonal_profile.table().to_csv(
            out / "clonal_segments.tsv", sep="\t", index=False
        )
        if snapshot:
            write_snapshot(self, out / "snapshot", "composed_clone_states")
        return out

    def plot(self):
        """Plot composed clone × genome state tracks (clonal + subclonal)."""
        from ..plotting.clonal_plotting import plot_composed_clone_states

        return plot_composed_clone_states(self)


@dataclass(frozen=True)
class _ClonalPiece:
    start: int
    end: int
    state: str | None
    support: float
    caveat: str
    het_fraction: float
    ancestral_supported: bool
    allelic_status: str
    bound_sensitive: bool = False


def _intersect_clonal_segments(
    r_start: int,
    r_end: int,
    sub: pd.DataFrame | None,
    kind: str,
    *,
    ploidy: float = 2.0,
) -> list[_ClonalPiece]:
    """Build an exact half-open partition of ``[r_start, r_end)`` against clonal segments.

    Uncovered leading, internal, and trailing gaps are retained explicitly as
    unassessed pieces (``state=None``). Calls are never extended beyond the
    clonal HMM segment bounds or snapped to a distant interval.
    """
    if r_end <= r_start:
        return []
    if sub is None or sub.empty:
        return [
            _ClonalPiece(
                r_start,
                r_end,
                None,
                float("nan"),
                "",
                float("nan"),
                False,
                "unresolved" if kind == "dual" else "unavailable",
            )
        ]

    sub_sorted = sub.sort_values(["start", "end"], kind="mergesort")
    s0 = sub_sorted["start"].to_numpy(dtype=np.int64)
    s1 = sub_sorted["end"].to_numpy(dtype=np.int64)
    has_anc = "ancestral_supported" in sub_sorted.columns
    has_al = "allelic_status" in sub_sorted.columns
    has_ch = "callable_het_rate" in sub_sorted.columns
    has_bs = "bound_sensitive" in sub_sorted.columns

    pieces: list[_ClonalPiece] = []
    cursor = int(r_start)
    unass_al = "unresolved" if kind == "dual" else "unavailable"

    for j in range(len(sub_sorted)):
        seg_s = int(s0[j])
        seg_e = int(s1[j])
        if seg_e <= cursor:
            continue
        if seg_s >= r_end:
            break
        p0 = max(cursor, seg_s)
        p1 = min(int(r_end), seg_e)
        if p0 > cursor:
            pieces.append(
                _ClonalPiece(
                    cursor, p0, None, float("nan"), "", float("nan"), False, unass_al
                )
            )
        if p1 > p0:
            row_c = sub_sorted.iloc[j]
            st = _map_clonal_state_label(str(row_c["state"]), kind, ploidy=ploidy)
            supp = float(row_c["posterior_support"])
            cav = str(row_c["caveat"]) if pd.notna(row_c.get("caveat", "")) else ""
            if has_ch and pd.notna(row_c["callable_het_rate"]):
                hf = float(row_c["callable_het_rate"])
            else:
                hf = float(row_c.get("het_gene_fraction", float("nan")))
            anc = bool(row_c["ancestral_supported"]) if has_anc else True
            al_st = (
                str(row_c["allelic_status"])
                if has_al
                else ("resolved" if kind == "dual" else "unavailable")
            )
            bs = bool(row_c["bound_sensitive"]) if has_bs else False
            pieces.append(_ClonalPiece(p0, p1, st, supp, cav, hf, anc, al_st, bs))
            cursor = p1

    if cursor < r_end:
        pieces.append(
            _ClonalPiece(
                cursor,
                int(r_end),
                None,
                float("nan"),
                "",
                float("nan"),
                False,
                unass_al,
            )
        )
    return pieces


_MAX_SHORT_OVERHANG_BP = 500_000
_MAX_SHORT_OVERHANG_FRAC = 0.05


def _coalesce_assessed_pieces(
    pieces: list[_ClonalPiece],
    *,
    chrom_hmm_min: int | None = None,
    chrom_hmm_max: int | None = None,
) -> list[_ClonalPiece]:
    """Absorb only genuinely terminal outer telomeric overhangs on assessed regions.

    Clonal HMM segments stop at the first/last active gene (``frac >= 0.10``),
    whereas Stage-2 segments extend to the first/last marker on the chromosome.
    When ``chrom_hmm_min`` / ``chrom_hmm_max`` (the chromosome-wide HMM coverage
    bounds) are supplied, only gaps lying strictly outside the chromosome-wide
    HMM span (``end <= chrom_hmm_min`` or ``start >= chrom_hmm_max``) qualify as
    terminal overhangs. Internal uncovered gaps — even if split by a Stage-2
    breakpoint — and long uncovered tails remain explicit ``state=None`` pieces.
    """
    if len(pieces) <= 1:
        return pieces
    out = list(pieces)

    # Leading genuinely terminal outer uncovered overhang only
    if len(out) >= 2 and out[0].state is None and out[1].state is not None:
        is_terminal = chrom_hmm_min is None or out[0].end <= chrom_hmm_min
        gap_bp = out[0].end - out[0].start
        cov_bp = out[1].end - out[1].start
        if (
            is_terminal
            and gap_bp <= _MAX_SHORT_OVERHANG_BP
            and cov_bp > 0
            and gap_bp <= _MAX_SHORT_OVERHANG_FRAC * cov_bp
        ):
            out[1] = replace(out[1], start=out[0].start)
            out.pop(0)

    # Trailing genuinely terminal outer uncovered overhang only
    if len(out) >= 2 and out[-1].state is None and out[-2].state is not None:
        is_terminal = chrom_hmm_max is None or out[-1].start >= chrom_hmm_max
        gap_bp = out[-1].end - out[-1].start
        cov_bp = out[-2].end - out[-2].start
        if (
            is_terminal
            and gap_bp <= _MAX_SHORT_OVERHANG_BP
            and cov_bp > 0
            and gap_bp <= _MAX_SHORT_OVERHANG_FRAC * cov_bp
        ):
            out[-2] = replace(out[-2], end=out[-1].end)
            out.pop()

    return out


if TYPE_CHECKING:
    from .clone_states import CloneStateCallResult


@dataclass(frozen=True)
class _IntervalScore:
    """Posterior and diagnostics for one clipped interval, indexed by clone."""

    posts: np.ndarray
    informative: np.ndarray
    indep_lbf: np.ndarray
    conflict_counts: np.ndarray
    conflict_barcodes: list[str]
    channel: AlleleChannel | None
    channel_index: int
    group_indices: list[np.ndarray]


def _score_clone_subintervals(
    active_sub_res,
    subinterval_requests: list[tuple[str, int, int]],
    *,
    genes=None,
    conflict_bf: float = 10.0,
    baseline_label: str | None = None,
) -> dict[tuple[str, int, int], _IntervalScore | None]:
    """Score clipped intervals, leaving pieces with no usable markers unassessed."""
    from ..calling.region_states import score_marker_intervals

    if not subinterval_requests:
        return {}

    grouping = active_sub_res.original
    calls = grouping.calls
    b = calls.prepared.bundle
    groups = active_sub_res.groups
    lp = np.log(active_sub_res.state_prior)

    m_chrom = np.array([normalize_chromosome(str(c)) for c in b.grid.chrom])
    m_start = np.asarray(b.grid.start, dtype=np.int64) - 1
    m_end = np.asarray(b.grid.end, dtype=np.int64)

    req_markers: dict[tuple[str, int, int], np.ndarray] = {}
    for key in subinterval_requests:
        ch, p0, p1 = key
        req_markers[key] = np.flatnonzero(
            (m_chrom == ch) & (m_end > p0) & (m_start < p1)
        )

    active_keys = [k for k in subinterval_requests if len(req_markers[k])]
    if not active_keys or calls.parameters is None:
        return {k: None for k in subinterval_requests}

    from types import SimpleNamespace

    proxy_segs = pd.DataFrame(
        [
            dict(
                segment_id=f"SUB{i + 1:03d}",
                chromosome=ch,
                start=int(p0),
                end=int(p1),
                marker_indices=tuple(int(m) for m in req_markers[(ch, p0, p1)]),
            )
            for i, (ch, p0, p1) in enumerate(active_keys)
        ]
    )
    proxy_calls = SimpleNamespace(
        prepared=calls.prepared,
        metadata=calls.metadata,
        model=calls.model,
        parameters=calls.parameters,
        kind=calls.kind,
        segments=proxy_segs,
        shared_phase=calls.shared_phase,
        phase_paths=calls.phase_paths,
        genome=getattr(calls, "genome", None),
    )

    ch_sub = None
    spec_sub = None
    if getattr(grouping, "segment_log_likelihoods", None) is not None:
        spec_sub, ch_sub, ll_g, mu_w, _, labels = grouping._build_evidence_channels(
            proxy_calls,
            np.arange(len(active_keys), dtype=int),
            genes=genes,
            target_labels=tuple(active_sub_res.state_labels),
        )
    else:
        labels, ll_all = score_marker_intervals(
            calls, [req_markers[k] for k in active_keys]
        )
        ll_g = ll_all[None, :, :, :]
        mu_w = np.zeros(1, dtype=float)

    n_st = len(labels)
    group_indices = [np.flatnonzero(grouping.groups == g) for g in groups]
    barcodes = tuple(calls.barcodes)

    channel = None
    if calls.kind == "dual" and calls.prepared is not None:
        spec = spec_sub if spec_sub is not None else grouping.model_spec(genes=genes)
        base_lbl = baseline_label
        if base_lbl is None:
            bp = int(round(spec.baseline_ploidy))
            base_lbl = f"{(bp + 1) // 2}+{bp // 2}"
        channel = clone_allele_support(
            proxy_calls, range(len(active_keys)), spec, group_indices, base_lbl
        )

    log_conflict_bf = float(np.log(conflict_bf))
    seg_marg_sub = ch_sub.segment_ll_marginal if ch_sub is not None else None
    x_marg = (
        np.asarray(seg_marg_sub, dtype=np.float64)
        if seg_marg_sub is not None
        else marginalize_offset_grid(ll_g, mu_w)
    )  # (B, R_sub, S)
    bc_info = np.ptp(x_marg, axis=-1)  # (B, R_sub)

    from ..core.numerics.quadrature_rules import score_offset_grid_chunk
    from .segment_evidence import iter_subinterval_scoring_chunks

    n_active = len(active_keys)
    posts_all = np.empty((len(groups), n_active, n_st), dtype=np.float64)
    indep_all = np.full((len(groups), n_active), np.nan, dtype=np.float64)
    gain_all = np.full((len(barcodes), n_active), np.nan, dtype=np.float64)
    for seg_slice, ll_chunk, mu_w_chunk in iter_subinterval_scoring_chunks(
        ch_sub, spec_sub, ll_g, mu_w, n_active
    ):
        cp_c, ci_c, _, _, gain_c = score_offset_grid_chunk(
            ll_chunk,
            mu_w_chunk,
            groups,
            grouping.groups,
            lp,
            x_marg[:, seg_slice, :],
        )
        posts_all[:, seg_slice, :] = cp_c
        indep_all[:, seg_slice] = ci_c
        gain_all[:, seg_slice] = gain_c

    out: dict[tuple[str, int, int], _IntervalScore | None] = {
        k: None for k in subinterval_requests
    }
    for r, k in enumerate(active_keys):
        posts = posts_all[:, r, :]
        informative = np.array(
            [int(np.sum(bc_info[ix_g, r] > 1e-12)) for ix_g in group_indices],
            dtype=int,
        )
        indep_lbf = indep_all[:, r].copy()
        conflict_counts = np.zeros(len(groups), dtype=int)
        conflict_barcodes: list[str] = [""] * len(groups)
        for gi, ix_g in enumerate(group_indices):
            conflicts = [
                barcodes[i]
                for i in ix_g
                if len(ix_g) > 1
                and np.isfinite(gain_all[i, r])
                and float(gain_all[i, r]) >= log_conflict_bf
            ]
            conflict_counts[gi] = len(conflicts)
            conflict_barcodes[gi] = ";".join(conflicts)

        out[k] = _IntervalScore(
            posts=posts,
            informative=informative,
            indep_lbf=indep_lbf,
            conflict_counts=conflict_counts,
            conflict_barcodes=conflict_barcodes,
            channel=channel,
            channel_index=r,
            group_indices=group_indices,
        )
    return out


def _resolve_compose_inputs(
    source,
    clonal_profile: ClonalProfileResult | None,
    reference,
    clonal_options: ClonalHMMOptions | None,
    state_kwargs: dict,
):
    """Validate grouping/clone-states inputs, ploidy compatibility, and clonal profile."""
    from .clone_states import CloneStateCallResult
    from .grouping_result import CloneGroupingResult

    if isinstance(source, CloneStateCallResult):
        cs_res = source
        grouping = source.original
    elif isinstance(source, CloneGroupingResult):
        grouping = source
        cs_res = grouping.call_clone_states(**state_kwargs)
    else:
        raise TypeError(
            "compose_clone_states requires CloneGroupingResult or CloneStateCallResult"
        )

    meta_ploidy = grouping.metadata.get("baseline_ploidy")
    model_ploidy = getattr(
        getattr(grouping.calls, "model", None), "baseline_ploidy", None
    )
    grouping_ploidy = float(
        meta_ploidy
        if meta_ploidy is not None
        else (model_ploidy if model_ploidy is not None else 2.0)
    )
    supported_ploidies = (2.0, 3.0)
    if not any(np.isclose(grouping_ploidy, p) for p in supported_ploidies):
        sup_str = ", ".join(f"{p:g}N" for p in supported_ploidies)
        raise ValueError(
            f"compose_clone_states does not support grouping baseline ploidy "
            f"{grouping_ploidy:g}N for {grouping.calls.kind} evidence "
            f"(supported clonal HMM ploidies: {sup_str})"
        )

    if clonal_profile is None:
        base_opts = ClonalHMMOptions() if clonal_options is None else clonal_options
        if not isinstance(base_opts, ClonalHMMOptions):
            raise TypeError(
                "clonal_options must be a ClonalHMMOptions instance or None"
            )
        if base_opts.baseline_ploidy is not None and not np.isclose(
            float(base_opts.baseline_ploidy), grouping_ploidy
        ):
            raise ValueError(
                f"clonal_options.baseline_ploidy ({base_opts.baseline_ploidy:g}N) "
                f"is incompatible with grouping baseline ploidy ({grouping_ploidy:g}N)"
            )
        eff_opts = replace(base_opts, baseline_ploidy=grouping_ploidy)
        clonal_profile = infer_clonal_profile(
            grouping, reference=reference, options=eff_opts
        )
    elif not isinstance(clonal_profile, ClonalProfileResult):
        raise TypeError("clonal_profile must be a ClonalProfileResult or None")
    elif clonal_profile.kind != grouping.calls.kind:
        raise ValueError(
            f"clonal_profile kind ({clonal_profile.kind!r}) is incompatible "
            f"with grouping evidence kind ({grouping.calls.kind!r})"
        )
    elif not np.isclose(float(clonal_profile.ploidy), grouping_ploidy):
        raise ValueError(
            f"clonal_profile ploidy ({clonal_profile.ploidy:g}N) is incompatible "
            f"with grouping baseline ploidy ({grouping_ploidy:g}N)"
        )

    eff_conflict_bf = float(
        state_kwargs.get(
            "conflict_bf",
            cs_res.metadata.get("conflict_bf", 10.0)
            if isinstance(getattr(cs_res, "metadata", None), dict)
            else 10.0,
        )
    )
    eff_genes = state_kwargs.get("genes")
    return (
        grouping,
        cs_res,
        grouping_ploidy,
        clonal_profile,
        eff_conflict_bf,
        eff_genes,
    )


def _partition_compose_regions(
    raw_df: pd.DataFrame,
    clonal_profile: ClonalProfileResult,
    active_sub_res,
    grouping,
) -> tuple[dict[str, bool], dict[str, list[_ClonalPiece]], list[tuple[str, int, int]]]:
    """Classify regions by subclonal variation and partition into clonal pieces."""
    segs = clonal_profile.segments
    kind = clonal_profile.kind

    segs_by_chrom: dict[str, pd.DataFrame] = {}
    if not segs.empty:
        for ch, grp in segs.groupby("chromosome", sort=False):
            segs_by_chrom[normalize_chromosome(str(ch))] = grp

    n_regions = active_sub_res.probabilities.shape[1]
    seg_sub_prob = grouping.metadata.get("segment_subclonal_probability")
    sub_prob_by_rid: dict[str, float] = {}
    if isinstance(seg_sub_prob, list) and len(seg_sub_prob) == n_regions:
        for i, v in enumerate(seg_sub_prob):
            sub_prob_by_rid[f"R{i + 1:03d}"] = np.nan if v is None else float(v)

    region_is_subclonal: dict[str, bool] = {}
    for rid, grp_df in raw_df.groupby("region_id", sort=False):
        rid_s = str(rid)
        states_non_null = grp_df["state"].dropna().astype(str).unique()
        varies_states = len(states_non_null) > 1
        sp = sub_prob_by_rid.get(rid_s, float("nan"))
        if np.isfinite(sp):
            region_is_subclonal[rid_s] = bool(sp >= 0.5 or varies_states)
        else:
            region_is_subclonal[rid_s] = bool(varies_states)

    uniq_regions = raw_df[["region_id", "chromosome", "start", "end"]].drop_duplicates()
    region_pieces: dict[str, list[_ClonalPiece]] = {}
    split_subintervals: list[tuple[str, int, int]] = []
    seen_split_keys: set[tuple[str, int, int]] = set()
    assessed_rids = set(raw_df.loc[raw_df["state"].notna(), "region_id"].astype(str))

    chrom_hmm_bounds: dict[str, tuple[int, int]] = {}
    for ch_key, grp_sub in segs_by_chrom.items():
        if not grp_sub.empty:
            chrom_hmm_bounds[ch_key] = (
                int(grp_sub["start"].min()),
                int(grp_sub["end"].max()),
            )

    for r in uniq_regions.itertuples(index=False):
        rid_s = str(r.region_id)
        ch = normalize_chromosome(str(r.chromosome))
        sub = segs_by_chrom.get(ch)
        pieces = _intersect_clonal_segments(
            int(r.start), int(r.end), sub, kind, ploidy=clonal_profile.ploidy
        )
        if rid_s in assessed_rids:
            ch_bounds = chrom_hmm_bounds.get(ch)
            pieces = _coalesce_assessed_pieces(
                pieces,
                chrom_hmm_min=ch_bounds[0] if ch_bounds is not None else None,
                chrom_hmm_max=ch_bounds[1] if ch_bounds is not None else None,
            )
        region_pieces[rid_s] = pieces
        if rid_s in assessed_rids and len(pieces) > 1:
            for p in pieces:
                key = (ch, p.start, p.end)
                if key not in seen_split_keys:
                    seen_split_keys.add(key)
                    split_subintervals.append(key)

    return region_is_subclonal, region_pieces, split_subintervals


def _apply_clonal_loh_conditioning(
    p_uncond: np.ndarray | None,
    piece: _ClonalPiece,
    sub_labels: tuple[str, ...],
    loh_idx: np.ndarray,
    *,
    kind: str,
    piece_is_hap: bool,
    enforce_clonal_loh: bool,
    min_loh_mass: float,
) -> tuple[float, bool, bool, str | None, float | None]:
    """Evaluate dual raw LOH mass, conflict flag, and opt-in clonal LOH conditioning."""
    if kind != "dual" or piece_is_hap or len(loh_idx) == 0 or p_uncond is None:
        return float("nan"), False, False, None, None

    raw_loh = float(np.sum(p_uncond[loh_idx]))
    bg_is_loh = _is_loh_label(piece.state)
    loh_conf = bool(bg_is_loh and raw_loh < float(min_loh_mass))
    if (
        enforce_clonal_loh
        and bg_is_loh
        and not loh_conf
        and piece.ancestral_supported
        and piece.allelic_status != "unresolved"
        and np.isfinite(piece.support)
        and piece.support >= 0.80
        and np.isfinite(piece.het_fraction)
        and piece.het_fraction <= 0.25
        and raw_loh > 0.0
    ):
        pi_loh = float(np.clip(piece.support, 0.0, 1.0))
        p_cond = np.zeros_like(p_uncond)
        p_cond[loh_idx] = p_uncond[loh_idx] / raw_loh
        p_final = pi_loh * p_cond + (1.0 - pi_loh) * p_uncond
        best_f = int(np.argmax(p_final))
        return raw_loh, loh_conf, True, str(sub_labels[best_f]), float(p_final[best_f])

    return raw_loh, loh_conf, False, None, None


@dataclass(kw_only=True)
class _Composition:
    """Per-call scoring context. Only whole intervals with a changed state need rescoring."""

    states: CloneStateCallResult
    profile: ClonalProfileResult
    intervals: dict[tuple[str, int, int], _IntervalScore | None]
    group_indices: list[np.ndarray]
    sex_karyotype: str | None
    genome: str | None
    genes: object
    baseline_label: str
    is_self_ref: bool
    enforce_clonal_loh: bool
    min_loh_mass: float
    _channels: dict[int, AlleleChannel] = field(default_factory=dict, init=False)

    @cached_property
    def labels(self):
        return self.states.state_labels

    @cached_property
    def loh_indices(self):
        return np.array(
            [i for i, label in enumerate(self.labels) if _is_loh_label(label)],
            dtype=np.int64,
        )

    def whole_channel(self, region: int) -> AlleleChannel | None:
        grouping = self.states.original
        calls = grouping.calls
        if (
            self.profile.kind != "dual"
            or calls.prepared is None
            or region >= len(calls.segments)
        ):
            return None
        if region not in self._channels:
            self._channels[region] = clone_allele_support(
                calls,
                [region],
                grouping.model_spec(genes=self.genes),
                self.group_indices,
                self.baseline_label,
            )
        return self._channels[region]

    def fill(self, rec, piece):
        """Fill a suppressed row only from a corroborated ancestral state."""
        profile = self.profile
        blocked = (
            profile.metadata.get("reference_mode", "reference_free") == "reference_free"
            and piece.state is not None
            and piece.state != self.baseline_label
            and _has_expression_baseline_caveat(piece.caveat)
            and _is_expression_only_clonal_state(
                piece.state, profile.kind, profile.ploidy
            )
        )
        can_fill = piece.state is not None and piece.ancestral_supported and not blocked
        rec["state"] = piece.state if can_fill else None
        rec["conditional_support"] = piece.support if can_fill else float("nan")
        rec["call_source"] = "clonal_hmm" if can_fill else "unassessed"

    def assess(self, rec, piece, *, chrom, split, group, region, subclonal):
        """Score one piece, condition on clonal LOH and refresh allele support if needed."""
        kind = self.profile.kind
        ploidy = int(round(self.profile.ploidy))
        sex = self.sex_karyotype
        if sex is None and chrom in ("chrY", "Y"):
            sex = "XY"
        haploid = is_haploid_sex_region(
            chrom,
            float(piece.start),
            float(piece.end),
            sex,
            baseline_ploidy=ploidy,
            genome=self.genome,
        )
        interval = None
        if split:
            interval = self.intervals.get((chrom, piece.start, piece.end))
            if interval is None or group is None:
                rec.update(
                    state=None,
                    conditional_support=float("nan"),
                    informative_members=0,
                    log_bf_independent_vs_shared=float("nan"),
                    conflict_count=0,
                    conflicting_barcodes="",
                    independent_phase_allele_log_bf=float("nan"),
                    independent_phase_allele_support="counts_only"
                    if kind != "dual"
                    else "unassessed",
                    call_source="unassessed",
                )
                return
            posterior = interval.posts[group]
            rec.update(
                informative_members=int(interval.informative[group]),
                log_bf_independent_vs_shared=float(interval.indep_lbf[group]),
                conflict_count=int(interval.conflict_counts[group]),
                conflicting_barcodes=interval.conflict_barcodes[group],
            )
        else:
            posterior = (
                self.states.probabilities[group, region]
                if group is not None and region is not None
                else None
            )

        if haploid and posterior is not None:
            label, support, _ = aggregate_haploid_posterior(
                posterior, self.labels, baseline_ploidy=ploidy
            )
            rec.update(state=label, conditional_support=float(support))
        elif split:
            best = int(np.argmax(posterior))
            rec.update(
                state=str(self.labels[best]), conditional_support=float(posterior[best])
            )

        raw, conflict, conditioned, label, support = _apply_clonal_loh_conditioning(
            posterior,
            piece,
            self.labels,
            self.loh_indices,
            kind=kind,
            piece_is_hap=haploid,
            enforce_clonal_loh=self.enforce_clonal_loh,
            min_loh_mass=self.min_loh_mass,
        )
        changed = conditioned and label != rec["state"]
        if conditioned:
            rec.update(state=label, conditional_support=support)
        if interval is not None or changed:
            lbf, status = _compute_allele_support_metrics(
                kind=kind,
                region_assessed=True,
                region_haploid=haploid,
                state_label=rec["state"],
                baseline_label=self.baseline_label,
                channel=interval.channel if interval else self.whole_channel(region),
                ix=interval.group_indices[group]
                if interval
                else self.group_indices[group],
                group_loio_idx=group,
                r_idx=interval.channel_index if interval else 0,
            )
            rec["independent_phase_allele_log_bf"] = lbf
            rec["independent_phase_allele_support"] = status
        rec["call_source"] = (
            "subclonal"
            if subclonal
            else ("clonal_cohort" if self.is_self_ref else "clonal_external")
        )
        rec.update(
            raw_loh_mass=raw,
            loh_conflict=bool(conflict),
            loh_conditioned=bool(conditioned),
        )

    def rows(self, source, pieces, *, assessed, subclonal, group, region):
        """Emit the same background columns for every piece, including uncovered gaps."""
        rid = str(source["region_id"])
        chrom = normalize_chromosome(str(source["chromosome"]))
        split = len(pieces) > 1
        for i, piece in enumerate(pieces, start=1):
            rec = source.to_dict()
            rec.update(
                region_id=f"{rid}.{i}" if split else rid,
                start=int(piece.start),
                end=int(piece.end),
            )
            rec.update(
                call_source="unassessed",
                clonal_background=piece.state,
                clonal_support=piece.support,
                clonal_caveat=piece.caveat,
                clonal_ancestral_supported=piece.ancestral_supported,
                clonal_bound_sensitive=bool(piece.bound_sensitive),
                raw_loh_mass=float("nan"),
                loh_conflict=False,
                loh_conditioned=False,
            )
            if assessed:
                self.assess(
                    rec,
                    piece,
                    chrom=chrom,
                    split=split,
                    group=group,
                    region=region,
                    subclonal=subclonal,
                )
            else:
                self.fill(rec, piece)
            yield rec


def _maybe_anchor_subclonal_states(
    grouping,
    cs_res,
    raw_df: pd.DataFrame,
    clonal_profile: ClonalProfileResult,
    *,
    anchor_subclonal_to_clonal: bool,
    scored_here: bool,
    eff_genes,
    eff_conflict_bf: float,
    state_kwargs: dict,
) -> tuple[object, pd.DataFrame, bool]:
    """Optionally re-score subclonal rows using clonal-fold-anchored self-reference."""
    if not anchor_subclonal_to_clonal:
        return cs_res, raw_df, False
    debiased = _debiased_self_ref_calls(grouping, clonal_profile, genes=eff_genes)
    if debiased is None:
        return cs_res, raw_df, False
    # Only assessed rows use the anchored table. Lifting the self-reference
    # mask cannot change those rows. A supplied result may have been scored
    # with different annotations or options, so reuse only this call's fit.
    if debiased is grouping and scored_here:
        return cs_res, raw_df, True

    from .clone_states import call_clone_states

    recall_kwargs = {
        k: v
        for k, v in state_kwargs.items()
        if k not in ("allow_self_ref_clonal", "out")
    }
    recall_kwargs.setdefault("conflict_bf", eff_conflict_bf)
    active_sub_res = call_clone_states(
        debiased, allow_self_ref_clonal=True, **recall_kwargs
    )
    return active_sub_res, active_sub_res.table(), True


def _build_compose_result(
    out_rows: list[dict],
    clonal_profile: ClonalProfileResult,
    cs_res,
    *,
    anchored_used: bool,
    enforce_clonal_loh: bool,
    min_loh_mass: float,
) -> ComposedCloneStatesResult:
    """Assemble ComposedCloneStatesResult table and audit metadata."""
    if out_rows:
        out_df = pd.DataFrame(out_rows).reset_index(drop=True)
    else:
        from ..grouping.clone_states import CLONE_COLUMNS

        out_df = pd.DataFrame(
            columns=[
                *CLONE_COLUMNS,
                "call_source",
                "clonal_background",
                "clonal_support",
                "clonal_caveat",
                "clonal_ancestral_supported",
                "clonal_bound_sensitive",
                "raw_loh_mass",
                "loh_conflict",
                "loh_conditioned",
            ]
        )
    counts = Counter(row["call_source"] for row in out_rows)
    return ComposedCloneStatesResult(
        composed=out_df,
        clonal_profile=clonal_profile,
        clone_states=cs_res,
        metadata=dict(
            reference_mode=clonal_profile.metadata.get("reference_mode"),
            loh_density_mode=clonal_profile.metadata.get("loh_density_mode"),
            ploidy=clonal_profile.ploidy,
            anchored_subclonal_to_clonal=anchored_used,
            enforce_clonal_loh=bool(enforce_clonal_loh),
            min_loh_mass=float(min_loh_mass),
            n_rows_subclonal=counts["subclonal"],
            n_rows_clonal_existing=counts["clonal_cohort"] + counts["clonal_external"],
            n_rows_loh_conditioned=sum(row["loh_conditioned"] for row in out_rows),
            n_rows_loh_conflicts=sum(row["loh_conflict"] for row in out_rows),
            n_rows_filled_by_clonal_hmm=counts["clonal_hmm"],
            n_rows_unassessed=counts["unassessed"],
        ),
    )


def compose_clone_states(
    source,
    *,
    clonal_profile: ClonalProfileResult | None = None,
    reference=None,
    clonal_options: ClonalHMMOptions | None = None,
    anchor_subclonal_to_clonal: bool = True,
    enforce_clonal_loh: bool = False,
    min_loh_mass: float = 1e-3,
    **state_kwargs,
) -> ComposedCloneStatesResult:
    """Compose clonal HMM calls onto an exact partition of clone-state intervals.

    Accepts either a ``CloneGroupingResult`` or a ``CloneStateCallResult``.
    - **Clonal (non-varying) regions** suppressed under cohort self-reference
      (``state is None``) are partitioned exactly against
      ``clonal_profile.segments`` using half-open intervals, tagging covered
      pieces ``call_source = "clonal_hmm"`` and preserving uncovered gaps as
      ``call_source = "unassessed"`` (``state = None``).
    - **Assessed regions** derive ``call_source`` from evidence of variation
      across clones: ``"subclonal"`` when Layer-2
      ``segment_subclonal_probability >= 0.5`` or clones carry distinct states,
      and ``"clonal_external"`` / ``"clonal_cohort"`` otherwise.
    - When a varying region straddles a clonal HMM breakpoint, clone state
      posteriors are re-scored independently on each intersection piece before
      any optional conditioning.
    - **Clonal LOH conditioning is opt-in** (``enforce_clonal_loh=False``).
      Every dual-mode assessed row preserves ``raw_loh_mass``, ``loh_conflict``,
      and ``loh_conditioned``. Even when ``enforce_clonal_loh=True``, LOH
      conditioning is refused whenever ``raw_loh_mass < min_loh_mass``
      (heterozygous counterevidence), whenever ``ancestral_supported`` is
      ``False``, or whenever allelic status is ``"unresolved"``; when applied,
      uncertainty in the clonal LOH premise is propagated smoothly via
      ``p_final = p_clonal_loh * p_cond_loh + (1 - p_clonal_loh) * p_uncond``.
    """
    from ..core.provenance import SexProvenance, resolve_calls_sex_karyotype
    from .clone_states import _is_self_referenced_grouping

    if not 0.0 < min_loh_mass < 1.0:
        raise ValueError("min_loh_mass must lie in (0, 1)")

    grouping, cs_res, grouping_ploidy, clonal_profile, eff_conflict_bf, eff_genes = (
        _resolve_compose_inputs(
            source, clonal_profile, reference, clonal_options, state_kwargs
        )
    )
    raw_df = cs_res.table()
    is_self_ref = _is_self_referenced_grouping(grouping)
    active_sub_res, sub_df, anchored_used = _maybe_anchor_subclonal_states(
        grouping,
        cs_res,
        raw_df,
        clonal_profile,
        anchor_subclonal_to_clonal=anchor_subclonal_to_clonal,
        scored_here=source is grouping and grouping.calls.prepared is not None,
        eff_genes=eff_genes,
        eff_conflict_bf=eff_conflict_bf,
        state_kwargs=state_kwargs,
    )
    region_is_subclonal, region_pieces, split_subintervals = _partition_compose_regions(
        raw_df, clonal_profile, active_sub_res, grouping
    )

    kind = clonal_profile.kind
    ploidy_int = int(round(grouping_ploidy))
    baseline_label = (
        str(ploidy_int)
        if kind == "counts"
        else f"{(ploidy_int + 1) // 2}+{ploidy_int // 2}"
    )
    subinterval_scores = _score_clone_subintervals(
        active_sub_res,
        split_subintervals,
        genes=eff_genes,
        conflict_bf=eff_conflict_bf,
        baseline_label=baseline_label,
    )

    sex_karyotype = resolve_calls_sex_karyotype(grouping.calls)
    if sex_karyotype is None:
        cp_sex = SexProvenance.from_dict(clonal_profile.metadata.get("sex"))
        sex_karyotype = cp_sex.karyotype if cp_sex is not None else None

    composition = _Composition(
        states=active_sub_res,
        profile=clonal_profile,
        intervals=subinterval_scores,
        group_indices=[
            np.flatnonzero(grouping.groups == g) for g in active_sub_res.groups
        ],
        sex_karyotype=sex_karyotype,
        genome=getattr(grouping.calls, "genome", None),
        genes=eff_genes,
        baseline_label=baseline_label,
        is_self_ref=is_self_ref,
        enforce_clonal_loh=enforce_clonal_loh,
        min_loh_mass=min_loh_mass,
    )
    group_to_idx = {int(g): i for i, g in enumerate(active_sub_res.groups)}
    n_regions = active_sub_res.probabilities.shape[1]
    rid_to_idx = {f"R{i + 1:03d}": i for i in range(n_regions)}
    out_rows = []
    for idx_row, raw_row in raw_df.iterrows():
        rid = str(raw_row["region_id"])
        assessed = pd.notna(raw_row["state"])
        source_row = sub_df.loc[idx_row] if assessed and anchored_used else raw_row
        out_rows.extend(
            composition.rows(
                source_row,
                region_pieces[rid],
                assessed=assessed,
                subclonal=region_is_subclonal.get(rid, False),
                group=group_to_idx.get(int(source_row["group"])) if assessed else None,
                region=rid_to_idx.get(rid),
            )
        )
    return _build_compose_result(
        out_rows,
        clonal_profile,
        cs_res,
        anchored_used=anchored_used,
        enforce_clonal_loh=enforce_clonal_loh,
        min_loh_mass=min_loh_mass,
    )
