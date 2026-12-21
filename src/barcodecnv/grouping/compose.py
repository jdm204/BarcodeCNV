"""Explicit composition of clonal HMM segments with subclonal clone states.

Owns ``ComposedCloneStatesResult`` and ``compose_clone_states()`` inside
``grouping/`` so ``calling/clonal_hmm.py`` has no upward dependency on clone
grouping or clone-state calling.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..calling.clonal_hmm import (
    ClonalHMMOptions,
    ClonalProfileResult,
    infer_clonal_profile,
)
from ..core.cn_states import is_loh_label as _is_loh_label
from ..core.genome import normalize_chromosome
from ..stage_io import LoadableStage, write_snapshot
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
            from ..core.haploid import is_haploid_sex_region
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


def _score_clone_subintervals(
    active_sub_res,
    subinterval_requests: list[tuple[str, int, int]],
    *,
    genes=None,
    conflict_bf: float = 10.0,
    baseline_label: str | None = None,
) -> dict[tuple[str, int, int], dict | None]:
    """Re-score clone-state posteriors and diagnostics on split subintervals.

    Returns a mapping from ``(chromosome, start, end)`` to a dict containing
    ``posts``, ``informative``, ``indep_lbf``, ``conflict_counts``,
    ``conflict_barcodes``, and dual allele-channel data, or ``None`` if the
    interval contains no markers.
    """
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

    af_ll = None
    af_loio_min = None
    af_idx: dict[str, int] = {}
    if calls.kind == "dual" and calls.prepared is not None:
        from .segment_evidence import compute_allele_channel

        spec = spec_sub if spec_sub is not None else grouping.model_spec(genes=genes)
        base_lbl = baseline_label
        if base_lbl is None:
            bp = int(round(spec.baseline_ploidy))
            base_lbl = f"{(bp + 1) // 2}+{bp // 2}"
        af_labels, af_ll, af_loio_min = compute_allele_channel(
            proxy_calls,
            list(range(len(active_keys))),
            islands=spec.gene_islands,
            ase_nodes=int(spec.options.nuisance.ase_nodes),
            ase_outlier_probability=float(
                spec.options.nuisance.ase_outlier_probability
            ),
            gene_island_pad_bp=int(spec.options.nuisance.gene_island_pad_bp),
            threads=int(spec.options.threads),
            loio_groups=group_indices,
            loio_baseline=base_lbl,
        )
        af_idx = {str(lbl): i for i, lbl in enumerate(af_labels)}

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

    out: dict[tuple[str, int, int], dict | None] = {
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

        out[k] = {
            "posts": posts,
            "informative": informative,
            "indep_lbf": indep_lbf,
            "conflict_counts": conflict_counts,
            "conflict_barcodes": conflict_barcodes,
            "r_idx": r,
            "af_ll": af_ll,
            "af_loio_min": af_loio_min,
            "af_idx": af_idx,
            "group_indices": group_indices,
        }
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


def _compose_assessed_pieces(
    src_row: pd.Series,
    rid: str,
    ch: str,
    pieces: list[_ClonalPiece],
    *,
    kind: str,
    ploidy_int: int,
    baseline_label: str,
    sex_karyotype: str | None,
    is_self_ref: bool,
    is_sub: bool,
    g_i: int | None,
    r_i: int | None,
    sub_labels: tuple[str, ...],
    loh_idx: np.ndarray,
    subinterval_scores: dict[tuple[str, int, int], dict | None],
    active_sub_res,
    enforce_clonal_loh: bool,
    min_loh_mass: float,
    get_unsplit_allele_channel,
    group_indices_all: list[np.ndarray],
    aggregate_haploid_posterior,
    is_haploid_sex_region,
    genome=None,
) -> tuple[list[dict], int, int, int, int, int]:
    """Compose one assessed Stage-2 row across clonal pieces and update summary counters."""
    multi = len(pieces) > 1
    row_source = (
        "subclonal"
        if is_sub
        else ("clonal_cohort" if is_self_ref else "clonal_external")
    )
    eff_k = (
        sex_karyotype
        if sex_karyotype is not None
        else ("XY" if ch in ("chrY", "Y") else None)
    )
    rows: list[dict] = []
    n_subclonal = 0
    n_clonal_existing = 0
    n_unassessed = 0
    n_loh_conditioned = 0
    n_loh_conflicts = 0

    for p_idx, piece in enumerate(pieces, start=1):
        rec = src_row.to_dict()
        rec["region_id"] = f"{rid}.{p_idx}" if multi else rid
        rec["start"] = int(piece.start)
        rec["end"] = int(piece.end)
        piece_is_hap = is_haploid_sex_region(
            ch,
            float(piece.start),
            float(piece.end),
            eff_k,
            baseline_ploidy=ploidy_int,
            genome=genome,
        )

        sub_info = None
        if multi:
            sub_info = subinterval_scores.get((ch, piece.start, piece.end))
            if sub_info is None or g_i is None:
                rec["state"] = None
                rec["conditional_support"] = float("nan")
                rec["informative_barcodes"] = 0
                rec["log_bf_independent_vs_shared"] = float("nan")
                rec["conflict_count"] = 0
                rec["conflicting_barcodes"] = ""
                rec["independent_phase_allele_log_bf"] = float("nan")
                rec["independent_phase_allele_support"] = (
                    "counts_only" if kind != "dual" else "unassessed"
                )
                rec["call_source"] = "unassessed"
                rec["clonal_background"] = piece.state
                rec["clonal_support"] = piece.support
                rec["clonal_caveat"] = piece.caveat
                rec["clonal_ancestral_supported"] = piece.ancestral_supported
                rec["clonal_bound_sensitive"] = bool(piece.bound_sensitive)
                rec["raw_loh_mass"] = float("nan")
                rec["loh_conflict"] = False
                rec["loh_conditioned"] = False
                rows.append(rec)
                n_unassessed += 1
                continue
            p_uncond = sub_info["posts"][g_i]
            rec["informative_barcodes"] = int(sub_info["informative"][g_i])
            rec["log_bf_independent_vs_shared"] = float(sub_info["indep_lbf"][g_i])
            rec["conflict_count"] = int(sub_info["conflict_counts"][g_i])
            rec["conflicting_barcodes"] = str(sub_info["conflict_barcodes"][g_i])
            if piece_is_hap:
                h_lbl, h_sup, _ = aggregate_haploid_posterior(
                    p_uncond, sub_labels, baseline_ploidy=ploidy_int
                )
                rec["state"] = h_lbl
                rec["conditional_support"] = float(h_sup)
            else:
                best_u = int(np.argmax(p_uncond))
                rec["state"] = str(sub_labels[best_u])
                rec["conditional_support"] = float(p_uncond[best_u])
        else:
            p_uncond = (
                active_sub_res.probabilities[g_i, r_i]
                if (g_i is not None and r_i is not None)
                else None
            )
            if piece_is_hap and p_uncond is not None:
                h_lbl, h_sup, _ = aggregate_haploid_posterior(
                    p_uncond, sub_labels, baseline_ploidy=ploidy_int
                )
                rec["state"] = h_lbl
                rec["conditional_support"] = float(h_sup)

        prev_state_before_loh = rec["state"]
        raw_loh, loh_conf, loh_cond, cond_state, cond_support = (
            _apply_clonal_loh_conditioning(
                p_uncond,
                piece,
                sub_labels,
                loh_idx,
                kind=kind,
                piece_is_hap=piece_is_hap,
                enforce_clonal_loh=enforce_clonal_loh,
                min_loh_mass=min_loh_mass,
            )
        )
        if loh_conf:
            n_loh_conflicts += 1
        if loh_cond:
            n_loh_conditioned += 1
            rec["state"] = cond_state
            rec["conditional_support"] = cond_support

        if multi and sub_info is not None and g_i is not None:
            a_lbf, a_sup = _compute_allele_support_metrics(
                kind=kind,
                region_assessed=True,
                region_haploid=piece_is_hap,
                state_label=rec["state"],
                baseline_label=baseline_label,
                af_ll=sub_info["af_ll"],
                af_loio_min=sub_info["af_loio_min"],
                af_idx=sub_info["af_idx"],
                ix=sub_info["group_indices"][g_i],
                group_loio_idx=g_i,
                r_idx=sub_info["r_idx"],
            )
            rec["independent_phase_allele_log_bf"] = a_lbf
            rec["independent_phase_allele_support"] = a_sup
        elif (
            not multi
            and loh_cond
            and rec["state"] != prev_state_before_loh
            and g_i is not None
            and r_i is not None
        ):
            u_af_ll, u_af_loio, u_af_idx = get_unsplit_allele_channel(r_i)
            a_lbf, a_sup = _compute_allele_support_metrics(
                kind=kind,
                region_assessed=True,
                region_haploid=piece_is_hap,
                state_label=rec["state"],
                baseline_label=baseline_label,
                af_ll=u_af_ll,
                af_loio_min=u_af_loio,
                af_idx=u_af_idx,
                ix=group_indices_all[g_i],
                group_loio_idx=g_i,
                r_idx=0,
            )
            rec["independent_phase_allele_log_bf"] = a_lbf
            rec["independent_phase_allele_support"] = a_sup

        rec["call_source"] = row_source
        rec["clonal_background"] = piece.state
        rec["clonal_support"] = piece.support
        rec["clonal_caveat"] = piece.caveat
        rec["clonal_ancestral_supported"] = piece.ancestral_supported
        rec["clonal_bound_sensitive"] = bool(piece.bound_sensitive)
        rec["raw_loh_mass"] = raw_loh
        rec["loh_conflict"] = bool(loh_conf)
        rec["loh_conditioned"] = bool(loh_cond)
        rows.append(rec)
        if row_source == "subclonal":
            n_subclonal += 1
        else:
            n_clonal_existing += 1

    return (
        rows,
        n_subclonal,
        n_clonal_existing,
        n_unassessed,
        n_loh_conditioned,
        n_loh_conflicts,
    )


def _compose_unassessed_pieces(
    raw_row: pd.Series,
    rid: str,
    pieces: list[_ClonalPiece],
    *,
    is_ref_free_cp: bool,
    base_label_cp: str,
    kind: str,
    ploidy: float,
) -> tuple[list[dict], int, int]:
    """Fill one unassessed Stage-2 row from corroborated clonal HMM segments."""
    multi = len(pieces) > 1
    rows: list[dict] = []
    n_filled = 0
    n_unassessed = 0
    for p_idx, piece in enumerate(pieces, start=1):
        rec = raw_row.to_dict()
        rec["region_id"] = f"{rid}.{p_idx}" if multi else rid
        rec["start"] = int(piece.start)
        rec["end"] = int(piece.end)
        expr_caveat_blocked = (
            is_ref_free_cp
            and piece.state is not None
            and piece.state != base_label_cp
            and _has_expression_baseline_caveat(piece.caveat)
            and _is_expression_only_clonal_state(piece.state, kind, ploidy)
        )
        can_fill = (
            piece.state is not None
            and bool(piece.ancestral_supported)
            and not expr_caveat_blocked
        )
        rec["state"] = piece.state if can_fill else None
        rec["conditional_support"] = piece.support if can_fill else float("nan")
        rec["call_source"] = "clonal_hmm" if can_fill else "unassessed"
        rec["clonal_background"] = piece.state
        rec["clonal_support"] = piece.support
        rec["clonal_caveat"] = piece.caveat
        rec["clonal_ancestral_supported"] = piece.ancestral_supported
        rec["clonal_bound_sensitive"] = bool(piece.bound_sensitive)
        rec["raw_loh_mass"] = float("nan")
        rec["loh_conflict"] = False
        rec["loh_conditioned"] = False
        rows.append(rec)
        if can_fill:
            n_filled += 1
        else:
            n_unassessed += 1
    return rows, n_filled, n_unassessed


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


def _make_unsplit_allele_loader(
    active_sub_res,
    grouping,
    *,
    kind: str,
    eff_genes,
    baseline_label: str,
):
    """Build lazy per-region allele-channel loader for unsplit assessed regions."""
    unsplit_af_cache: dict[int, tuple] = {}
    group_indices_all = [
        np.flatnonzero(grouping.groups == g) for g in active_sub_res.groups
    ]

    def _get_unsplit_allele_channel(r_idx: int):
        if r_idx not in unsplit_af_cache:
            calls_obj = active_sub_res.original.calls
            if (
                kind == "dual"
                and calls_obj.prepared is not None
                and len(calls_obj.segments) > r_idx
            ):
                from .segment_evidence import compute_allele_channel

                spec = active_sub_res.original.model_spec(genes=eff_genes)
                af_labels, af_ll, af_loio_min = compute_allele_channel(
                    calls_obj,
                    [r_idx],
                    islands=spec.gene_islands,
                    ase_nodes=int(spec.options.nuisance.ase_nodes),
                    ase_outlier_probability=float(
                        spec.options.nuisance.ase_outlier_probability
                    ),
                    gene_island_pad_bp=int(spec.options.nuisance.gene_island_pad_bp),
                    threads=int(spec.options.threads),
                    loio_groups=group_indices_all,
                    loio_baseline=baseline_label,
                )
                unsplit_af_cache[r_idx] = (
                    af_ll,
                    af_loio_min,
                    {str(lbl): i for i, lbl in enumerate(af_labels)},
                )
            else:
                unsplit_af_cache[r_idx] = (None, None, {})
        return unsplit_af_cache[r_idx]

    return _get_unsplit_allele_channel, group_indices_all


def _build_compose_result(
    out_rows: list[dict],
    clonal_profile: ClonalProfileResult,
    cs_res,
    *,
    anchored_used: bool,
    enforce_clonal_loh: bool,
    min_loh_mass: float,
    counts_summary: dict[str, int],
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
            **counts_summary,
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
    from ..core.haploid import (
        aggregate_haploid_posterior,
        is_haploid_sex_region,
    )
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

    sub_labels = active_sub_res.state_labels
    loh_idx = np.array(
        [i for i, lbl in enumerate(sub_labels) if _is_loh_label(lbl)],
        dtype=np.int64,
    )
    group_to_idx = {int(g): i for i, g in enumerate(active_sub_res.groups)}
    n_regions = active_sub_res.probabilities.shape[1]
    rid_to_idx = {f"R{i + 1:03d}": i for i in range(n_regions)}
    get_unsplit_allele_channel, group_indices_all = _make_unsplit_allele_loader(
        active_sub_res,
        grouping,
        kind=kind,
        eff_genes=eff_genes,
        baseline_label=baseline_label,
    )

    out_rows = []
    n_filled = n_subclonal = n_clonal_existing = 0
    n_unassessed = n_loh_conditioned = n_loh_conflicts = 0
    is_ref_free_cp = (
        clonal_profile.metadata.get("reference_mode", "reference_free")
        == "reference_free"
    )
    base_label_cp = (
        ("1+1" if abs(clonal_profile.ploidy - 2.0) < 1e-6 else "2+1")
        if kind == "dual"
        else str(int(round(clonal_profile.ploidy)))
    )

    for idx_row, raw_row in raw_df.iterrows():
        rid = str(raw_row["region_id"])
        pieces = region_pieces[rid]
        ch = normalize_chromosome(str(raw_row["chromosome"]))

        if pd.notna(raw_row["state"]):
            src_row = sub_df.loc[idx_row] if anchored_used else raw_row
            rows, d_sub, d_clo, d_un, d_cond, d_conf = _compose_assessed_pieces(
                src_row,
                rid,
                ch,
                pieces,
                kind=kind,
                ploidy_int=ploidy_int,
                baseline_label=baseline_label,
                sex_karyotype=sex_karyotype,
                is_self_ref=is_self_ref,
                is_sub=region_is_subclonal.get(rid, False),
                g_i=group_to_idx.get(int(src_row["group"])),
                r_i=rid_to_idx.get(rid),
                sub_labels=sub_labels,
                loh_idx=loh_idx,
                subinterval_scores=subinterval_scores,
                active_sub_res=active_sub_res,
                enforce_clonal_loh=enforce_clonal_loh,
                min_loh_mass=min_loh_mass,
                get_unsplit_allele_channel=get_unsplit_allele_channel,
                group_indices_all=group_indices_all,
                aggregate_haploid_posterior=aggregate_haploid_posterior,
                is_haploid_sex_region=is_haploid_sex_region,
                genome=getattr(grouping.calls, "genome", None),
            )
            out_rows.extend(rows)
            n_subclonal += d_sub
            n_clonal_existing += d_clo
            n_unassessed += d_un
            n_loh_conditioned += d_cond
            n_loh_conflicts += d_conf
        else:
            rows, d_fill, d_un = _compose_unassessed_pieces(
                raw_row,
                rid,
                pieces,
                is_ref_free_cp=is_ref_free_cp,
                base_label_cp=base_label_cp,
                kind=kind,
                ploidy=clonal_profile.ploidy,
            )
            out_rows.extend(rows)
            n_filled += d_fill
            n_unassessed += d_un

    return _build_compose_result(
        out_rows,
        clonal_profile,
        cs_res,
        anchored_used=anchored_used,
        enforce_clonal_loh=enforce_clonal_loh,
        min_loh_mass=min_loh_mass,
        counts_summary=dict(
            n_rows_subclonal=int(n_subclonal),
            n_rows_clonal_existing=int(n_clonal_existing),
            n_rows_loh_conditioned=int(n_loh_conditioned),
            n_rows_loh_conflicts=int(n_loh_conflicts),
            n_rows_filled_by_clonal_hmm=int(n_filled),
            n_rows_unassessed=int(n_unassessed),
        ),
    )
