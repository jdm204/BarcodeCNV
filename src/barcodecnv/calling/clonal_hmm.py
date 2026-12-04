"""Reference-free and shrunk-reference clonal HMM with clonal+subclonal composition.

Infers large clonal (cohort-shared) copy-number segments directly from a
pure-tumour cohort by combining:

1. **Left-truncated Negative-Binomial detection emission (reference-free):**
   Fits a dataset-specific NB dispersion ``r`` linking per-gene detection rate
   ``p_g = P(X_gc > 0)`` to mean counts ``E[X_gc]`` across autosomal active
   genes (``p_g >= min_cell_fraction``), inverts ``p_g = 1 - (1 + lam/r)^(-r)``
   to obtain the burst-immune log capture rate ``u_g = log(r * ((1 - p_g)^(-1/r) - 1))``,
   and scores each copy-number fold ``f_s = CN_s / B_0`` via exact left-truncated
   Gaussian log-density.
2. **Empirical-Bayes shrunk external-reference fusion with regional offset check:**
   Fits a heavy-tailed ``Student-t(df=4)`` regression
   ``u_g ~ beta_0 + beta_1 * log(r_ext_g)`` with ``beta_1 in [0, 1]`` on
   autosomal active genes, with a residual-scale floor preventing synthetic or
   over-confident references from overriding balanced alleles. For every altered
   segment, compares the CNA hypothesis against a shared regional
   reference-offset null hypothesis using the exact truncated joint likelihood
   ``p(a_u | a_u >= u_min, Delta) * p(u_pred | a_u, Delta + delta_ref)`` and
   exposes ``obs_dosage_ref_free``, ``ref_free_state``,
   ``log_bf_cna_vs_ref_offset``, and ``ref_dependent_call``.
3. **Callable-homozygosity LOH emission + phased gene-unit Beta-Binomial allele
   emission (dual mode):**
   Uses pre-filter ``measured_alleles`` catalogue sites with pooled depth
   ``>= min_callable_site_depth`` mapped via an exact interval lookup (handling
   unsorted and nested gene spans) to distinguish callable homozygosity from
   missing SNP coverage. Genes with zero callable sites emit zero LOH evidence;
   when ``measured_alleles`` is unavailable, density-based LOH is disabled and
   unassayed regions are marked ``allelic_status = "unresolved"``.
4. **Per-barcode ancestral corroboration:**
   Scores every altered clonal segment independently per barcode across all
   states and computes the exact shared-versus-heterogeneous Bayes factor
   (``ancestral_log_bf``) together with informative/supporting/conflicting
   barcode counts so pooled dominant-clone artefacts are distinguished from
   ancestral events.

``compose_clone_states`` composes clonal calls onto an exact half-open
partition of clone-state intervals, retaining uncovered gaps as ``unassessed``,
deriving ``call_source`` from evidence of variation across clones, preserving
unconditioned LOH probability mass and conflicts, and keeping clonal-LOH
ladder conditioning opt-in (``enforce_clonal_loh=False``) with uncertainty
propagation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize, minimize_scalar
from scipy.special import betaln, expit, gammaln, log_ndtr, logsumexp, softmax

from ..calling.clonal_screen import _extract_bundle_and_kind
from ..calling.shared_boundaries import HG38_CENTROMERES
from ..io.loading import chromosome as normalize_chromosome
from ..io.stage_io import LoadableStage, write_snapshot

_CENTROMERES = {c: (s, e) for c, s, e in HG38_CENTROMERES}

# (label, copy_number, theta_major, is_loh, init_weight)
_STATES_2N = (
    ("1+0", 1.0, 0.96, True, 0.04),
    ("2+0", 2.0, 0.96, True, 0.04),
    ("1+1", 2.0, 0.50, False, 0.72),
    ("2+1", 3.0, 2.0 / 3.0, False, 0.12),
    ("2+2", 4.0, 0.50, False, 0.04),
    ("3+1", 4.0, 0.75, False, 0.04),
)
_STATES_3N = (
    ("1+0", 1.0, 0.96, True, 0.05),
    ("2+0", 2.0, 0.96, True, 0.10),
    ("3+0", 3.0, 0.96, True, 0.15),
    ("1+1", 2.0, 0.50, False, 0.10),
    ("2+1", 3.0, 2.0 / 3.0, False, 0.40),
    ("2+2", 4.0, 0.50, False, 0.08),
    ("3+1", 4.0, 0.75, False, 0.07),
    ("4+1", 5.0, 0.80, False, 0.05),
)
_STATES_COUNTS = (
    ("loss", 1.0, 0.50, False, 0.08),
    ("neutral", 2.0, 0.50, False, 0.84),
    ("gain", 3.0, 0.50, False, 0.08),
)


@dataclass(frozen=True)
class ClonalHMMOptions:
    """Configuration for reference-free / shrunk-reference clonal HMM inference."""

    min_cell_fraction: float = 0.10
    baseline_ploidy: float | None = None
    switch_penalty: float | None = None
    centromere_penalty_scale: float = 0.35
    allele_concentration: float = 25.0
    ase_outlier_probability: float = 0.05
    loh_snp_rate_ratio: float = 0.12
    min_snp_depth: int = 10
    min_callable_site_depth: int = 15
    max_callable_sites_per_gene: int = 4
    gene_flank_bp: int = 25_000
    nb_dispersion: float | None = None
    ref_expression_weight: float = 0.5
    ref_student_df: float = 4.0
    min_ref_residual_scale: float = 0.25
    regional_ref_offset_sd: float = 0.5
    regional_ref_offset_prior: float = 0.05

    def __post_init__(self):
        if not 0.0 < self.min_cell_fraction < 1.0:
            raise ValueError("min_cell_fraction must lie in (0, 1)")
        if self.baseline_ploidy is not None and self.baseline_ploidy not in (2.0, 3.0):
            raise ValueError("baseline_ploidy must be 2.0, 3.0, or None")
        if self.switch_penalty is not None and self.switch_penalty <= 0:
            raise ValueError("switch_penalty must be positive or None")
        if not 0.0 < self.centromere_penalty_scale <= 1.0:
            raise ValueError("centromere_penalty_scale must lie in (0, 1]")
        if self.allele_concentration <= 0:
            raise ValueError("allele_concentration must be positive")
        if not 0.0 <= self.ase_outlier_probability < 1.0:
            raise ValueError("ase_outlier_probability must lie in [0, 1)")
        if not 0.0 < self.loh_snp_rate_ratio < 1.0:
            raise ValueError("loh_snp_rate_ratio must lie in (0, 1)")
        if self.min_snp_depth < 1:
            raise ValueError("min_snp_depth must be >= 1")
        if self.min_callable_site_depth < 1:
            raise ValueError("min_callable_site_depth must be >= 1")
        if self.max_callable_sites_per_gene < 1:
            raise ValueError("max_callable_sites_per_gene must be >= 1")
        if self.gene_flank_bp < 0:
            raise ValueError("gene_flank_bp must be >= 0")
        if self.nb_dispersion is not None and self.nb_dispersion <= 0:
            raise ValueError("nb_dispersion must be positive or None")
        if not 0.0 < self.ref_expression_weight <= 1.0:
            raise ValueError("ref_expression_weight must lie in (0, 1]")
        if self.ref_student_df <= 1.0:
            raise ValueError("ref_student_df must be > 1")
        if self.min_ref_residual_scale <= 0.0:
            raise ValueError("min_ref_residual_scale must be positive")
        if self.regional_ref_offset_sd <= 0.0:
            raise ValueError("regional_ref_offset_sd must be positive")
        if not 0.0 < self.regional_ref_offset_prior < 1.0:
            raise ValueError("regional_ref_offset_prior must lie in (0, 1)")


@dataclass(frozen=True)
class ClonalProfileResult:
    """Clonal HMM segmentation and baseline-ploidy evidence."""

    segments: pd.DataFrame
    ploidy: float
    ploidy_log_evidence: dict[float, float]
    kind: str
    metadata: dict

    def table(self) -> pd.DataFrame:
        return self.segments.copy(deep=True)

    def events(self, *, include_sex: bool = False) -> pd.DataFrame:
        df = self.segments
        if df.empty:
            return df.copy(deep=True)
        mask = ~df["is_baseline"]
        if not include_sex:
            mask &= ~df["chromosome"].isin(["chrX", "X"])
        return df[mask].reset_index(drop=True).copy(deep=True)

    def plot(self):
        """Plot genome-wide clonal HMM segments (dosage and dual het-site track)."""
        import matplotlib.pyplot as plt

        df = self.segments
        if df.empty:
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.text(
                0.5,
                0.5,
                "No active genes available for clonal HMM",
                ha="center",
                va="center",
            )
            ax.axis("off")
            return fig

        dual = self.kind == "dual"
        nrows = 2 if dual else 1
        fig, axes = plt.subplots(
            nrows,
            1,
            figsize=(14, 3.6 * nrows),
            sharex=True,
            layout="constrained",
        )
        axes = np.atleast_1d(axes)

        chroms = list(dict.fromkeys(df["chromosome"]))
        offsets = {}
        centers = []
        cursor = 0.0
        for ch in chroms:
            sub = df[df["chromosome"] == ch]
            span = float(sub["end"].max())
            offsets[ch] = cursor
            centers.append((ch, cursor + 0.5 * span))
            cursor += span + 1.5e7

        colors = {
            "1+0": "#2166ac",
            "loss": "#2166ac",
            "2+0": "#762a83",
            "3+0": "#9970ab",
            "1+1": "#4d4d4d",
            "neutral": "#4d4d4d",
            "2+1": "#d6604d",
            "2+2": "#f4a582",
            "3+1": "#b2182b",
            "gain": "#b2182b",
            "4+1": "#67001f",
        }
        ax0 = axes[0]
        ax0.axhline(1.0, color="#666666", lw=0.8, ls="--")
        for row in df.itertuples():
            x0 = offsets[row.chromosome] + float(row.start)
            x1 = offsets[row.chromosome] + float(row.end)
            col = "#999999" if row.is_baseline else colors.get(row.state, "#333333")
            ax0.hlines(row.obs_dosage, x0, x1, colors=col, lw=3.2)
            ax0.hlines(row.expected_fold, x0, x1, colors=col, lw=1.0, linestyles=":")
        for ch in chroms[1:]:
            ax0.axvline(offsets[ch] - 7.5e6, color="#e0e0e0", lw=0.7)
        ref_mode = self.metadata.get("reference_mode", "reference_free")
        ax0.set_ylabel("Clonal dosage ratio\n(NB-detection / shrunk ref)")
        ax0.set_title(
            f"Clonal HMM ({self.kind}, {ref_mode}, baseline={self.ploidy:.0f}N)"
        )

        if dual:
            ax1 = axes[1]
            use_callable = (
                "callable_het_rate" in df.columns
                and df["callable_het_rate"].notna().any()
            )
            for row in df.itertuples():
                x0 = offsets[row.chromosome] + float(row.start)
                x1 = offsets[row.chromosome] + float(row.end)
                val = (
                    getattr(row, "callable_het_rate", float("nan"))
                    if use_callable
                    else row.het_gene_fraction
                )
                if np.isfinite(val):
                    col = (
                        "#999999"
                        if row.is_baseline
                        else colors.get(row.state, "#333333")
                    )
                    ax1.hlines(val, x0, x1, colors=col, lw=3.2)
            for ch in chroms[1:]:
                ax1.axvline(offsets[ch] - 7.5e6, color="#e0e0e0", lw=0.7)
            ax1.set_ylabel(
                "Callable-site het rate"
                if use_callable
                else "Het-SNP active-gene fraction"
            )
            ax1.set_ylim(-0.02, 1.02)

        axes[-1].set_xticks(
            [c[1] for c in centers],
            [c[0].replace("chr", "") for c in centers],
            fontsize=8,
        )
        axes[-1].set_xlabel("Chromosome")
        return fig


@dataclass(frozen=True)
class ComposedCloneStatesResult(LoadableStage):
    """Composed clone × region states combining clonal HMM and subclonal calls."""

    composed: pd.DataFrame
    clonal_profile: ClonalProfileResult
    clone_states: object
    metadata: dict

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
        base_label = (
            ("1+1" if abs(self.ploidy - 2.0) < 1e-6 else "2+1")
            if self.kind == "dual"
            else str(int(round(self.ploidy)))
        )
        mask = df["state"].notna() & (df["state"] != base_label)
        if not include_sex:
            mask &= ~df["chromosome"].isin(["chrX", "X"])
        return df[mask].reset_index(drop=True).copy(deep=True)

    def save(self, out) -> Path:
        """Persist versioned snapshot and TSV reports without refitting on load."""
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        self.clone_states.save(out / "clone_states")
        self.table().to_csv(out / "composed_clone_states.tsv", sep="\t", index=False)
        self.clonal_profile.table().to_csv(
            out / "clonal_profile.tsv", sep="\t", index=False
        )
        write_snapshot(self, out, "composed_clone_states")
        return out

    def plot(self):
        """Plot composed clone × genome state tracks (clonal + subclonal)."""
        import matplotlib.pyplot as plt

        df = self.composed
        if df.empty:
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.text(0.5, 0.5, "No clone state calls to plot", ha="center", va="center")
            ax.axis("off")
            return fig

        groups = sorted(df["group"].unique().tolist())
        chroms = list(dict.fromkeys(df["chromosome"]))
        offsets = {}
        centers = []
        cursor = 0.0
        for ch in chroms:
            sub = df[df["chromosome"] == ch]
            span = float(sub["end"].max())
            offsets[ch] = cursor
            centers.append((ch, cursor + 0.5 * span))
            cursor += span + 1.5e7

        colors = {
            "0+0": "#053061",
            "0": "#053061",
            "1+0": "#2166ac",
            "1": "#2166ac",
            "loss": "#2166ac",
            "2+0": "#762a83",
            "3+0": "#9970ab",
            "1+1": "#d9d9d9",
            "2": "#d9d9d9",
            "neutral": "#d9d9d9",
            "2+1": "#ef8a62",
            "3": "#ef8a62",
            "gain": "#ef8a62",
            "2+2": "#f4a582",
            "3+1": "#b2182b",
            "4": "#b2182b",
            "4+1": "#67001f",
            "3+2": "#d6604d",
        }
        fig, ax = plt.subplots(
            figsize=(14, max(2.8, 0.65 * len(groups) + 1.4)),
            layout="constrained",
        )
        for y_idx, g in enumerate(groups):
            sub = df[df["group"] == g]
            for row in sub.itertuples():
                x0 = offsets[row.chromosome] + float(row.start)
                x1 = offsets[row.chromosome] + float(row.end)
                col = (
                    colors.get(str(row.state), "#f0f0f0")
                    if pd.notna(row.state)
                    else "#ffffff"
                )
                diverges = (
                    row.call_source == "subclonal"
                    and pd.notna(row.state)
                    and (
                        pd.isna(row.clonal_background)
                        or str(row.state) != str(row.clonal_background)
                    )
                )
                edge = "#222222" if diverges else "none"
                lw = 0.7 if diverges else 0.0
                ax.barh(
                    y_idx,
                    max(x1 - x0, 1.0),
                    left=x0,
                    height=0.78,
                    color=col,
                    edgecolor=edge,
                    linewidth=lw,
                )
        for ch in chroms[1:]:
            ax.axvline(offsets[ch] - 7.5e6, color="#bbbbbb", lw=0.6)
        ax.set_yticks(range(len(groups)), [f"Clone {g}" for g in groups])
        ax.set_xticks(
            [c[1] for c in centers],
            [c[0].replace("chr", "") for c in centers],
            fontsize=8,
        )
        ax.set_xlabel("Chromosome")
        ref_mode = self.clonal_profile.metadata.get("reference_mode", "reference_free")
        ax.set_title(
            f"Composed clonal + subclonal clone states ({self.kind}, {ref_mode}, {self.ploidy:.0f}N)"
        )
        return fig


def _extract_prepared(source):
    from ..calling.shared_boundary_result import SharedBoundaryResult
    from ..io.evidence import PreparedEvidence
    from ..io.stages import CloneGroupingResult

    if isinstance(source, CloneGroupingResult):
        return source.calls.prepared
    if isinstance(source, SharedBoundaryResult):
        return source.prepared
    if isinstance(source, PreparedEvidence):
        return source
    raise TypeError(
        "infer_clonal_profile requires PreparedEvidence, SharedBoundaryResult, "
        "or CloneGroupingResult"
    )


def _resolve_external_reference_map(source, reference) -> dict[str, float] | None:
    """Resolve an external (non-self) reference profile map, or None for ref-free."""
    from ..calling.shared_boundary_result import SharedBoundaryResult
    from ..grouping.segment_evidence import _is_self_referenced_prepared
    from ..io.bundle import CellBundle
    from ..io.evidence import PreparedEvidence, project_reference_fractions
    from ..io.stages import CloneGroupingResult
    from ..prep.reference import FittedReference

    if isinstance(reference, str) and reference.lower() in ("none", "off", "free"):
        return None

    prep = _extract_prepared(source)
    counts = prep.counts if hasattr(prep, "counts") else prep

    def _project(raw: Mapping[str, float]) -> dict[str, float] | None:
        projected = project_reference_fractions(
            raw, counts.bundle.gene_ids, counts.provenance
        )
        return projected or None

    if reference is not None:
        if isinstance(reference, Mapping):
            raw = {str(k): float(v) for k, v in reference.items()}
            return _project(raw) if raw else None
        if isinstance(reference, FittedReference):
            raw = {str(k): float(v) for k, v in reference.profile.items()}
            return _project(raw) if raw else None
        if isinstance(reference, CellBundle):
            raw = {
                str(g): float(v)
                for g, v in zip(reference.gene_ids, reference.reference_fractions)
            }
            return _project(raw) if raw else None
        if isinstance(
            reference, (PreparedEvidence, SharedBoundaryResult, CloneGroupingResult)
        ):
            from ..io.loading import canonical_gene

            ref_prep = _extract_prepared(reference)
            if _is_self_referenced_prepared(ref_prep):
                raise ValueError(
                    "reference must be an external reference, not a cohort self-reference"
                )
            ref_counts = ref_prep.counts if hasattr(ref_prep, "counts") else ref_prep
            ref_prov = getattr(ref_counts, "provenance", None) or {}
            # Prefer the original uncollapsed per-gene external profile when preserved
            # so any target paralog grouping receives exact per-gene fractions.
            ref_meta = ref_prov.get("reference")
            if isinstance(ref_meta, dict) and isinstance(
                ref_meta.get("profile"), Mapping
            ):
                raw = {
                    str(k): float(v)
                    for k, v in ref_meta["profile"].items()
                    if float(v) > 0
                }
                if raw:
                    return _project(raw)
            ref_fit = getattr(ref_counts, "reference_fit", None)
            if ref_fit is not None and isinstance(
                getattr(ref_fit, "profile", None), Mapping
            ):
                raw = {
                    str(k): float(v) for k, v in ref_fit.profile.items() if float(v) > 0
                }
                if raw:
                    return _project(raw)

            # Otherwise project from the reference bundle's fractions, rejecting any
            # pre-collapsed reference cluster that would need to be split for the target.
            ref_clusters = (ref_prov.get("paralogs") or {}).get("clusters") or {}
            if ref_clusters:
                target_clusters = (getattr(counts, "provenance", None) or {}).get(
                    "paralogs", {}
                ).get("clusters", {}) or {}
                target_sets = [
                    (
                        tg,
                        {canonical_gene(m) for m in target_clusters.get(tg, (tg,))},
                    )
                    for tg in counts.bundle.gene_ids
                ]
                for ref_rep, ref_members in ref_clusters.items():
                    if len(ref_members) < 2:
                        continue
                    ref_set = {canonical_gene(m) for m in ref_members}
                    hits = [(tg, t_set) for tg, t_set in target_sets if t_set & ref_set]
                    if hits and (len(hits) != 1 or not ref_set.issubset(hits[0][1])):
                        raise ValueError(
                            f"External prepared reference collapses paralog cluster "
                            f"{ref_rep!r} ({len(ref_members)} genes) incompatibly with "
                            f"the target and has no uncollapsed per-gene profile; pass "
                            f"the original reference profile or a compatibly grouped "
                            f"reference."
                        )
            b = ref_prep.bundle
            raw = {
                str(g): float(v)
                for g, v in zip(b.gene_ids, b.reference_fractions)
                if float(v) > 0
            }
            return _project(raw) if raw else None
        raise TypeError(
            "reference must be None, 'none', a Mapping[str, float], FittedReference, "
            "CellBundle, or PreparedEvidence/stage result"
        )

    # Auto-detect from source: prefer active external reference, otherwise recover
    # any original external reference preserved prior to self-reference fallback.
    if not _is_self_referenced_prepared(prep):
        b = prep.bundle
        if float(b.reference_fractions.sum()) > 0:
            raw = {
                str(g): float(v)
                for g, v in zip(b.gene_ids, b.reference_fractions)
                if float(v) > 0
            }
            return _project(raw) if raw else None

    orig_ref = (getattr(counts, "provenance", None) or {}).get(
        "original_external_reference"
    )
    if isinstance(orig_ref, dict) and isinstance(orig_ref.get("profile"), Mapping):
        raw = {str(k): float(v) for k, v in orig_ref["profile"].items() if float(v) > 0}
        if raw:
            return _project(raw)
    return None


def _map_positions_to_genes(
    s_pos: np.ndarray,
    g_starts: np.ndarray,
    g_ends: np.ndarray,
    flank_bp: int,
) -> np.ndarray:
    """Map genomic positions to the exact nearest gene interval within ``flank_bp``.

    Handles unsorted, overlapping, and nested gene intervals exactly via sorted
    interval lookup with prefix-maximum end bounds.

    Deterministic tie-breaking rule (in priority order):
    1. Minimum distance ``max(0, start - pos, pos - end)`` (containment ``0`` wins).
    2. Shortest gene span ``end - start``.
    3. Smallest gene ``start``.
    4. Smallest original index in ``g_starts``.
    """
    n_s = len(s_pos)
    n_g = len(g_starts)
    assigned = np.full(n_s, -1, dtype=np.int64)
    if n_s == 0 or n_g == 0:
        return assigned

    lo = np.minimum(g_starts, g_ends).astype(np.int64, copy=False)
    hi = np.maximum(g_starts, g_ends).astype(np.int64, copy=False)
    spans = hi - lo
    orig = np.arange(n_g, dtype=np.int64)
    order = np.lexsort((orig, spans, lo))

    s_lo = lo[order]
    s_hi = hi[order]
    s_len = spans[order]
    s_orig = orig[order]
    pref_max_end = np.maximum.accumulate(s_hi)

    r_idx = np.searchsorted(s_lo, s_pos, side="right")
    flank = int(flank_bp)

    for j in range(n_s):
        p = int(s_pos[j])
        rk = int(r_idx[j])
        best_orig = -1
        best_d = flank + 1
        best_len = 0
        best_s = 0

        if rk < n_g:
            d_r = int(s_lo[rk]) - p
            if d_r <= flank:
                best_orig = int(s_orig[rk])
                best_d = d_r
                best_len = int(s_len[rk])
                best_s = int(s_lo[rk])

        k = rk - 1
        while k >= 0:
            limit_d = best_d if best_orig != -1 else flank
            if int(pref_max_end[k]) < p - limit_d:
                break
            hi_k = int(s_hi[k])
            d = 0 if p <= hi_k else p - hi_k
            if d <= limit_d:
                len_k = int(s_len[k])
                lo_k = int(s_lo[k])
                orig_k = int(s_orig[k])
                if best_orig == -1 or (d, len_k, lo_k, orig_k) < (
                    best_d,
                    best_len,
                    best_s,
                    best_orig,
                ):
                    best_orig = orig_k
                    best_d = d
                    best_len = len_k
                    best_s = lo_k
            k -= 1

        assigned[j] = best_orig
    return assigned


def _fit_nb_dispersion(mean_x: np.ndarray, frac_cells: np.ndarray) -> float:
    """Fit global NB dispersion r from p_g = 1 - (1 + mean_x / r)^(-r)."""
    if len(mean_x) < 10:
        return 2.0

    def loss(log_r: float) -> float:
        r = float(np.exp(log_r))
        pred = 1.0 - (1.0 + mean_x / r) ** (-r)
        return float(np.median((frac_cells - pred) ** 2))

    opt = minimize_scalar(loss, bounds=(-3.0, 4.0), method="bounded")
    return float(np.exp(opt.x))


_LTN_T_BOUNDS: tuple[float, float] = (-2.0, 2.0)
_LTN_SIG_BOUNDS: tuple[float, float] = (0.2, 4.0)
_LTN_BOUND_TOL: float = 1e-3
_LTN_RELAX_T: float = 0.25
_LTN_RELAX_SIG_FACTOR: float = 1.25


def _fit_left_truncated_normal_detailed(
    u: np.ndarray,
    u_min: float,
    *,
    t_bounds: tuple[float, float] = _LTN_T_BOUNDS,
    sig_bounds: tuple[float, float] = _LTN_SIG_BOUNDS,
) -> tuple[float, float, float, tuple[str, ...]]:
    """Bounded MLE of (mu, sigma) for X ~ N(mu, sigma^2) left-truncated at u_min.

    Parameterises in ``(t, log_sig)`` with ``t = (u_min - mu) / sig`` bounded to
    ``t_bounds`` (default ``[-2.0, 2.0]``) and ``sig`` bounded to ``sig_bounds``
    (default ``[0.2, 4.0]``). Returns ``(mu, sigma, t, active_bounds)``, where
    ``active_bounds`` lists every box constraint reached at the optimum.
    """
    if len(u) < 2:
        return float(u_min), 1.0, 0.0, ()

    t_lo, t_hi = float(t_bounds[0]), float(t_bounds[1])
    s_lo, s_hi = float(sig_bounds[0]), float(sig_bounds[1])
    ls_lo, ls_hi = float(np.log(s_lo)), float(np.log(s_hi))

    def nll(theta: np.ndarray) -> float:
        t = float(theta[0])
        log_sig = float(theta[1])
        sig = float(np.exp(log_sig))
        mu = u_min - t * sig
        log_pdf = -0.5 * np.log(2.0 * np.pi) - log_sig - 0.5 * ((u - mu) / sig) ** 2
        log_surv = float(log_ndtr(-t))
        return -float(np.sum(log_pdf - log_surv))

    s_init = float(np.clip(np.std(u), max(0.4, s_lo), min(3.0, s_hi)))
    t_init = float(
        np.clip(
            (u_min - (float(np.median(u)) - 0.3)) / s_init,
            max(t_lo + 0.1, -1.5),
            min(t_hi - 0.1, 1.5),
        )
    )
    res = minimize(
        nll,
        np.array([t_init, np.log(s_init)], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(t_lo, t_hi), (ls_lo, ls_hi)],
    )
    t = float(res.x[0])
    log_sig = float(res.x[1])
    sig = float(np.exp(log_sig))
    mu = float(u_min - t * sig)

    active: list[str] = []
    if t <= t_lo + _LTN_BOUND_TOL:
        active.append("t_lower")
    if t >= t_hi - _LTN_BOUND_TOL:
        active.append("t_upper")
    if log_sig <= ls_lo + _LTN_BOUND_TOL:
        active.append("sigma_lower")
    if log_sig >= ls_hi - _LTN_BOUND_TOL:
        active.append("sigma_upper")
    return mu, sig, t, tuple(active)


def _fit_left_truncated_normal(u: np.ndarray, u_min: float) -> tuple[float, float]:
    """Bounded MLE of (mu, sigma) for X ~ N(mu, sigma^2) left-truncated at u_min."""
    mu, sig, _, _ = _fit_left_truncated_normal_detailed(u, u_min)
    return mu, sig


def _trunc_norm_ll(
    u: np.ndarray, mu: float, sig: float, u_min: float, log_fold: float
) -> np.ndarray:
    m = mu + log_fold
    log_pdf = -0.5 * np.log(2.0 * np.pi) - np.log(sig) - 0.5 * ((u - m) / sig) ** 2
    log_surv = float(log_ndtr((m - u_min) / sig))
    return log_pdf - log_surv


def _fit_shrunk_ref_student_t(
    x_ref: np.ndarray, y_u: np.ndarray, *, df: float = 4.0
) -> tuple[float, float, float]:
    """Fit robust Student-t(df) regression y_u ~ beta0 + beta1 * x_ref, beta1 in [0, 1]."""

    def nll(theta: np.ndarray) -> float:
        b0 = float(theta[0])
        b1 = float(theta[1])
        ls = float(np.clip(theta[2], -3.0, 3.0))
        s = float(np.exp(ls))
        z = (y_u - (b0 + b1 * x_ref)) / s
        return float(np.sum(ls + 0.5 * (df + 1.0) * np.log1p((z * z) / df)))

    init = np.array(
        [float(np.median(y_u)), 0.5, np.log(max(float(np.std(y_u)) * 0.5, 0.3))]
    )
    res = minimize(
        nll,
        init,
        method="L-BFGS-B",
        bounds=[(None, None), (0.0, 1.0), (-3.0, 3.0)],
    )
    return float(res.x[0]), float(res.x[1]), float(np.exp(res.x[2]))


def _student_t_ll(res: np.ndarray, scale: float, *, df: float = 4.0) -> np.ndarray:
    c = (
        gammaln(0.5 * (df + 1.0))
        - gammaln(0.5 * df)
        - 0.5 * np.log(df * np.pi)
        - np.log(scale)
    )
    return c - 0.5 * (df + 1.0) * np.log1p((res / scale) ** 2 / df)


def _fit_callable_site_het_rate(c_eff: np.ndarray, has_het: np.ndarray) -> float:
    """Exact 1D MLE of per-site heterozygosity q under P(y=1|c) = 1 - (1 - q)^c."""
    if len(c_eff) < 5 or has_het.sum() == 0:
        return 0.25
    if has_het.sum() == len(has_het):
        return 0.85

    def nll(q: float) -> float:
        log1mq = np.log1p(-q)
        p_hom = np.exp(c_eff * log1mq)
        p_het = np.maximum(1.0 - p_hom, 1e-12)
        return -float(
            np.sum(has_het * np.log(p_het) + (1.0 - has_het) * c_eff * log1mq)
        )

    opt = minimize_scalar(nll, bounds=(0.02, 0.90), method="bounded")
    return float(np.clip(opt.x, 0.02, 0.90))


def _callable_loh_loglik(
    c_eff: np.ndarray, has_het: np.ndarray, q_site: float
) -> np.ndarray:
    """Per-gene log-likelihood of observing >=1 callable het site given c_eff sites.

    Genes with ``c_eff == 0`` (unassayed) receive strictly ``0.0`` log-likelihood.
    """
    out = np.zeros(len(c_eff), dtype=np.float64)
    pos = c_eff > 0
    if not np.any(pos):
        return out
    c = c_eff[pos]
    y = has_het[pos]
    log1mq = float(np.log1p(-np.clip(q_site, 1e-6, 1.0 - 1e-6)))
    p_hom = np.exp(c * log1mq)
    p_het = np.maximum(1.0 - p_hom, 1e-12)
    out[pos] = y * np.log(p_het) + (1.0 - y) * c * log1mq
    return out


def _bb_logpmf(k: np.ndarray, n: np.ndarray, p: float, conc: float) -> np.ndarray:
    a = p * conc
    b = (1.0 - p) * conc
    c_bin = -np.log(n + 1.0) - betaln(n - k + 1.0, k + 1.0)
    return c_bin + betaln(k + a, n - k + b) - betaln(a, b)


def _bb_ase_logpmf(k: np.ndarray, n: np.ndarray) -> np.ndarray:
    c_bin = -np.log(n + 1.0) - betaln(n - k + 1.0, k + 1.0)
    return c_bin + betaln(k + 0.5, n - k + 0.5) - betaln(0.5, 0.5)


def _segment_caveat(chrom: str, start: int, end: int) -> str:
    if chrom in ("chrX", "X"):
        return "sex-chromosome ploidy depends on donor sex and X-inactivation"
    if chrom == "chr19" and end >= 40_000_000 and start <= 59_000_000:
        return "overlaps chr19q KRAB-ZNF cluster (expression baseline can shift without CNA)"
    return ""


def _build_gene_phase_transitions(
    pos_c: np.ndarray,
    cm_c: np.ndarray,
    has_r_c: np.ndarray,
    snp_idx_c: np.ndarray | None,
    *,
    chrom: str,
    physical_transitions: np.ndarray | None = None,
) -> np.ndarray:
    """Build per-step 2x2 log phase transition matrices along an active-gene track.

    When ``physical_transitions`` (shape ``(L - 1, 2, 2)`` in log space) is
    supplied on the prepared loci chain, composes exact 2x2 Chapman-Kolmogorov
    products between consecutive retained allele-bearing genes so molecule-backed
    same-phase and opposite-phase links govern both HMM discovery and regional
    reference-offset scoring. Falls back to genetic-distance recombination when
    physical transitions are unavailable, and resets to 50/50 across centromeres.
    """
    t_len = len(pos_c)
    ph_log_tr = np.empty((max(0, t_len - 1), 2, 2), dtype=np.float64)
    if t_len <= 1:
        return ph_log_tr

    cent = _CENTROMERES.get(chrom)
    cmid = 0.5 * (cent[0] + cent[1]) if cent else -1.0
    log_half = float(np.log(0.5))
    ident = np.array([[0.0, -np.inf], [-np.inf, 0.0]], dtype=np.float64)
    unif = np.full((2, 2), log_half, dtype=np.float64)

    use_phys = physical_transitions is not None and snp_idx_c is not None
    phys_prob = np.exp(physical_transitions) if use_phys else None

    last_cm = float(cm_c[0]) if has_r_c[0] else None
    last_snp = (
        int(snp_idx_c[0])
        if (use_phys and has_r_c[0] and int(snp_idx_c[0]) >= 0)
        else None
    )

    for t in range(1, t_len):
        cross_cent = (cmid > 0) and (pos_c[t - 1] < cmid <= pos_c[t])
        if cross_cent:
            ph_log_tr[t - 1] = unif
        elif not has_r_c[t]:
            ph_log_tr[t - 1] = ident
        elif use_phys and last_snp is not None and int(snp_idx_c[t]) >= 0:
            cur_snp = int(snp_idx_c[t])
            if cur_snp == last_snp:
                ph_log_tr[t - 1] = ident
            else:
                lo, hi = (
                    (last_snp, cur_snp) if last_snp < cur_snp else (cur_snp, last_snp)
                )
                mat = np.eye(2, dtype=np.float64)
                for j in range(lo, hi):
                    mat = mat @ phys_prob[j]
                if last_snp > cur_snp:
                    mat = mat.T
                row_sums = mat.sum(axis=1, keepdims=True)
                mat = np.where(row_sums > 0.0, mat / np.maximum(row_sums, 1e-300), 0.5)
                with np.errstate(divide="ignore"):
                    ph_log_tr[t - 1] = np.log(mat)
        elif last_cm is not None:
            dcm = max(0.0, float(cm_c[t]) - last_cm)
            p_ph = float(
                np.clip(0.5 * (1.0 - np.exp(-0.04 * dcm)) + 0.005, 0.005, 0.45)
            )
            ls = float(np.log1p(-p_ph))
            lf = float(np.log(p_ph))
            ph_log_tr[t - 1, 0, 0] = ls
            ph_log_tr[t - 1, 1, 1] = ls
            ph_log_tr[t - 1, 0, 1] = lf
            ph_log_tr[t - 1, 1, 0] = lf
        else:
            ph_log_tr[t - 1] = unif

        if has_r_c[t]:
            last_cm = float(cm_c[t])
            if use_phys and int(snp_idx_c[t]) >= 0:
                last_snp = int(snp_idx_c[t])

    return ph_log_tr


def _phase_integrated_seg_ll(
    em_seg: np.ndarray,
    pos_seg: np.ndarray,
    cm_seg: np.ndarray,
    has_r_seg: np.ndarray,
    *,
    chrom: str,
    snp_idx_seg: np.ndarray | None = None,
    physical_transitions: np.ndarray | None = None,
) -> float:
    """Exact phase-integrated log-likelihood for one constant state on a segment."""
    t_len = len(em_seg)
    if t_len == 0:
        return 0.0
    ph_log_tr = _build_gene_phase_transitions(
        pos_seg,
        cm_seg,
        has_r_seg,
        snp_idx_seg,
        chrom=chrom,
        physical_transitions=physical_transitions,
    )
    v0 = float(em_seg[0, 0] - np.log(2.0))
    v1 = float(em_seg[0, 1] - np.log(2.0))
    for t in range(1, t_len):
        tr = ph_log_tr[t - 1]
        nv0 = float(np.logaddexp(v0 + tr[0, 0], v1 + tr[1, 0])) + float(em_seg[t, 0])
        nv1 = float(np.logaddexp(v0 + tr[0, 1], v1 + tr[1, 1])) + float(em_seg[t, 1])
        v0, v1 = nv0, nv1
    return float(np.logaddexp(v0, v1))


def _forward_backward_viterbi(
    em_c: np.ndarray,
    pos_c: np.ndarray,
    cm_c: np.ndarray,
    has_r_c: np.ndarray,
    log_init: np.ndarray,
    *,
    chrom: str,
    switch_penalty: float,
    centromere_penalty_scale: float,
    snp_idx_c: np.ndarray | None = None,
    physical_transitions: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Run exact Forward-Backward and Viterbi over 2*K (state, phase) HMM states."""
    t_len, k_states, _ = em_c.shape
    m_states = 2 * k_states
    cent = _CENTROMERES.get(chrom)
    cmid = 0.5 * (cent[0] + cent[1]) if cent else -1.0
    ph_log_tr = _build_gene_phase_transitions(
        pos_c,
        cm_c,
        has_r_c,
        snp_idx_c,
        chrom=chrom,
        physical_transitions=physical_transitions,
    )

    trs = np.empty((max(0, t_len - 1), m_states, m_states), dtype=np.float64)
    for t in range(1, t_len):
        cross_cent = (cmid > 0) and (pos_c[t - 1] < cmid <= pos_c[t])
        sw = (
            -centromere_penalty_scale * switch_penalty
            if cross_cent
            else -switch_penalty
        )
        l_diff = sw - float(np.log(max(1, 2 * (k_states - 1))))
        tr = np.full((m_states, m_states), l_diff, dtype=np.float64)
        pt = ph_log_tr[t - 1]
        p00 = float(pt[0, 0]) if np.isfinite(pt[0, 0]) else -1e9
        p01 = float(pt[0, 1]) if np.isfinite(pt[0, 1]) else -1e9
        p10 = float(pt[1, 0]) if np.isfinite(pt[1, 0]) else -1e9
        p11 = float(pt[1, 1]) if np.isfinite(pt[1, 1]) else -1e9
        for k in range(k_states):
            i0, i1 = 2 * k, 2 * k + 1
            tr[i0, i0] = p00
            tr[i0, i1] = p01
            tr[i1, i0] = p10
            tr[i1, i1] = p11
        trs[t - 1] = tr

    em_flat = em_c.reshape(t_len, m_states)
    init_flat = np.repeat(log_init - np.log(2.0), 2)

    alpha = np.empty((t_len, m_states), dtype=np.float64)
    alpha[0] = init_flat + em_flat[0]
    vit = alpha[0].copy()
    bp = np.zeros((t_len, m_states), dtype=np.int32)

    for t in range(1, t_len):
        tr = trs[t - 1]
        alpha[t] = logsumexp(alpha[t - 1][:, None] + tr, axis=0) + em_flat[t]
        cand = vit[:, None] + tr
        bp[t] = np.argmax(cand, axis=0)
        vit = cand[bp[t], np.arange(m_states)] + em_flat[t]

    log_ev = float(logsumexp(alpha[-1]))

    beta = np.zeros((t_len, m_states), dtype=np.float64)
    for t in range(t_len - 2, -1, -1):
        beta[t] = logsumexp(trs[t] + (em_flat[t + 1] + beta[t + 1])[None, :], axis=1)

    log_post = alpha + beta - log_ev
    post_flat = np.exp(log_post)
    post_state = post_flat.reshape(t_len, k_states, 2).sum(axis=2)

    path = np.empty(t_len, dtype=np.int32)
    path[-1] = int(np.argmax(vit))
    for t in range(t_len - 2, -1, -1):
        path[t] = bp[t + 1, path[t + 1]]
    return log_ev, path // 2, path % 2, post_state


def _ancestral_bayes_factor(
    ll_entity: np.ndarray, k_state: int, log_init: np.ndarray
) -> tuple[float, int, int, int]:
    """Compare universal shared state ``k_state`` vs shared background with exceptions.

    Under ``H_shared``, all ``E`` barcodes share ``k_state``. Under
    ``H_exception``, a shared background ``k_state`` has an unknown fraction
    ``f ~ Beta(1, 1)`` of exception barcodes drawing an alternative state
    ``j != k_state`` (weighted by normalized ``log_init[j]``), conditioned on
    at least one exception. This avoids charging ``log_init[k_state]`` ``E``
    times against the agreeing barcodes in large cohorts.

    Parameters
    ----------
    ll_entity : ndarray of shape (E, K)
        Per-entity segment log-likelihoods across all ``K`` HMM states.
    k_state : int
        Index of the proposed clonal state.
    log_init : ndarray of shape (K,)
        Normalized log prior weights over states.

    Returns
    -------
    ancestral_log_bf, n_informative, n_supporting, n_conflicting
    """
    n_ent, k_states = ll_entity.shape
    if n_ent < 2 or k_states < 2:
        return float("nan"), 0, 0, 0

    thr_supp = float(np.log(3.0))
    thr_conf = float(np.log(10.0))
    n_info = 0
    n_supp = 0
    n_conf = 0
    for e in range(n_ent):
        row = ll_entity[e]
        ll_k = float(row[k_state])
        others = np.delete(row, k_state)
        ll_best_other = float(np.max(others)) if len(others) else -np.inf
        lr = ll_k - ll_best_other
        span = float(np.max(row) - np.min(row))
        if abs(lr) >= thr_supp or span >= 2.0:
            n_info += 1
        if lr >= thr_supp:
            n_supp += 1
        elif lr <= -thr_conf:
            n_conf += 1

    # Shared ancestral model: all E entities share the proposed state k_state.
    a = ll_entity[:, k_state].astype(np.float64)
    ll_shared = float(np.sum(a))

    # Alternative-state marginal log-likelihood per entity (given exception != k_state).
    alt_idx = np.array([j for j in range(k_states) if j != k_state], dtype=np.int64)
    log_alt_prior = log_init[alt_idx] - float(logsumexp(log_init[alt_idx]))
    b = logsumexp(ll_entity[:, alt_idx] + log_alt_prior[None, :], axis=1)

    # Exact Gauss-Legendre integration over exception frequency f ~ Beta(1, 1)
    # conditioned on at least one exception (P(>=1 exception) = E / (E + 1)).
    nodes, weights = leggauss(max(16, (n_ent + 2) // 2))
    f_grid = 0.5 * (nodes + 1.0)
    lw_grid = np.log(0.5 * weights)
    diff_ba = b - a
    lse_diff = float(logsumexp(diff_ba))

    log_ex_nodes = np.empty(len(f_grid), dtype=np.float64)
    for qi, fq in enumerate(f_grid):
        lf = float(np.log(fq))
        l1mf = float(np.log1p(-fq))
        log_tot = float(np.sum(np.logaddexp(l1mf + a, lf + b)))
        log_none = n_ent * l1mf + ll_shared
        gap = log_none - log_tot
        if gap < -1e-12:
            log_ex_nodes[qi] = log_tot + float(np.log(-np.expm1(gap)))
        else:
            # First-order exact asymptotic when all entities unanimously favour k_state.
            log_ex_nodes[qi] = log_none + (lf - l1mf) + lse_diff

    log_p_at_least_one = float(np.log(n_ent / float(n_ent + 1)))
    ll_exception = float(logsumexp(log_ex_nodes + lw_grid)) - log_p_at_least_one
    return float(ll_shared - ll_exception), n_info, n_supp, n_conf


def _corroborate_segments_across_entities(
    *,
    expr,
    h1,
    h2,
    measured_alleles,
    entity_labels: np.ndarray,
    act_idx: np.ndarray,
    a_auto: np.ndarray,
    a_u: np.ndarray,
    r_hat: float,
    mu0: float,
    sig0: float,
    rep_snp_idx: np.ndarray,
    has_rep: np.ndarray,
    gene_ma_rows: list[np.ndarray] | None,
    loh_density_mode: str,
    q_site_het: float,
    q_site_loh: float,
    use_shrunk_ref: bool,
    u_pred: np.ndarray,
    has_ref: np.ndarray,
    sig_res_eff: float,
    seg_records: list[dict],
    seg_slices: list[np.ndarray],
    seg_phase_paths: list[np.ndarray],
    states: tuple,
    base_ploidy: float,
    dual: bool,
    options: ClonalHMMOptions,
) -> None:
    """Populate per-barcode/clone ancestral corroboration fields on ``seg_records``."""
    uniq_ent = list(dict.fromkeys(entity_labels.tolist()))
    n_ent = len(uniq_ent)
    k_states = len(states)
    folds = np.array([s[1] / base_ploidy for s in states], dtype=np.float64)
    log_folds = np.log(folds)
    thetas = np.array([s[2] for s in states], dtype=np.float64)
    is_loh = np.array([s[3] for s in states], dtype=bool)
    log_init = np.log(np.array([s[4] for s in states], dtype=np.float64))
    log_init -= float(logsumexp(log_init))

    if n_ent < 2:
        for rec in seg_records:
            rec["n_barcodes_informative"] = 0
            rec["n_barcodes_supporting"] = 0
            rec["n_barcodes_conflicting"] = 0
            rec["ancestral_log_bf"] = float("nan")
            rec["corroboration_status"] = "unassessed"
            rec["ancestral_supported"] = False
        return

    # Precompute per-entity NB-inverted detection expression matching the pooled HMM.
    ent_cols = [np.flatnonzero(entity_labels == e) for e in uniq_ent]
    expr_csc = expr.tocsc()
    n_act = len(act_idx)
    ent_u = np.full((n_ent, n_act), np.nan, dtype=np.float64)
    ent_det = np.zeros((n_ent, n_act), dtype=bool)
    ent_u_min = np.full(n_ent, np.nan, dtype=np.float64)
    ent_mu = np.full(n_ent, mu0, dtype=np.float64)
    ent_ref_shift = np.zeros(n_ent, dtype=np.float64)
    ent_use_nb = np.zeros(n_ent, dtype=bool)

    for ei, cols in enumerate(ent_cols):
        nc = len(cols)
        if nc == 0:
            continue
        sub_x = expr_csc[:, cols]
        if nc >= 10:
            det_cnt = np.asarray((sub_x > 0).sum(axis=1), dtype=np.float64).ravel()[
                act_idx
            ]
            frac_e = det_cnt / float(nc)
            min_f_e = max(float(options.min_cell_fraction), 1.0 / float(nc))
            det_m = frac_e >= min_f_e
            if int((det_m & a_auto).sum()) < 15:
                continue
            p_clip_e = np.minimum(frac_e[det_m], 1.0 - 0.5 / float(nc))
            lam_e = r_hat * ((1.0 - p_clip_e) ** (-1.0 / r_hat) - 1.0)
            u_e = np.log(np.maximum(lam_e, 1e-12))
            u_min_e = float(np.log(r_hat * ((1.0 - min_f_e) ** (-1.0 / r_hat) - 1.0)))
            ent_u[ei, det_m] = u_e
            ent_det[ei] = det_m
            ent_u_min[ei] = u_min_e
            auto_det = det_m & a_auto
            ent_mu[ei] = mu0 + float(np.median(ent_u[ei, auto_det] - a_u[auto_det]))
            if use_shrunk_ref and np.any(auto_det & has_ref):
                m_r = auto_det & has_ref
                ent_ref_shift[ei] = float(np.median(ent_u[ei, m_r] - u_pred[m_r]))
            ent_use_nb[ei] = True
        else:
            umi_e = np.asarray(sub_x.sum(axis=1), dtype=np.float64).ravel()[act_idx]
            pos_m = umi_e > 0
            if int((pos_m & a_auto).sum()) < 15:
                continue
            ent_u[ei, pos_m] = np.log(umi_e[pos_m] / float(nc))
            ent_det[ei] = pos_m
            auto_pos = pos_m & a_auto
            ent_mu[ei] = float(np.median(ent_u[ei, auto_pos]))
            if use_shrunk_ref and np.any(auto_pos & has_ref):
                m_r = auto_pos & has_ref
                ent_ref_shift[ei] = float(np.median(ent_u[ei, m_r] - u_pred[m_r]))

    h1_csc = h1.tocsc() if (dual and h1.shape[0] > 0) else None
    h2_csc = h2.tocsc() if (dual and h2.shape[0] > 0) else None
    ma_ref_csc = (
        measured_alleles.ref.tocsc()
        if (
            dual
            and loh_density_mode == "measured_alleles"
            and measured_alleles is not None
        )
        else None
    )
    ma_alt_csc = (
        measured_alleles.alt.tocsc()
        if (
            dual
            and loh_density_mode == "measured_alleles"
            and measured_alleles is not None
        )
        else None
    )

    p_ase = float(options.ase_outlier_probability)
    conc = float(options.allele_concentration)
    lin = float(np.log1p(-p_ase)) if p_ase > 0 else 0.0
    lout = float(np.log(p_ase)) if p_ase > 0 else -np.inf
    df_t = float(options.ref_student_df)
    w_ref = float(options.ref_expression_weight)
    min_bc_call_dp = min(8, int(options.min_callable_site_depth))
    max_c = int(options.max_callable_sites_per_gene)

    state_to_idx = {s[0]: idx for idx, s in enumerate(states)}

    for rec, sl, ph_seg in zip(seg_records, seg_slices, seg_phase_paths):
        k_state = state_to_idx[rec["state"]]
        ll_entity = np.zeros((n_ent, k_states), dtype=np.float64)

        # 1. Per-entity expression component (exact NB-detection matching pooled HMM)
        for ei in range(n_ent):
            sl_d = sl[ent_det[ei, sl]]
            if len(sl_d) == 0:
                continue
            u_seg = ent_u[ei, sl_d]
            if ent_use_nb[ei]:
                mu_e = float(ent_mu[ei])
                u_min_e = float(ent_u_min[ei])
                if use_shrunk_ref:
                    hr = has_ref[sl_d]
                    sh = float(ent_ref_shift[ei])
                    for k in range(k_states):
                        lf = float(log_folds[k])
                        tot_ll = 0.0
                        if np.any(hr):
                            tot_ll += w_ref * float(
                                np.sum(
                                    _student_t_ll(
                                        u_seg[hr] - (u_pred[sl_d[hr]] + sh + lf),
                                        sig_res_eff,
                                        df=df_t,
                                    )
                                )
                            )
                        if np.any(~hr):
                            tot_ll += float(
                                np.sum(
                                    _trunc_norm_ll(u_seg[~hr], mu_e, sig0, u_min_e, lf)
                                )
                            )
                        ll_entity[ei, k] += tot_ll
                else:
                    for k in range(k_states):
                        ll_entity[ei, k] += float(
                            np.sum(
                                _trunc_norm_ll(
                                    u_seg, mu_e, sig0, u_min_e, float(log_folds[k])
                                )
                            )
                        )
            else:
                mu_e = float(ent_mu[ei])
                for k in range(k_states):
                    ll_entity[ei, k] += 0.5 * float(
                        np.sum(
                            _student_t_ll(
                                u_seg - (mu_e + float(log_folds[k])),
                                max(sig0, 0.5),
                                df=df_t,
                            )
                        )
                    )

        # 2. Per-entity phased allele component (using pooled segment phase path)
        if dual and h1_csc is not None and h2_csc is not None:
            rep_mask = has_rep[sl]
            if np.any(rep_mask):
                sl_rep = sl[rep_mask]
                snp_ids = rep_snp_idx[sl_rep]
                ph_rep = ph_seg[rep_mask]
                h1_sub = h1_csc[snp_ids, :]
                h2_sub = h2_csc[snp_ids, :]
                for ei, cols in enumerate(ent_cols):
                    if len(cols) == 0:
                        continue
                    a1 = np.asarray(
                        h1_sub[:, cols].sum(axis=1), dtype=np.float64
                    ).ravel()
                    a2 = np.asarray(
                        h2_sub[:, cols].sum(axis=1), dtype=np.float64
                    ).ravel()
                    n_r = a1 + a2
                    keep = n_r >= 2.0
                    if not np.any(keep):
                        continue
                    k_o0 = np.where(ph_rep[keep] == 0, a1[keep], a2[keep])
                    n_k = n_r[keep]
                    k_o1 = n_k - k_o0
                    ll_ase = _bb_ase_logpmf(k_o0, n_k)
                    for k in range(k_states):
                        th = float(thetas[k])
                        l0 = _bb_logpmf(k_o0, n_k, th, conc)
                        l1 = _bb_logpmf(k_o1, n_k, th, conc)
                        if p_ase > 0:
                            l0 = np.logaddexp(lin + l0, lout + ll_ase)
                            l1 = np.logaddexp(lin + l1, lout + ll_ase)
                        ll_entity[ei, k] += float(
                            np.logaddexp(
                                float(np.sum(l0)) - np.log(2.0),
                                float(np.sum(l1)) - np.log(2.0),
                            )
                        )

        # 3. Per-entity callable-site homozygosity/heterozygosity component
        if (
            dual
            and loh_density_mode == "measured_alleles"
            and ma_ref_csc is not None
            and ma_alt_csc is not None
            and gene_ma_rows is not None
        ):
            seg_rows_list = [
                gene_ma_rows[int(g)] for g in sl if len(gene_ma_rows[int(g)])
            ]
            if seg_rows_list:
                # Flatten unique measured_alleles rows with their local gene index
                flat_rows = np.concatenate(seg_rows_list)
                flat_g = np.concatenate(
                    [
                        np.full(len(arr), idx_g, dtype=np.int64)
                        for idx_g, arr in enumerate(seg_rows_list)
                    ]
                )
                n_g_seg = len(seg_rows_list)
                r_sub = ma_ref_csc[flat_rows, :]
                a_sub = ma_alt_csc[flat_rows, :]
                for ei, cols in enumerate(ent_cols):
                    if len(cols) == 0:
                        continue
                    re_ = np.asarray(r_sub[:, cols].sum(axis=1), dtype=np.int64).ravel()
                    ae_ = np.asarray(a_sub[:, cols].sum(axis=1), dtype=np.int64).ravel()
                    dp_ = re_ + ae_
                    call_m = dp_ >= min_bc_call_dp
                    if not np.any(call_m):
                        continue
                    g_call = flat_g[call_m]
                    minor = np.minimum(re_[call_m], ae_[call_m])
                    het_m = (minor >= 2) & (minor >= 0.08 * dp_[call_m])
                    c_g = np.bincount(g_call, minlength=n_g_seg)
                    h_g = np.bincount(g_call[het_m], minlength=n_g_seg)
                    c_eff_e = np.minimum(c_g, max_c).astype(np.float64)
                    y_e = (h_g > 0).astype(np.float64)
                    ll_het_e = float(
                        np.sum(_callable_loh_loglik(c_eff_e, y_e, q_site_het))
                    )
                    ll_loh_e = float(
                        np.sum(_callable_loh_loglik(c_eff_e, y_e, q_site_loh))
                    )
                    for k in range(k_states):
                        ll_entity[ei, k] += ll_loh_e if is_loh[k] else ll_het_e

        anc_bf, n_info, n_supp, n_conf = _ancestral_bayes_factor(
            ll_entity, k_state, log_init
        )
        if n_info < 2:
            corrob_status = "unassessed"
            anc_ok = False
        elif np.isfinite(anc_bf) and anc_bf >= 0.0 and n_supp > n_conf:
            corrob_status = "supported"
            anc_ok = True
        else:
            corrob_status = "rejected"
            anc_ok = False
        rec["n_barcodes_informative"] = int(n_info)
        rec["n_barcodes_supporting"] = int(n_supp)
        rec["n_barcodes_conflicting"] = int(n_conf)
        rec["ancestral_log_bf"] = float(anc_bf)
        rec["corroboration_status"] = corrob_status
        rec["ancestral_supported"] = bool(anc_ok)


def infer_clonal_profile(
    source,
    *,
    reference=None,
    options: ClonalHMMOptions | None = None,
) -> ClonalProfileResult:
    """Infer large clonal CNA segments via NB-inverted detection + optional shrunk reference.

    Accepts ``PreparedEvidence``, ``SharedBoundaryResult``, or
    ``CloneGroupingResult``. When an external reference is attached (including
    one preserved prior to a Stage-1/Stage-2 self-reference fallback) or passed
    via ``reference=``, it is empirically shrunk into the NB-inverted detection
    rate with a robust ``Student-t`` regression and checked against a shared
    regional reference-offset null hypothesis. Pass ``reference="none"`` to
    force pure reference-free inference.
    """
    if options is None:
        options = ClonalHMMOptions()
    if not isinstance(options, ClonalHMMOptions):
        raise TypeError("options must be a ClonalHMMOptions instance")

    prep = _extract_prepared(source)
    bundle, dual = _extract_bundle_and_kind(source)
    if (
        not dual
        and options.baseline_ploidy is not None
        and options.baseline_ploidy != 2.0
    ):
        raise ValueError(
            "counts-only infer_clonal_profile only supports baseline_ploidy=2.0 or None "
            "(absolute ploidy requires dual allele evidence)"
        )

    ref_map = _resolve_external_reference_map(source, reference)
    expr = bundle.expression.tocsr()
    n_cells = int(expr.shape[1])
    if n_cells == 0:
        raise ValueError("bundle has no cells")

    mean_x = np.asarray(expr.mean(axis=1), dtype=np.float64).ravel()
    frac = np.asarray((expr > 0).sum(axis=1), dtype=np.float64).ravel() / n_cells

    g_chrom = np.array(
        [
            normalize_chromosome(str(c))
            for c in np.asarray(bundle.grid.chrom)[bundle.gene_markers]
        ]
    )
    g_start = np.asarray(bundle.grid.start, dtype=np.int64)[bundle.gene_markers]
    g_span_start = (
        np.asarray(bundle.gene_starts, dtype=np.int64)
        if bundle.gene_starts is not None
        else g_start
    )
    g_span_end = (
        np.asarray(bundle.gene_ends, dtype=np.int64)
        if bundle.gene_ends is not None
        else np.asarray(bundle.grid.end, dtype=np.int64)[bundle.gene_markers]
    )

    valid_chrom = ~np.isin(g_chrom, ["chrM", "MT", "chrMT", "chrY", "Y"])
    act_idx = np.flatnonzero(valid_chrom & (frac >= options.min_cell_fraction))
    if len(act_idx) < 20:
        return ClonalProfileResult(
            segments=pd.DataFrame(),
            ploidy=float(options.baseline_ploidy or 2.0),
            ploidy_log_evidence={},
            kind="dual" if dual else "counts",
            metadata={"status": "insufficient_active_genes"},
        )

    a_chrom = g_chrom[act_idx]
    a_pos = g_start[act_idx]
    a_span_start = g_span_start[act_idx]
    a_span_end = g_span_end[act_idx]
    a_auto = ~np.isin(a_chrom, ["chrX", "X"])
    if not a_auto.any():
        a_auto = np.ones(len(act_idx), dtype=bool)

    if options.nb_dispersion is not None:
        r_hat = float(options.nb_dispersion)
    else:
        fit_nb = (
            valid_chrom
            & (~np.isin(g_chrom, ["chrX", "X"]))
            & (frac >= options.min_cell_fraction)
            & (frac <= 0.98)
        )
        r_hat = _fit_nb_dispersion(mean_x[fit_nb], frac[fit_nb])

    p_clip = np.minimum(frac, 1.0 - 0.5 / n_cells)
    lam_nb = r_hat * ((1.0 - p_clip) ** (-1.0 / r_hat) - 1.0)
    u_min = float(
        np.log(r_hat * ((1.0 - options.min_cell_fraction) ** (-1.0 / r_hat) - 1.0))
    )

    a_lam = lam_nb[act_idx]
    a_u = np.log(np.maximum(a_lam, 1e-12))
    mu0, sig0, t0, ltn_active_bounds = _fit_left_truncated_normal_detailed(
        a_u[a_auto], u_min
    )
    med_lam_auto = float(np.median(a_lam[a_auto]))

    # Empirical-Bayes shrunk external reference fit (if available and informative)
    use_shrunk_ref = False
    has_ref = np.zeros(len(act_idx), dtype=bool)
    u_pred = np.zeros(len(act_idx), dtype=np.float64)
    beta1 = 0.0
    sig_res = float("nan")
    sig_res_eff = float("nan")
    info_gain = 1.0
    ref_mode = "reference_free"

    if ref_map is not None:
        r_ext_all = np.array(
            [ref_map.get(bundle.gene_ids[i], 0.0) for i in act_idx], dtype=np.float64
        )
        has_ref = r_ext_all > 0
        fit_r = a_auto & has_ref
        if fit_r.sum() >= 25:
            x_fit = np.log(r_ext_all[fit_r])
            y_fit = a_u[fit_r]
            b0_t, b1_t, s_t = _fit_shrunk_ref_student_t(
                x_fit, y_fit, df=float(options.ref_student_df)
            )
            mad_free = float(1.4826 * np.median(np.abs(y_fit - np.median(y_fit))))
            res_shrunk = y_fit - (b0_t + b1_t * x_fit)
            mad_shrunk = float(1.4826 * np.median(np.abs(res_shrunk)))
            if b1_t > 0.05 and mad_shrunk < 0.98 * max(mad_free, 1e-6):
                use_shrunk_ref = True
                beta1 = b1_t
                sig_res = s_t
                sig_res_eff = max(s_t, float(options.min_ref_residual_scale))
                info_gain = (mad_free / max(mad_shrunk, 1e-6)) ** 2
                u_pred[has_ref] = b0_t + b1_t * np.log(r_ext_all[has_ref])
                ref_mode = "shrunk_external"

    # Map retained phased SNPs to exact nearest active gene within +-gene_flank_bp
    n_act = len(act_idx)
    flank = int(options.gene_flank_bp)
    has_het = np.zeros(n_act, dtype=np.float64)
    rep_h1 = np.zeros(n_act, dtype=np.float64)
    rep_h2 = np.zeros(n_act, dtype=np.float64)
    rep_cm = np.zeros(n_act, dtype=np.float64)
    rep_snp_idx = np.full(n_act, -1, dtype=np.int64)
    has_rep = np.zeros(n_act, dtype=bool)

    from ..prep.sex_chromosomes import is_chrx_nonpar_position, mask_sex_nonpar_het

    if dual and len(bundle.loci):
        s_chrom = np.array(
            [
                normalize_chromosome(str(c))
                for c in np.asarray(bundle.grid.chrom)[bundle.loci.marker]
            ]
        )
        s_pos = np.asarray(bundle.loci.position, dtype=np.int64)
        s_cm = np.asarray(bundle.loci.genetic_cm, dtype=np.float64)
        s_eligible = (
            mask_sex_nonpar_het(bundle.het, bundle.grid.chrom, bundle.loci) > 0.0
        )
        h1_t = np.asarray(bundle.h1.sum(axis=1), dtype=np.float64).ravel()
        h2_t = np.asarray(bundle.h2.sum(axis=1), dtype=np.float64).ravel()
        at_t = h1_t + h2_t

        for ch in dict.fromkeys(a_chrom):
            gi = np.flatnonzero(a_chrom == ch)
            si = np.flatnonzero((s_chrom == ch) & s_eligible)
            if not len(si):
                continue
            mapped = _map_positions_to_genes(
                s_pos[si], a_span_start[gi], a_span_end[gi], flank
            )
            best_depth: dict[int, float] = {}
            for j in range(len(si)):
                m_local = int(mapped[j])
                if m_local < 0:
                    continue
                g_local = int(gi[m_local])
                snp_i = int(si[j])
                d = float(at_t[snp_i])
                if d > 0.0:
                    has_het[g_local] = 1.0
                if d >= options.min_snp_depth and d > best_depth.get(g_local, 0.0):
                    best_depth[g_local] = d
                    rep_h1[g_local] = h1_t[snp_i]
                    rep_h2[g_local] = h2_t[snp_i]
                    rep_cm[g_local] = s_cm[snp_i]
                    rep_snp_idx[g_local] = snp_i
                    has_rep[g_local] = True

    # Callable-site homozygosity / heterozygosity from pre-filter measured_alleles
    from ..prep.paralogs import paralog_snp_mask_spans, positions_in_paralog_mask

    measured_alleles = getattr(prep, "measured_alleles", None) if dual else None
    snp_mask_spans = (
        paralog_snp_mask_spans(
            prep,
            require_persisted_when_masked=(
                measured_alleles is not None and len(measured_alleles.records) > 0
            ),
        )
        if dual
        else {}
    )
    n_ma_sites_masked = 0
    n_callable_sites = np.zeros(n_act, dtype=np.int64)
    n_callable_het = np.zeros(n_act, dtype=np.int64)
    has_callable_het = np.zeros(n_act, dtype=np.float64)
    ll_callable_het = np.zeros(n_act, dtype=np.float64)
    ll_callable_loh = np.zeros(n_act, dtype=np.float64)
    q_site_het = float("nan")
    q_site_loh = float("nan")
    gene_ma_rows: list[np.ndarray] | None = None

    if not dual:
        loh_density_mode = "unavailable_counts"
    elif measured_alleles is None or len(measured_alleles.records) == 0:
        loh_density_mode = "unavailable_no_measured_alleles"
    else:
        ma_ref_t = np.asarray(measured_alleles.ref.sum(axis=1), dtype=np.int64).ravel()
        ma_alt_t = np.asarray(measured_alleles.alt.sum(axis=1), dtype=np.int64).ravel()
        ma_dp_t = ma_ref_t + ma_alt_t
        keep_ma = np.flatnonzero(ma_dp_t >= int(options.min_callable_site_depth))
        if len(keep_ma) > 0:
            recs = measured_alleles.records
            sex_masked = np.array(
                [
                    is_chrx_nonpar_position(str(recs[i][0]), int(recs[i][1]))
                    for i in keep_ma
                ],
                dtype=bool,
            )
            if np.any(sex_masked):
                keep_ma = keep_ma[~sex_masked]
        if len(keep_ma) > 0 and snp_mask_spans:
            recs = measured_alleles.records
            cand_chrom = [str(recs[i][0]) for i in keep_ma]
            cand_pos = np.array([int(recs[i][1]) for i in keep_ma], dtype=np.int64)
            is_masked = positions_in_paralog_mask(cand_chrom, cand_pos, snp_mask_spans)
            n_ma_sites_masked = int(is_masked.sum())
            if n_ma_sites_masked > 0:
                keep_ma = keep_ma[~is_masked]
        if len(keep_ma) == 0:
            loh_density_mode = "unavailable_no_callable_sites"
        else:
            recs = measured_alleles.records
            c_chrom = np.array([normalize_chromosome(str(recs[i][0])) for i in keep_ma])
            c_pos = np.array([int(recs[i][1]) for i in keep_ma], dtype=np.int64)
            c_minor = np.minimum(ma_ref_t[keep_ma], ma_alt_t[keep_ma])
            c_is_het = (c_minor >= 2) & (c_minor >= 0.05 * ma_dp_t[keep_ma])

            gene_ma_lists: list[list[int]] = [[] for _ in range(n_act)]
            for ch in dict.fromkeys(a_chrom):
                gi = np.flatnonzero(a_chrom == ch)
                ci = np.flatnonzero(c_chrom == ch)
                if not len(ci):
                    continue
                mapped = _map_positions_to_genes(
                    c_pos[ci], a_span_start[gi], a_span_end[gi], flank
                )
                for j in range(len(ci)):
                    m_local = int(mapped[j])
                    if m_local < 0:
                        continue
                    g_local = int(gi[m_local])
                    n_callable_sites[g_local] += 1
                    if c_is_het[ci[j]]:
                        n_callable_het[g_local] += 1
                    gene_ma_lists[g_local].append(int(keep_ma[ci[j]]))

            if int(n_callable_sites.sum()) == 0:
                loh_density_mode = "unavailable_no_callable_sites"
            else:
                loh_density_mode = "measured_alleles"
                gene_ma_rows = [
                    np.asarray(lst, dtype=np.int64) for lst in gene_ma_lists
                ]
                has_callable_het = (n_callable_het > 0).astype(np.float64)
                c_eff = np.minimum(
                    n_callable_sites, int(options.max_callable_sites_per_gene)
                ).astype(np.float64)
                callable_auto = a_auto & (n_callable_sites > 0)
                ch_rates = {}
                for ch in dict.fromkeys(a_chrom[callable_auto]):
                    m_ch = callable_auto & (a_chrom == ch)
                    ch_rates[ch] = float(
                        n_callable_het[m_ch].sum()
                        / max(int(n_callable_sites[m_ch].sum()), 1)
                    )
                if ch_rates:
                    med_rate = float(np.median(list(ch_rates.values())))
                    fit_c = callable_auto & np.array(
                        [ch_rates.get(c, 0.0) >= 0.7 * med_rate for c in a_chrom]
                    )
                    if int(fit_c.sum()) < 15:
                        fit_c = callable_auto
                else:
                    fit_c = callable_auto
                q_site_het = _fit_callable_site_het_rate(
                    c_eff[fit_c], has_callable_het[fit_c]
                )
                q_site_loh = float(
                    np.clip(options.loh_snp_rate_ratio * q_site_het, 0.003, 0.08)
                )
                ll_callable_het = _callable_loh_loglik(
                    c_eff, has_callable_het, q_site_het
                )
                ll_callable_loh = _callable_loh_loglik(
                    c_eff, has_callable_het, q_site_loh
                )

    sw_pen = (
        float(options.switch_penalty)
        if options.switch_penalty is not None
        else (30.0 if dual else (10.0 if use_shrunk_ref else 7.0))
    )

    # Precompute Gaussian quadrature grid for regional reference-offset null
    delta_grid = np.linspace(-2.0, 2.0, 41, dtype=np.float64)
    reg_sd = float(options.regional_ref_offset_sd)
    log_w_delta = -0.5 * (delta_grid / reg_sd) ** 2
    log_w_delta -= float(logsumexp(log_w_delta))
    log_prior_cna_vs_ref = float(
        np.log(
            (1.0 - options.regional_ref_offset_prior)
            / options.regional_ref_offset_prior
        )
    )

    def _build_emissions(
        states,
        base_ploidy: float,
        *,
        force_ref_free: bool = False,
        mu_override: float | None = None,
        sig_override: float | None = None,
    ):
        k_states = len(states)
        folds = np.array([s[1] / base_ploidy for s in states], dtype=np.float64)
        log_folds = np.log(folds)
        thetas = np.array([s[2] for s in states], dtype=np.float64)
        is_loh = np.array([s[3] for s in states], dtype=bool)
        log_init = np.log(np.array([s[4] for s in states], dtype=np.float64))
        log_init -= float(logsumexp(log_init))

        em_expr = np.zeros((n_act, k_states), dtype=np.float64)
        em_allele = np.zeros((n_act, k_states, 2), dtype=np.float64)
        w_ref = float(options.ref_expression_weight)
        df_t = float(options.ref_student_df)
        shrunk_active = use_shrunk_ref and not force_ref_free
        mu_use = mu0 if mu_override is None else float(mu_override)
        sig_use = sig0 if sig_override is None else float(sig_override)

        for k in range(k_states):
            lf = float(log_folds[k])
            if shrunk_active:
                ll_e = np.empty(n_act, dtype=np.float64)
                ll_e[has_ref] = w_ref * _student_t_ll(
                    a_u[has_ref] - (u_pred[has_ref] + lf), sig_res_eff, df=df_t
                )
                if np.any(~has_ref):
                    ll_e[~has_ref] = _trunc_norm_ll(
                        a_u[~has_ref], mu_use, sig_use, u_min, lf
                    )
                em_expr[:, k] = ll_e
            else:
                em_expr[:, k] = _trunc_norm_ll(a_u, mu_use, sig_use, u_min, lf)

        if dual:
            if loh_density_mode == "measured_alleles":
                for k in range(k_states):
                    em_allele[:, k, :] += (
                        ll_callable_loh if is_loh[k] else ll_callable_het
                    )[:, None]

            idx_r = np.flatnonzero(has_rep)
            if len(idx_r):
                k_r = rep_h1[idx_r]
                n_r = rep_h1[idx_r] + rep_h2[idx_r]
                ll_ase = _bb_ase_logpmf(k_r, n_r)
                p_ase = float(options.ase_outlier_probability)
                conc = float(options.allele_concentration)
                lin = float(np.log1p(-p_ase)) if p_ase > 0 else 0.0
                lout = float(np.log(p_ase)) if p_ase > 0 else -np.inf
                for k in range(k_states):
                    th = float(thetas[k])
                    l0 = _bb_logpmf(k_r, n_r, th, conc)
                    l1 = _bb_logpmf(k_r, n_r, 1.0 - th, conc)
                    if p_ase > 0:
                        l0 = np.logaddexp(lin + l0, lout + ll_ase)
                        l1 = np.logaddexp(lin + l1, lout + ll_ase)
                    em_allele[idx_r, k, 0] += l0
                    em_allele[idx_r, k, 1] += l1

        em = em_expr[:, :, None] + em_allele
        return em, em_allele, folds, log_folds, log_init

    physical_transitions = (
        bundle.loci.physical_transitions if (dual and len(bundle.loci)) else None
    )

    def _solve_ploidy(
        states,
        base_ploidy: float,
        *,
        mu_override: float | None = None,
        sig_override: float | None = None,
    ):
        base_label = (
            ("1+1" if abs(base_ploidy - 2.0) < 1e-6 else "2+1") if dual else "neutral"
        )
        base_k = [s[0] for s in states].index(base_label)
        em, em_allele, folds, log_folds, log_init = _build_emissions(
            states,
            base_ploidy,
            force_ref_free=False,
            mu_override=mu_override,
            sig_override=sig_override,
        )

        # Also decode pure reference-free state path when shrunk reference is active
        rf_gene_states = np.empty(n_act, dtype=np.int32)
        if use_shrunk_ref:
            em_rf, _, _, _, _ = _build_emissions(
                states,
                base_ploidy,
                force_ref_free=True,
                mu_override=mu_override,
                sig_override=sig_override,
            )
            for ch in dict.fromkeys(a_chrom):
                gi = np.flatnonzero(a_chrom == ch)
                if not len(gi):
                    continue
                _, st_rf, _, _ = _forward_backward_viterbi(
                    em_rf[gi],
                    a_pos[gi],
                    rep_cm[gi],
                    has_rep[gi],
                    log_init,
                    chrom=str(ch),
                    switch_penalty=sw_pen,
                    centromere_penalty_scale=float(options.centromere_penalty_scale),
                    snp_idx_c=rep_snp_idx[gi],
                    physical_transitions=physical_transitions,
                )
                rf_gene_states[gi] = st_rf

        mu_eff = mu0 if mu_override is None else float(mu_override)
        sig_eff = sig0 if sig_override is None else float(sig_override)
        total_auto_ll = 0.0
        seg_rows: list[dict] = []
        seg_slices: list[np.ndarray] = []
        seg_phase_paths: list[np.ndarray] = []
        w_ref = float(options.ref_expression_weight)
        df_t = float(options.ref_student_df)

        for ch in dict.fromkeys(a_chrom):
            gi = np.flatnonzero(a_chrom == ch)
            if not len(gi):
                continue
            log_ev, st_path, ph_path, post_st = _forward_backward_viterbi(
                em[gi],
                a_pos[gi],
                rep_cm[gi],
                has_rep[gi],
                log_init,
                chrom=str(ch),
                switch_penalty=sw_pen,
                centromere_penalty_scale=float(options.centromere_penalty_scale),
                snp_idx_c=rep_snp_idx[gi],
                physical_transitions=physical_transitions,
            )
            if ch not in ("chrX", "X"):
                total_auto_ll += log_ev

            runs = np.r_[0, np.flatnonzero(np.diff(st_path)) + 1, len(gi)]
            n_runs = len(runs) - 1
            # Single shared half-open breakpoint between adjacent clonal states
            # so overlapping/nested gene spans never assign one base to two states,
            # while intergenic/centromere gaps remain untouched.
            inner_bps = [
                (int(a_pos[gi[runs[m + 1] - 1]]) + int(a_pos[gi[runs[m + 1]]])) // 2
                for m in range(n_runs - 1)
            ]
            for run_i, (r0, r1) in enumerate(zip(runs[:-1], runs[1:])):
                k = int(st_path[r0])
                sl = gi[r0:r1]
                st_label = states[k][0]
                raw_s = max(0, int(np.min(a_span_start[sl])) - 1)
                raw_e = int(np.max(a_span_end[sl]))
                s_bp = max(raw_s, inner_bps[run_i - 1]) if run_i > 0 else raw_s
                e_bp = min(raw_e, inner_bps[run_i]) if run_i < n_runs - 1 else raw_e
                if e_bp < s_bp:
                    e_bp = s_bp
                obs_dos_rf = float(np.median(a_lam[sl]) / max(med_lam_auto, 1e-12))
                if use_shrunk_ref and has_ref[sl].any():
                    sl_r = sl[has_ref[sl]]
                    obs_dos = float(np.exp(np.median(a_u[sl_r] - u_pred[sl_r])))
                else:
                    obs_dos = obs_dos_rf

                n_al = int(has_rep[sl].sum()) if dual else 0
                n_cs = int(n_callable_sites[sl].sum()) if dual else 0
                n_cg = int((n_callable_sites[sl] > 0).sum()) if dual else 0
                c_het_rate = (
                    float(n_callable_het[sl].sum() / n_cs) if n_cs > 0 else float("nan")
                )
                if not dual:
                    al_status = "unavailable"
                elif n_al >= 3 or (
                    loh_density_mode == "measured_alleles" and n_cg >= 5
                ):
                    al_status = "resolved"
                else:
                    al_status = "unresolved"

                raw_post = float(np.mean(post_st[r0:r1, k]))
                cav = _segment_caveat(str(ch), s_bp, e_bp)
                log_bf_ref = float("nan")
                rf_state = st_label
                ref_dep = False
                final_k = k
                final_support = raw_post

                if use_shrunk_ref:
                    vals, cnts = np.unique(rf_gene_states[sl], return_counts=True)
                    rf_state = states[int(vals[int(np.argmax(cnts))])][0]
                    sl_r = sl[has_ref[sl]]
                    if k != base_k and len(sl_r) >= 5:
                        # Exact chain-rule comparison conditioned on a_u >= u_min:
                        #   p(a_u, u_pred | a_u >= u_min) = p(a_u | a_u >= u_min) * p(u_pred | a_u)
                        ll_au_cna = float(
                            np.sum(
                                _trunc_norm_ll(
                                    a_u[sl], mu_eff, sig_eff, u_min, float(log_folds[k])
                                )
                            )
                        )
                        ll_au_base = float(
                            np.sum(_trunc_norm_ll(a_u[sl], mu_eff, sig_eff, u_min, 0.0))
                        )
                        res_seg = a_u[sl_r] - u_pred[sl_r]
                        ll_res_cna = float(
                            w_ref
                            * np.sum(
                                _student_t_ll(
                                    res_seg - float(log_folds[k]), sig_res_eff, df=df_t
                                )
                            )
                        )
                        ll_res_grid = np.array(
                            [
                                w_ref
                                * float(
                                    np.sum(
                                        _student_t_ll(
                                            res_seg - float(d), sig_res_eff, df=df_t
                                        )
                                    )
                                )
                                for d in delta_grid
                            ],
                            dtype=np.float64,
                        )
                        ll_res_offset = float(logsumexp(log_w_delta + ll_res_grid))
                        if dual:
                            ll_al_cna = _phase_integrated_seg_ll(
                                em_allele[sl, k, :],
                                a_pos[sl],
                                rep_cm[sl],
                                has_rep[sl],
                                chrom=str(ch),
                                snp_idx_seg=rep_snp_idx[sl],
                                physical_transitions=physical_transitions,
                            )
                            ll_al_base = _phase_integrated_seg_ll(
                                em_allele[sl, base_k, :],
                                a_pos[sl],
                                rep_cm[sl],
                                has_rep[sl],
                                chrom=str(ch),
                                snp_idx_seg=rep_snp_idx[sl],
                                physical_transitions=physical_transitions,
                            )
                        else:
                            ll_al_cna = 0.0
                            ll_al_base = 0.0

                        log_bf_ref = (ll_au_cna + ll_res_cna + ll_al_cna) - (
                            ll_au_base + ll_res_offset + ll_al_base
                        )
                        p_cna_vs_ref = float(expit(log_bf_ref + log_prior_cna_vs_ref))
                        if p_cna_vs_ref < 0.5:
                            final_k = base_k
                            final_support = float(1.0 - p_cna_vs_ref)
                            ref_dep = True
                            note_ref = (
                                "regional reference offset favoured over CNA "
                                f"(raw panel state {st_label})"
                            )
                            cav = f"{cav}; {note_ref}" if cav else note_ref
                        else:
                            final_support = float(raw_post * p_cna_vs_ref)
                            ref_dep = rf_state != st_label
                    else:
                        ref_dep = (k != base_k) and (rf_state != st_label)

                final_label = states[final_k][0]
                seg_rows.append(
                    dict(
                        chromosome=str(ch),
                        start=s_bp,
                        end=e_bp,
                        mb=(e_bp - s_bp) / 1e6,
                        n_active_genes=int(len(sl)),
                        state=final_label,
                        copy_number=float(states[final_k][1]),
                        expected_fold=float(folds[final_k]),
                        obs_dosage=obs_dos,
                        obs_dosage_ref_free=obs_dos_rf,
                        ref_free_state=rf_state,
                        log_bf_cna_vs_ref_offset=log_bf_ref,
                        ref_dependent_call=bool(ref_dep),
                        het_gene_fraction=float(has_het[sl].mean())
                        if dual
                        else float("nan"),
                        n_allele_genes=n_al,
                        n_callable_sites=n_cs,
                        n_callable_genes=n_cg,
                        callable_het_rate=c_het_rate,
                        allelic_status=al_status,
                        posterior_support=final_support,
                        is_baseline=(final_label == base_label),
                        caveat=cav,
                    )
                )
                seg_slices.append(sl)
                seg_phase_paths.append(ph_path[r0:r1])

        return total_auto_ll, seg_rows, seg_slices, seg_phase_paths

    if dual:
        candidates = (
            [
                (
                    float(options.baseline_ploidy),
                    _STATES_2N if options.baseline_ploidy == 2.0 else _STATES_3N,
                )
            ]
            if options.baseline_ploidy is not None
            else [(2.0, _STATES_2N), (3.0, _STATES_3N)]
        )
        ev_map: dict[float, float] = {}
        sol_map = {}
        for pl, st_set in candidates:
            ll_p, rows_p, sl_p, ph_p = _solve_ploidy(st_set, pl)
            ev_map[pl] = ll_p
            sol_map[pl] = (st_set, rows_p, sl_p, ph_p)
        best_ploidy = max(ev_map, key=lambda p: ev_map[p])
        best_states, best_rows, best_slices, best_phases = sol_map[best_ploidy]
    else:
        ll_c, best_rows, best_slices, best_phases = _solve_ploidy(_STATES_COUNTS, 2.0)
        best_ploidy = 2.0
        best_states = _STATES_COUNTS
        ev_map = {2.0: ll_c}

    # Per-barcode ancestral corroboration across all altered segments
    _corroborate_segments_across_entities(
        expr=expr,
        h1=bundle.h1,
        h2=bundle.h2,
        measured_alleles=measured_alleles,
        entity_labels=np.asarray(bundle.barcode_labels),
        act_idx=act_idx,
        a_auto=a_auto,
        a_u=a_u,
        r_hat=r_hat,
        mu0=mu0,
        sig0=sig0,
        rep_snp_idx=rep_snp_idx,
        has_rep=has_rep,
        gene_ma_rows=gene_ma_rows,
        loh_density_mode=loh_density_mode,
        q_site_het=q_site_het if np.isfinite(q_site_het) else 0.25,
        q_site_loh=q_site_loh if np.isfinite(q_site_loh) else 0.03,
        use_shrunk_ref=use_shrunk_ref,
        u_pred=u_pred,
        has_ref=has_ref,
        sig_res_eff=sig_res_eff
        if np.isfinite(sig_res_eff)
        else float(options.min_ref_residual_scale),
        seg_records=best_rows,
        seg_slices=best_slices,
        seg_phase_paths=best_phases,
        states=best_states,
        base_ploidy=best_ploidy,
        dual=dual,
        options=options,
    )

    # Bound-sensitivity diagnostic: when the left-truncated Normal MLE lands on
    # an active box constraint, re-score with that bound modestly relaxed and
    # flag any segment whose decoded state changes.
    mu_rel: float | None = None
    sig_rel: float | None = None
    t_rel: float | None = None
    for rec in best_rows:
        rec["bound_sensitive"] = False
        rec["relaxed_bound_state"] = None

    if ltn_active_bounds and best_rows:
        t_lo_r = (
            _LTN_T_BOUNDS[0] - _LTN_RELAX_T
            if "t_lower" in ltn_active_bounds
            else _LTN_T_BOUNDS[0]
        )
        t_hi_r = (
            _LTN_T_BOUNDS[1] + _LTN_RELAX_T
            if "t_upper" in ltn_active_bounds
            else _LTN_T_BOUNDS[1]
        )
        s_lo_r = (
            _LTN_SIG_BOUNDS[0] / _LTN_RELAX_SIG_FACTOR
            if "sigma_lower" in ltn_active_bounds
            else _LTN_SIG_BOUNDS[0]
        )
        s_hi_r = (
            _LTN_SIG_BOUNDS[1] * _LTN_RELAX_SIG_FACTOR
            if "sigma_upper" in ltn_active_bounds
            else _LTN_SIG_BOUNDS[1]
        )
        mu_rel, sig_rel, t_rel, _ = _fit_left_truncated_normal_detailed(
            a_u[a_auto],
            u_min,
            t_bounds=(t_lo_r, t_hi_r),
            sig_bounds=(s_lo_r, s_hi_r),
        )
        # Re-run the exact same full solver (including regional reference-offset
        # post-processing) so identical (mu, sigma) is guaranteed to produce zero
        # bound-sensitive flags.
        _, rel_rows, rel_slices, _ = _solve_ploidy(
            best_states,
            best_ploidy,
            mu_override=mu_rel,
            sig_override=sig_rel,
        )
        state_to_idx = {str(s[0]): idx for idx, s in enumerate(best_states)}
        rel_gene_states = np.full(n_act, -1, dtype=np.int32)
        for rel_rec, rel_sl in zip(rel_rows, rel_slices):
            if len(rel_sl) > 0:
                rel_gene_states[rel_sl] = state_to_idx[str(rel_rec["state"])]

        for rec, sl in zip(best_rows, best_slices):
            if len(sl) == 0:
                continue
            valid_rel = rel_gene_states[sl]
            valid_rel = valid_rel[valid_rel >= 0]
            if len(valid_rel) == 0:
                continue
            rel_k = int(np.bincount(valid_rel, minlength=len(best_states)).argmax())
            rel_label = str(best_states[rel_k][0])
            rec["relaxed_bound_state"] = rel_label
            if rel_label != str(rec["state"]):
                rec["bound_sensitive"] = True

    n_bound_sensitive = int(sum(1 for r in best_rows if r["bound_sensitive"]))
    best_segs = pd.DataFrame(best_rows)

    return ClonalProfileResult(
        segments=best_segs.reset_index(drop=True),
        ploidy=float(best_ploidy),
        ploidy_log_evidence=ev_map,
        kind="dual" if dual else "counts",
        metadata=dict(
            min_cell_fraction=float(options.min_cell_fraction),
            switch_penalty=sw_pen,
            centromere_penalty_scale=float(options.centromere_penalty_scale),
            nb_dispersion_r=r_hat,
            trunc_norm_mu=mu0,
            trunc_norm_sigma=sig0,
            trunc_norm_t=t0,
            trunc_norm_u_min=u_min,
            trunc_norm_active_bounds=list(ltn_active_bounds),
            trunc_norm_bound_active=bool(ltn_active_bounds),
            trunc_norm_relaxed_mu=mu_rel,
            trunc_norm_relaxed_sigma=sig_rel,
            trunc_norm_relaxed_t=t_rel,
            n_bound_sensitive_segments=n_bound_sensitive,
            reference_mode=ref_mode,
            reference_shrinkage_beta1=beta1,
            reference_residual_scale=sig_res,
            reference_residual_scale_effective=sig_res_eff,
            reference_info_gain=info_gain,
            loh_density_mode=loh_density_mode,
            physical_phase_used=bool(dual and physical_transitions is not None),
            paralog_snp_mask_applied=bool(snp_mask_spans),
            measured_alleles_sites_masked=int(n_ma_sites_masked),
            callable_site_het_rate=q_site_het,
            callable_site_loh_rate=q_site_loh,
            n_active_genes=int(n_act),
            note="Exploratory clonal HMM; whole-genome doubling (2N vs 4N) is unidentifiable without an external reference.",
        ),
    )


def _map_clonal_state_label(state: str, kind: str) -> str:
    if kind == "counts":
        return {"loss": "1", "neutral": "2", "gain": "3"}.get(state, state)
    return state


def _segment_anchor_mode(row, *, has_anc_col: bool) -> str | None:
    """Classify whether a clonal HMM segment should de-bias a cohort self-reference.

    Returns ``"ancestral"`` when the segment passes ancestral corroboration (or
    no corroboration column is present), ``"majority_dosage"`` when ancestral
    corroboration was rejected because a subclonal subset diverged on top of a
    clonal background yet a strict majority of informative barcodes support the
    altered state and the observed cohort dosage lies strictly closer (in
    log-space) to ``expected_fold`` than to ``1.0``, or ``None`` otherwise.
    """
    fold = float(row.expected_fold)
    if not np.isfinite(fold) or fold <= 0.0 or abs(fold - 1.0) < 1e-6:
        return None
    if not has_anc_col or bool(row.ancestral_supported):
        return "ancestral"
    if bool(getattr(row, "bound_sensitive", False)):
        return None
    obs = getattr(row, "obs_dosage", np.nan)
    n_inf = getattr(row, "n_barcodes_informative", 0)
    n_sup = getattr(row, "n_barcodes_supporting", 0)
    n_cnf = getattr(row, "n_barcodes_conflicting", 0)
    if obs is None or not np.isfinite(float(obs)) or float(obs) <= 0.0:
        return None
    n_inf_i = int(n_inf)
    n_sup_i = int(n_sup)
    n_cnf_i = int(n_cnf)
    if n_inf_i < 2 or n_sup_i <= n_cnf_i or 2 * n_sup_i <= n_inf_i:
        return None
    log_obs = float(np.log(float(obs)))
    log_fold = float(np.log(fold))
    if log_obs * log_fold > 0.0 and abs(log_obs - log_fold) < abs(log_obs):
        return "majority_dosage"
    return None


def _debiased_self_ref_calls(grouping, clonal_profile: ClonalProfileResult):
    """Anchor self-reference fractions to clonal_profile folds for subclonal re-scoring.

    Under cohort self-reference, ``r_self[g] ~= f_clonal[g] * r_diploid[g]``.
    Dividing ``r_self[g]`` by ``f_clonal[g]`` on genes inside corroborated
    clonal HMM segments—or segments where a strict majority of barcodes share a
    non-diploid background with matching cohort dosage despite subclonal
    divergence—restores the diploid baseline while leaving diploid (f=1.0) and
    minority-subclonal regions untouched.
    """
    from dataclasses import replace

    from ..grouping.clone_states import _is_self_referenced_grouping
    from ..io.evidence import PreparedDualEvidence

    if not _is_self_referenced_grouping(grouping):
        return None
    segs = clonal_profile.segments
    if (
        segs.empty
        or (np.abs(segs["expected_fold"].to_numpy(dtype=float) - 1.0) < 1e-6).all()
    ):
        return None

    calls = grouping.calls
    prep = calls.prepared
    counts = prep.counts if isinstance(prep, PreparedDualEvidence) else prep
    b = counts.bundle
    ref = np.array(b.reference_fractions, dtype=np.float64, copy=True)
    g_chrom = np.array(
        [normalize_chromosome(str(c)) for c in np.asarray(b.grid.chrom)[b.gene_markers]]
    )
    g_pos0 = np.asarray(b.grid.start, dtype=np.int64)[b.gene_markers] - 1

    has_anc_col = "ancestral_supported" in segs.columns
    changed = False
    for row in segs.itertuples():
        if _segment_anchor_mode(row, has_anc_col=has_anc_col) is None:
            continue
        fold = float(row.expected_fold)
        ch = normalize_chromosome(str(row.chromosome))
        m = (g_chrom == ch) & (g_pos0 >= int(row.start)) & (g_pos0 < int(row.end))
        if m.any():
            ref[m] /= fold
            changed = True
    if not changed:
        return None

    # Preserve exact expected rate on diploid (f=1.0) genes: only rescale ref
    # if dividing by clonal folds pushes ref.sum() above 1.0, and compensate
    # params.mu by +log(new_sum) so rate_g = L * ref_g * exp(mu) is invariant
    # on every f=1.0 gene.
    new_sum = float(ref.sum())
    mu_shift = 0.0
    if new_sum > 1.0:
        ref /= new_sum
        mu_shift = float(np.log(new_sum))

    updated_counts = replace(counts, bundle=replace(b, reference_fractions=ref))
    updated_prep = (
        replace(prep, counts=updated_counts)
        if isinstance(prep, PreparedDualEvidence)
        else updated_counts
    )
    updated_params = (
        replace(calls.parameters, mu=float(calls.parameters.mu) + mu_shift)
        if (calls.parameters is not None and abs(mu_shift) > 0.0)
        else calls.parameters
    )
    updated_calls = replace(
        calls,
        prepared=updated_prep,
        parameters=updated_params,
        state_evidence=None,
    )
    return replace(grouping, calls=updated_calls)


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
            st = _map_clonal_state_label(str(row_c["state"]), kind)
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


def _score_clone_subintervals(
    active_sub_res,
    subinterval_requests: list[tuple[str, int, int]],
) -> dict[tuple[str, int, int], np.ndarray | None]:
    """Score exact per-clone state posteriors on sub-intervals intersecting breakpoints.

    Returns a mapping from ``(chromosome, start, end)`` to an array of shape
    ``(n_groups, n_states)`` or ``None`` if the interval contains no markers.
    """
    from .depth_controls import DepthOptions, DepthWorkspace
    from .joint import JointWorkspace
    from .phase_paths import compress_phase
    from .region_states import _phase_scores, _state_configuration_groups

    if not subinterval_requests:
        return {}

    grouping = active_sub_res.original
    calls = grouping.calls
    b = calls.prepared.bundle
    dual = calls.kind == "dual"
    _, state_groups = _state_configuration_groups(calls.model, dual)
    groups = active_sub_res.groups
    lp = np.log(active_sub_res.state_prior)

    m_chrom = np.array([normalize_chromosome(str(c)) for c in b.grid.chrom])
    m_start = np.asarray(b.grid.start, dtype=np.int64) - 1
    m_end = np.asarray(b.grid.end, dtype=np.int64)

    req_markers: dict[tuple[str, int, int], np.ndarray] = {}
    any_markers = False
    for key in subinterval_requests:
        ch, p0, p1 = key
        ix = np.flatnonzero((m_chrom == ch) & (m_end > p0) & (m_start < p1))
        req_markers[key] = ix
        if len(ix):
            any_markers = True

    if not any_markers or calls.parameters is None:
        return {k: None for k in subinterval_requests}

    sex_meta = (
        calls.metadata.get("sex")
        or getattr(calls.prepared, "provenance", {}).get("sex")
        or {}
    )
    sex_karyotype = sex_meta.get("karyotype") if isinstance(sex_meta, dict) else None
    data = b.prepared(sex_karyotype=sex_karyotype)
    depth_meta = calls.metadata.get("depth_options", {})
    d_opts = DepthOptions(
        outlier_probability=depth_meta.get(
            "outlier_probability",
            calls.metadata.get("depth_outlier_probability", 0.05),
        ),
        outlier_log_sd=depth_meta.get(
            "outlier_log_sd",
            calls.metadata.get("depth_outlier_log_sd", 3.0),
        ),
        likelihood_threads=depth_meta.get("likelihood_threads", 8),
    )
    work = (
        JointWorkspace(
            data,
            calls.model,
            calls.parameters,
            depth_options=d_opts,
            shared_phase=calls.shared_phase,
            phase_paths=calls.phase_paths,
        )
        if dual
        else DepthWorkspace(data, calls.model, d_opts)
    )
    initial = np.asarray(calls.model.initial, dtype=np.float64)
    active_keys = [k for k in subinterval_requests if len(req_markers[k])]
    key_phase = (
        {k: compress_phase(work.phase_transitions, req_markers[k]) for k in active_keys}
        if dual
        else {}
    )

    n_bc = len(b.barcodes)
    n_st = len(state_groups)
    ll_by_key = {k: np.empty((n_bc, n_st), dtype=np.float64) for k in active_keys}

    for i, e in enumerate(work.emissions(calls.parameters)):
        for k in active_keys:
            ix = req_markers[k]
            ll = (
                e[ix].sum(0)
                if not dual
                else _phase_scores(e[ix], key_phase[k], work.phase_initial[ix[0]])
            )
            for s, ids in enumerate(state_groups):
                weights = initial[ids]
                weights = (
                    weights / weights.sum()
                    if weights.sum()
                    else np.ones(len(ids)) / len(ids)
                )
                ll_by_key[k][i, s] = float(logsumexp(ll[ids] + np.log(weights)))
            ll_by_key[k][i] -= float(np.max(ll_by_key[k][i]))

    out: dict[tuple[str, int, int], np.ndarray | None] = {
        k: None for k in subinterval_requests
    }
    for k in active_keys:
        x_k = ll_by_key[k]
        posts = np.empty((len(groups), n_st), dtype=np.float64)
        for gi, g in enumerate(groups):
            ix_g = np.flatnonzero(grouping.groups == g)
            w = x_k[ix_g].sum(0) + lp
            posts[gi] = softmax(w)
        out[k] = posts
    return out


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
    from ..grouping.clone_states import (
        CloneStateCallResult,
        _is_self_referenced_grouping,
        call_clone_states,
    )
    from ..io.stages import CloneGroupingResult

    if not 0.0 < min_loh_mass < 1.0:
        raise ValueError("min_loh_mass must lie in (0, 1)")

    if isinstance(source, CloneStateCallResult):
        cs_res = source
        grouping = source.original
    elif isinstance(source, CloneGroupingResult):
        grouping = source
        cs_res = call_clone_states(grouping, **state_kwargs)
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
    supported_ploidies = (2.0, 3.0) if grouping.calls.kind == "dual" else (2.0,)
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

    raw_df = cs_res.table()
    is_self_ref = _is_self_referenced_grouping(grouping)

    # Optionally re-score subclonal rows using clonal-fold-anchored self-reference
    active_sub_res = cs_res
    sub_df = raw_df
    anchored_used = False
    if anchor_subclonal_to_clonal:
        debiased = _debiased_self_ref_calls(grouping, clonal_profile)
        if debiased is not None:
            active_sub_res = call_clone_states(
                debiased, allow_self_ref_clonal=True, **state_kwargs
            )
            sub_df = active_sub_res.table()
            anchored_used = True

    segs = clonal_profile.segments
    kind = clonal_profile.kind

    segs_by_chrom: dict[str, pd.DataFrame] = {}
    if not segs.empty:
        for ch, grp in segs.groupby("chromosome", sort=False):
            segs_by_chrom[normalize_chromosome(str(ch))] = grp

    # Determine per-region variation provenance from Layer-2 probability & clone calls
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

    # Precompute exact half-open intersection partition per unique region_id
    uniq_regions = raw_df[["region_id", "chromosome", "start", "end"]].drop_duplicates()
    region_pieces: dict[str, list[_ClonalPiece]] = {}
    split_subintervals: list[tuple[str, int, int]] = []
    seen_split_keys: set[tuple[str, int, int]] = set()
    assessed_rids = set(raw_df.loc[raw_df["state"].notna(), "region_id"].astype(str))

    for r in uniq_regions.itertuples(index=False):
        rid_s = str(r.region_id)
        ch = normalize_chromosome(str(r.chromosome))
        sub = segs_by_chrom.get(ch)
        pieces = _intersect_clonal_segments(int(r.start), int(r.end), sub, kind)
        region_pieces[rid_s] = pieces
        if rid_s in assessed_rids and len(pieces) > 1:
            for p in pieces:
                key = (ch, p.start, p.end)
                if key not in seen_split_keys:
                    seen_split_keys.add(key)
                    split_subintervals.append(key)

    subinterval_posts = _score_clone_subintervals(active_sub_res, split_subintervals)

    from ..prep.sex_chromosomes import (
        aggregate_haploid_posterior,
        is_haploid_sex_region,
    )

    sex_meta = (
        grouping.calls.metadata.get("sex")
        or getattr(grouping.calls.prepared, "provenance", {}).get("sex")
        or clonal_profile.metadata.get("sex")
        or {}
    )
    sex_karyotype = sex_meta.get("karyotype") if isinstance(sex_meta, dict) else None
    ploidy_int = int(round(grouping_ploidy))

    # Precompute LOH state indices for exact Bayesian conditioning
    sub_labels = active_sub_res.state_labels
    loh_idx = np.array(
        [i for i, lbl in enumerate(sub_labels) if str(lbl).endswith("+0")],
        dtype=np.int64,
    )
    group_to_idx = {int(g): i for i, g in enumerate(active_sub_res.groups)}
    rid_to_idx = {f"R{i + 1:03d}": i for i in range(n_regions)}

    out_rows = []
    n_filled = 0
    n_subclonal = 0
    n_clonal_existing = 0
    n_unassessed = 0
    n_loh_conditioned = 0
    n_loh_conflicts = 0

    for idx_row, raw_row in raw_df.iterrows():
        rid = str(raw_row["region_id"])
        pieces = region_pieces[rid]
        multi = len(pieces) > 1
        ch = normalize_chromosome(str(raw_row["chromosome"]))

        if pd.notna(raw_row["state"]):
            src_row = sub_df.loc[idx_row] if anchored_used else raw_row
            is_sub = region_is_subclonal.get(rid, False)
            row_source = (
                "subclonal"
                if is_sub
                else ("clonal_cohort" if is_self_ref else "clonal_external")
            )
            g_i = group_to_idx.get(int(src_row["group"]))
            r_i = rid_to_idx.get(rid)

            for p_idx, piece in enumerate(pieces, start=1):
                rec = src_row.to_dict()
                rec["region_id"] = f"{rid}.{p_idx}" if multi else rid
                rec["start"] = int(piece.start)
                rec["end"] = int(piece.end)
                eff_k = (
                    sex_karyotype
                    if sex_karyotype is not None
                    else ("XY" if ch in ("chrY", "Y") else None)
                )
                piece_is_hap = is_haploid_sex_region(
                    ch,
                    float(piece.start),
                    float(piece.end),
                    eff_k,
                    baseline_ploidy=ploidy_int,
                )

                if multi:
                    posts_piece = subinterval_posts.get((ch, piece.start, piece.end))
                    if posts_piece is None or g_i is None:
                        rec["state"] = None
                        rec["conditional_support"] = float("nan")
                        rec["call_source"] = "unassessed"
                        rec["clonal_background"] = piece.state
                        rec["clonal_support"] = piece.support
                        rec["clonal_caveat"] = piece.caveat
                        rec["clonal_ancestral_supported"] = piece.ancestral_supported
                        rec["clonal_bound_sensitive"] = bool(piece.bound_sensitive)
                        rec["raw_loh_mass"] = float("nan")
                        rec["loh_conflict"] = False
                        rec["loh_conditioned"] = False
                        out_rows.append(rec)
                        n_unassessed += 1
                        continue
                    p_uncond = posts_piece[g_i]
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

                raw_loh = float("nan")
                loh_conf = False
                loh_cond = False
                bg_is_loh = piece.state is not None and str(piece.state).endswith("+0")

                if (
                    kind == "dual"
                    and not piece_is_hap
                    and len(loh_idx) > 0
                    and p_uncond is not None
                ):
                    raw_loh = float(np.sum(p_uncond[loh_idx]))
                    if bg_is_loh and raw_loh < float(min_loh_mass):
                        loh_conf = True
                        n_loh_conflicts += 1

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
                        rec["state"] = str(sub_labels[best_f])
                        rec["conditional_support"] = float(p_final[best_f])
                        loh_cond = True
                        n_loh_conditioned += 1

                rec["call_source"] = row_source
                rec["clonal_background"] = piece.state
                rec["clonal_support"] = piece.support
                rec["clonal_caveat"] = piece.caveat
                rec["clonal_ancestral_supported"] = piece.ancestral_supported
                rec["clonal_bound_sensitive"] = bool(piece.bound_sensitive)
                rec["raw_loh_mass"] = raw_loh
                rec["loh_conflict"] = bool(loh_conf)
                rec["loh_conditioned"] = bool(loh_cond)
                out_rows.append(rec)
                if row_source == "subclonal":
                    n_subclonal += 1
                else:
                    n_clonal_existing += 1
        else:
            for p_idx, piece in enumerate(pieces, start=1):
                rec = raw_row.to_dict()
                rec["region_id"] = f"{rid}.{p_idx}" if multi else rid
                rec["start"] = int(piece.start)
                rec["end"] = int(piece.end)
                can_fill = piece.state is not None and bool(piece.ancestral_supported)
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
                out_rows.append(rec)
                if can_fill:
                    n_filled += 1
                else:
                    n_unassessed += 1

    out_df = pd.DataFrame(out_rows).reset_index(drop=True)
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
            n_rows_subclonal=int(n_subclonal),
            n_rows_clonal_existing=int(n_clonal_existing),
            n_rows_loh_conditioned=int(n_loh_conditioned),
            n_rows_loh_conflicts=int(n_loh_conflicts),
            n_rows_filled_by_clonal_hmm=int(n_filled),
            n_rows_unassessed=int(n_unassessed),
        ),
    )
