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
2. **Empirical-Bayes shrunk external-reference fusion (when an external reference
   is attached or supplied — even if Stage-1/Stage-2 fell back to cohort
   self-reference):**
   Fits a heavy-tailed ``Student-t(df=4)`` regression
   ``u_g ~ beta_0 + beta_1 * log(r_ext_g)`` with ``beta_1 in [0, 1]`` on
   autosomal active genes. High-quality references naturally receive
   ``beta_1 -> 1``, mismatched cross-tissue references shrink automatically
   (``beta_1 ~ 0.2–0.7``) while Student-t absorbs outlier marker genes, and
   uninformative references fall back smoothly to ``beta_1 = 0`` (pure
   reference-free NB-detection).
3. **UMI-conditioned Bernoulli het-gene LOH emission + phased gene-unit
   Beta-Binomial allele emission (dual mode):**
   Detects clonal LOH even where homozygous variants were filtered out prior to
   phasing, and scores phased allele counts with a ``Beta(0.5, 0.5)``
   ASE-outlier floor.

``compose_clone_states`` composes these clonal calls onto the disjoint clonal
(non-varying) segments of a self-referenced ``CloneStateCallResult`` while
preserving all subclonal genotype calls intact and annotating each segment's
``call_source`` and ``clonal_background``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import betaln, expit, gammaln, log_ndtr, logsumexp

from ..calling.clonal_screen import _extract_bundle_and_kind
from ..calling.shared_boundaries import HG38_CENTROMERES
from ..io.loading import chromosome as normalize_chromosome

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
    gene_flank_bp: int = 25_000
    nb_dispersion: float | None = None
    ref_expression_weight: float = 0.5
    ref_student_df: float = 4.0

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
        if self.gene_flank_bp < 0:
            raise ValueError("gene_flank_bp must be >= 0")
        if self.nb_dispersion is not None and self.nb_dispersion <= 0:
            raise ValueError("nb_dispersion must be positive or None")
        if not 0.0 < self.ref_expression_weight <= 1.0:
            raise ValueError("ref_expression_weight must lie in (0, 1]")
        if self.ref_student_df <= 1.0:
            raise ValueError("ref_student_df must be > 1")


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
        mask = ~df["is_baseline"]
        if not include_sex:
            mask &= ~df["chromosome"].isin(["chrX", "X"])
        return df[mask].reset_index(drop=True).copy(deep=True)

    def plot(self):
        """Plot genome-wide clonal HMM segments (dosage and dual het-gene track)."""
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
            for row in df.itertuples():
                x0 = offsets[row.chromosome] + float(row.start)
                x1 = offsets[row.chromosome] + float(row.end)
                col = "#999999" if row.is_baseline else colors.get(row.state, "#333333")
                ax1.hlines(row.het_gene_fraction, x0, x1, colors=col, lw=3.2)
            for ch in chroms[1:]:
                ax1.axvline(offsets[ch] - 7.5e6, color="#e0e0e0", lw=0.7)
            ax1.set_ylabel("Het-SNP active-gene fraction")
            ax1.set_ylim(-0.02, 1.02)

        axes[-1].set_xticks(
            [c[1] for c in centers],
            [c[0].replace("chr", "") for c in centers],
            fontsize=8,
        )
        axes[-1].set_xlabel("Chromosome")
        return fig


@dataclass(frozen=True)
class ComposedCloneStatesResult:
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
        base_label = (
            ("1+1" if abs(self.ploidy - 2.0) < 1e-6 else "2+1")
            if self.kind == "dual"
            else str(int(round(self.ploidy)))
        )
        mask = df["state"].notna() & (df["state"] != base_label)
        if not include_sex:
            mask &= ~df["chromosome"].isin(["chrX", "X"])
        return df[mask].reset_index(drop=True).copy(deep=True)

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
    from ..io.evidence import PreparedEvidence
    from ..io.stages import CloneGroupingResult
    from ..prep.reference import FittedReference

    if isinstance(reference, str) and reference.lower() in ("none", "off", "free"):
        return None

    if reference is not None:
        if isinstance(reference, Mapping):
            out = {str(k): float(v) for k, v in reference.items() if float(v) > 0}
            return out or None
        if isinstance(reference, FittedReference):
            out = {
                str(k): float(v) for k, v in reference.profile.items() if float(v) > 0
            }
            return out or None
        if isinstance(reference, CellBundle):
            out = {
                str(g): float(v)
                for g, v in zip(reference.gene_ids, reference.reference_fractions)
                if float(v) > 0
            }
            return out or None
        if isinstance(
            reference, (PreparedEvidence, SharedBoundaryResult, CloneGroupingResult)
        ):
            ref_prep = _extract_prepared(reference)
            if _is_self_referenced_prepared(ref_prep):
                raise ValueError(
                    "reference must be an external reference, not a cohort self-reference"
                )
            b = ref_prep.bundle
            out = {
                str(g): float(v)
                for g, v in zip(b.gene_ids, b.reference_fractions)
                if float(v) > 0
            }
            return out or None
        raise TypeError(
            "reference must be None, 'none', a Mapping[str, float], FittedReference, "
            "CellBundle, or PreparedEvidence/stage result"
        )

    # Auto-detect from source: prefer active external reference, otherwise recover
    # any original external reference preserved prior to self-reference fallback.
    prep = _extract_prepared(source)
    if not _is_self_referenced_prepared(prep):
        b = prep.bundle
        if float(b.reference_fractions.sum()) > 0:
            return {
                str(g): float(v)
                for g, v in zip(b.gene_ids, b.reference_fractions)
                if float(v) > 0
            }

    counts = prep.counts if hasattr(prep, "counts") else prep
    orig_ref = (getattr(counts, "provenance", None) or {}).get(
        "original_external_reference"
    )
    if isinstance(orig_ref, dict) and isinstance(orig_ref.get("profile"), Mapping):
        out = {str(k): float(v) for k, v in orig_ref["profile"].items() if float(v) > 0}
        if out:
            return out
    return None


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


def _fit_left_truncated_normal(u: np.ndarray, u_min: float) -> tuple[float, float]:
    """Exact MLE of (mu, sigma) for X ~ N(mu, sigma^2) left-truncated at u_min."""

    def nll(theta: np.ndarray) -> float:
        mu = float(theta[0])
        log_sig = float(np.clip(theta[1], -3.0, 3.0))
        sig = float(np.exp(log_sig))
        log_pdf = -0.5 * np.log(2.0 * np.pi) - log_sig - 0.5 * ((u - mu) / sig) ** 2
        log_surv = float(log_ndtr((mu - u_min) / sig))
        return -float(np.sum(log_pdf - log_surv))

    init = np.array([float(np.median(u)) - 0.3, np.log(max(float(np.std(u)), 0.4))])
    res = minimize(nll, init, method="BFGS")
    mu = float(res.x[0])
    sig = float(np.exp(np.clip(res.x[1], -3.0, 3.0)))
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


def _fit_het_logistic(log_umi: np.ndarray, has_het: np.ndarray) -> tuple[float, float]:
    """Fit P(has_het = 1 | log_umi) = sigmoid(a + b * log_umi) with tiny L2 prior."""
    if len(log_umi) < 10 or has_het.sum() == 0 or has_het.sum() == len(has_het):
        p = float(np.clip(np.mean(has_het) if len(has_het) else 0.3, 0.05, 0.95))
        return float(np.log(p / (1.0 - p))), 0.0

    def nll(theta: np.ndarray) -> float:
        a, b = float(theta[0]), float(theta[1])
        eta = np.clip(a + b * log_umi, -30.0, 30.0)
        return float(np.sum(np.logaddexp(0.0, eta) - has_het * eta)) + 1e-3 * (
            a * a + b * b
        )

    res = minimize(nll, np.array([-2.0, 0.4]), method="BFGS")
    return float(res.x[0]), float(res.x[1])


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
) -> tuple[float, np.ndarray, np.ndarray]:
    """Run exact Forward-Backward and Viterbi over 2*K (state, phase) HMM states."""
    t_len, k_states, _ = em_c.shape
    m_states = 2 * k_states
    cent = _CENTROMERES.get(chrom)
    cmid = 0.5 * (cent[0] + cent[1]) if cent else -1.0

    trs = np.empty((max(0, t_len - 1), m_states, m_states), dtype=np.float64)
    last_cm = float(cm_c[0]) if has_r_c[0] else None
    for t in range(1, t_len):
        cross_cent = (cmid > 0) and (pos_c[t - 1] < cmid <= pos_c[t])
        sw = (
            -centromere_penalty_scale * switch_penalty
            if cross_cent
            else -switch_penalty
        )
        if has_r_c[t] and last_cm is not None:
            dcm = max(0.0, float(cm_c[t]) - last_cm)
            p_ph = float(
                np.clip(0.5 * (1.0 - np.exp(-0.04 * dcm)) + 0.005, 0.005, 0.45)
            )
        elif has_r_c[t]:
            p_ph = 0.5
        else:
            p_ph = 0.0
        if has_r_c[t]:
            last_cm = float(cm_c[t])
        if cross_cent:
            p_ph = 0.5

        l_same = float(np.log1p(-p_ph)) if p_ph < 1.0 else -1e9
        l_flip = float(np.log(p_ph)) if p_ph > 0.0 else -1e9
        l_diff = sw - float(np.log(max(1, 2 * (k_states - 1))))
        tr = np.full((m_states, m_states), l_diff, dtype=np.float64)
        for k in range(k_states):
            i0, i1 = 2 * k, 2 * k + 1
            tr[i0, i0] = l_same
            tr[i1, i1] = l_same
            tr[i0, i1] = l_flip
            tr[i1, i0] = l_flip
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
    return log_ev, path // 2, post_state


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
    rate with a robust ``Student-t`` regression. Pass ``reference="none"`` to
    force pure reference-free inference.
    """
    if options is None:
        options = ClonalHMMOptions()
    if not isinstance(options, ClonalHMMOptions):
        raise TypeError("options must be a ClonalHMMOptions instance")

    bundle, dual = _extract_bundle_and_kind(source)
    ref_map = _resolve_external_reference_map(source, reference)
    expr = bundle.expression.tocsr()
    n_cells = int(expr.shape[1])
    if n_cells == 0:
        raise ValueError("bundle has no cells")

    mean_x = np.asarray(expr.mean(axis=1), dtype=np.float64).ravel()
    tot_umi = np.asarray(expr.sum(axis=1), dtype=np.float64).ravel()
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
    a_log_umi = np.log1p(tot_umi[act_idx])
    mu0, sig0 = _fit_left_truncated_normal(a_u[a_auto], u_min)
    med_lam_auto = float(np.median(a_lam[a_auto]))

    # Empirical-Bayes shrunk external reference fit (if available and informative)
    use_shrunk_ref = False
    has_ref = np.zeros(len(act_idx), dtype=bool)
    u_pred = np.zeros(len(act_idx), dtype=np.float64)
    beta1 = 0.0
    sig_res = float("nan")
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
                info_gain = (mad_free / max(mad_shrunk, 1e-6)) ** 2
                u_pred[has_ref] = b0_t + b1_t * np.log(r_ext_all[has_ref])
                ref_mode = "shrunk_external"

    # Map SNPs to nearest active gene within +-gene_flank_bp (dual mode)
    n_act = len(act_idx)
    has_het = np.zeros(n_act, dtype=np.float64)
    rep_h1 = np.zeros(n_act, dtype=np.float64)
    rep_h2 = np.zeros(n_act, dtype=np.float64)
    rep_cm = np.zeros(n_act, dtype=np.float64)
    has_rep = np.zeros(n_act, dtype=bool)
    q_het = q_loh = None
    het_a = het_b = float("nan")

    if dual and len(bundle.loci):
        s_chrom = np.array(
            [
                normalize_chromosome(str(c))
                for c in np.asarray(bundle.grid.chrom)[bundle.loci.marker]
            ]
        )
        s_pos = np.asarray(bundle.loci.position, dtype=np.int64)
        s_cm = np.asarray(bundle.loci.genetic_cm, dtype=np.float64)
        h1_t = np.asarray(bundle.h1.sum(axis=1), dtype=np.float64).ravel()
        h2_t = np.asarray(bundle.h2.sum(axis=1), dtype=np.float64).ravel()
        at_t = h1_t + h2_t

        a_starts = g_span_start[act_idx]
        a_ends = g_span_end[act_idx]
        flank = int(options.gene_flank_bp)

        for ch in dict.fromkeys(a_chrom):
            gi = np.flatnonzero(a_chrom == ch)
            si = np.flatnonzero(s_chrom == ch)
            if not len(si):
                continue
            starts = a_starts[gi]
            ends = a_ends[gi]
            p_s = s_pos[si]
            idx = np.searchsorted(starts, p_s, side="right") - 1
            best_depth: dict[int, float] = {}
            for j in range(len(si)):
                p = int(p_s[j])
                i0 = int(idx[j])
                if i0 >= 0:
                    d_l = 0 if p <= ends[i0] else p - int(ends[i0])
                else:
                    d_l = 10**12
                d_r = int(starts[i0 + 1]) - p if (i0 + 1 < len(starts)) else 10**12
                if d_l <= d_r and d_l <= flank:
                    g_local = int(gi[i0])
                elif d_r < d_l and d_r <= flank:
                    g_local = int(gi[i0 + 1])
                else:
                    continue
                has_het[g_local] = 1.0
                d = float(at_t[si[j]])
                if d >= options.min_snp_depth and d > best_depth.get(g_local, 0.0):
                    best_depth[g_local] = d
                    rep_h1[g_local] = h1_t[si[j]]
                    rep_h2[g_local] = h2_t[si[j]]
                    rep_cm[g_local] = s_cm[si[j]]
                    has_rep[g_local] = True

        ch_het = {
            ch: float(has_het[(a_chrom == ch) & a_auto].mean())
            for ch in dict.fromkeys(a_chrom[a_auto])
        }
        med_het = float(np.median(list(ch_het.values())))
        fit_mask = a_auto & np.array(
            [ch_het.get(c, 0.0) >= 0.7 * med_het for c in a_chrom]
        )
        if fit_mask.sum() < 20:
            fit_mask = a_auto
        het_a, het_b = _fit_het_logistic(a_log_umi[fit_mask], has_het[fit_mask])
        q_het = np.clip(expit(het_a + het_b * a_log_umi), 0.02, 0.98)
        q_loh = np.clip(options.loh_snp_rate_ratio * q_het, 0.005, 0.15)

    sw_pen = (
        float(options.switch_penalty)
        if options.switch_penalty is not None
        else (30.0 if dual else (10.0 if use_shrunk_ref else 7.0))
    )

    def _solve_ploidy(states, base_ploidy: float):
        k_states = len(states)
        folds = np.array([s[1] / base_ploidy for s in states], dtype=np.float64)
        log_folds = np.log(folds)
        thetas = np.array([s[2] for s in states], dtype=np.float64)
        is_loh = np.array([s[3] for s in states], dtype=bool)
        log_init = np.log(np.array([s[4] for s in states], dtype=np.float64))
        log_init -= float(logsumexp(log_init))
        base_label = (
            ("1+1" if abs(base_ploidy - 2.0) < 1e-6 else "2+1") if dual else "neutral"
        )

        em = np.zeros((n_act, k_states, 2), dtype=np.float64)
        w_ref = float(options.ref_expression_weight)
        df_t = float(options.ref_student_df)
        for k in range(k_states):
            lf = float(log_folds[k])
            if use_shrunk_ref:
                ll_e = np.empty(n_act, dtype=np.float64)
                ll_e[has_ref] = w_ref * _student_t_ll(
                    a_u[has_ref] - (u_pred[has_ref] + lf), sig_res, df=df_t
                )
                if np.any(~has_ref):
                    ll_e[~has_ref] = _trunc_norm_ll(a_u[~has_ref], mu0, sig0, u_min, lf)
                em[:, k, :] += ll_e[:, None]
            else:
                em[:, k, :] += _trunc_norm_ll(a_u, mu0, sig0, u_min, lf)[:, None]

        if dual and q_het is not None:
            ll_het = has_het * np.log(q_het) + (1.0 - has_het) * np.log1p(-q_het)
            ll_loh = has_het * np.log(q_loh) + (1.0 - has_het) * np.log1p(-q_loh)
            for k in range(k_states):
                em[:, k, :] += (ll_loh if is_loh[k] else ll_het)[:, None]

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
                    em[idx_r, k, 0] += l0
                    em[idx_r, k, 1] += l1

        total_auto_ll = 0.0
        seg_rows = []
        for ch in dict.fromkeys(a_chrom):
            gi = np.flatnonzero(a_chrom == ch)
            if not len(gi):
                continue
            log_ev, st_path, post_st = _forward_backward_viterbi(
                em[gi],
                a_pos[gi],
                rep_cm[gi],
                has_rep[gi],
                log_init,
                chrom=str(ch),
                switch_penalty=sw_pen,
                centromere_penalty_scale=float(options.centromere_penalty_scale),
            )
            if ch not in ("chrX", "X"):
                total_auto_ll += log_ev

            runs = np.r_[0, np.flatnonzero(np.diff(st_path)) + 1, len(gi)]
            for r0, r1 in zip(runs[:-1], runs[1:]):
                k = int(st_path[r0])
                sl = gi[r0:r1]
                st_label = states[k][0]
                s_bp = int(a_pos[sl[0]])
                e_bp = int(a_pos[sl[-1]])
                if use_shrunk_ref and has_ref[sl].any():
                    sl_r = sl[has_ref[sl]]
                    obs_dos = float(np.exp(np.median(a_u[sl_r] - u_pred[sl_r])))
                else:
                    obs_dos = float(np.median(a_lam[sl]) / max(med_lam_auto, 1e-12))
                seg_rows.append(
                    dict(
                        chromosome=str(ch),
                        start=s_bp,
                        end=e_bp,
                        mb=(e_bp - s_bp) / 1e6,
                        n_active_genes=int(len(sl)),
                        state=st_label,
                        copy_number=float(states[k][1]),
                        expected_fold=float(folds[k]),
                        obs_dosage=obs_dos,
                        het_gene_fraction=float(has_het[sl].mean())
                        if dual
                        else float("nan"),
                        n_allele_genes=int(has_rep[sl].sum()) if dual else 0,
                        posterior_support=float(np.mean(post_st[r0:r1, k])),
                        is_baseline=(st_label == base_label),
                        caveat=_segment_caveat(str(ch), s_bp, e_bp),
                    )
                )
        return total_auto_ll, pd.DataFrame(seg_rows)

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
        seg_map: dict[float, pd.DataFrame] = {}
        for pl, st_set in candidates:
            ll_p, seg_p = _solve_ploidy(st_set, pl)
            ev_map[pl] = ll_p
            seg_map[pl] = seg_p
        best_ploidy = max(ev_map, key=lambda p: ev_map[p])
        best_segs = seg_map[best_ploidy]
    else:
        ll_c, best_segs = _solve_ploidy(_STATES_COUNTS, 2.0)
        best_ploidy = 2.0
        ev_map = {2.0: ll_c}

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
            trunc_norm_u_min=u_min,
            reference_mode=ref_mode,
            reference_shrinkage_beta1=beta1,
            reference_residual_scale=sig_res,
            reference_info_gain=info_gain,
            het_logistic_intercept=het_a,
            het_logistic_slope=het_b,
            n_active_genes=int(n_act),
            note="Exploratory clonal HMM; whole-genome doubling (2N vs 4N) is unidentifiable without an external reference.",
        ),
    )


def _map_clonal_state_label(state: str, kind: str) -> str:
    if kind == "counts":
        return {"loss": "1", "neutral": "2", "gain": "3"}.get(state, state)
    return state


def _debiased_self_ref_calls(grouping, clonal_profile: ClonalProfileResult):
    """Anchor self-reference fractions to clonal_profile folds for subclonal re-scoring.

    Under cohort self-reference, ``r_self[g] ~= f_clonal[g] * r_diploid[g]``.
    Dividing ``r_self[g]`` by ``f_clonal[g]`` on genes inside clonal HMM segments
    restores the diploid baseline on non-1+1 clonal backgrounds (e.g. chr11q 2+1,
    chr12q 3+1, chr16p 2+1) while leaving diploid (f=1.0) regions untouched.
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
    g_pos = np.asarray(b.grid.start, dtype=np.int64)[b.gene_markers]

    changed = False
    for row in segs.itertuples():
        fold = float(row.expected_fold)
        if abs(fold - 1.0) < 1e-6 or fold <= 0:
            continue
        ch = normalize_chromosome(str(row.chromosome))
        m = (g_chrom == ch) & (g_pos >= int(row.start)) & (g_pos <= int(row.end))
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


def _intersect_clonal_segments(
    r_start: int,
    r_end: int,
    sub: pd.DataFrame | None,
    kind: str,
) -> list[tuple[int, int, str | None, float, str, float]]:
    """Intersect a clonal region [r_start, r_end] with clonal HMM segments."""
    if sub is None or sub.empty:
        return [(r_start, r_end, None, float("nan"), "", float("nan"))]
    s0 = sub["start"].to_numpy(dtype=np.int64)
    s1 = sub["end"].to_numpy(dtype=np.int64)
    ov = np.minimum(s1, r_end) - np.maximum(s0, r_start)
    hit = np.flatnonzero(ov > 0)
    if not len(hit):
        mids = 0.5 * (s0 + s1)
        rmid = 0.5 * (r_start + r_end)
        j = int(np.argmin(np.abs(mids - rmid)))
        row_c = sub.iloc[j]
        return [
            (
                r_start,
                r_end,
                _map_clonal_state_label(str(row_c["state"]), kind),
                float(row_c["posterior_support"]),
                str(row_c["caveat"]),
                float(row_c["het_gene_fraction"]),
            )
        ]

    pieces: list[tuple[int, int, str | None, float, str, float]] = []
    for k_i, j in enumerate(hit):
        row_c = sub.iloc[int(j)]
        p0 = r_start if k_i == 0 else max(r_start, int(s0[j]))
        p1 = r_end if k_i == len(hit) - 1 else min(r_end, int(s1[j]))
        if p1 <= p0:
            continue
        st = _map_clonal_state_label(str(row_c["state"]), kind)
        supp = float(row_c["posterior_support"])
        cav = str(row_c["caveat"])
        hf = float(row_c["het_gene_fraction"])
        # Merge consecutive pieces with identical clonal state
        if pieces and pieces[-1][2] == st:
            prev = pieces[-1]
            pieces[-1] = (
                prev[0],
                p1,
                st,
                max(prev[3], supp),
                prev[4] or cav,
                min(prev[5], hf) if (np.isfinite(prev[5]) and np.isfinite(hf)) else hf,
            )
        else:
            pieces.append((p0, p1, st, supp, cav, hf))
    return pieces or [(r_start, r_end, None, float("nan"), "", float("nan"))]


def compose_clone_states(
    source,
    *,
    clonal_profile: ClonalProfileResult | None = None,
    reference=None,
    clonal_options: ClonalHMMOptions | None = None,
    anchor_subclonal_to_clonal: bool = True,
    enforce_clonal_loh: bool = True,
    **state_kwargs,
) -> ComposedCloneStatesResult:
    """Compose clonal HMM calls onto the disjoint clonal regions of clone states.

    Accepts either a ``CloneGroupingResult`` or a ``CloneStateCallResult``.
    - **Clonal (non-varying) regions** suppressed under cohort self-reference
      (``state is None``) are intersected with ``clonal_profile.segments`` so
      clonal breakpoints (e.g. ``chr17p`` ``1+0`` vs ``chr17q`` ``1+1``) are
      preserved without being swallowed by longer segments, tagged
      ``call_source = "clonal_hmm"``.
    - **Subclonal / varying regions** retain ``call_source = "subclonal"`` and
      receive ``clonal_background``; when ``anchor_subclonal_to_clonal=True``
      under a self-referenced grouping, their self-reference baseline is
      re-anchored by the clonal HMM's ``expected_fold`` so subclonal clones
      riding on a clonal gain/loss background (e.g. ``chr11q 2+1``, ``chr12q 3+1``)
      are called in absolute rather than relative copy-number states. When
      ``enforce_clonal_loh=True`` in dual mode, subclonal posteriors inside
      high-confidence clonal LOH blocks (``het_gene_fraction <= 0.25`` and
      ``posterior_support >= 0.80``) are conditioned onto the LOH state ladder
      (``*+0``), reflecting Dollo irreversibility of parental haplotype loss.
    """
    from ..grouping.clone_states import CloneStateCallResult, call_clone_states
    from ..io.stages import CloneGroupingResult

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

    if clonal_profile is None:
        clonal_profile = infer_clonal_profile(
            grouping, reference=reference, options=clonal_options
        )
    elif not isinstance(clonal_profile, ClonalProfileResult):
        raise TypeError("clonal_profile must be a ClonalProfileResult or None")

    raw_df = cs_res.table()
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

    # Precompute intersection pieces and dominant clonal background per unique region_id
    uniq_regions = raw_df[["region_id", "chromosome", "start", "end"]].drop_duplicates()
    region_pieces: dict[str, list[tuple[int, int, str | None, float, str, float]]] = {}
    region_dom_bg: dict[str, tuple[str | None, float, str, float]] = {}
    for r in uniq_regions.itertuples(index=False):
        ch = normalize_chromosome(str(r.chromosome))
        sub = segs_by_chrom.get(ch)
        pieces = _intersect_clonal_segments(int(r.start), int(r.end), sub, kind)
        region_pieces[r.region_id] = pieces
        best_p = max(pieces, key=lambda p: p[1] - p[0])
        region_dom_bg[r.region_id] = (best_p[2], best_p[3], best_p[4], best_p[5])

    # Precompute LOH state indices for exact Bayesian conditioning on clonal LOH blocks
    sub_labels = active_sub_res.state_labels
    loh_idx = np.array(
        [i for i, lbl in enumerate(sub_labels) if str(lbl).endswith("+0")],
        dtype=np.int64,
    )
    group_to_idx = {int(g): i for i, g in enumerate(active_sub_res.groups)}
    rid_to_idx = {
        f"R{i + 1:03d}": i for i in range(active_sub_res.probabilities.shape[1])
    }

    out_rows = []
    n_filled = 0
    n_subclonal = 0
    n_loh_conditioned = 0
    for idx_row, raw_row in raw_df.iterrows():
        rid = str(raw_row["region_id"])
        if pd.notna(raw_row["state"]):
            src_row = sub_df.loc[idx_row] if anchored_used else raw_row
            bg_st, bg_supp, bg_cav, bg_het = region_dom_bg[rid]
            rec = src_row.to_dict()
            if (
                enforce_clonal_loh
                and kind == "dual"
                and len(loh_idx) > 0
                and bg_st is not None
                and str(bg_st).endswith("+0")
                and np.isfinite(bg_supp)
                and bg_supp >= 0.80
                and np.isfinite(bg_het)
                and bg_het <= 0.25
            ):
                g_i = group_to_idx.get(int(rec["group"]))
                r_i = rid_to_idx.get(rid)
                if g_i is not None and r_i is not None:
                    p_loh = active_sub_res.probabilities[g_i, r_i, loh_idx]
                    p_sum = float(p_loh.sum())
                    if p_sum > 0.0:
                        best_k = int(np.argmax(p_loh))
                        rec["state"] = str(sub_labels[int(loh_idx[best_k])])
                        rec["conditional_support"] = float(p_loh[best_k] / p_sum)
                    else:
                        rec["state"] = str(bg_st)
                        rec["conditional_support"] = float(bg_supp)
                    n_loh_conditioned += 1
            rec["call_source"] = "subclonal"
            rec["clonal_background"] = bg_st
            rec["clonal_support"] = bg_supp
            rec["clonal_caveat"] = bg_cav
            out_rows.append(rec)
            n_subclonal += 1
        else:
            pieces = region_pieces[rid]
            multi = len(pieces) > 1
            for p_idx, (p0, p1, c_st, c_supp, c_cav, _) in enumerate(pieces, start=1):
                rec = raw_row.to_dict()
                rec["region_id"] = f"{rid}.{p_idx}" if multi else rid
                rec["start"] = int(p0)
                rec["end"] = int(p1)
                rec["state"] = c_st
                rec["conditional_support"] = c_supp
                rec["call_source"] = "clonal_hmm" if c_st is not None else "unassessed"
                rec["clonal_background"] = c_st
                rec["clonal_support"] = c_supp
                rec["clonal_caveat"] = c_cav
                out_rows.append(rec)
                if c_st is not None:
                    n_filled += 1

    out_df = pd.DataFrame(out_rows).reset_index(drop=True)
    return ComposedCloneStatesResult(
        composed=out_df,
        clonal_profile=clonal_profile,
        clone_states=cs_res,
        metadata=dict(
            reference_mode=clonal_profile.metadata.get("reference_mode"),
            ploidy=clonal_profile.ploidy,
            anchored_subclonal_to_clonal=anchored_used,
            enforce_clonal_loh=bool(enforce_clonal_loh),
            n_rows_subclonal=int(n_subclonal),
            n_rows_loh_conditioned=int(n_loh_conditioned),
            n_rows_filled_by_clonal_hmm=int(n_filled),
        ),
    )
