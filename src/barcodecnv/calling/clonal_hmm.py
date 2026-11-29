"""Reference-free clonal HMM with Negative-Binomial detection & phased allele emissions.

Infers large clonal (cohort-shared) copy-number segments directly from a
pure-tumour cohort without a matched external normal reference by combining:

1. **Left-truncated Negative-Binomial detection emission (expression channel):**
   Fits a dataset-specific NB dispersion ``r`` linking per-gene detection rate
   ``p_g = P(X_gc > 0)`` to mean counts ``E[X_gc]`` across autosomal active
   genes (``p_g >= min_cell_fraction``), inverts ``p_g = 1 - (1 + lam/r)^(-r)``
   to obtain the burst-immune log capture rate ``u_g = log(r * ((1 - p_g)^(-1/r) - 1))``,
   fits a left-truncated Gaussian ``N(mu_0, sigma_0^2)`` at ``u_min``, and scores
   each copy-number fold ``f_s = CN_s / B_0`` via exact truncated log-density
   ``log N(u_g | mu_0 + log f_s, sigma_0^2) - log(1 - Phi((u_min - mu_0 - log f_s)/sigma_0))``.
2. **UMI-conditioned Bernoulli het-gene LOH emission (dual mode):**
   Fits ``q_het(g) = sigmoid(a + b * log(1 + UMI_g))`` across heterozygous
   autosomal chromosomes and scores LOH states with depleted rate
   ``q_loh(g) = loh_snp_rate_ratio * q_het(g)``, detecting clonal LOH even when
   homozygous variants were filtered out prior to phasing.
3. **Phased gene-unit Beta-Binomial allele emission (dual mode):**
   Selects the deepest SNP per active gene (``±gene_flank_bp``), scores both
   haplotype orientations under a Beta-Binomial mixture with a ``Beta(0.5, 0.5)``
   ASE-outlier floor, and transitions phase along genetic distance (cM).

In dual mode, exact HMM forward log-evidence compares diploid (``2N``) and
triploid (``3N``) baseline ploidy models automatically unless ``baseline_ploidy``
is fixed. Whole-genome doubling (``2N`` vs ``4N``) remains unidentifiable
without an external reference or DNA ploidy measurement.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import betaln, expit, log_ndtr, logsumexp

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
    """Configuration for reference-free clonal HMM inference."""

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


@dataclass(frozen=True)
class ClonalProfileResult:
    """Reference-free clonal HMM segmentation and ploidy evidence."""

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

        # Build cumulative genome coordinates across chromosomes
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
        ax0.set_ylabel("NB-inverted detection dosage\n(vs autosomal median)")
        ax0.set_title(
            f"Reference-free clonal HMM ({self.kind}, baseline={self.ploidy:.0f}N)"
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

    # Precompute transition matrices per step t = 1..T-1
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

    # Forward + Viterbi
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

    # Backward
    beta = np.zeros((t_len, m_states), dtype=np.float64)
    for t in range(t_len - 2, -1, -1):
        beta[t] = logsumexp(trs[t] + (em_flat[t + 1] + beta[t + 1])[None, :], axis=1)

    log_post = alpha + beta - log_ev
    post_flat = np.exp(log_post)
    post_state = post_flat.reshape(t_len, k_states, 2).sum(axis=2)

    # Viterbi backtrack
    path = np.empty(t_len, dtype=np.int32)
    path[-1] = int(np.argmax(vit))
    for t in range(t_len - 2, -1, -1):
        path[t] = bp[t + 1, path[t + 1]]
    return log_ev, path // 2, post_state


def infer_clonal_profile(
    source,
    *,
    options: ClonalHMMOptions | None = None,
) -> ClonalProfileResult:
    """Infer large clonal CNA segments without a matched normal reference.

    Accepts ``PreparedEvidence``, ``SharedBoundaryResult``, or
    ``CloneGroupingResult``.
    """
    if options is None:
        options = ClonalHMMOptions()
    if not isinstance(options, ClonalHMMOptions):
        raise TypeError("options must be a ClonalHMMOptions instance")

    bundle, dual = _extract_bundle_and_kind(source)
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

    # Fit NB dispersion r_hat from autosomal active genes (non-saturated)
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

        # Fit logistic q_het(log_umi) on heterozygous autosomal chromosomes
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
        else (30.0 if dual else 7.0)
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
        for k in range(k_states):
            em[:, k, :] += _trunc_norm_ll(a_u, mu0, sig0, u_min, float(log_folds[k]))[
                :, None
            ]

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
                        obs_dosage=float(
                            np.median(a_lam[sl]) / max(med_lam_auto, 1e-12)
                        ),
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
            het_logistic_intercept=het_a,
            het_logistic_slope=het_b,
            n_active_genes=int(n_act),
            note="Exploratory reference-free clonal HMM; whole-genome doubling (2N vs 4N) is unidentifiable without an external reference.",
        ),
    )
