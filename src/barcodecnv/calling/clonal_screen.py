"""Diagnostic arm-level clonal screening from active-gene detection & alleles.

Exposed under ``barcodecnv.diagnostics.screen_clonal_arms`` so arm-level
summary measurements (detection rate, heterozygous-site coverage, informative
gene count and allelic imbalance) remain accessible independently of fitting
the primary clonal HMM (``barcodecnv.infer_clonal_profile``). Its
fixed-threshold ``screen_call`` labels are exploratory screening candidates
rather than final copy-number calls.

Without a matched external normal reference, absolute clonal copy-number states
are unidentifiable gene-by-gene. Across whole chromosome arms (typically 80–500
actively expressed genes), however, the Poisson capture rate implied by
per-cell binary gene detection,

    lambda_g = -log(1 - p_det,g),

scales linearly with copy number whilst remaining insensitive to single-cell
transcriptional bursts and hyper-expressed gene-family outliers. In dual mode,
combining this reference-free dosage proxy with gene-unit Beta-Binomial mixture
allelic imbalance (absorbing single-gene ASE outliers) and active-gene-normalised
heterozygous SNP density distinguishes candidate clonal LOH deletions,
copy-neutral LOH, imbalanced gains, imbalanced losses, and odd-ploidy baselines.

This screen is exploratory and arm-level; chromosome-specific gene families
(such as the KRAB-ZNF cluster on ``chr19q``) can shift baseline expression
independently of copy number. Use ``infer_clonal_profile`` and an external
matched normal reference for definitive absolute clonal calls.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import betaln

from ..calling.shared_boundaries import HG38_CENTROMERES
from ..grouping.segment_evidence import _bundle_gene_islands, _locus_unit_spans
from ..io.evidence import PreparedDualEvidence, PreparedEvidence
from ..io.loading import chromosome as normalize_chromosome

_CENTROMERES = {c: (s, e) for c, s, e in HG38_CENTROMERES}
_CAVEATED_ARMS = {
    "chr19q": "KRAB-ZNF cluster lowers active-gene expression in some cell types",
    "chrXp": "sex-chromosome ploidy depends on donor sex and X-inactivation",
    "chrXq": "sex-chromosome ploidy depends on donor sex and X-inactivation",
}


def _arm_of(chrom: str, pos: float) -> str:
    if chrom in _CENTROMERES:
        c_mid = 0.5 * (_CENTROMERES[chrom][0] + _CENTROMERES[chrom][1])
        return f"{chrom}{'p' if pos < c_mid else 'q'}"
    return chrom


def _extract_bundle_and_kind(source):
    from ..calling.shared_boundary_result import SharedBoundaryResult
    from ..io.stages import CloneGroupingResult

    if isinstance(source, CloneGroupingResult):
        prep = source.calls.prepared
    elif isinstance(source, SharedBoundaryResult):
        prep = source.prepared
    elif isinstance(source, PreparedEvidence):
        prep = source
    else:
        raise TypeError(
            "screen_clonal_arms requires PreparedEvidence, SharedBoundaryResult, "
            "or CloneGroupingResult"
        )
    return prep.bundle, isinstance(prep, PreparedDualEvidence)


def _bb_sym_logpmf(
    k: np.ndarray, n: np.ndarray, theta: float, conc: float
) -> np.ndarray:
    """Symmetric Beta-Binomial log-likelihood for unphased counts under (theta, 1-theta)."""
    a = theta * conc
    b = (1.0 - theta) * conc
    c_bin = -np.log(n + 1.0) - betaln(n - k + 1.0, k + 1.0)
    ll1 = c_bin + betaln(k + a, n - k + b) - betaln(a, b)
    ll2 = c_bin + betaln(k + b, n - k + a) - betaln(a, b)
    return np.logaddexp(ll1, ll2) - np.log(2.0)


def _fit_arm_allele_theta(
    k_units: np.ndarray,
    n_units: np.ndarray,
    *,
    conc: float = 25.0,
    p_ase: float = 0.05,
) -> tuple[float, float]:
    """Robust gene-unit Beta-Binomial mixture MLE of arm major-allele fraction.

    Each locus unit contributes one representative SNP (highest total depth) so
    a single multi-SNP gene with strong monoallelic ASE cannot dominate the arm,
    and a ``Beta(0.5, 0.5)`` outlier component with weight ``p_ase`` absorbs
    gene-level ASE outliers. Returns ``(theta_hat, log_likelihood_ratio)``.
    """
    if len(n_units) < 5:
        return float("nan"), 0.0
    c_bin = -np.log(n_units + 1.0) - betaln(n_units - k_units + 1.0, k_units + 1.0)
    ll_ase = c_bin + betaln(k_units + 0.5, n_units - k_units + 0.5) - betaln(0.5, 0.5)
    log_in = float(np.log1p(-p_ase))
    log_out = float(np.log(p_ase))

    def total_ll(theta: float) -> float:
        ll_m = _bb_sym_logpmf(k_units, n_units, theta, conc)
        return float(np.sum(np.logaddexp(log_in + ll_m, log_out + ll_ase)))

    ll0 = total_ll(0.5)
    opt = minimize_scalar(lambda t: -total_ll(t), bounds=(0.5, 0.98), method="bounded")
    return float(opt.x), max(0.0, float(-opt.fun - ll0))


def _representative_unit_counts(
    ms: np.ndarray,
    s_chrom: np.ndarray,
    s_pos: np.ndarray,
    s_markers: np.ndarray,
    h1_tot: np.ndarray,
    h2_tot: np.ndarray,
    at_tot: np.ndarray,
    islands,
    *,
    min_snp_depth: int,
    flank_bp: int = 25_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Select one highest-depth SNP per gene-island (or marker) unit."""
    if not len(ms):
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    if islands is not None:
        ch = normalize_chromosome(str(s_chrom[ms[0]]))
        us, ue = _locus_unit_spans(s_pos[ms], ch, islands, flank_bp=flank_bp)
    else:
        markers = s_markers[ms]
        bounds = np.r_[0, np.flatnonzero(np.diff(markers)) + 1, len(ms)]
        us, ue = bounds[:-1], bounds[1:]
    k_u, n_u = [], []
    for a_i, b_i in zip(us, ue):
        sl = ms[a_i:b_i]
        best = sl[int(np.argmax(at_tot[sl]))]
        if at_tot[best] >= min_snp_depth:
            k_u.append(h1_tot[best])
            n_u.append(at_tot[best])
    return np.asarray(k_u, dtype=np.float64), np.asarray(n_u, dtype=np.float64)


@dataclass(frozen=True)
class ClonalScreenResult:
    """Reference-free arm-level clonal CNA screen."""

    arms: pd.DataFrame
    kind: str
    metadata: dict

    def table(self) -> pd.DataFrame:
        return self.arms.copy(deep=True)

    def candidates(self, *, include_sex: bool = False) -> pd.DataFrame:
        excluded = (
            {"baseline_like"} if include_sex else {"baseline_like", "sex_chromosome"}
        )
        return (
            self.arms[~self.arms["screen_call"].isin(excluded)]
            .reset_index(drop=True)
            .copy(deep=True)
        )

    def plot(self):
        """Plot reference-free arm dosage ratios (and dual allele diagnostics)."""
        import matplotlib.pyplot as plt

        df = self.arms
        if df.empty:
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.text(
                0.5,
                0.5,
                "No chromosome arms met minimum active-gene count",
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
            figsize=(max(12, 0.34 * len(df)), 4.0 * nrows),
            sharex=True,
            layout="constrained",
        )
        axes = np.atleast_1d(axes)
        x = np.arange(len(df))
        colors = {
            "clonal_loh_loss": "#2166ac",
            "clonal_imbalanced_loss": "#4393c3",
            "clonal_balanced_loss_candidate": "#92c5de",
            "clonal_loss_candidate": "#67a9cf",
            "clonal_cn_loh": "#762a83",
            "clonal_imbalanced_gain": "#b2182b",
            "clonal_balanced_gain_candidate": "#f4a582",
            "clonal_gain_candidate": "#ef8a62",
            "clonal_imbalanced_baseline": "#e08214",
            "sex_chromosome": "#bdbdbd",
            "baseline_like": "#999999",
        }
        c_list = [colors.get(s, "#999999") for s in df["screen_call"]]

        ax0 = axes[0]
        ax0.axhline(1.0, color="#444444", lw=0.8, ls="--")
        y = df["dosage_ratio"].to_numpy(dtype=float)
        ylo = np.maximum(0.0, y - df["dosage_ci_low"].to_numpy(dtype=float))
        yhi = np.maximum(0.0, df["dosage_ci_high"].to_numpy(dtype=float) - y)
        ax0.errorbar(
            x,
            y,
            yerr=[ylo, yhi],
            fmt="none",
            ecolor="#666666",
            elinewidth=0.9,
            capsize=2,
            zorder=1,
        )
        ax0.scatter(x, y, c=c_list, s=42, zorder=2, edgecolors="white", linewidths=0.4)
        ax0.set_ylabel("Active-gene dosage ratio\n(-log(1 - det) vs median)")
        regime = self.metadata.get("baseline_allelic_regime", "unavailable")
        title = "Exploratory reference-free clonal arm screen"
        if dual and regime != "unavailable":
            title += f" ({regime})"
        ax0.set_title(title)

        if dual:
            ax1 = axes[1]
            ax1.axhline(0.25, color="#762a83", lw=0.7, ls=":")
            theta = df["allele_theta"].to_numpy(dtype=float)
            snp_d = df["het_snp_density_ratio"].to_numpy(dtype=float)
            ax1.bar(
                x,
                snp_d,
                width=0.55,
                color="#d9d9d9",
                alpha=0.7,
                label="Het SNP density ratio",
            )
            ax1_r = ax1.twinx()
            ax1_r.axhline(0.50, color="#444444", lw=0.8, ls="--")
            ax1_r.axhline(0.67, color="#b2182b", lw=0.7, ls=":")
            ax1_r.scatter(x, theta, c=c_list, s=42, edgecolors="white", linewidths=0.4)
            ax1.set_ylabel("Het SNP / active-gene ratio")
            ax1_r.set_ylabel("Gene-unit allele fraction (theta)")
            ax1_r.set_ylim(0.45, 1.02)

        axes[-1].set_xticks(x, df["arm"].tolist(), rotation=60, ha="right", fontsize=8)
        return fig


def screen_clonal_arms(
    source,
    *,
    min_cell_fraction: float = 0.10,
    min_active_genes: int = 25,
    min_snp_depth: int = 15,
    allele_concentration: float = 25.0,
    ase_outlier_probability: float = 0.05,
    n_bootstrap: int = 200,
    seed: int = 7311,
) -> ClonalScreenResult:
    """Screen chromosome arms for large clonal events without an external reference.

    Uses the Poisson capture rate implied by binary per-cell gene detection
    (``-log(1 - frac_cells)``) across active genes (detected in at least
    ``min_cell_fraction`` of cells), paired in dual mode with gene-unit
    Beta-Binomial mixture allelic imbalance and active-gene-normalised
    heterozygous SNP density.
    """
    if not 0.0 < min_cell_fraction < 1.0:
        raise ValueError("min_cell_fraction must lie in (0, 1)")
    if min_active_genes < 5:
        raise ValueError("min_active_genes must be >= 5")
    if min_snp_depth < 1:
        raise ValueError("min_snp_depth must be >= 1")
    if allele_concentration <= 0:
        raise ValueError("allele_concentration must be positive")
    if not 0.0 <= ase_outlier_probability < 1.0:
        raise ValueError("ase_outlier_probability must lie in [0, 1)")

    bundle, dual = _extract_bundle_and_kind(source)
    expr = bundle.expression.tocsr()
    n_cells = int(expr.shape[1])
    if n_cells == 0:
        raise ValueError("bundle has no cells")
    libs = np.asarray(bundle.libraries, dtype=np.float64)
    tot_lib = float(libs.sum())
    if tot_lib <= 0:
        raise ValueError("bundle has zero total library counts")

    tot_umi = np.asarray(expr.sum(axis=1), dtype=np.float64).ravel()
    frac_cells = np.asarray((expr > 0).sum(axis=1), dtype=np.float64).ravel() / n_cells
    clog_rate = -np.log(1.0 - np.minimum(frac_cells, 1.0 - 0.5 / n_cells))
    cpm = tot_umi / tot_lib * 1e6

    g_chrom = np.asarray(bundle.grid.chrom)[bundle.gene_markers]
    g_pos = np.asarray(bundle.grid.start, dtype=np.float64)[bundle.gene_markers]
    g_arm = np.array([_arm_of(str(c), float(p)) for c, p in zip(g_chrom, g_pos)])

    if dual and len(bundle.loci):
        from ..prep.sex_chromosomes import mask_sex_nonpar_het

        islands = _bundle_gene_islands(bundle)
        s_markers = np.asarray(bundle.loci.marker, dtype=np.int64)
        s_chrom = np.asarray(bundle.grid.chrom)[s_markers]
        s_pos = np.asarray(bundle.loci.position, dtype=np.int64)
        s_arm = np.array([_arm_of(str(c), float(p)) for c, p in zip(s_chrom, s_pos)])
        s_elig = mask_sex_nonpar_het(bundle.het, bundle.grid.chrom, bundle.loci) > 0.0
        h1_tot = np.asarray(bundle.h1.sum(axis=1), dtype=np.float64).ravel()
        h2_tot = np.asarray(bundle.h2.sum(axis=1), dtype=np.float64).ravel()
        h1_tot[~s_elig] = 0.0
        h2_tot[~s_elig] = 0.0
        at_tot = h1_tot + h2_tot
    else:
        islands = None
        s_markers = np.array([], dtype=np.int64)
        s_chrom = np.array([], dtype=object)
        s_pos = np.array([], dtype=np.int64)
        s_arm = np.array([], dtype=object)
        h1_tot = h2_tot = at_tot = np.array([], dtype=np.float64)

    ordered_arms = [
        a for a in dict.fromkeys(g_arm) if not a.startswith(("chrM", "MT", "chrY", "Y"))
    ]

    raw_rows = []
    arm_clog_data = {}
    for arm in ordered_arms:
        m = g_arm == arm
        act = m & (frac_cells >= min_cell_fraction)
        n_act = int(act.sum())
        if n_act < min_active_genes:
            continue
        det_vals = frac_cells[act]
        clog_vals = clog_rate[act]
        cpm_vals = cpm[act]
        arm_clog_data[arm] = clog_vals
        rec = dict(
            arm=arm,
            is_autosome=not arm.startswith(("chrX", "X")),
            n_genes=int(m.sum()),
            n_active_genes=n_act,
            med_det=float(np.median(det_vals)),
            med_clog=float(np.median(clog_vals)),
            med_cpm=float(np.median(cpm_vals)),
        )
        if dual and len(s_arm):
            ms = np.flatnonzero(s_arm == arm)
            k_u, n_u = _representative_unit_counts(
                ms,
                s_chrom,
                s_pos,
                s_markers,
                h1_tot,
                h2_tot,
                at_tot,
                islands,
                min_snp_depth=min_snp_depth,
            )
            theta_hat, allele_llr = _fit_arm_allele_theta(
                k_u,
                n_u,
                conc=float(allele_concentration),
                p_ase=float(ase_outlier_probability),
            )
            rec["n_het_snps"] = int(len(ms))
            rec["het_snp_per_active_gene"] = float(len(ms)) / max(1, n_act)
            rec["n_allele_units"] = int(len(n_u))
            rec["allele_theta"] = theta_hat
            rec["allele_llr"] = allele_llr
        else:
            rec["n_het_snps"] = 0
            rec["het_snp_per_active_gene"] = np.nan
            rec["n_allele_units"] = 0
            rec["allele_theta"] = np.nan
            rec["allele_llr"] = np.nan
        raw_rows.append(rec)

    if not raw_rows:
        return ClonalScreenResult(
            arms=pd.DataFrame(),
            kind="dual" if dual else "counts",
            metadata={"status": "insufficient_active_genes"},
        )

    df = pd.DataFrame(raw_rows)
    auto = df["is_autosome"].to_numpy(dtype=bool)
    if not auto.any():
        auto = np.ones(len(df), dtype=bool)

    auto_med_det = float(np.median(df.loc[auto, "med_det"]))
    auto_med_clog = float(np.median(df.loc[auto, "med_clog"]))
    auto_med_cpm = float(np.median(df.loc[auto, "med_cpm"]))
    df["active_det_ratio"] = df["med_det"] / max(auto_med_det, 1e-12)
    df["active_cpm_ratio"] = df["med_cpm"] / max(auto_med_cpm, 1e-12)
    df["dosage_ratio"] = df["med_clog"] / max(auto_med_clog, 1e-12)

    # Gene-level bootstrap 95% CI on dosage_ratio
    rng = np.random.default_rng(seed)
    ci_lo, ci_hi = [], []
    for arm in df["arm"]:
        clog_v = arm_clog_data[arm]
        n_v = len(clog_v)
        idx = rng.integers(0, n_v, size=(n_bootstrap, n_v))
        b_dos = np.median(clog_v[idx], axis=1) / max(auto_med_clog, 1e-12)
        ci_lo.append(float(np.quantile(b_dos, 0.025)))
        ci_hi.append(float(np.quantile(b_dos, 0.975)))
    df["dosage_ci_low"] = ci_lo
    df["dosage_ci_high"] = ci_hi

    # Robust z-score across autosomal arms in log space
    log_dos = np.log(np.maximum(df["dosage_ratio"].to_numpy(dtype=float), 1e-6))
    auto_ld = log_dos[auto]
    ld_med = float(np.median(auto_ld))
    ld_mad = float(1.4826 * np.median(np.abs(auto_ld - ld_med)))
    df["dosage_z"] = (log_dos - ld_med) / max(ld_mad, 0.05)

    if dual and df.loc[auto, "het_snp_per_active_gene"].notna().any():
        auto_snp_med = float(np.nanmedian(df.loc[auto, "het_snp_per_active_gene"]))
        df["het_snp_density_ratio"] = df["het_snp_per_active_gene"] / max(
            auto_snp_med, 1e-12
        )
    else:
        df["het_snp_density_ratio"] = np.nan

    # Classify each arm transparently
    allele_statuses = []
    calls = []
    caveats = []
    for row in df.itertuples():
        caveat = _CAVEATED_ARMS.get(row.arm, "")
        caveats.append(caveat)
        if dual:
            snp_r = row.het_snp_density_ratio
            theta = row.allele_theta
            llr = row.allele_llr
            if (np.isfinite(snp_r) and snp_r < 0.25) or (
                np.isfinite(theta) and theta >= 0.85 and llr >= 8.0
            ):
                al_st = "loh"
            elif np.isfinite(theta) and theta >= 0.58 and llr >= 10.0:
                al_st = "imbalanced"
            elif row.n_allele_units >= 5:
                al_st = "balanced"
            else:
                al_st = "sparse"
        else:
            al_st = "unavailable"
        allele_statuses.append(al_st)

        if not row.is_autosome:
            sc = "sex_chromosome"
        elif al_st == "loh":
            if (
                row.dosage_ratio < 0.82
                or row.dosage_ci_high < 0.90
                or row.dosage_z <= -1.6
            ):
                sc = "clonal_loh_loss"
            else:
                sc = "clonal_cn_loh"
        elif al_st == "imbalanced":
            if (
                row.dosage_ratio >= 1.12
                or row.dosage_ci_low > 1.03
                or row.dosage_z >= 1.2
            ):
                sc = "clonal_imbalanced_gain"
            elif (
                row.dosage_ratio <= 0.88
                or row.dosage_ci_high < 0.94
                or row.dosage_z <= -1.2
            ):
                sc = "clonal_imbalanced_loss"
            else:
                sc = "clonal_imbalanced_baseline"
        elif dual:
            # Alleles are balanced (or sparse): require strong dosage shift
            if (
                row.dosage_ratio >= 1.25
                and row.dosage_ci_low > 1.12
                and row.dosage_z >= 2.2
            ):
                sc = "clonal_balanced_gain_candidate"
            elif (
                row.dosage_ratio <= 0.72
                and row.dosage_ci_high < 0.82
                and row.dosage_z <= -2.5
            ):
                sc = "clonal_balanced_loss_candidate"
            else:
                sc = "baseline_like"
        else:
            if row.dosage_ci_high < 0.82 and row.dosage_z <= -2.3:
                sc = "clonal_loss_candidate"
            elif row.dosage_ci_low > 1.15 and row.dosage_z >= 2.0:
                sc = "clonal_gain_candidate"
            else:
                sc = "baseline_like"
        calls.append(sc)

    df["allele_status"] = allele_statuses
    df["screen_call"] = calls
    df["caveat"] = caveats

    # Infer cohort baseline allelic regime from baseline-dosage autosomal arms
    if dual:
        base_m = (
            auto
            & (df["dosage_ratio"] >= 0.88)
            & (df["dosage_ratio"] <= 1.15)
            & df["allele_status"].isin(["balanced", "imbalanced"])
        )
        if base_m.any():
            base_imb_frac = float(
                (df.loc[base_m, "allele_status"] == "imbalanced").mean()
            )
            regime = "odd_ploidy_like" if base_imb_frac >= 0.45 else "even_ploidy_like"
        else:
            base_imb_frac = float("nan")
            regime = "undetermined"
    else:
        base_imb_frac = float("nan")
        regime = "unavailable"

    out_cols = [
        "arm",
        "n_genes",
        "n_active_genes",
        "active_det_ratio",
        "active_cpm_ratio",
        "dosage_ratio",
        "dosage_ci_low",
        "dosage_ci_high",
        "dosage_z",
        "n_allele_units",
        "het_snp_density_ratio",
        "allele_theta",
        "allele_llr",
        "allele_status",
        "screen_call",
        "caveat",
    ]
    return ClonalScreenResult(
        arms=df[out_cols].reset_index(drop=True),
        kind="dual" if dual else "counts",
        metadata=dict(
            min_cell_fraction=float(min_cell_fraction),
            min_active_genes=int(min_active_genes),
            min_snp_depth=int(min_snp_depth),
            allele_concentration=float(allele_concentration),
            ase_outlier_probability=float(ase_outlier_probability),
            n_bootstrap=int(n_bootstrap),
            autosomal_median_det=auto_med_det,
            autosomal_median_clog=auto_med_clog,
            autosomal_median_cpm=auto_med_cpm,
            autosomal_log_dosage_mad=ld_mad,
            baseline_imbalanced_fraction=base_imb_frac,
            baseline_allelic_regime=regime,
            note="Exploratory reference-free arm-level screen; use an external matched normal reference for definitive absolute clonal calls.",
        ),
    )
