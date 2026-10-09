"""Observed expression/allele distributions for inspecting ploidy assumptions.

These distributions cannot determine absolute ploidy: normalized expression loses
its absolute scale, and allele ratios are compatible with several copy numbers.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


@dataclass
class PloidyDiagnostics:
    """One row per barcode and discovery window, including unselected windows."""

    observations: pd.DataFrame
    metadata: dict

    def observations_table(self):
        return self.observations.copy(deep=True)

    def plot(self, *, barcode=None):
        """Return histograms and joint densities; never infer a ploidy value."""
        import matplotlib.pyplot as plt

        frame = self.observations
        if barcode is not None:
            if barcode not in set(frame.barcode):
                raise ValueError("barcode is not present in these diagnostics")
            frame = frame[frame.barcode == barcode]
        fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
        weight = frame.end.to_numpy() - frame.start.to_numpy()
        for col, label, color, style in (
            ("self_expression", "Self-centred", "#0072B2", "-"),
            ("reference_expression", "Supplied reference-relative", "#D55E00", "--"),
        ):
            valid = np.isfinite(frame[col])
            if valid.any():
                axes[0, 0].hist(
                    frame.loc[valid, col],
                    bins=50,
                    weights=weight[valid],
                    density=True,
                    histtype="step",
                    color=color,
                    linestyle=style,
                    linewidth=1.5,
                    label=label,
                )
        axes[0, 0].set(
            xlabel="Mean smoothed log₂ relative expression", ylabel="Density"
        )
        if axes[0, 0].get_legend_handles_labels()[0]:
            axes[0, 0].legend()
        hf_ok = np.isfinite(frame.minor_fraction)
        for depth, color, style in (
            (10, "#999999", ":"),
            (50, "#0072B2", "-"),
            (200, "#D55E00", "--"),
        ):
            use = hf_ok & (
                frame.allele_depth >= max(depth, self.metadata["min_alleles"])
            )
            if use.any():
                axes[0, 1].hist(
                    frame.loc[use, "minor_fraction"],
                    bins=np.linspace(0, 0.5, 31),
                    weights=weight[use],
                    density=True,
                    histtype="step",
                    color=color,
                    linestyle=style,
                    linewidth=1.5,
                    label=f"Depth ≥{max(depth, self.metadata['min_alleles'])}: {use.sum()} windows × barcodes",
                )
        for x, label in (
            (0.5, "1:1"),
            (1 / 3, "2:1"),
            (0.25, "3:1"),
            (0, "one allele"),
        ):
            axes[0, 1].axvline(x, color="#888888", lw=0.7)
            axes[0, 1].text(
                x,
                1.01,
                label,
                transform=axes[0, 1].get_xaxis_transform(),
                ha="center",
                fontsize=8,
            )
        axes[0, 1].set(
            xlabel="Folded phase-oriented HF", ylabel="Density", xlim=(-0.01, 0.51)
        )
        if axes[0, 1].get_legend_handles_labels()[0]:
            axes[0, 1].legend(fontsize=8)
        else:
            axes[0, 1].text(
                0.5,
                0.5,
                "No qualifying phased allele observations",
                transform=axes[0, 1].transAxes,
                ha="center",
            )
        for ax, col, title in (
            (axes[1, 0], "self_expression", "Self-centred expression × HF"),
            (
                axes[1, 1],
                "reference_expression",
                "Supplied reference-relative expression × HF",
            ),
        ):
            use = hf_ok & np.isfinite(frame[col])
            if use.any():
                artist = ax.hexbin(
                    frame.loc[use, col],
                    frame.loc[use, "minor_fraction"],
                    C=weight[use] / 1e6,
                    reduce_C_function=np.sum,
                    gridsize=35,
                    mincnt=1,
                    bins="log",
                    cmap="cividis",
                )
                fig.colorbar(artist, ax=ax, label="Mb × barcode (log colour scale)")
            else:
                ax.text(
                    0.5,
                    0.5,
                    "No paired observations",
                    transform=ax.transAxes,
                    ha="center",
                )
            ax.set(
                title=title,
                xlabel="Mean smoothed log₂ relative expression",
                ylabel="Folded HF",
                ylim=(-0.01, 0.51),
            )
            for v in (1 / 3, 0.5):
                ax.axhline(v, color="#777777", lw=0.6, ls="--")
        fig.suptitle(
            "Ploidy diagnostics · observed whole-genome distributions"
            + (f" · {barcode}" if barcode is not None else "")
            + "\nRatios are not unique copy states; balanced data cannot distinguish diploid from balanced WGD."
            + "\nGenomic-span weighting, not read weighting; overlapping smoothing and shared phase make points dependent.",
            fontsize=11,
        )
        return fig


def ploidy_diagnostics(
    discovery, *, min_genes=10, min_alleles=10, min_phase_confidence=0.9
):
    """Summarize all saved discovery windows, not just selected CNA candidates.

    Whole-genome 101-gene smoothing precedes window averaging. HF is pooled only
    over finite shared-phase loci meeting the requested phase confidence, with
    existing heterozygosity weights. No phase is invented for counts-only data.
    Supplied reference fractions are used as-is; inspect their provenance before
    interpreting that panel. No data-dependent normalization estimates ploidy.
    """
    from .smoothing import infercnv_smoothing

    for name, value in (("min_genes", min_genes), ("min_alleles", min_alleles)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < 1
        ):
            raise ValueError(f"{name} must be a positive integer")
    if not np.isfinite(min_phase_confidence) or not 0.5 <= min_phase_confidence <= 1:
        raise ValueError("min_phase_confidence must be between 0.5 and 1")
    b = discovery.prepared.bundle
    windows = discovery.windows
    if not {"chrom", "start", "end"} <= set(windows):
        raise ValueError("discovery windows are required for ploidy diagnostics")
    windows = windows[["chrom", "start", "end"]].drop_duplicates()
    B = len(b.barcodes)
    pool = csr_matrix(
        (np.ones(len(b.cell_ids)), (np.arange(len(b.cell_ids)), b.membership)),
        shape=(len(b.cell_ids), B),
    )
    counts = (b.expression @ pool).toarray()
    libraries = np.asarray(b.libraries @ pool).ravel()
    chrom = np.asarray(b.grid.chrom)
    pos = (b.grid.start.astype(float) + b.grid.end) / 2
    gc, gp = chrom[b.gene_markers], pos[b.gene_markers]
    self_values = np.full(counts.shape, np.nan)
    ref_values = np.full(counts.shape, np.nan)
    if np.all(libraries > 0) and np.all(counts.sum(0) > 0):
        ref = np.median(counts / libraries[None, :], axis=1)
        if ref.sum() > 0:
            ref *= np.median(counts.sum(0)) / ref.sum()
            self_values = infercnv_smoothing(counts, gc, reference=ref)
        covered = b.reference_fractions > 0
        if covered.any() and np.all(counts[covered].sum(0) > 0):
            ref = b.reference_fractions[covered]
            ref = ref * np.median(counts[covered].sum(0)) / ref.sum()
            ref_values[covered] = infercnv_smoothing(
                counts[covered], gc[covered], reference=ref
            )
    phase = getattr(discovery, "shared_phase", None)
    numerator = denominator = None
    if phase is not None:
        valid = np.isfinite(phase) & (
            np.maximum(phase, 1 - phase) >= min_phase_confidence
        )
        weight = b.het * valid
        ph = np.nan_to_num(phase, nan=0.5)
        a, z = (b.h1 @ pool).toarray(), (b.h2 @ pool).toarray()
        numerator = (a * ph[:, None] + z * (1 - ph[:, None])) * weight[:, None]
        denominator = (a + z) * weight[:, None]
    lc, lp = chrom[b.loci.marker], pos[b.loci.marker]
    rows = []
    for w in windows.itertuples(index=False):
        ix = (gc == w.chrom) & (gp >= w.start) & (gp < w.end)

        def mean_valid(values, ix=ix):
            v = values[ix]
            valid = np.isfinite(v)
            n = valid.sum(0)
            return np.divide(
                np.where(valid, v, 0).sum(0),
                n,
                out=np.full(B, np.nan),
                where=n >= min_genes,
            ), n

        self_mean, ng = mean_valid(self_values)
        ref_mean, nr = mean_valid(ref_values)
        n, hf = np.zeros(B), np.full(B, np.nan)
        if numerator is not None:
            ix = (lc == w.chrom) & (lp >= w.start) & (lp < w.end)
            n = denominator[ix].sum(0)
            hf = np.divide(
                numerator[ix].sum(0), n, out=np.full(B, np.nan), where=n >= min_alleles
            )
        for i, barcode in enumerate(b.barcodes):
            rows.append(
                dict(
                    barcode=barcode,
                    chrom=w.chrom,
                    start=w.start,
                    end=w.end,
                    self_expression=self_mean[i],
                    reference_expression=ref_mean[i],
                    genes=int(ng[i]),
                    reference_genes=int(nr[i]),
                    allele_depth=n[i],
                    haplotype_fraction=hf[i],
                    minor_fraction=min(hf[i], 1 - hf[i]),
                )
            )
    return PloidyDiagnostics(
        pd.DataFrame(rows),
        dict(
            min_genes=min_genes,
            min_alleles=min_alleles,
            min_phase_confidence=min_phase_confidence,
            phase_available=phase is not None,
            window_source="all discovery windows",
            expression_smoothing_genes=101,
            weighting="genomic span per barcode",
            interpretation="diagnostic only; not an absolute ploidy estimator",
        ),
    )
