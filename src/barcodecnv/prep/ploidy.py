"""Reference-free HF peak voting. Vote shares are not absolute-ploidy posteriors."""

import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from ..core.genome import DEFAULT_GENOME, get_genome
from ..core.numerics import ploidy as model
from ..io.loading import chromosome_key

LOG = logging.getLogger("barcodecnv")

VOTES = ("2N", "3N", "4N", "abstain")
COLORS = ("#0072B2", "#D55E00", "#CC79A7", "#BBBBBB")


def _autosome_windows(bundle, window_bp=5_000_000, *, genome=DEFAULT_GENOME):
    cent = get_genome(genome).centromere_map
    informative = np.asarray(bundle.expression.sum(axis=1)).ravel() > 0
    gene_markers = bundle.gene_markers[informative]
    gene_chrom = np.asarray(bundle.grid.chrom)[gene_markers]
    gene_pos = ((bundle.grid.start.astype(float) + bundle.grid.end) / 2)[gene_markers]
    locus_chrom = np.asarray(bundle.grid.chrom)[bundle.loci.marker]
    locus_pos = ((bundle.grid.start.astype(float) + bundle.grid.end) / 2)[
        bundle.loci.marker
    ]
    measured = set(gene_chrom) | set(locus_chrom)
    rows = []
    for chrom in dict.fromkeys(bundle.grid.chrom):
        if chrom not in measured or chrom in ("chrX", "chrY"):
            continue
        lp = locus_pos[locus_chrom == chrom]
        gp = gene_pos[gene_chrom == chrom]
        end = int(max(gp.max() if len(gp) else 0, lp.max() if len(lp) else 0)) + 1
        arms = [("whole", 0, end)]
        if chrom in cent:
            lo, hi = cent[chrom]
            arms = [("p", 0, min(lo, end)), ("q", hi, end)]
        for _, left, right in arms:
            for lo in range(left, right, window_bp):
                rows.append(dict(chrom=chrom, start=lo, end=min(lo + window_bp, right)))
    return rows, locus_chrom, locus_pos


@dataclass
class PloidyEstimate:
    """Length-weighted local allele-ratio support, with a parsimonious ploidy hint.

    Balanced signal votes for 2N, but cannot distinguish 1+1 from 2+2.
    LOH/background abstains. No genome-fraction or local confidence cutoff.
    """

    observations: pd.DataFrame
    bins: pd.DataFrame
    metadata: dict

    @property
    def votes(self):
        if self.bins.empty or self.bins.covered_bp.sum() == 0:
            return dict(zip(VOTES, (0.0, 0.0, 0.0, 1.0)))
        values = np.average(
            self.bins[list(VOTES)], axis=0, weights=self.bins.covered_bp
        )
        return dict(zip(VOTES, map(float, values)))

    @property
    def suggested_ploidy(self):
        values = np.array([self.votes[k] for k in VOTES[:3]])
        if not values.any() or np.count_nonzero(np.isclose(values, values.max())) > 1:
            return None
        return int(values.argmax() + 2)

    def observations_table(self):
        return self.observations.copy(deep=True)

    def bins_table(self):
        return self.bins.copy(deep=True)

    def summary(self):
        return dict(
            suggested_ploidy=self.suggested_ploidy, votes=self.votes, **self.metadata
        )

    def plot(self):
        """Show genome-wide votes and individual bins, including abstaining mass."""
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(
            2,
            1,
            figsize=(13, 7),
            layout="constrained",
            gridspec_kw={"height_ratios": [1, 3]},
        )
        left = 0
        bottom = np.zeros(len(self.bins))
        for key, color in zip(VOTES, COLORS):
            value = self.votes[key]
            axes[0].barh([0], [value], left=left, color=color, label=key)
            if value >= 0.04:
                axes[0].text(
                    left + value / 2, 0, f"{value:.1%}", ha="center", va="center"
                )
            left += value
            axes[1].bar(
                np.arange(len(bottom)), self.bins[key], bottom=bottom, color=color
            )
            bottom += self.bins[key].to_numpy(dtype=float)
        axes[0].set(xlim=(0, 1), yticks=[], xlabel="Share of assessed genomic span")
        axes[0].legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.6))
        axes[1].set(ylim=(0, 1), ylabel="Bin vote distribution", xlabel="Genomic bin")
        axes[1].set_xticks(
            np.arange(len(bottom)),
            [
                f"{r.chrom}:{r.start / 1e6:g}–{r.end / 1e6:g}"
                for r in self.bins.itertuples()
            ],
            rotation=90,
            fontsize=7,
        )
        hint = f"{self.suggested_ploidy}N" if self.suggested_ploidy else "unresolved"
        fig.suptitle(
            f"HF soft voting · {self.metadata['bin_width'] / 1e6:g} Mb bins · suggestion: {hint}\n"
            "Vote shares are not ploidy probabilities; balanced 2N and 4N are indistinguishable."
        )
        return fig

    def save(self, out):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
        self.observations.to_csv(out / "observations.tsv", sep="\t", index=False)
        self.bins.to_csv(out / "bins.tsv", sep="\t", index=False)
        (out / "ploidy.json").write_text(
            json.dumps(self.summary(), indent=2, allow_nan=False) + "\n"
        )
        import matplotlib.pyplot as plt

        fig = self.plot()
        fig.savefig(out / "ploidy.png", dpi=180)
        plt.close(fig)
        return out


def _vote_bins(frame, concentration, width):
    local = model.local_log_evidence(
        frame.hf.to_numpy(), frame.effective_reads.to_numpy(), concentration
    )
    # Split windows crossing a voting boundary; conserve both evidence and span.
    groups = {}
    for i, row in enumerate(frame.itertuples()):
        for start in range(int(row.start) // width * width, int(row.end), width):
            lo, hi = max(row.start, start), min(row.end, start + width)
            groups.setdefault((row.chrom, start), []).append(
                (i, lo, hi, (hi - lo) / (row.end - row.start))
            )
    rows = []

    for chrom, start in sorted(
        groups, key=lambda key: (chromosome_key(key[0]), key[1])
    ):
        items = groups[chrom, start]
        ll = sum(local[i] * fraction for i, _, _, fraction in items)
        votes = model.ploidy_votes(ll)
        intervals = sorted(set((lo, hi) for _, lo, hi, _ in items))
        covered, end = 0, -1
        for lo, hi in intervals:
            covered += max(0, hi - max(lo, end))
            end = max(end, hi)
        rows.append(
            dict(
                chrom=chrom,
                start=start,
                end=start + width,
                covered_bp=covered,
                **dict(zip(VOTES, votes)),
            )
        )
    return pd.DataFrame(rows, columns=["chrom", "start", "end", "covered_bp", *VOTES])


def vote_ploidy(observations, *, bin_width=100_000_000):
    """Fit shared peak noise and sum soft votes from effective-count observations."""
    if (
        isinstance(bin_width, bool)
        or not isinstance(bin_width, (int, np.integer))
        or bin_width < 1
    ):
        raise ValueError("bin_width must be a positive integer")
    frame = observations.copy().reset_index(drop=True)
    for key in ("hf", "effective_reads", "start", "end"):
        frame[key] = pd.to_numeric(frame[key])
    valid = (
        np.isfinite(frame.hf)
        & frame.hf.between(0, 1)
        & np.isfinite(frame.effective_reads)
        & (frame.effective_reads >= 10)
        & (frame.end > frame.start)
    )
    frame = frame.loc[valid].reset_index(drop=True)
    metadata = dict(
        bin_width=int(bin_width),
        min_effective_reads=10,
        interpretation="HF peak vote shares, not absolute-ploidy probabilities; balanced signal defaults to 2N",
    )
    bins = pd.DataFrame(columns=["chrom", "start", "end", "covered_bp", *VOTES])
    if frame.empty:
        metadata.update(
            converged=False, message="No qualifying phased allele observations"
        )
    else:
        k, diagnostics = model.fit_peak_noise(
            frame.hf.to_numpy(),
            frame.effective_reads.to_numpy(),
            (frame.end - frame.start).to_numpy(),
        )
        metadata.update(diagnostics)
        if k is not None:
            bins = _vote_bins(frame, k, bin_width)
    return PloidyEstimate(frame, bins, metadata)


def _eligible_cells(original):
    sizes = np.bincount(original.membership, minlength=len(original.barcodes))
    excluded = tuple(np.asarray(original.barcodes)[sizes < 2])
    selected = np.flatnonzero(sizes[original.membership] >= 2)
    b = (
        replace(
            original,
            cell_ids=tuple(original.cell_ids[i] for i in selected),
            barcode_labels=tuple(original.barcode_labels[i] for i in selected),
            libraries=original.libraries[selected],
            expression=original.expression[:, selected],
            h1=original.h1[:, selected],
            h2=original.h2[:, selected],
        )
        if len(selected)
        else None
    )
    return b, excluded


def _phase_windows(bundle, windows, locus_chrom, locus_position):
    """Pool for phase fitting, then collect oriented counts for individual cells."""
    phase_failures = 0
    pool = csr_matrix(
        (
            np.ones(len(bundle.cell_ids)),
            (np.arange(len(bundle.cell_ids)), bundle.membership),
        ),
        shape=(len(bundle.cell_ids), len(bundle.barcodes)),
    )
    h1_by_barcode, h2_by_barcode = (
        (bundle.h1 @ pool).toarray(),
        (bundle.h2 @ pool).toarray(),
    )
    # Only window-by-cell arrays are dense, never the whole locus-by-cell matrix.
    oriented_counts, total_counts, retained = [], [], []
    for window in windows:
        ix = np.flatnonzero(
            (locus_chrom == window["chrom"])
            & (locus_position >= window["start"])
            & (locus_position < window["end"])
        )
        if len(ix) < 3:
            continue
        transitions = model.window_transitions(
            ix, bundle.loci.physical_transitions, bundle.loci.genetic_cm
        )
        phase = model.orient_window(
            h1_by_barcode[ix], h2_by_barcode[ix], bundle.het[ix], transitions
        )
        if phase is None:
            phase_failures += 1
            continue
        good, orient = phase
        loci = ix[good]
        oriented_counts.append(
            np.asarray(
                (
                    bundle.h1[loci].multiply(orient[:, None])
                    + bundle.h2[loci].multiply(1 - orient[:, None])
                ).sum(0)
            ).ravel()
        )
        total_counts.append(
            np.asarray((bundle.h1[loci] + bundle.h2[loci]).sum(0)).ravel()
        )
        retained.append(window)
    return (
        retained,
        np.asarray(oriented_counts, dtype=float),
        np.asarray(total_counts, dtype=float),
        phase_failures,
    )


def _collect_observations(prepared, bundle, bootstraps, seed):
    if bundle is None:
        return [], 0
    windows, chrom, position = _autosome_windows(
        prepared.bundle, genome=prepared.genome
    )
    LOG.info("HF ploidy: fitting shared phase in %d windows", len(windows))
    retained, ycell, ncell, failures = _phase_windows(bundle, windows, chrom, position)
    if not retained:
        return [], failures

    LOG.info("HF ploidy: %d cell bootstraps per barcode", bootstraps)
    rng = np.random.default_rng(seed)
    rows = []
    for i, barcode in enumerate(bundle.barcodes):
        cells = np.flatnonzero(bundle.membership == i)
        n, hf, effective = model.bootstrap_depths(
            ycell[:, cells], ncell[:, cells], bootstraps, rng
        )
        for j, w in enumerate(retained):
            rows.append(
                dict(
                    barcode=barcode,
                    chrom=w["chrom"],
                    start=w["start"],
                    end=w["end"],
                    cells=len(cells),
                    reads=n[j],
                    hf=hf[j],
                    effective_reads=effective[j],
                )
            )
    return rows, failures


def estimate_ploidy(prepared, *, bin_width=100_000_000, bootstraps=128, seed=92009):
    """Infer shared phase in 5 Mb windows, bootstrap cells, then vote in coarse bins.

    Reference and CN state catalogue are not used. Windows exclude centromeres
    and sex chromosomes. Barcodes with fewer than two cells cannot estimate
    sampling variability and are omitted.
    """
    from .evidence import PreparedDualEvidence

    if not isinstance(prepared, PreparedDualEvidence):
        raise TypeError("HF ploidy voting requires PreparedDualEvidence")
    if (
        isinstance(bootstraps, bool)
        or not isinstance(bootstraps, int)
        or bootstraps < 2
    ):
        raise ValueError("bootstraps must be an integer >= 2")
    if isinstance(bin_width, bool) or not isinstance(bin_width, int) or bin_width < 1:
        raise ValueError("bin_width must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    bundle, excluded = _eligible_cells(prepared.bundle)
    rows, phase_failures = _collect_observations(prepared, bundle, bootstraps, seed)
    columns = [
        "barcode",
        "chrom",
        "start",
        "end",
        "cells",
        "reads",
        "hf",
        "effective_reads",
    ]
    LOG.info("HF ploidy: fitting peak noise and genomic votes")
    result = vote_ploidy(pd.DataFrame(rows, columns=columns), bin_width=bin_width)
    result.metadata.update(
        bootstraps=bootstraps,
        seed=seed,
        observation_window_bp=5_000_000,
        phase_confidence=0.9,
        min_heterozygosity=0.9,
        phase_failed_windows=phase_failures,
        excluded_barcodes=list(excluded),
        excluded_chromosomes=["chrX", "chrY"],
    )
    return result
