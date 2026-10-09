"""Reference-free HF peak voting. Vote shares are not absolute-ploidy posteriors."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln, logsumexp, softmax

LOG = logging.getLogger("barcodecnv")

PEAKS = np.array([0.01, 0.25, 1 / 3, 0.5])
VOTES = ("2N", "3N", "4N", "abstain")
COLORS = ("#0072B2", "#D55E00", "#CC79A7", "#BBBBBB")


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


def _kernels(frame, concentration):
    n = frame.effective_reads.to_numpy()[:, None]
    y = frame.hf.to_numpy()[:, None] * n
    a, b = concentration * PEAKS, concentration * (1 - PEAKS)
    peaks = (
        np.logaddexp(betaln(y + a, n - y + b), betaln(n - y + a, y + b))
        - betaln(a, b)
        - np.log(2)
    )
    return np.column_stack([peaks, betaln(y + 1, n - y + 1)[:, 0]])


def _fit_noise(frame):
    weight = (frame.end - frame.start).to_numpy()

    def objective(theta):
        ll = _kernels(frame, np.exp(theta[0])) + np.log(softmax(np.r_[theta[1:], 0.0]))
        return -np.average(logsumexp(ll, axis=1), weights=weight)

    fits = [
        minimize(
            objective,
            np.r_[np.log(k), np.zeros(4)],
            method="L-BFGS-B",
            bounds=[(np.log(5), np.log(5000))] + [(-12, 12)] * 4,
            options={"maxiter": 200, "ftol": 1e-11},
        )
        for k in (20, 100, 500)
    ]
    finite = [r for r in fits if np.isfinite(r.fun) and np.all(np.isfinite(r.x))]
    if not finite:
        return None, {"converged": False, "message": "No finite noise fit"}
    best = min(finite, key=lambda r: r.fun)
    k = float(np.exp(best.x[0]))
    return k, dict(
        concentration=k,
        converged=bool(best.success),
        message=str(best.message),
        objective=float(best.fun),
        at_boundary=bool(k <= 5.01 or k >= 4999),
        starts=[
            dict(
                converged=bool(r.success),
                objective=float(r.fun) if np.isfinite(r.fun) else None,
            )
            for r in fits
        ],
    )


def _vote_bins(frame, concentration, width):
    kernel = _kernels(frame, concentration)
    robust = np.logaddexp(np.log(0.9) + kernel[:, :4], np.log(0.1) + kernel[:, 4, None])
    local = np.column_stack([robust, kernel[:, 4]]) - kernel[:, 4, None]
    # Split windows crossing a voting boundary; conserve both evidence and span.
    groups = {}
    for i, row in enumerate(frame.itertuples()):
        for start in range(int(row.start) // width * width, int(row.end), width):
            lo, hi = max(row.start, start), min(row.end, start + width)
            groups.setdefault((row.chrom, start), []).append(
                (i, lo, hi, (hi - lo) / (row.end - row.start))
            )
    rows = []
    from .loading import chromosome_key

    for chrom, start in sorted(
        groups, key=lambda key: (chromosome_key(key[0]), key[1])
    ):
        items = groups[chrom, start]
        ll = sum(local[i] * fraction for i, _, _, fraction in items)
        p = softmax(
            ll
        )  # Equal local priors; global fitted peak weights are not priors.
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
                **dict(zip(VOTES, (p[3], p[2], p[1], p[0] + p[4]))),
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
        k, diagnostics = _fit_noise(frame)
        metadata.update(diagnostics)
        if k is not None:
            bins = _vote_bins(frame, k, bin_width)
    return PloidyEstimate(frame, bins, metadata)


def estimate_ploidy(prepared, *, bin_width=100_000_000, bootstraps=128, seed=92009):
    """Infer shared phase in 5 Mb windows, bootstrap cells, then vote in coarse bins.

    Reference and CN state catalogue are not used. Windows exclude centromeres
    and sex chromosomes. Barcodes with fewer than two cells cannot estimate
    sampling variability and are omitted.
    """
    from .discovery import DiscoveryOptions, _windows
    from .discovery_data import DiscoveryData
    from .discovery_phase import emissions, fit, phase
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
    data = DiscoveryData(prepared, seed)
    rows, phase_failures = [], 0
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
    if data.bundle is not None:
        b = data.bundle
        windows = _windows(
            data, DiscoveryOptions(excluded_chromosomes=("chrX", "chrY"))
        )
        LOG.info("HF ploidy: fitting shared phase in %d windows", len(windows))
        a, z = data.pool(data.weights(data.members), alleles=True)
        # Only window-by-cell arrays are dense, never the whole locus-by-cell matrix.
        ys, ns, retained = [], [], []
        for w in windows:
            ix = np.flatnonzero(
                (data.locus_chrom == w["chrom"])
                & (data.locus_position >= w["start"])
                & (data.locus_position < w["end"])
            )
            if len(ix) < 3:
                continue
            tr = data.phase_transitions(ix)
            e = emissions(a[ix], z[ix], b.het[ix])
            _, alt, diag = fit(e, tr)
            if not diag["converged"]:
                phase_failures += 1
                continue
            _, pp = phase(e[:, np.arange(len(b.barcodes)), alt].sum(1), tr)
            good = (pp.max(1) >= 0.9) & (b.het[ix] >= 0.9)
            loci = ix[good]
            orient = (pp[good, 0] >= 0.5).astype(float)
            ys.append(
                np.asarray(
                    (
                        b.h1[loci].multiply(orient[:, None])
                        + b.h2[loci].multiply(1 - orient[:, None])
                    ).sum(0)
                ).ravel()
            )
            ns.append(np.asarray((b.h1[loci] + b.h2[loci]).sum(0)).ravel())
            retained.append(w)
        if retained:
            LOG.info("HF ploidy: %d cell bootstraps per barcode", bootstraps)
            ycell, ncell = np.array(ys, dtype=float), np.array(ns, dtype=float)
            rng = np.random.default_rng(seed)
            for barcode, cells in zip(b.barcodes, data.members):
                weights = rng.multinomial(
                    len(cells), np.full(len(cells), 1 / len(cells)), size=bootstraps
                ).T
                y, n = ycell[:, cells].sum(1), ncell[:, cells].sum(1)
                yy, nn = ycell[:, cells] @ weights, ncell[:, cells] @ weights
                hf = np.divide(y, n, out=np.full(len(n), np.nan), where=n > 0)
                draws = np.divide(yy, nn, out=np.full(nn.shape, np.nan), where=nn > 0)
                valid = np.isfinite(draws)
                ct = valid.sum(1)
                mean = np.divide(
                    np.where(valid, draws, 0).sum(1),
                    ct,
                    out=np.zeros(len(n)),
                    where=ct > 0,
                )
                var = np.divide(
                    np.where(valid, (draws - mean[:, None]) ** 2, 0).sum(1),
                    ct - 1,
                    out=np.full(len(n), np.nan),
                    where=ct > 1,
                )
                q = (y + 0.5) / (n + 1)
                effective = np.minimum(
                    n, np.divide(q * (1 - q), var, out=n.copy(), where=var > 0)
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
    LOG.info("HF ploidy: fitting peak noise and genomic votes")
    result = vote_ploidy(pd.DataFrame(rows, columns=columns), bin_width=bin_width)
    result.metadata.update(
        bootstraps=bootstraps,
        seed=seed,
        observation_window_bp=5_000_000,
        phase_confidence=0.9,
        min_heterozygosity=0.9,
        phase_failed_windows=phase_failures,
        excluded_barcodes=list(data.excluded),
        excluded_chromosomes=["chrX", "chrY"],
    )
    return result
