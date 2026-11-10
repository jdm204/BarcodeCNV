"""Experimental multivariate expression segmentation, conditional on discovery.

No clone labels or absolute CN states enter this fit. Diagonal, regularized
bootstrap variances define a predictive loss, not a calibrated Bayes factor.
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .stages import SubclonalRegion


def _prefix(y, precision):
    return tuple(
        np.vstack([np.zeros(y.shape[1]), np.cumsum(x, axis=0)])
        for x in (precision, precision * y, precision * y**2)
    )


def _cost(prefix, left, right):
    w, s, ss = (x[right] - x[left] for x in prefix)
    return 0.5 * np.sum(ss - s**2 / np.maximum(w, 1e-30), axis=-1)


def segment_pattern(y, precision, penalty, minimum):
    """Exact penalized piecewise-constant fit; endpoints index observed bins."""
    n = len(y)
    if n < 2 * minimum:
        return [0, n]
    prefix = _prefix(y, precision)
    best = np.full(n + 1, np.inf)
    previous = np.zeros(n + 1, dtype=int)
    best[0] = -penalty
    for right in range(minimum, n + 1):
        left = np.arange(right - minimum + 1)
        score = best[left] + _cost(prefix, left, right) + penalty
        k = int(np.argmin(score))
        best[right], previous[right] = score[k], left[k]
    cuts = [n]
    while cuts[-1]:
        cuts.append(int(previous[cuts[-1]]))
    return cuts[::-1]


def _mean(y, p):
    return np.sum(y * p, axis=0) / np.maximum(p.sum(axis=0), 1e-30)


def reciprocal_gain(halves, precisions, left, cut, right):
    """Held-out improvement from two training means versus one training mean."""
    gains = []
    for train, test in ((0, 1), (1, 0)):
        y, p = halves[train], precisions[train]
        common = _mean(y[left:right], p[left:right])
        separate = np.vstack(
            [
                np.tile(_mean(y[left:cut], p[left:cut]), (cut - left, 1)),
                np.tile(_mean(y[cut:right], p[cut:right]), (right - cut, 1)),
            ]
        )
        observed, weight = halves[test][left:right], precisions[test][left:right]
        gains.append(
            float(
                0.5
                * np.sum(
                    weight * ((observed - common) ** 2 - (observed - separate) ** 2)
                )
            )
        )
    return gains


def validated_cuts(halves, precisions, penalty, minimum, gain_threshold):
    """Union half-wise proposals, pruning unsupported breaks in their new context."""
    cuts = sorted(
        set(segment_pattern(halves[0], precisions[0], penalty, minimum))
        | set(segment_pattern(halves[1], precisions[1], penalty, minimum))
    )
    rejected = 0
    while len(cuts) > 2:
        gains = [
            reciprocal_gain(halves, precisions, a, b, c)
            for a, b, c in zip(cuts, cuts[1:], cuts[2:])
        ]
        strength = [
            min(g) if min(b - a, c - b) >= minimum else -np.inf
            for (a, b, c), g in zip(zip(cuts, cuts[1:], cuts[2:]), gains)
        ]
        k = int(np.argmin(strength))
        if strength[k] > gain_threshold:
            break
        cuts.pop(k + 1)
        rejected += 1
    diagnostics = {
        b: reciprocal_gain(halves, precisions, a, b, c)
        for a, b, c in zip(cuts, cuts[1:], cuts[2:])
    }
    return cuts, diagnostics, rejected


def _boundary_bootstrap(draws, precision, left, right, minimum, penalty):
    """Localise a break conditional on its two neighbouring accepted segments."""
    candidates = np.arange(left + minimum, right - minimum + 1)
    locations = []
    for y in draws:
        prefix = _prefix(y, precision)
        gains = (
            _cost(prefix, left, right)
            - _cost(prefix, left, candidates)
            - _cost(prefix, candidates, right)
        )
        k = int(np.argmax(gains))
        if gains[k] > penalty:
            locations.append(int(candidates[k]))
    return locations


def _unrefined_record(seed):
    return dict(
        chromosome=seed.chromosome,
        channel="expression",
        method="barcode_pattern",
        seed_start=seed.start,
        seed_end=seed.end,
        start=seed.start,
        end=seed.end,
        accepted=False,
        reason="no_validated_pattern_segment",
    )


def extend_patterns(data, seeds, options, config):
    """Return seed-overlapping segments, diagnostics, and long barcode profiles."""
    bins, rr, cc = [], [], []
    for chrom in dict.fromkeys(s.chromosome for s in seeds):
        maximum = data.position[data.chrom == chrom].max()
        n = int(maximum // options.bin_bp) + 1
        if n > options.max_bins_per_chromosome:
            raise ValueError(
                "extension bin size creates too many bins; increase bin_bp"
            )
        for j in range(n):
            lo, hi = j * options.bin_bp, (j + 1) * options.bin_bp
            genes = np.flatnonzero(
                (data.chrom == chrom) & (data.position >= lo) & (data.position < hi)
            )
            arm = 0
            for c, a, b in config.centromeres:
                if c == chrom:
                    arm = -1 if lo < b and hi > a else int(lo >= b)
            if len(genes) < options.min_genes or arm < 0:
                continue
            rr.extend([len(bins)] * len(genes))
            cc.extend(genes)
            bins.append((chrom, lo, hi, len(genes), arm))
    if not bins:
        return list(seeds), [_unrefined_record(s) for s in seeds], []
    bins = pd.DataFrame(bins, columns=["chrom", "start", "end", "genes", "arm"])
    agg = csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(len(bins), len(data.chrom)))

    def features(weights):
        y = (agg @ data.feature(*data.pool(weights))) / bins.genes.to_numpy()[:, None]
        # A cohort-wide abundance change is not a subclonal contrast.
        return y - y.mean(axis=1, keepdims=True)

    full = features(data.weights(data.members))
    halves = np.array([features(data.weights(h)) for h in data.halves])
    rng = np.random.default_rng(options.expression_seed)
    draws = np.array(
        [
            [features(data.weights(h, rng=rng)) for _ in range(options.bootstraps)]
            for h in data.halves
        ]
    )
    variance = draws.var(axis=1, ddof=1)
    # Borrow variance per barcode across measured bins, while retaining local noise.
    variance = 0.5 * variance + 0.5 * np.median(variance, axis=1, keepdims=True)
    p = 1 / (variance + options.variance_floor**2)
    p = np.minimum(p, options.precision_cap * np.median(p, axis=1, keepdims=True))
    regions, records, profiles = [], [], []
    for (chrom, _arm), frame in bins.groupby(["chrom", "arm"], sort=False):
        ids = frame.index.to_numpy()
        gaps = frame.start.to_numpy()[1:] - frame.end.to_numpy()[:-1]
        for ix in np.split(ids, np.flatnonzero(gaps > options.pattern_max_gap_bp) + 1):
            bb = bins.loc[ix]
            n = len(ix)
            overlapping = [
                s
                for s in seeds
                if s.chromosome == chrom
                and s.start < bb.end.iloc[-1]
                and s.end > bb.start.iloc[0]
            ]
            if not overlapping:
                continue
            y, precision = halves[:, ix], p[:, ix]
            # BIC-shaped complexity cost; experimental multiplier is recorded.
            penalty = (
                options.pattern_penalty
                * 0.5
                * (len(data.barcodes) - 1)
                * np.log(max(n, 2))
            )
            cuts, gain, rejected = validated_cuts(
                y,
                precision,
                penalty,
                options.pattern_min_bins,
                options.pattern_min_gain,
            )
            boundary = {}
            for a, b, c in zip(cuts, cuts[1:], cuts[2:]):
                locations = _boundary_bootstrap(
                    draws[:, :, ix].reshape(-1, n, len(data.barcodes)),
                    precision.mean(0),
                    a,
                    c,
                    options.pattern_min_bins,
                    penalty,
                )
                coords = bb.start.to_numpy()[locations]
                boundary[b] = dict(
                    ab=gain[b][0],
                    ba=gain[b][1],
                    bootstrap_fraction=len(locations) / (2 * options.bootstraps),
                    bootstrap90=np.quantile(coords, [0.05, 0.95]).tolist()
                    if len(coords)
                    else None,
                    gap_start=int(bb.end.iloc[b - 1]),
                    gap_end=int(bb.start.iloc[b]),
                )
            # With no validated break do not expand a seed to an entire chromosome arm.
            spans = (
                [
                    (
                        a,
                        b,
                        int(bb.start.iloc[a]),
                        int(bb.start.iloc[b]) if b < n else int(bb.end.iloc[b - 1]),
                    )
                    for a, b in zip(cuts, cuts[1:])
                ]
                if len(cuts) > 2
                else []
            )
            for a, b, lo, hi in spans:
                hits = [s for s in overlapping if s.start < hi and s.end > lo]
                if not hits:
                    continue
                regions.append(SubclonalRegion(chrom, lo, hi, channels=("expression",)))
                records.append(
                    dict(
                        chromosome=chrom,
                        channel="expression",
                        method="barcode_pattern",
                        seed_start=min(s.start for s in hits),
                        seed_end=max(s.end for s in hits),
                        start=lo,
                        end=hi,
                        accepted=True,
                        reason="reciprocal_pattern_segmentation",
                        valid_bins=b - a,
                        penalty=penalty,
                        rejected_boundaries=rejected,
                        left_boundary=boundary.get(a),
                        right_boundary=boundary.get(b),
                        seed_count=len(hits),
                    )
                )
            for j in range(n):
                for k, barcode in enumerate(data.barcodes):
                    profiles.append(
                        dict(
                            chrom=chrom,
                            start=int(bb.start.iloc[j]),
                            end=int(bb.end.iloc[j]),
                            genes=int(bb.genes.iloc[j]),
                            channel="expression",
                            method="barcode_pattern",
                            barcode=barcode,
                            expression=float(full[ix[j], k]),
                            half0=float(y[0, j, k]),
                            half1=float(y[1, j, k]),
                            precision0=float(precision[0, j, k]),
                            precision1=float(precision[1, j, k]),
                        )
                    )
    # Retain unrepresented seeds for assessment, without inventing supported extents.
    fitted_regions = tuple(regions)
    for s in seeds:
        if not any(
            r.chromosome == s.chromosome and r.start < s.end and r.end > s.start
            for r in fitted_regions
        ):
            regions.append(s)
            records.append(_unrefined_record(s))
    regions = list(dict.fromkeys(regions))
    return regions, records, [pd.DataFrame(profiles)] if profiles else []
