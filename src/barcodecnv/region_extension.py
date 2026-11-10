"""Channel-specific extent fitting for reference-free subclonal seeds.

Expression allows a common outside contrast; allele differences use a zero
outside null. Boundary bootstrap ranges are conditional, not posterior CIs.
"""

import logging
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .discovery import DiscoveryOptions
from .discovery_data import DiscoveryData, InsufficientExpression, partition_modes
from .stages import SubclonalDiscoveryResult, SubclonalRegion

LOG = logging.getLogger("barcodecnv")


@dataclass(frozen=True)
class ExtensionOptions:
    bin_bp: int = 1_000_000
    bootstraps: int = 128
    expression_seed: int = 61008
    allele_seed: int = 61009
    min_genes: int = 5
    min_allele_observations: float = 10.0
    variance_floor: float = 0.02
    precision_cap: float = 4.0
    minimum_mode_barcodes: int = 2
    reciprocal_gain_threshold: float = 0.0
    max_bins_per_chromosome: int = 2000
    expression_method: str = "binary_contrast"
    pattern_penalty: float = 1.0
    pattern_min_bins: int = 2
    pattern_min_gain: float = 0.0
    pattern_max_gap_bp: int = 5_000_000

    def __post_init__(self):
        if self.expression_method not in ("binary_contrast", "barcode_pattern"):
            raise ValueError("unknown expression refinement method")
        if not np.isfinite(self.pattern_min_gain) or self.pattern_min_gain < 0:
            raise ValueError("pattern_min_gain must be finite and nonnegative")
        for name, minimum in [
            ("pattern_min_bins", 2),
            ("pattern_max_gap_bp", 0),
            ("bin_bp", 1),
            ("bootstraps", 2),
            ("expression_seed", 0),
            ("allele_seed", 0),
            ("min_genes", 1),
            ("minimum_mode_barcodes", 1),
            ("max_bins_per_chromosome", 2),
        ]:
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        for name in [
            "min_allele_observations",
            "variance_floor",
            "precision_cap",
            "pattern_penalty",
        ]:
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if (
            not np.isfinite(self.reciprocal_gain_threshold)
            or self.reciprocal_gain_threshold < 0
        ):
            raise ValueError("reciprocal gain threshold must be nonnegative")


def _interval(y, precision, edges, lo, hi, *, zero_outside):
    n = len(y)
    # The discovery window locates an event, not its minimum width. Retain
    # its strongest informative positive-contrast bin while fitting either
    # endpoint freely; otherwise contraction could jump to another event.
    seed = (edges[:-1] < hi) & (edges[1:] > lo) & (precision > 0) & (y > 0)
    if not np.any(seed):
        return None
    strength = np.where(seed, y * np.sqrt(precision), -np.inf)
    anchor = int(np.argmax(strength))
    left, right = np.meshgrid(np.arange(n), np.arange(1, n + 1), indexing="ij")
    keep = (right > left) & (left <= anchor) & (right > anchor)
    left = left[keep]
    right = right[keep]
    mass = np.r_[0, np.cumsum(precision)]
    inside = mass[right] - mass[left]
    outside = mass[-1] - inside
    keep = inside > 0
    if not zero_outside:
        keep &= outside > 0
    left = left[keep]
    right = right[keep]
    inside = inside[keep]
    outside = outside[keep]
    if not len(left):
        return None
    sums = np.r_[0, np.cumsum(precision * y)]
    yi = sums[right] - sums[left]
    yo = sums[-1] - yi
    score = yi**2 / inside
    mu = yi / inside
    other = np.zeros(len(mu)) if zero_outside else yo / outside
    if not zero_outside:
        score += yo**2 / outside
    score[mu <= other] = -np.inf
    if not np.isfinite(score).any():
        return None
    k = int(np.argmax(score))
    ties = np.flatnonzero(np.isclose(score, score[k], rtol=0, atol=1e-8))
    # Do not report unsupported flanks as known extent when scores tie.
    # Keep the complete tie range to expose boundary uncertainty.
    k = int(ties[np.argmin(edges[right[ties]] - edges[left[ties]])])
    return dict(
        start=int(edges[left[k]]),
        end=int(edges[right[k]]),
        inside=float(mu[k]),
        outside=float(other[k]),
        start_range=(int(edges[left[ties]].min()), int(edges[left[ties]].max())),
        end_range=(int(edges[right[ties]].min()), int(edges[right[ties]].max())),
    )


def _precision(draws, valid, options):
    variance = np.var(draws, axis=0, ddof=1) + options.variance_floor**2
    precision = np.where(valid, 1 / variance, 0)
    if valid.any():
        precision = np.minimum(
            precision, np.median(precision[valid]) * options.precision_cap
        )
    return precision


def _edges(maximum, options):
    n = int(np.floor(maximum / options.bin_bp)) + 1
    if n > options.max_bins_per_chromosome:
        raise ValueError("extension bin size creates too many bins; increase bin_bp")
    return np.arange(n + 1) * options.bin_bp


def _record(seed, channel, fit, drawfits, accepted, **extra):
    region = (
        SubclonalRegion(
            seed.chromosome,
            fit["start"],
            fit["end"],
            channels=(channel,),
            start_range=fit["start_range"],
            end_range=fit["end_range"],
        )
        if accepted
        else SubclonalRegion(seed.chromosome, seed.start, seed.end, channels=(channel,))
    )
    boundaries = np.array([[f["start"], f["end"]] for f in drawfits if f is not None])
    diag = dict(
        chromosome=seed.chromosome,
        channel=channel,
        seed_start=seed.start,
        seed_end=seed.end,
        start=region.start,
        end=region.end,
        accepted=accepted,
        bootstrap_successes=len(boundaries),
        bootstrap90=np.quantile(boundaries, [0.05, 0.95], axis=0).tolist()
        if len(boundaries)
        else None,
        **extra,
    )
    return region, diag


def _expression_seeds(discovery):
    # Strongest seed in each contiguous supported run; gaps/centromeres split runs.
    seeds = []
    windows = discovery.windows
    for chromosome in dict.fromkeys(r.chromosome for r in discovery.regions):
        selected = sorted(
            (
                r
                for r in discovery.regions
                if r.chromosome == chromosome and "expression" in r.channels
            ),
            key=lambda r: r.start,
        )
        runs = []
        for r in selected:
            if runs and r.start <= runs[-1][-1].end:
                runs[-1].append(r)
            else:
                runs.append([r])

        def score(r):
            if windows.empty:
                return 0.0
            hit = windows[
                (windows.chrom == r.chromosome)
                & (windows.start == r.start)
                & (windows.end == r.end)
            ]
            return (
                float(hit[["expr_ab", "expr_ba"]].min(axis=1).iloc[0])
                if len(hit)
                else 0.0
            )

        seeds.extend(max(run, key=score) for run in runs)
    return seeds


def _extend_expression(data, seeds, options):
    if not seeds:
        return [], [], []
    rows = []
    rr = []
    cc = []
    for chrom in dict.fromkeys(s.chromosome for s in seeds):
        edges = _edges(data.position[data.chrom == chrom].max(), options)
        for lo, hi in zip(edges[:-1], edges[1:]):
            ix = np.flatnonzero(
                (data.chrom == chrom) & (data.position >= lo) & (data.position < hi)
            )
            rr.extend([len(rows)] * len(ix))
            cc.extend(ix)
            rows.append((chrom, lo, hi, len(ix)))
    bins = pd.DataFrame(rows, columns=["chrom", "start", "end", "genes"])
    agg = csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(len(rows), len(data.chrom)))
    masks = [
        (data.chrom == s.chromosome)
        & (data.position >= s.start)
        & (data.position < s.end)
        for s in seeds
    ]

    def contrasts(weights):
        raw = data.feature(*data.pool(weights))
        y = (agg @ raw) / np.maximum(bins.genes.to_numpy()[:, None], 1)
        wt = data.effective_cells(weights)
        out = []
        for mask in masks:
            lab = partition_modes(raw[mask].mean(0), wt, options.minimum_mode_barcodes)
            out.append(
                np.average(y[:, lab == 1], axis=1, weights=wt[lab == 1])
                - np.average(y[:, lab == 0], axis=1, weights=wt[lab == 0])
            )
        return np.array(out)

    full = contrasts(data.weights(data.members))
    rng = np.random.default_rng(options.expression_seed)
    draws = np.array(
        [
            contrasts(data.weights(data.members, rng=rng))
            for _ in range(options.bootstraps)
        ]
    )
    regions = []
    records = []
    profiles = []
    for j, s in enumerate(seeds):
        ix = np.flatnonzero(bins.chrom == s.chromosome)
        bb = bins.iloc[ix]
        edges = np.r_[bb.start, bb.end.iloc[-1]]
        valid = bb.genes.to_numpy() >= options.min_genes
        p = _precision(draws[:, j, ix], valid, options)
        f = _interval(full[j, ix], p, edges, s.start, s.end, zero_outside=False)
        fits = [
            _interval(v[j, ix], p, edges, s.start, s.end, zero_outside=False)
            for v in draws
        ]
        region, record = _record(
            s,
            "expression",
            f,
            fits,
            f is not None,
            valid_bins=int(valid.sum()),
            reason="fitted" if f is not None else "insufficient_extent_support",
        )
        regions.append(region)
        records.append(record)
        pp = bb.copy()
        pp["channel"] = "expression"
        pp["seed_start"] = s.start
        pp["seed_end"] = s.end
        pp["contrast"] = full[j, ix]
        pp["precision"] = p
        profiles.append(pp)
    LOG.info("Expression extent fitting complete: %s seeds", len(seeds))
    return regions, records, profiles


def _extend_alleles(data, seeds, options, discovery_options):
    if not seeds:
        return [], [], []
    from scipy.stats import betabinom

    from .discovery_phase import Q, emissions, fit, phase

    rng = np.random.default_rng(options.allele_seed)
    b = data.bundle
    full = [data.pool(data.weights(h), alleles=True) for h in data.halves]
    regions = []
    records = []
    profiles = []
    for seed in seeds:
        ix = np.flatnonzero(data.locus_chrom == seed.chromosome)
        si = np.flatnonzero(
            (data.locus_chrom == seed.chromosome)
            & (data.locus_position >= seed.start)
            & (data.locus_position < seed.end)
        )
        if len(si) < discovery_options.min_loci:
            r, d = _record(
                seed, "allele", None, [], False, reason="insufficient_seed_loci"
            )
            regions.append(r)
            records.append(d)
            continue
        edges = _edges(data.locus_position[ix].max(), options)
        n = len(edges) - 1
        which = (data.locus_position[ix] / options.bin_bp).astype(int)
        agg = csr_matrix(
            (np.ones(len(ix)), (which, np.arange(len(ix)))), shape=(n, len(ix))
        )
        tr = data.phase_transitions(ix)
        qs = []
        labels = []
        converged = True
        for a, bb in full:
            _, alt, diag = fit(
                emissions(
                    a[si], bb[si], b.het[si], discovery_options.allele_concentration
                ),
                data.phase_transitions(si),
                seed=discovery_options.seed,
                prior_sd=discovery_options.allele_prior_sd,
                max_iterations=discovery_options.phase_iterations,
            )
            q = Q[alt]
            qs.append(q)
            labels.append(
                partition_modes(
                    q, (a[si] + bb[si]).sum(0), options.minimum_mode_barcodes
                )
            )
            converged &= diag["converged"]

        def profile(pooled, side, ix=ix, qs=qs, tr=tr, agg=agg, labels=labels, n=n):
            a, bb = [v[ix] for v in pooled[side]]
            q = qs[side]
            conc = discovery_options.allele_concentration
            e = np.stack(
                [
                    b.het[ix, None]
                    * betabinom.logpmf(
                        h, a + bb, conc * q[None, :], conc * (1 - q[None, :])
                    )
                    for h in [a, bb]
                ],
                -1,
            ).sum(1)
            _, pp = phase(e, tr)
            a, bb = [v[ix] for v in pooled[1 - side]]
            oriented = (pp[:, 0, None] * a + pp[:, 1, None] * bb) * b.het[ix, None]
            depth = (a + bb) * b.het[ix, None]
            fractions = []
            mass = []
            for g in [0, 1]:
                den = np.asarray(agg @ depth[:, labels[side] == g].sum(1)).ravel()
                num = np.asarray(agg @ oriented[:, labels[side] == g].sum(1)).ravel()
                mass.append(den)
                fractions.append(np.divide(num, den, out=np.zeros(n), where=den > 0))
            return fractions[1] - fractions[0], np.minimum(*mass)

        observed = [profile(full, side) for side in [0, 1]]
        contrast = (observed[0][0] + observed[1][0]) / 2
        valid = (observed[0][1] >= options.min_allele_observations) & (
            observed[1][1] >= options.min_allele_observations
        )
        draws = []
        for _rep in range(options.bootstraps):
            pooled = [
                data.pool(data.weights(half, rng=rng), alleles=True)
                for half in data.halves
            ]
            draws.append((profile(pooled, 0)[0] + profile(pooled, 1)[0]) / 2)
        draws = np.array(draws)
        p = _precision(draws, valid, options)
        f = _interval(contrast, p, edges, seed.start, seed.end, zero_outside=True)
        gains = []
        for side in [0, 1]:
            hf = _interval(
                observed[side][0], p, edges, seed.start, seed.end, zero_outside=True
            )
            if hf is None:
                gains.append(None)
                continue
            pred = np.where(
                (edges[:-1] >= hf["start"]) & (edges[1:] <= hf["end"]),
                hf["inside"],
                0.0,
            )
            gains.append(
                float(
                    0.5
                    * np.sum(
                        p
                        * (
                            observed[1 - side][0] ** 2
                            - (observed[1 - side][0] - pred) ** 2
                        )
                    )
                )
            )
        accepted = bool(
            converged
            and f is not None
            and all(
                v is not None and v > options.reciprocal_gain_threshold for v in gains
            )
        )
        fits = [
            _interval(v, p, edges, seed.start, seed.end, zero_outside=True)
            for v in draws
        ]
        region, record = _record(
            seed,
            "allele",
            f,
            fits,
            accepted,
            valid_bins=int(valid.sum()),
            reciprocal_gains=gains,
            phase_converged=bool(converged),
            reason="fitted" if accepted else "insufficient_reciprocal_extent_support",
        )
        regions.append(region)
        records.append(record)
        profiles.append(
            pd.DataFrame(
                dict(
                    chrom=seed.chromosome,
                    channel="allele",
                    seed_start=seed.start,
                    seed_end=seed.end,
                    start=edges[:-1],
                    end=edges[1:],
                    contrast=contrast,
                    half0=observed[0][0],
                    half1=observed[1][0],
                    precision=p,
                    depth0=observed[0][1],
                    depth1=observed[1][1],
                )
            )
        )
        LOG.info(
            "Allele extent fitting complete: %s:%s-%s",
            seed.chromosome,
            seed.start,
            seed.end,
        )
    return regions, records, profiles


_DEFAULT_OPTIONS = ExtensionOptions()


def extend_regions(discovery, *, options=_DEFAULT_OPTIONS, out=None):
    """Refine seeds in memory, allowing expansion and contraction.

    Return a new result retaining discovery provenance.

    Counts extends expression only. Dual additionally extends HF-only seeds;
    allele extension never requires an expression difference. Empty/insufficient
    inputs retain their seeds. Re-extending an already extended result is rejected.
    Expression bin means, gene thresholds and search extents use the same fixed
    cohort-wide nonzero-gene mask as discovery, including for saved seed results.
    """
    if not isinstance(discovery, SubclonalDiscoveryResult):
        raise TypeError("extend_regions requires a subclonal discovery result")
    if not isinstance(options, ExtensionOptions):
        raise TypeError("options must be ExtensionOptions")
    if "extension_options" in discovery.metadata:
        raise ValueError(
            "extend the original seed result, not an already extended result"
        )
    config = DiscoveryOptions(**discovery.metadata.get("options", {}))
    data = DiscoveryData(discovery.prepared, config.seed)
    metadata = {
        **discovery.metadata,
        "extension_options": asdict(options),
        "extension_uncertainty": "Whole-cell bootstrap conditional on discovery; HF seed fractions/modes fixed. Equal-score ranges retained separately.",
    }
    pattern = options.expression_method == "barcode_pattern"
    if pattern:
        metadata["expression_pattern_refinement"] = {
            "status": "experimental",
            "loss": "diagonal regularized bootstrap-weighted squared prediction error",
            "penalty": "multiplier * 0.5 * (barcodes - 1) * log(measured bins)",
            "validation": "both reciprocal cell-half gains must exceed pattern_min_gain; conditional on discovery and half-wise breakpoint proposals",
            "uncertainty": "local half-cell bootstrap localisation conditional on neighbouring accepted segments; not posterior confidence",
            "seeds": "all expression discovery windows; no binary mode reduction",
        }
    minimum_barcodes = 2 if pattern else 2 * options.minimum_mode_barcodes
    if not discovery.regions or len(data.members) < minimum_barcodes:
        result = replace(
            discovery,
            metadata={
                **metadata,
                "extension_status": "no_seeds"
                if not discovery.regions
                else "insufficient_replicated_barcodes",
            },
        )
    else:
        expression_seeds = (
            [
                replace(r, channels=("expression",))
                for r in discovery.regions
                if "expression" in r.channels
            ]
            if pattern
            else _expression_seeds(discovery)
        )
        expression = [
            r
            for r in expression_seeds
            if np.any(
                (data.chrom == r.chromosome)
                & (data.position >= r.start)
                & (data.position < r.end)
            )
        ]
        seeds_without_genes = [r for r in expression_seeds if r not in expression]
        try:
            if pattern:
                from .pattern_refinement import extend_patterns

                regions, records, profiles = extend_patterns(
                    data, expression, options, config
                )
            else:
                regions, records, profiles = _extend_expression(
                    data, expression, options
                )
        except InsufficientExpression:
            regions = [
                SubclonalRegion(r.chromosome, r.start, r.end, channels=("expression",))
                for r in expression
            ]
            records = [
                dict(
                    chromosome=r.chromosome,
                    channel="expression",
                    seed_start=r.start,
                    seed_end=r.end,
                    start=r.start,
                    end=r.end,
                    accepted=False,
                    reason="insufficient_resampled_expression",
                )
                for r in expression
            ]
            profiles = []
        regions.extend(seeds_without_genes)
        if discovery.kind == "dual":
            allele = [r for r in discovery.regions if "allele" in r.channels]
            ar, ad, ap = _extend_alleles(data, allele, options, config)
            regions += ar
            records += ad
            profiles += ap
        result = replace(
            discovery,
            regions=tuple(regions),
            metadata={**metadata, "extension_status": "complete"},
            extensions=pd.DataFrame(records),
            extension_profiles=pd.concat(profiles, ignore_index=True)
            if profiles
            else pd.DataFrame(),
        )
    if out is not None:
        result.save(out)
    return result
