"""Reference-free subclonal seeds from reciprocal cell-half prediction."""

import logging
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.linalg import helmert

from .discovery_data import DiscoveryData, InsufficientExpression
from .evidence import PreparedCountsEvidence, PreparedDualEvidence
from .genome_partitions import HG38_CENTROMERES
from .stages import (
    CountsSubclonalDiscoveryResult,
    DualSubclonalDiscoveryResult,
    SubclonalRegion,
)

LOG = logging.getLogger("barcodecnv")


@dataclass(frozen=True)
class DiscoveryOptions:
    expression_method: str = "window_mean"
    smoothing_genes: int = 101
    smoothing_stride: int = 10
    smoothing_gap_bp: int = 5_000_000
    window_bp: int = 5_000_000
    bootstraps: int = 64
    # Per half; None allows twice the requested number of valid draws.
    max_bootstrap_attempts: int | None = None
    seed: int = 41001
    expression_threshold: float = 3.0
    allele_threshold: float = 10.0
    min_genes: int = 10
    min_loci: int = 3
    covariance_floor: float = 0.05
    covariance_shrinkage: float = 0.8
    covariance_borrowing: float = 20.0
    expression_prior_sd: float = 0.2
    allele_concentration: float = 20.0
    allele_prior_sd: float = 1.5
    phase_iterations: int = 60
    confirm_expression_hf: bool = True
    hf_confirmation_widths: tuple[int, ...] = (5_000_000, 10_000_000, 20_000_000)
    hf_minimum_mode_barcodes: int = 2
    centromeres: tuple = HG38_CENTROMERES
    excluded_chromosomes: tuple[str, ...] = ("chrY",)

    def __post_init__(self):
        if self.expression_method not in ("window_mean", "smoothed"):
            raise ValueError("expression_method must be window_mean or smoothed")
        for name in ("smoothing_genes", "smoothing_stride", "smoothing_gap_bp"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.smoothing_genes % 2 != 1:
            raise ValueError("smoothing_genes must be odd")
        for key, minimum in [
            ("window_bp", 1),
            ("bootstraps", 2),
            ("min_genes", 1),
            ("min_loci", 1),
            ("phase_iterations", 1),
            ("hf_minimum_mode_barcodes", 1),
            ("seed", 0),
        ]:
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}")
        attempts = self.max_bootstrap_attempts
        if attempts is not None and (
            isinstance(attempts, bool)
            or not isinstance(attempts, int)
            or attempts < self.bootstraps
        ):
            raise ValueError("max_bootstrap_attempts must be an integer >= bootstraps")
        for key in [
            "expression_threshold",
            "allele_threshold",
            "covariance_floor",
            "covariance_borrowing",
            "expression_prior_sd",
            "allele_concentration",
            "allele_prior_sd",
        ]:
            if not np.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if not 0 <= self.covariance_shrinkage < 1:
            raise ValueError("covariance shrinkage must be in [0,1)")
        if not isinstance(self.confirm_expression_hf, bool):
            raise ValueError("confirm_expression_hf must be boolean")
        widths = tuple(self.hf_confirmation_widths)
        if any(isinstance(w, bool) or not isinstance(w, int) or w < 1 for w in widths):
            raise ValueError("HF confirmation widths must be positive integers")
        object.__setattr__(self, "hf_confirmation_widths", widths)
        cent = tuple(tuple(row) for row in self.centromeres)
        if any(len(row) != 3 for row in cent):
            raise ValueError("invalid centromere interval")
        if len({row[0] for row in cent}) != len(cent):
            raise ValueError("duplicate centromere chromosome")
        for row in cent:
            if (
                len(row) != 3
                or not isinstance(row[0], str)
                or not all(
                    isinstance(v, int) and not isinstance(v, bool) for v in row[1:]
                )
                or not 0 <= row[1] < row[2]
            ):
                raise ValueError("invalid centromere interval")
        object.__setattr__(self, "centromeres", cent)
        object.__setattr__(
            self, "excluded_chromosomes", tuple(self.excluded_chromosomes)
        )


def _covariance(boot, neff, cells, options):
    covariance = np.atleast_2d(np.cov(boot, rowvar=False))
    variance = np.diag(covariance)
    eligible = cells >= 5
    if eligible.sum() < 2:
        eligible = np.ones(len(variance), bool)
    borrowed = np.median(variance[eligible] * neff[eligible]) / neff
    target = (
        np.maximum(
            variance,
            borrowed
            * options.covariance_borrowing
            / (neff + options.covariance_borrowing),
        )
        + options.covariance_floor**2
    )
    return options.covariance_shrinkage * covariance + np.diag(
        target - options.covariance_shrinkage * variance
    )


def _normal_score(y, covariance):
    sign, logdet = np.linalg.slogdet(covariance)
    if sign <= 0:
        raise ArithmeticError("non-positive expression covariance")
    return -0.5 * (
        y @ np.linalg.solve(covariance, y) + logdet + len(y) * np.log(2 * np.pi)
    )


def _expression_score(y, covariance, test, test_covariance, prior_sd):
    prior = prior_sd**2 * np.eye(len(y))
    posterior = np.linalg.inv(np.linalg.inv(prior) + np.linalg.inv(covariance))
    mean = posterior @ np.linalg.solve(covariance, y)
    return float(
        _normal_score(test - mean, test_covariance + posterior)
        - _normal_score(test, test_covariance)
    )


def _windows(data, options):
    cent = {c: (lo, hi) for c, lo, hi in options.centromeres}
    rows = []
    # Loci still define discovery windows when a chromosome has no informative
    # expression genes (including an entirely expression-free dual dataset).
    measured = set(data.chrom) | set(data.locus_chrom)
    for chrom in dict.fromkeys(data.bundle.grid.chrom):
        if chrom not in measured:
            continue
        if chrom in options.excluded_chromosomes:
            continue
        locus = data.locus_position[data.locus_chrom == chrom]
        genes = data.position[data.chrom == chrom]
        end = (
            int(
                max(
                    genes.max() if len(genes) else 0,
                    locus.max() if len(locus) else 0,
                )
            )
            + 1
        )
        arms = [("whole", 0, end)]
        if chrom in cent:
            lo, hi = cent[chrom]
            arms = [("p", 0, min(lo, end)), ("q", hi, end)]
        for arm, left, right in arms:
            for lo in range(left, right, options.window_bp):
                rows.append(
                    dict(
                        chrom=chrom,
                        arm=arm,
                        start=lo,
                        end=min(lo + options.window_bp, right),
                    )
                )
    return rows


_DEFAULT_OPTIONS = DiscoveryOptions()


def discover_subclonal(prepared, *, options=_DEFAULT_OPTIONS, out=None):
    """Identify reference-free seed regions, without fitting absolute CN states.

    Barcodes with fewer than two cells cannot be split into independent halves
    and are omitted from detection only, with their IDs recorded. They remain
    in prepared evidence for later calling. Expression means, gene counts and
    search extents exclude genes with zero counts across the whole input cohort;
    this mask is fixed before cell splitting or resampling. The prepared evidence
    is retained unchanged. Scores are predictive diagnostics,
    not calibrated significance probabilities. Use extend_regions afterwards.
    """
    if not isinstance(prepared, (PreparedCountsEvidence, PreparedDualEvidence)):
        raise TypeError("discover_subclonal requires prepared counts or dual evidence")
    if not isinstance(options, DiscoveryOptions):
        raise TypeError("options must be DiscoveryOptions")
    data = DiscoveryData(prepared, options.seed)
    result_type = (
        CountsSubclonalDiscoveryResult
        if prepared.kind == "counts"
        else DualSubclonalDiscoveryResult
    )
    metadata = dict(
        options=asdict(options),
        status="complete",
        eligible_barcodes=list(data.barcodes),
        excluded_barcodes=list(data.excluded),
        uncertainty="Reciprocal predictive scores; not calibrated p-values",
    )
    if len(data.members) < 2:
        result = result_type(
            prepared=prepared,
            regions=(),
            metadata={**metadata, "status": "insufficient_replicated_barcodes"},
        )
        if out is not None:
            result.save(out)
        return result
    rows = _windows(data, options)
    if not rows:
        result = result_type(
            prepared=prepared,
            regions=(),
            metadata={**metadata, "status": "no_discovery_windows"},
        )
        if out is not None:
            result.save(out)
        return result
    masks = [
        (data.chrom == r["chrom"])
        & (data.position >= r["start"])
        & (data.position < r["end"])
        for r in rows
    ]
    weights = [data.weights(half) for half in data.halves]
    expression_available = True
    try:
        raw = [data.feature(*data.pool(w)) for w in weights]
        observed = np.array(
            [
                [
                    v[m].mean(0) if m.any() else np.zeros(len(data.members))
                    for m in masks
                ]
                for v in raw
            ]
        )
    except InsufficientExpression:
        expression_available = False
        metadata["expression_status"] = "insufficient_expression_for_centering"
    if expression_available and options.expression_method == "window_mean":
        boot = np.zeros((2, options.bootstraps, len(rows), len(data.members)))
        limit = options.max_bootstrap_attempts or 2 * options.bootstraps
        diagnostics = []
        metadata["expression_bootstrap"] = diagnostics
        for side, half in enumerate(data.halves):
            record = dict(
                half=side + 1,
                requested=options.bootstraps,
                max_attempts=limit,
                attempted=0,
                accepted=0,
                rejected=0,
                rejection_reason="insufficient_expression_for_centering",
            )
            diagnostics.append(record)
            while (
                record["accepted"] < options.bootstraps and record["attempted"] < limit
            ):
                record["attempted"] += 1
                try:
                    v = data.feature(*data.pool(data.weights(half, rng=data.rng)))
                except InsufficientExpression:
                    record["rejected"] += 1
                    continue
                boot[side, record["accepted"]] = [
                    v[m].mean(0) if m.any() else np.zeros(len(data.members))
                    for m in masks
                ]
                record["accepted"] += 1
            if record["accepted"] < options.bootstraps:
                expression_available = False
                metadata["expression_status"] = (
                    "insufficient_valid_expression_bootstraps"
                )
            LOG.info("Subclonal expression bootstrap half %s: %s", side + 1, record)
    h = helmert(len(data.members))
    neff = [
        np.array(
            [
                data.bundle.libraries[ix].sum() ** 2
                / np.square(data.bundle.libraries[ix]).sum()
                for ix in half
            ]
        )
        for half in data.halves
    ]
    sampling = []
    if expression_available and options.expression_method == "window_mean":
        spread = np.std(boot, axis=1, ddof=1)
        for j, (row, mask) in enumerate(zip(rows, masks)):
            if not mask.any():
                continue
            for i, barcode in enumerate(data.barcodes):
                record = dict(
                    barcode=barcode,
                    chromosome=row["chrom"],
                    start=row["start"],
                    end=row["end"],
                    genes=int(mask.sum()),
                    half_difference=float(observed[0, j, i] - observed[1, j, i]),
                )
                for side in (0, 1):
                    ix = data.halves[side][i]
                    record.update(
                        {
                            f"half{side + 1}_expression": float(observed[side, j, i]),
                            f"half{side + 1}_bootstrap_sd": float(spread[side, j, i]),
                            f"half{side + 1}_cells": len(ix),
                            f"half{side + 1}_library": float(
                                data.bundle.libraries[ix].sum()
                            ),
                            f"half{side + 1}_effective_cells": float(neff[side][i]),
                        }
                    )
                sampling.append(record)
        metadata["expression_sampling"] = (
            "Window-mean self-centred expression in each cell half; bootstrap SD "
            "is conditional on that half and usable resamples, before covariance regularization. "
            "One split, correlated windows; not full-pseudobulk error bars."
        )
    smoothed = None
    if options.expression_method == "smoothed":
        from .discovery_smoothed import score_windows

        smoothed, metadata["smoothed_expression"] = score_windows(
            prepared, rows, options
        )
        metadata["expression_sampling"] = (
            "Scan-level diagnostics in smoothed_expression; nominated windows are not event extents."
        )
    allele_data = None
    shared_phase = np.full(len(prepared.bundle.loci), np.nan)
    phase_blocks = []
    if prepared.kind == "dual":
        from .discovery_phase import emissions, fit, predictive
        from .hmm import HMMEngine
        from .phase_paths import PhasePathPosterior

        allele_data = [data.pool(w, alleles=True) for w in weights]
        full_alleles = data.pool(data.weights(data.members), alleles=True)
    regions = []
    for j, (row, mask) in enumerate(zip(rows, masks)):
        ix = np.flatnonzero(
            (data.locus_chrom == row["chrom"])
            & (data.locus_position >= row["start"])
            & (data.locus_position < row["end"])
        )
        row.update(genes=int(mask.sum()), expr_ab=np.nan, expr_ba=np.nan)
        if smoothed is not None:
            row["expr_ab"], row["expr_ba"] = smoothed[j]
        elif expression_available and mask.sum() >= options.min_genes:
            cov = [
                h
                @ _covariance(
                    boot[s, :, j],
                    neff[s],
                    np.array([len(v) for v in data.halves[s]]),
                    options,
                )
                @ h.T
                for s in [0, 1]
            ]
            y = [h @ observed[s, j] for s in [0, 1]]
            row["expr_ab"] = _expression_score(
                y[0], cov[0], y[1], cov[1], options.expression_prior_sd
            )
            row["expr_ba"] = _expression_score(
                y[1], cov[1], y[0], cov[0], options.expression_prior_sd
            )
        expr = min(row["expr_ab"], row["expr_ba"]) >= options.expression_threshold
        hf = False
        if allele_data is not None:
            depth = (full_alleles[0][ix] + full_alleles[1][ix]).sum(0)
            row.update(
                loci=len(ix),
                af_ab=np.nan,
                af_ba=np.nan,
                af_converged=False,
                af_iterations=0,
                phase_entropy=np.nan,
                allele_observations=float(depth.sum()),
                barcodes_with_alleles=int(np.count_nonzero(depth)),
            )
            if len(ix) >= options.min_loci:
                tr = data.phase_transitions(ix)
                em = [
                    emissions(
                        a[ix], b[ix], data.bundle.het[ix], options.allele_concentration
                    )
                    for a, b in allele_data
                ]
                fits = [
                    fit(
                        e,
                        tr,
                        seed=options.seed,
                        prior_sd=options.allele_prior_sd,
                        max_iterations=options.phase_iterations,
                    )
                    for e in em
                ]
                for side in [0, 1]:
                    null, alt, _ = fits[side]
                    row[["af_ab", "af_ba"][side]] = float(
                        predictive(em[side], em[1 - side], tr, alt)
                        - predictive(em[side], em[1 - side], tr, null)
                    )
                e = emissions(
                    full_alleles[0][ix],
                    full_alleles[1][ix],
                    data.bundle.het[ix],
                    options.allele_concentration,
                )
                _, alt, diag = fit(
                    e,
                    tr,
                    seed=options.seed,
                    prior_sd=options.allele_prior_sd,
                    max_iterations=options.phase_iterations,
                )
                phase_post = HMMEngine(tr, np.log([0.5, 0.5])).infer(
                    e[:, np.arange(len(data.members)), alt].sum(1)
                )
                pp = phase_post.probabilities
                phase_blocks.append((ix, phase_post))
                shared_phase[ix] = pp[:, 0]
                row["af_iterations"] = max(
                    [v[2]["iterations"] for v in fits] + [diag["iterations"]]
                )
                row["phase_entropy"] = float(
                    -np.sum(pp * np.log(np.maximum(pp, 1e-300)), axis=1).mean()
                    / np.log(2)
                )
                row["af_converged"] = (
                    all(v[2]["converged"] for v in fits) and diag["converged"]
                )
                hf = (
                    row["af_converged"]
                    and min(row["af_ab"], row["af_ba"]) >= options.allele_threshold
                )
            row["allele_supported"] = bool(hf)
        row["expression_supported"] = bool(expr)
        if expr or hf:
            regions.append(
                SubclonalRegion(
                    row["chrom"],
                    row["start"],
                    row["end"],
                    channels=tuple(
                        k for k, v in [("expression", expr), ("allele", hf)] if v
                    ),
                )
            )
    values = dict(
        prepared=prepared,
        regions=tuple(regions),
        metadata=metadata,
        windows=pd.DataFrame(rows),
        expression_sampling=pd.DataFrame(sampling),
    )
    if allele_data is not None:
        values["shared_phase"] = shared_phase
        values["phase_paths"] = PhasePathPosterior.from_blocks(
            len(prepared.bundle.loci), phase_blocks
        )
        if expression_available and options.confirm_expression_hf:
            from .discovery_confirmation import confirm_expression_modes

            confirmation, partitions = confirm_expression_modes(
                data, values["windows"], raw, allele_data, neff, options
            )
            values["hf_confirmation"] = confirmation
            values["hf_partitions"] = partitions
            metadata["hf_confirmation_role"] = (
                "Diagnostic only: difference somewhere in tested region, not inferred extent"
            )
    result = result_type(**values)
    if out is not None:
        result.save(out)
    return result
