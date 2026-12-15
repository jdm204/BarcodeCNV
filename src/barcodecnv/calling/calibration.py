"""Joint baseline-offset and noise calibration with a fixed contamination model.

The score sums over latent CN and phase paths; it never selects baseline genes
or uses clone labels. The caller owns the likelihood and fixes allele parameters
and the outlier distribution throughout the search.
"""

import logging
from dataclasses import asdict, dataclass, replace
from time import perf_counter

import numpy as np

from ..core.numerics.calibration import CalibrationOptimum, search_offset_and_noise
from .fitting import DispersionFit

LOG = logging.getLogger("barcodecnv")


@dataclass(frozen=True)
class CalibrationFit(DispersionFit):
    # The inherited trace records (alpha, objective); this one also records mu.
    offset_trace: tuple[tuple[float, float, float], ...]
    optima: tuple[CalibrationOptimum, ...]
    method: str = "offset_and_noise"
    status: str = "fitted"


def fit_offset_and_noise(initial, score, options, *, observations, checkpoint=None):
    """Bounded multistart fit; retain failures rather than hiding them.

    ``score(parameters)`` returns the full log likelihood. Scaling by the number
    of usable gene observations makes optimizer tolerances independent of assay
    size. Central numerical derivatives avoid one-sided gradient bias near an
    optimum. All groups participate in one search, with no redundant pilot refit.
    """
    trace = []
    cache = {}
    records = [] if checkpoint is None else list(checkpoint.records)
    for mu, log_sigma, value in records:
        cache[(mu, log_sigma)] = value / max(1, observations)
        trace.append((mu, float(np.expm1(np.exp(2 * log_sigma))), value))
    if records:
        LOG.info(
            "Depth calibration: reusing %s completed objective evaluations",
            len(records),
        )
    low, high = (0.5 * np.log(np.log1p(a)) for a in options.alpha_bounds)
    mu_low, mu_high = options.offset_bounds
    bounds = [(mu_low, mu_high), (low, high)]

    def objective(x):
        key = tuple(float(v) for v in x)
        if key not in cache:
            p = replace(initial, mu=key[0], alpha=float(np.expm1(np.exp(2 * key[1]))))
            start = perf_counter()
            LOG.info(
                "Depth calibration: evaluation %s starting (offset=%.5g, sigma=%.5g)",
                len(trace) + 1,
                p.mu,
                np.exp(key[1]),
            )
            value = -float(score(p))
            if not np.isfinite(value):
                raise ArithmeticError("nonfinite likelihood during depth calibration")
            trace.append((p.mu, p.alpha, value))
            cache[key] = value / max(1, observations)
            records.append([*key, value])
            if checkpoint is not None:
                checkpoint.save(records)
            LOG.info(
                "Depth calibration: evaluation %s complete in %.1fs; negative log likelihood %.9g",
                len(trace),
                perf_counter() - start,
                value,
            )
        return cache[key]

    if float(initial.alpha) > 0.0:
        initial_x = (float(initial.mu), 0.5 * np.log(np.log1p(float(initial.alpha))))
        baseline = objective(initial_x)
    else:
        initial_x = None
        baseline_val = -float(score(initial))
        if not np.isfinite(baseline_val):
            raise ArithmeticError("nonfinite likelihood during depth calibration")
        trace.append((float(initial.mu), float(initial.alpha), baseline_val))
        baseline = baseline_val / max(1, observations)
    if observations == 0:
        return CalibrationFit(
            initial,
            initial,
            True,
            False,
            0.0,
            tuple((a, v) for _, a, v in trace),
            tuple(trace),
            (),
            status="no_depth_evidence",
        )
    best, optima = search_offset_and_noise(
        objective,
        bounds,
        initial_x,
        baseline,
        observations,
        max_iterations=options.calibration_max_iterations,
        progress=LOG.info,
    )
    # A better but unconverged optimum is never silently replaced by a worse
    # converged one. Callers can inspect this fit; inference requires convergence.
    parameters = replace(initial, mu=best.mu, alpha=best.alpha)
    fit = CalibrationFit(
        parameters,
        initial,
        best.converged,
        best.at_boundary,
        float(baseline * observations - best.negative_log_likelihood),
        tuple((a, v) for _, a, v in trace),
        tuple(trace),
        tuple(optima),
    )

    if checkpoint is not None:
        checkpoint.save(
            records,
            status="complete" if fit.converged else "unconverged",
            fit=asdict(fit),
        )
    return fit
