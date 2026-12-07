"""Joint baseline-offset and noise calibration with a fixed contamination model.

The score sums over latent CN and phase paths; it never selects baseline genes
or uses clone labels. The caller owns the likelihood and fixes allele parameters
and the outlier distribution throughout the search.
"""

import logging
from dataclasses import asdict, dataclass, replace
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from .fitting import DispersionFit

LOG = logging.getLogger("barcodecnv")


@dataclass(frozen=True)
class CalibrationOptimum:
    mu: float
    alpha: float
    negative_log_likelihood: float
    converged: bool
    at_boundary: bool
    iterations: int
    message: str


@dataclass(frozen=True)
class CalibrationFit(DispersionFit):
    # The inherited trace records (alpha, objective); this one also records mu.
    offset_trace: tuple[tuple[float, float, float], ...]
    optima: tuple[CalibrationOptimum, ...]
    method: str = "offset_and_noise"
    status: str = "fitted"


def _make_bounded_fd_grad(objective, bounds, step: float, *, central: bool):
    """Build a bounded forward or central finite-difference gradient callable."""

    def grad(x):
        x0 = np.asarray(x, dtype=float)
        f0 = None if central else objective(x0)
        g = np.empty_like(x0)
        for i, (lo, hi) in enumerate(bounds):
            span = hi - lo
            if span <= 0.0:
                g[i] = 0.0
                continue
            h = min(step, 0.5 * span)
            if central:
                if x0[i] + h <= hi and x0[i] - h >= lo:
                    xp = x0.copy()
                    xm = x0.copy()
                    xp[i] += h
                    xm[i] -= h
                    g[i] = (objective(xp) - objective(xm)) / (2.0 * h)
                elif x0[i] + h <= hi:
                    f_here = objective(x0)
                    xp = x0.copy()
                    xp[i] += h
                    g[i] = (objective(xp) - f_here) / h
                else:
                    f_here = objective(x0)
                    xm = x0.copy()
                    xm[i] -= h
                    g[i] = (f_here - objective(xm)) / h
            else:
                if x0[i] + h <= hi:
                    xp = x0.copy()
                    xp[i] += h
                    g[i] = (objective(xp) - f0) / h
                else:
                    xm = x0.copy()
                    xm[i] -= h
                    g[i] = (f0 - objective(xm)) / h
        return g

    return grad


def _make_calibration_optimum(
    x,
    fun: float,
    converged: bool,
    iterations: int,
    message: str,
    bounds,
    observations: int,
) -> CalibrationOptimum:
    """Build a CalibrationOptimum record with boundary-proximity detection."""
    return CalibrationOptimum(
        float(x[0]),
        float(np.expm1(np.exp(2 * x[1]))),
        float(fun * observations),
        bool(converged),
        bool(any(v <= lo + 0.011 or v >= hi - 0.011 for v, (lo, hi) in zip(x, bounds))),
        int(iterations),
        str(message),
    )


def _select_polish_candidates(coarse_optima):
    """Sort coarse optima and deduplicate distinct near-optimal basins for polishing."""
    sorted_optima = sorted(coarse_optima, key=lambda item: item[0])
    best_coarse_fun = sorted_optima[0][0]
    polish_candidates = []
    for fun, res in sorted_optima:
        if fun > best_coarse_fun + 1e-3 and polish_candidates:
            continue
        x = res.x
        if any(
            abs(float(x[0]) - float(px[0])) < 0.05
            and abs(float(x[1]) - float(px[1])) < 0.05
            for px in polish_candidates
        ):
            continue
        polish_candidates.append(x)
    return sorted_optima, polish_candidates


def _nelder_mead_polish(objective, bounds, x_start, *, maxiter: int):
    """Fallback bounded Nelder-Mead polish using a small local simplex."""
    lows = np.array([lo for lo, _ in bounds], dtype=float)
    highs = np.array([hi for _, hi in bounds], dtype=float)
    x_base = np.clip(np.asarray(x_start, dtype=float), lows, highs)
    free = [i for i, (lo, hi) in enumerate(bounds) if hi > lo]
    if not free:
        return x_base, float(objective(x_base)), True, 0, "fixed bounds"
    x0 = np.array([x_base[i] for i in free], dtype=float)
    free_bounds = [bounds[i] for i in free]
    simplex = np.tile(x0, (len(free) + 1, 1))
    for k, (lo, hi) in enumerate(free_bounds):
        delta = min(1e-3, 0.1 * (hi - lo))
        simplex[k + 1, k] = x0[k] + delta if x0[k] + delta <= hi else x0[k] - delta

    def sub_objective(z):
        full = x_base.copy()
        for k, idx in enumerate(free):
            full[idx] = z[k]
        return objective(full)

    res = minimize(
        sub_objective,
        x0,
        method="Nelder-Mead",
        bounds=free_bounds,
        options={
            "initial_simplex": simplex,
            "xatol": 1e-6,
            "fatol": 1e-8,
            "maxiter": maxiter,
        },
    )
    full = x_base.copy()
    for k, idx in enumerate(free):
        full[idx] = res.x[k]
    return full, float(res.fun), bool(res.success), int(res.nit), str(res.message)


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
    offsets = np.unique(np.clip([-0.8, -0.4, 0.0, 0.4, 0.8], mu_low, mu_high))
    sigmas = np.unique(np.clip(np.log([0.25, 0.6, 1.2]), low, high))
    LOG.info(
        "Depth calibration: comparing %s starting points", len(offsets) * len(sigmas)
    )
    grid = [(objective((mu, sigma)), (mu, sigma)) for mu in offsets for sigma in sigmas]
    # Include the current estimate when it lies inside the requested bounds.
    if (
        initial_x is not None
        and mu_low <= initial_x[0] <= mu_high
        and low <= initial_x[1] <= high
    ):
        grid.append((baseline, initial_x))
    grid.sort(key=lambda item: item[0])
    # A coarse grid score can prefer a different CN/offset alias even when its
    # local optimum is worse. Explore the best noise seed at every grid offset
    # with a fast 2-point pass, then polish the winning basin(s) to high precision.
    starts = []
    seen_offsets = set()
    for _, x in grid:
        if x[0] not in seen_offsets:
            starts.append(x)
            seen_offsets.add(x[0])

    coarse_optima = []
    coarse_maxiter = (
        min(15, options.calibration_max_iterations)
        if options.calibration_max_iterations > 1
        else 1
    )
    coarse_grad = _make_bounded_fd_grad(objective, bounds, 1e-3, central=False)
    for index, start in enumerate(starts, 1):
        LOG.info("Depth calibration: optimizing start %s/%s", index, len(starts))
        result = minimize(
            objective,
            start,
            method="L-BFGS-B",
            jac=coarse_grad,
            bounds=bounds,
            options={
                "ftol": 1e-5,
                "gtol": 1e-3,
                "maxiter": coarse_maxiter,
            },
        )
        coarse_optima.append((float(result.fun), result))

    coarse_optima, polish_candidates = _select_polish_candidates(coarse_optima)
    optima = [
        _make_calibration_optimum(
            res.x, res.fun, res.success, res.nit, res.message, bounds, observations
        )
        for _, res in coarse_optima
    ]

    if options.calibration_max_iterations > 1:
        polish_grad = _make_bounded_fd_grad(objective, bounds, 1e-4, central=True)
        for index, cand in enumerate(polish_candidates, 1):
            LOG.info(
                "Depth calibration: polishing candidate %s/%s",
                index,
                len(polish_candidates),
            )
            polished = minimize(
                objective,
                cand,
                method="L-BFGS-B",
                jac=polish_grad,
                bounds=bounds,
                options={
                    "ftol": 1e-8,
                    "gtol": 1e-5,
                    "maxiter": options.calibration_max_iterations,
                },
            )
            optima.append(
                _make_calibration_optimum(
                    polished.x,
                    polished.fun,
                    polished.success,
                    polished.nit,
                    polished.message,
                    bounds,
                    observations,
                )
            )
            if not polished.success and "ABNORMAL" in str(polished.message).upper():
                LOG.info(
                    "Depth calibration: L-BFGS-B line search stalled (%s); "
                    "finishing polish with bounded Nelder-Mead",
                    polished.message,
                )
                nm_x, nm_fun, nm_ok, nm_nit, nm_msg = _nelder_mead_polish(
                    objective,
                    bounds,
                    polished.x,
                    maxiter=max(40, options.calibration_max_iterations),
                )
                optima.append(
                    _make_calibration_optimum(
                        nm_x,
                        nm_fun,
                        nm_ok,
                        nm_nit,
                        f"Nelder-Mead: {nm_msg}",
                        bounds,
                        observations,
                    )
                )
    min_nll = min(fit.negative_log_likelihood for fit in optima)
    tie_tol = 1e-9 * max(1.0, float(observations))
    best = min(
        optima,
        key=lambda fit: (
            fit.negative_log_likelihood > min_nll + tie_tol,
            not fit.converged,
            fit.negative_log_likelihood,
        ),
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
