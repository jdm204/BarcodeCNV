"""Bounded depth calibration searches over offset and log standard deviation."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from .depth import nb_logpmf, poilog_logpmf


@dataclass(frozen=True)
class CalibrationOptimum:
    mu: float
    alpha: float
    negative_log_likelihood: float
    converged: bool
    at_boundary: bool
    iterations: int
    message: str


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


def search_offset_and_noise(
    objective, bounds, initial_x, baseline, observations, *, max_iterations, progress
):
    """Compare initial basins and refine the best candidates within the same bounds."""
    (mu_low, mu_high), (low, high) = bounds
    offsets = np.unique(np.clip([-0.8, -0.4, 0.0, 0.4, 0.8], mu_low, mu_high))
    sigmas = np.unique(np.clip(np.log([0.25, 0.6, 1.2]), low, high))
    progress(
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
    coarse_maxiter = min(15, max_iterations) if max_iterations > 1 else 1
    coarse_grad = _make_bounded_fd_grad(objective, bounds, 1e-3, central=False)
    for index, start in enumerate(starts, 1):
        progress("Depth calibration: optimizing start %s/%s", index, len(starts))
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

    if max_iterations > 1:
        polish_grad = _make_bounded_fd_grad(objective, bounds, 1e-4, central=True)
        for index, cand in enumerate(polish_candidates, 1):
            progress(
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
                    "maxiter": max_iterations,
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
                progress(
                    "Depth calibration: L-BFGS-B line search stalled (%s); "
                    "finishing polish with bounded Nelder-Mead",
                    polished.message,
                )
                nm_x, nm_fun, nm_ok, nm_nit, nm_msg = _nelder_mead_polish(
                    objective,
                    bounds,
                    polished.x,
                    maxiter=max(40, max_iterations),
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
    return best, optima


def fit_dispersion_alpha(initial_alpha, score, alpha_bounds, tolerance, max_iterations):
    """Bounded noise-only search with the initial estimate as a candidate."""
    trace = []

    def objective(log_sigma):
        # Same search coordinate as Julia; alpha is the public parameter.
        alpha = float(np.expm1(np.exp(2 * log_sigma)))
        objective_value = -score(alpha)
        trace.append((alpha, objective_value))
        return objective_value

    low, high = (0.5 * np.log(np.log1p(a)) for a in alpha_bounds)
    if float(initial_alpha) > 0.0:
        baseline = objective(0.5 * np.log(np.log1p(float(initial_alpha))))
    else:
        baseline = -score(initial_alpha)
        trace.append((float(initial_alpha), baseline))
    result = minimize_scalar(
        objective,
        bounds=(low, high),
        method="bounded",
        options={
            "xatol": tolerance,
            "maxiter": max_iterations,
        },
    )
    chosen = (
        float(np.expm1(np.exp(2 * result.x)))
        if result.fun <= baseline
        else float(initial_alpha)
    )
    if chosen > 0.0:
        coordinate = 0.5 * np.log(np.log1p(chosen))
        boundary = coordinate <= low + 0.011 or coordinate >= high - 0.011
    else:
        boundary = True
    return (
        chosen,
        bool(result.success),
        bool(boundary),
        float(baseline - min(baseline, result.fun)),
        tuple(trace),
    )


def fit_reference_alpha(
    count,
    expected,
    weight,
    *,
    center_offset,
    depth_family,
    outlier_probability,
    outlier_log_sd,
    threads,
):
    """Estimate depth dispersion on positive-weight genes for reference comparison."""
    keep = (expected > 0) & (weight > 0)
    if not np.any(keep):
        return 0.08
    cnt = count[keep]
    exp = expected[keep]
    wt = weight[keep]
    if len(cnt) > 40_000:
        step = len(cnt) // 40_000
        cnt, exp, wt = cnt[::step], exp[::step], wt[::step]

    if center_offset:
        pos = cnt > 0
        if np.any(pos):
            log_ratio = np.log(cnt[pos] / exp[pos])
            mu_hat = float(np.clip(np.median(log_ratio), -2.0, 2.0))
            exp = exp * float(np.exp(mu_hat))

    p_out = outlier_probability
    out_ll = (
        poilog_logpmf(cnt, exp, outlier_log_sd, threads=threads) if p_out > 0 else None
    )

    def nll(log_sigma: float) -> float:
        sigma = float(np.exp(log_sigma))
        if depth_family == "pln":
            ll = poilog_logpmf(cnt, exp, sigma, threads=threads)
        else:
            ll = nb_logpmf(cnt, exp, float(np.expm1(sigma * sigma)))
        if p_out > 0:
            ll = np.logaddexp(np.log1p(-p_out) + ll, np.log(p_out) + out_ll)
        return -float(np.dot(wt, ll))

    opt = minimize_scalar(
        nll,
        bounds=(float(np.log(0.05)), float(np.log(1.8))),
        method="bounded",
        options={"xatol": 1e-2, "maxiter": 16},
    )
    sigma_hat = float(np.exp(opt.x))
    return float(np.expm1(sigma_hat * sigma_hat))
