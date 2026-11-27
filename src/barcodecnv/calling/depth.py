"""Poisson–lognormal count probabilities using SciPy numerical specialists.

Adapts the mode/curvature rescaling used by the Julia BCNV emission (itself
following Numbat's Poisson–lognormal likelihood). SciPy Wright omega locates
the unique mode analytically; A compiled adaptive Gauss–Kronrod kernel integrates batches in parallel;
SciPy QUADPACK remains the reference and fallback if a batch fails to converge.
The supplied rate is the latent median, not its mean.
"""

import numpy as np
from numba import carray, cfunc, get_num_threads, set_num_threads, types
from scipy import LowLevelCallable
from scipy.integrate import quad
from scipy.special import wrightomega
from scipy.stats import poisson


@cfunc(types.double(types.intc, types.CPointer(types.double)), cache=True)
def _integrand(n, pointer):
    z, mode_rate, scale, variance = carray(pointer, n)
    delta = scale * z
    return np.exp(
        -mode_rate * (np.expm1(delta) - delta) - delta * delta / (2 * variance)
    )


_callback = LowLevelCallable(_integrand.ctypes)


def poilog_logpmf(
    count, median, sigma, *, threads=8, backend="batched", relative_tolerance=1e-9
):
    """Same PLN likelihood; batched adaptive integration or reference scipy backend."""
    if (
        not np.isfinite(relative_tolerance)
        or not 50 * np.finfo(float).eps <= relative_tolerance < 1
    ):
        raise ValueError("PLN relative tolerance outside quadrature precision")
    if backend not in {"batched", "scipy"}:
        raise ValueError("unknown PLN integration backend")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("likelihood threads must be a positive integer")
    y, rate = np.broadcast_arrays(np.asarray(count, float), np.asarray(median, float))
    if (
        not np.isfinite(sigma)
        or sigma < 0
        or np.any(~np.isfinite(y))
        or np.any(~np.isfinite(rate))
        or np.any(y < 0)
        or np.any(y != np.floor(y))
        or np.any(rate < 0)
    ):
        raise ValueError(
            "Poisson–lognormal requires nonnegative integer counts, rates and sigma"
        )
    if sigma == 0:
        return poisson.logpmf(y, rate)
    shape = y.shape
    y, rate = y.ravel(), rate.ravel()
    result = np.where(y == 0, 0.0, -np.inf)
    keep = np.flatnonzero(rate > 0)
    variance = sigma * sigma

    for begin in range(0, len(keep), 65536):
        ix = keep[begin : begin + 65536]
        log_median = np.log(rate[ix])
        mode_rate = (
            wrightomega(np.log(variance) + log_median + variance * y[ix]).real
            / variance
        )
        scale = 1 / np.sqrt(mode_rate + 1 / variance)
        integrals = np.full(len(ix), np.nan)
        if backend == "batched":
            from .depth_quadrature import integrate_parallel, integrate_serial

            previous = get_num_threads()
            workers = min(threads, previous)
            if workers > 1 and len(ix) >= 4096:
                try:
                    set_num_threads(workers)
                    integrals = integrate_parallel(
                        mode_rate, scale, variance, relative_tolerance
                    )
                finally:
                    set_num_threads(previous)
            else:
                integrals = integrate_serial(
                    mode_rate, scale, variance, relative_tolerance
                )
        for j in np.flatnonzero(~np.isfinite(integrals)):
            mode, width = mode_rate[j], scale[j]
            integral = quad(
                _callback,
                -np.inf,
                np.inf,
                args=(mode, width, variance),
                epsabs=0.0,
                epsrel=relative_tolerance,
                full_output=1,
            )
            # With full_output, QUADPACK appends an explanation on failure
            # instead of emitting IntegrationWarning. Never silently accept it.
            if len(integral) != 3 or not np.isfinite(integral[0]) or integral[0] <= 0:
                raise ArithmeticError("Poisson–lognormal quadrature did not converge")
            integrals[j] = integral[0]
        displacement = np.log(mode_rate) - log_median
        result[ix] = (
            poisson.logpmf(y[ix], mode_rate)
            - displacement**2 / (2 * variance)
            + np.log(scale / sigma)
            - 0.5 * np.log(2 * np.pi)
            + np.log(integrals)
        )
    return result.reshape(shape)
