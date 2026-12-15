"""Poisson–lognormal count probabilities using SciPy numerical specialists.

Adapts the mode/curvature rescaling used by the Julia BCNV emission (itself
following Numbat's Poisson–lognormal likelihood). SciPy Wright omega locates
the unique mode analytically; A compiled adaptive Gauss–Kronrod kernel integrates batches in parallel;
SciPy QUADPACK remains the reference and fallback if a batch fails to converge.
The supplied rate is the latent median, not its mean.
"""

import threading
from collections import OrderedDict
from contextlib import contextmanager

import numpy as np
from numba import carray, cfunc, get_num_threads, set_num_threads, types
from scipy import LowLevelCallable
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.special import gammaln, wrightomega
from scipy.stats import nbinom, poisson

_NUMBA_THREAD_LOCK = threading.Lock()
_TABLE_CACHE_LOCK = threading.Lock()
_TABLE_CACHE: OrderedDict[float, np.ndarray] = OrderedDict()
_TABLE_CACHE_MAX = 16
_TABLE_K_CAP = 64
_TABLE_U_MIN = -10.0
_TABLE_U_MAX = 9.0
_TABLE_DU = 0.02
_TABLE_PAD = 4
_TABLE_MIN_SIGMA = 0.10


@contextmanager
def numba_thread_scope(threads: int):
    """Temporarily cap Numba thread count under a shared process-wide lock."""
    with _NUMBA_THREAD_LOCK:
        previous = get_num_threads()
        workers = min(int(threads), previous)
        if workers > 1:
            set_num_threads(workers)
            try:
                yield workers
            finally:
                set_num_threads(previous)
        else:
            yield workers


def poilog_cubic_table(sigma: float, *, threads: int = 8):
    """Return cached 1D cubic spline lookup table for ``poilog_logpmf`` at ``sigma``."""
    key = float(sigma)
    with _TABLE_CACHE_LOCK:
        cached = _TABLE_CACHE.get(key)
        if cached is not None:
            _TABLE_CACHE.move_to_end(key)
            return cached, _TABLE_U_MIN, _TABLE_U_MAX, _TABLE_DU

    u_pad_min = _TABLE_U_MIN - _TABLE_PAD * _TABLE_DU
    u_pad_max = _TABLE_U_MAX + _TABLE_PAD * _TABLE_DU
    n_pad = int(round((u_pad_max - u_pad_min) / _TABLE_DU)) + 1
    u_knots = np.linspace(u_pad_min, u_pad_max, n_pad)
    ks = np.arange(_TABLE_K_CAP, dtype=np.float64)
    vals = poilog_logpmf(
        np.repeat(ks, n_pad),
        np.tile(np.exp(u_knots), _TABLE_K_CAP),
        key,
        threads=threads,
        backend="batched",
        relative_tolerance=1e-12,
    ).reshape(_TABLE_K_CAP, n_pad)
    cs = CubicSpline(u_knots, vals, axis=1)
    coeffs = np.ascontiguousarray(
        cs.c[:, _TABLE_PAD : n_pad - 1 - _TABLE_PAD, :].transpose(2, 1, 0)
    )
    coeffs.setflags(write=False)

    with _TABLE_CACHE_LOCK:
        existing = _TABLE_CACHE.get(key)
        if existing is not None:
            _TABLE_CACHE.move_to_end(key)
            return existing, _TABLE_U_MIN, _TABLE_U_MAX, _TABLE_DU
        _TABLE_CACHE[key] = coeffs
        if len(_TABLE_CACHE) > _TABLE_CACHE_MAX:
            _TABLE_CACHE.popitem(last=False)
    return coeffs, _TABLE_U_MIN, _TABLE_U_MAX, _TABLE_DU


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

    if (
        backend == "batched"
        and relative_tolerance >= 1e-9
        and sigma >= _TABLE_MIN_SIGMA
        and len(keep) >= 8192
    ):
        key = float(sigma)
        with _TABLE_CACHE_LOCK:
            cached = key in _TABLE_CACHE
        if cached or len(keep) >= 131072:
            from .quadrature import eval_table_parallel, eval_table_serial

            coeffs, u_min, u_max, du = poilog_cubic_table(key, threads=threads)
            inv_du = 1.0 / du
            if threads > 1:
                with numba_thread_scope(threads) as workers:
                    if workers > 1:
                        miss = eval_table_parallel(
                            y, rate, keep, coeffs, u_min, u_max, du, inv_du, result
                        )
                    else:
                        miss = eval_table_serial(
                            y, rate, keep, coeffs, u_min, u_max, du, inv_du, result
                        )
            else:
                miss = eval_table_serial(
                    y, rate, keep, coeffs, u_min, u_max, du, inv_du, result
                )
            keep = keep[miss != 0]

    for begin in range(0, len(keep), 65536):
        ix = keep[begin : begin + 65536]
        log_median = np.log(rate[ix])
        z_arg = np.log(variance) + log_median + variance * y[ix]
        w = wrightomega(z_arg).real
        # Use exact np.log(mode_rate) - log_median and scipy poisson.logpmf whenever
        # w > 1e-300 (preserving full float64 precision at large y like 1e6 where
        # variance*y - w suffers cancellation), and fall back to the Wright-omega
        # identity log(mode_rate) = log_median + variance*y - w only on underflow.
        underflow = w <= 1e-300
        log_mode_under = log_median + variance * y[ix] - w
        mode_rate = np.where(
            underflow,
            np.exp(np.clip(log_mode_under, -745.0, 700.0)),
            w / variance,
        )
        scale = 1.0 / np.sqrt(mode_rate + 1.0 / variance)
        integrals = np.full(len(ix), np.nan)
        if backend == "batched":
            from .quadrature import integrate_parallel, integrate_serial

            if threads > 1 and len(ix) >= 4096:
                with numba_thread_scope(threads) as workers:
                    if workers > 1:
                        integrals = integrate_parallel(
                            mode_rate, scale, variance, relative_tolerance
                        )
                    else:
                        integrals = integrate_serial(
                            mode_rate, scale, variance, relative_tolerance
                        )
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
        with np.errstate(divide="ignore", invalid="ignore"):
            small_w = w < 1e-6
            displacement = np.where(
                small_w,
                variance * y[ix] - w,
                np.log(mode_rate) - log_median,
            )
            pois_ll = np.where(
                underflow,
                np.where(
                    y[ix] == 0,
                    -mode_rate,
                    y[ix] * log_mode_under - mode_rate - gammaln(y[ix] + 1.0),
                ),
                poisson.logpmf(y[ix], mode_rate),
            )
        result[ix] = (
            pois_ll
            - displacement**2 / (2.0 * variance)
            + np.log(scale / sigma)
            - 0.5 * np.log(2.0 * np.pi)
            + np.log(integrals)
        )
    return result.reshape(shape)


def nb_logpmf(count, mean, alpha):
    """NB2 parameterization; alpha=0 is its exact Poisson limit."""
    if np.ndim(alpha) == 0:
        if alpha == 0:
            return poisson.logpmf(count, mean)
        return nbinom.logpmf(count, 1 / alpha, 1 / (1 + alpha * mean))
    alpha = np.asarray(alpha, dtype=float)
    if not np.any(alpha):
        return poisson.logpmf(count, mean)
    if np.all(alpha > 0):
        return nbinom.logpmf(count, 1 / alpha, 1 / (1 + alpha * mean))
    shape = np.broadcast(count, mean, alpha).shape
    count_b = np.broadcast_to(count, shape)
    mean_b = np.broadcast_to(mean, shape)
    alpha_b = np.broadcast_to(alpha, shape)
    out = np.empty(shape, dtype=float)
    zero = alpha_b == 0
    out[zero] = poisson.logpmf(count_b[zero], mean_b[zero])
    nz = ~zero
    a_nz = alpha_b[nz]
    m_nz = mean_b[nz]
    out[nz] = nbinom.logpmf(count_b[nz], 1 / a_nz, 1 / (1 + a_nz * m_nz))
    return out
