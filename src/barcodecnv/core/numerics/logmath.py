"""Shared Numba-compiled log-space arithmetic primitives.

Leaf module (stdlib + NumPy + Numba only) imported by ``calling`` and
``grouping`` kernels so log-add-exp and log-sum-exp routines are defined
and JIT-cached once across the package.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from numba.extending import overload


@njit(cache=True)
def compress_phase(transitions: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Compose adjacent 2x2 log-space phase transition matrices over ``active`` indices."""
    out = np.empty((max(len(active) - 1, 0), 2, 2))
    for j in range(len(active) - 1):
        v = np.full((2, 2), -np.inf)
        v[0, 0] = 0.0
        v[1, 1] = 0.0
        for t in range(active[j], active[j + 1]):
            w = np.empty((2, 2))
            for a in range(2):
                for b in range(2):
                    w[a, b] = np.logaddexp(
                        v[a, 0] + transitions[t, 0, b], v[a, 1] + transitions[t, 1, b]
                    )
            v = w
        out[j] = v
    return out


@njit(cache=True, nogil=True)
def lae(a: float, b: float) -> float:
    """Scalar log-add-exp with float64-exact -45 nat cutoff."""
    if a == -np.inf:
        return b
    if b == -np.inf:
        return a
    if a == b:
        return a + math.log(2.0) if math.isfinite(a) else a
    if a > b:
        d = b - a
        return a if d < -45.0 else a + math.log1p(math.exp(d))
    d = a - b
    return b if d < -45.0 else b + math.log1p(math.exp(d))


@njit(cache=True, nogil=True)
def lse1d_n(arr: np.ndarray, n: int) -> float:
    """Log-sum-exp over the first ``n`` entries of 1D array ``arr``."""
    mx = -np.inf
    for i in range(n):
        v = arr[i]
        if v > mx:
            mx = v
    if not math.isfinite(mx):
        return mx
    total = 0.0
    for i in range(n):
        d = arr[i] - mx
        if d == 0.0:
            total += 1.0
        elif d > -45.0:
            total += math.exp(d)
    return mx + math.log(total)


@njit(cache=True, nogil=True)
def lse1d(arr: np.ndarray) -> float:
    """Log-sum-exp over all entries of 1D array ``arr``."""
    return lse1d_n(arr, len(arr))


@njit(cache=True, nogil=True)
def lse_add_n(a: np.ndarray, b: np.ndarray, n: int) -> float:
    """Log inner product ``logsumexp(a[:n] + b[:n])`` without allocation."""
    mx = -np.inf
    for i in range(n):
        v = a[i] + b[i]
        if v > mx:
            mx = v
    if not math.isfinite(mx):
        return mx
    total = 0.0
    for i in range(n):
        d = a[i] + b[i] - mx
        if d == 0.0:
            total += 1.0
        elif d > -45.0:
            total += math.exp(d)
    return mx + math.log(total)


@njit(cache=True, nogil=True)
def lse_add(a: np.ndarray, b: np.ndarray) -> float:
    """Log inner product ``logsumexp(a + b)`` without allocation."""
    return lse_add_n(a, b, len(a))


@njit(cache=True, nogil=True)
def lse_pair(a: np.ndarray, b: np.ndarray) -> float:
    """Log-sum-exp across two equal-length 1D arrays without allocation."""
    n = len(a)
    mx = -np.inf
    for i in range(n):
        if a[i] > mx:
            mx = a[i]
        if b[i] > mx:
            mx = b[i]
    if not math.isfinite(mx):
        return mx
    total = 0.0
    for i in range(n):
        da = a[i] - mx
        if da == 0.0:
            total += 1.0
        elif da > -45.0:
            total += math.exp(da)
        db = b[i] - mx
        if db == 0.0:
            total += 1.0
        elif db > -45.0:
            total += math.exp(db)
    return mx + math.log(total)


@njit(cache=True, nogil=True)
def lse_dot_pair(
    a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray
) -> float:
    """Log inner product across paired (phase 0, phase 1) 1D arrays."""
    n = len(a0)
    mx = -np.inf
    for i in range(n):
        v0 = a0[i] + b0[i]
        if v0 > mx:
            mx = v0
        v1 = a1[i] + b1[i]
        if v1 > mx:
            mx = v1
    if not math.isfinite(mx):
        return mx
    total = 0.0
    for i in range(n):
        d0 = a0[i] + b0[i] - mx
        if d0 == 0.0:
            total += 1.0
        elif d0 > -45.0:
            total += math.exp(d0)
        d1 = a1[i] + b1[i] - mx
        if d1 == 0.0:
            total += 1.0
        elif d1 > -45.0:
            total += math.exp(d1)
    return mx + math.log(total)


def offset_row(mu_log_w: np.ndarray, r: int) -> np.ndarray:
    """Return 1D ``(Q,)`` offset log-weights for segment ``r`` from 1D ``(Q,)`` or 2D ``(R, Q)``."""
    return mu_log_w[r] if mu_log_w.ndim == 2 else mu_log_w


@overload(offset_row)
def _overload_offset_row(mu_log_w, r):
    if mu_log_w.ndim == 2:

        def impl(mu_log_w, r):
            return mu_log_w[r]

        return impl

    def impl(mu_log_w, r):
        return mu_log_w

    return impl
