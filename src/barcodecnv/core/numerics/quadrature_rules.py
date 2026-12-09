"""Fixed positive-weight quadrature rules for Stage-2 nuisance integration.

Pure numerical quadrature helpers (no grouping-domain state) shared across
Stage-2 evidence assembly and mixture scoring:
- ``normalize_offset_log_weights``: log-sum-exp normalisation of offset weights.
- ``ase_quadrature``: Beta(0.5, 0.5) quadrature on (0, 1) via ``p = sin^2(theta)``.
- ``reference_quadrature``: truncated-Gaussian (``tan``-stretched Gauss-Legendre)
  or unbounded Gauss-Hermite quadrature for cohort-shared log reference offsets.
- ``drift_quadrature``: truncated Student-t (``tan``-stretched Gauss-Legendre)
  or unbounded Gauss-Hermite quadrature for per-barcode segment RNA drift.
- ``quad_2state`` / ``quad_3state``: Gauss-Legendre on [0, 1] and 9-point
  Duffy-transform quadrature on the 2-simplex for Dirichlet(1, 1, 1).
"""

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from scipy.special import logsumexp


def normalize_offset_log_weights(log_w) -> np.ndarray:
    """Normalise a 1D offset-quadrature log-weight vector to sum to 1 in probability."""
    arr = np.asarray(log_w, dtype=np.float64)
    return arr - float(logsumexp(arr))


def ase_quadrature(n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Beta(0.5, 0.5) quadrature on (0, 1) via p = sin^2(theta)."""
    nodes, weights = leggauss(n_nodes)
    theta = (nodes + 1.0) * (np.pi / 4.0)
    p = np.clip(np.sin(theta) ** 2, 1e-4, 1.0 - 1e-4)
    return p, np.log(weights / 2.0)


def reference_quadrature(
    sd: float, bound: float | None, n_nodes: int
) -> tuple[np.ndarray, np.ndarray]:
    """Quadrature for cohort reference offset mu_ref ~ N(0, sd^2) on [-bound, bound].

    For bounded intervals, substitutes ``mu = c * tan(theta)`` with
    ``c = 0.7 * sd`` before Gauss-Legendre integration on
    ``[-arctan(bound / c), arctan(bound / c)]`` (Jacobian
    ``d mu / d theta = c / cos^2(theta)``). Concentrating nodes near ``0``
    prevents raw Gauss-Legendre's wide central gap from allowing an outer
    node (e.g. ``mu + log(1.5)``) to alias small benign diploid offsets on
    large cohorts, whilst preserving outer coverage near ``±bound``.
    """
    if sd <= 0 or n_nodes <= 1:
        return np.array([0.0]), np.array([0.0])
    if bound is not None:
        c = 0.7 * float(sd)
        theta_max = np.arctan(float(bound) / c)
        t, w = leggauss(n_nodes)
        theta = theta_max * t
        mu = c * np.tan(theta)
        log_jac = -2.0 * np.log(np.cos(theta))
        log_w = normalize_offset_log_weights(
            np.log(w) + log_jac - 0.5 * (mu / float(sd)) ** 2
        )
        return mu, log_w
    x_mu, w_mu = hermgauss(n_nodes)
    return np.sqrt(2.0) * float(sd) * x_mu, np.log(w_mu / np.sqrt(np.pi))


def drift_quadrature(
    sd: float, df: float | None, bound: float, n_nodes: int
) -> tuple[np.ndarray, np.ndarray]:
    """Quadrature for per-barcode segment RNA drift (Student-t or Gaussian).

    For Student-t(df, scale=sd) truncated to [-bound, bound], substitutes
    ``delta = sd * sqrt(df) * tan(theta)`` so the transformed density is
    proportional to ``cos(theta)^(df - 1)``, integrated smoothly by
    Gauss-Legendre quadrature across both core and heavy tails.
    """
    if sd <= 0 or n_nodes <= 1:
        return np.array([0.0]), np.array([0.0])
    if df is not None:
        c = float(sd) * np.sqrt(float(df))
        theta_max = np.arctan(float(bound) / c)
        t, w = leggauss(n_nodes)
        theta = theta_max * t
        delta = c * np.tan(theta)
        log_w = np.log(w) + (float(df) - 1.0) * np.log(np.cos(theta))
        log_w -= logsumexp(log_w)
        return delta, log_w
    x_d, w_d = hermgauss(n_nodes)
    return np.sqrt(2.0) * float(sd) * x_d, np.log(w_d / np.sqrt(np.pi))


def quad_2state(n: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre quadrature on (0, 1) for 2-state mixture fractions."""
    nodes, weights = leggauss(n)
    return (nodes + 1.0) / 2.0, np.log(weights / 2.0)


def quad_3state() -> tuple[np.ndarray, np.ndarray]:
    """9-point positive Duffy-transform quadrature on the 2-simplex for Dirichlet(1,1,1)."""
    nu, wu = leggauss(3)
    nv, wv = leggauss(3)
    u = (nu + 1.0) / 2.0
    v = (nv + 1.0) / 2.0
    pts, wts = [], []
    for i in range(len(u)):
        for j in range(len(v)):
            pts.append((1.0 - u[i], u[i] * (1.0 - v[j]), u[i] * v[j]))
            wts.append(2.0 * u[i] * (wu[i] / 2.0) * (wv[j] / 2.0))
    pts_arr = np.asarray(pts, dtype=np.float64)
    wts_arr = np.asarray(wts, dtype=np.float64)
    wts_arr /= wts_arr.sum()
    return pts_arr, np.log(wts_arr)


P2, LW2 = quad_2state(6)
P3, LW3 = quad_3state()
