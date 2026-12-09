"""Fixed and selectively refined positive-weight quadrature rules for Stage-2 nuisance integration.

Pure numerical quadrature helpers (no grouping-domain state) shared across
Stage-2 evidence assembly and mixture scoring:
- ``normalize_offset_log_weights``: log-sum-exp normalisation for 1D offset
  weights (preserves exact full-domain calibration for 2D per-segment weights).
- ``as_kernel_offset_log_weights``: convert 1D ``(Q,)`` or 2D ``(Q, R)`` offset
  log-weights into C-contiguous ``(R, Q)`` arrays for Numba kernels.
- ``ase_quadrature``: Beta(0.5, 0.5) quadrature on (0, 1) via ``p = sin^2(theta)``.
- ``reference_quadrature``: truncated-Gaussian (``tan``-stretched Gauss-Legendre)
  or unbounded Gauss-Hermite quadrature for cohort-shared log reference offsets.
- ``uniform_reference_grid`` / ``select_segment_reference_nodes``: fine uniform
  midpoint scan plus multi-stride per-segment selective refinement, keeping
  the node grid shared across all barcodes and states within each segment.
- ``drift_quadrature``: truncated Student-t (``tan``-stretched Gauss-Legendre)
  or unbounded Gauss-Hermite quadrature for per-barcode segment RNA drift.
- ``quad_2state`` / ``quad_3state``: Gauss-Legendre on [0, 1] and 9-point
  Duffy-transform quadrature on the 2-simplex for Dirichlet(1, 1, 1).
"""

import math

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from scipy.special import erf, logsumexp


def normalize_offset_log_weights(log_w) -> np.ndarray:
    """Normalise 1D offset-quadrature log-weights to sum to 1 in probability.

    2D ``(Q, R)`` per-segment weights produced by selective refinement are
    already calibrated against the full-domain truncated-Gaussian normaliser
    ``Z_prior`` and are returned as a float64 copy without renormalising active
    sub-regions to unit mass.
    """
    arr = np.asarray(log_w, dtype=np.float64)
    if arr.ndim == 2:
        return arr.copy()
    if arr.ndim != 1:
        raise ValueError(
            f"offset log-weights must be 1D (Q,) or 2D (Q, R), got shape {arr.shape}"
        )
    return arr - float(logsumexp(arr))


def as_kernel_offset_log_weights(mu_log_w, r_count: int) -> np.ndarray:
    """Convert 1D ``(Q,)`` or 2D ``(Q, R)`` offset log-weights to contiguous ``(R, Q)``."""
    arr = np.asarray(mu_log_w, dtype=np.float64)
    if arr.ndim == 1:
        return np.ascontiguousarray(
            np.broadcast_to(arr[None, :], (int(r_count), arr.shape[0]))
        )
    if arr.ndim == 2:
        if arr.shape[1] != int(r_count):
            raise ValueError(
                f"2D mu_log_w second axis ({arr.shape[1]}) must match segment count ({r_count})"
            )
        return np.ascontiguousarray(arr.T)
    raise ValueError(f"mu_log_w must be 1D (Q,) or 2D (Q, R), got shape {arr.shape}")


def ase_quadrature(n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Beta(0.5, 0.5) quadrature on (0, 1) via p = sin^2(theta)."""
    nodes, weights = leggauss(n_nodes)
    theta = (nodes + 1.0) * (np.pi / 4.0)
    p = np.clip(np.sin(theta) ** 2, 1e-4, 1.0 - 1e-4)
    return p, np.log(weights / 2.0)


def _truncated_gaussian_log_z(sd: float, bound: float) -> float:
    """Log normalising constant of N(0, sd^2) truncated to [-bound, bound]."""
    z = (
        math.sqrt(2.0 * math.pi)
        * float(sd)
        * float(erf(float(bound) / (math.sqrt(2.0) * float(sd))))
    )
    return math.log(max(z, 1e-300))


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


def uniform_reference_grid(
    sd: float, bound: float, n_fine: int
) -> tuple[np.ndarray, np.ndarray]:
    """Uniform midpoint grid on [-bound, bound] with exact truncated-Gaussian log-weights."""
    n = int(n_fine)
    b = float(bound)
    s = float(sd)
    h = 2.0 * b / n
    mu = -b + (np.arange(n, dtype=np.float64) + 0.5) * h
    log_z = _truncated_gaussian_log_z(s, b)
    lw = math.log(h) - 0.5 * (mu / s) ** 2 - log_z
    return mu, lw


def select_segment_reference_nodes(
    raw_ll_fine: np.ndarray,
    mu_fine: np.ndarray,
    lw_fine: np.ndarray,
    sd: float,
    bound: float,
    state_prior: np.ndarray,
    n_keep: int,
    *,
    active_drop: float = -12.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select ``n_keep`` shared reference-offset nodes per segment via multi-stride refinement.

    Parameters
    ----------
    raw_ll_fine : ndarray, shape ``(Q_fine, B, R_chunk, S)``
        Unshifted barcode-state log-likelihoods on the fine uniform midpoint grid.
    mu_fine, lw_fine : ndarray, shape ``(Q_fine,)``
        Fine grid node locations and exact midpoint truncated-Gaussian log-weights.
    sd, bound : float
        Truncated-Gaussian prior scale and half-width bound.
    state_prior : ndarray, shape ``(S,)``
        State prior probabilities.
    n_keep : int
        Target node count per segment (shared across all barcodes and competing
        states within each segment).
    active_drop : float
        Log-posterior threshold below each segment's peak defining active support.

    Returns
    -------
    raw_ll_sel : ndarray, shape ``(n_keep, B, R_chunk, S)``
    mu_lw_sel : ndarray, shape ``(n_keep, R_chunk)``
    mu_sel : ndarray, shape ``(n_keep, R_chunk)``
    """
    q_fine, b_count, r_count, s_count = raw_ll_fine.shape
    k = int(n_keep)
    lp = np.log(np.asarray(state_prior, dtype=np.float64))

    # Clonal-null, prior-weighted independent, and uniform-state-prior upper-bound
    # offset profiles: (Q_fine, R_chunk). Including the uniform-state-prior profile
    # avoids penalising a multi-barcode clade sharing a non-baseline state by
    # K_clade * log(prior_alt), which could otherwise shift the selector peak away
    # from the fitted clone-tree peak.
    l0_qr = (
        logsumexp(raw_ll_fine.sum(axis=1) + lp[None, None, :], axis=-1)
        + lw_fine[:, None]
    )
    u_prior_qr = (
        logsumexp(raw_ll_fine + lp[None, None, None, :], axis=-1).sum(axis=1)
        + lw_fine[:, None]
    )
    u_unif_qr = logsumexp(raw_ll_fine, axis=-1).sum(axis=1) + lw_fine[:, None]

    # Wide-segment fallback indices and exact full-domain midpoint weights
    idx_wide = np.round(np.linspace(0, q_fine - 1, k)).astype(np.int64)
    mu_wide = mu_fine[idx_wide]
    lw_wide = -0.5 * (mu_wide / float(sd)) ** 2
    lw_wide = lw_wide - float(logsumexp(lw_wide))

    max_stride = max(1, q_fine // k)
    stride_grids = []
    for stride in range(1, max_stride + 1):
        offset = ((q_fine - 1) % stride) // 2
        sub_idx = np.arange(offset, q_fine, stride, dtype=np.int64)
        if len(sub_idx) < k:
            break
        stride_grids.append((stride, math.log(float(stride)), sub_idx))

    raw_ll_out = np.empty((k, b_count, r_count, s_count), dtype=np.float64)
    mu_lw_out = np.empty((k, r_count), dtype=np.float64)
    mu_out = np.empty((k, r_count), dtype=np.float64)

    for r in range(r_count):
        l0_r = l0_qr[:, r]
        up_r = u_prior_qr[:, r]
        uu_r = u_unif_qr[:, r]
        m0 = float(np.max(l0_r))
        mp = float(np.max(up_r))
        mu_u = float(np.max(uu_r))
        if not (math.isfinite(m0) or math.isfinite(mp) or math.isfinite(mu_u)):
            raw_ll_out[:, :, r, :] = raw_ll_fine[idx_wide, :, r, :]
            mu_lw_out[:, r] = lw_wide
            mu_out[:, r] = mu_wide
            continue
        s0 = (l0_r - m0) if math.isfinite(m0) else np.full(q_fine, -np.inf)
        sp_r = (up_r - mp) if math.isfinite(mp) else np.full(q_fine, -np.inf)
        su = (uu_r - mu_u) if math.isfinite(mu_u) else np.full(q_fine, -np.inf)
        score = np.maximum(np.maximum(s0, sp_r), su)

        chosen = None
        chosen_lw = None
        for _, log_stride, sub_idx in stride_grids:
            sub_score = score[sub_idx]
            if int(np.sum(sub_score > active_drop)) <= k:
                if len(sub_idx) == k:
                    chosen = sub_idx
                    chosen_lw = lw_fine[chosen] - float(logsumexp(lw_fine[chosen]))
                else:
                    top_local = np.sort(np.argpartition(sub_score, -k)[-k:])
                    chosen = sub_idx[top_local]
                    chosen_lw = lw_fine[chosen] + log_stride
                break

        if chosen is None:
            raw_ll_out[:, :, r, :] = raw_ll_fine[idx_wide, :, r, :]
            mu_lw_out[:, r] = lw_wide
            mu_out[:, r] = mu_wide
        else:
            raw_ll_out[:, :, r, :] = raw_ll_fine[chosen, :, r, :]
            mu_lw_out[:, r] = chosen_lw
            mu_out[:, r] = mu_fine[chosen]

    return raw_ll_out, mu_lw_out, mu_out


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
