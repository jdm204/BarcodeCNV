"""Array-level phase fitting, effective depths and ploidy peak likelihoods."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, expit, logit, logsumexp, softmax
from scipy.stats import betabinom

from .hmm import _phase_forward_backward
from .logmath import compress_phase

PEAKS = np.array([0.01, 0.25, 1 / 3, 0.5])
_AF_GRID = np.linspace(0.01, 0.99, 51)
_AF_GRID.flags.writeable = False


def _window_emissions(h1, h2, het, concentration=20.0):
    """Evaluate each ordered haplotype count pair once per window."""
    pairs, inverse = np.unique(
        np.column_stack((h1.ravel(), h2.ravel())), axis=0, return_inverse=True
    )
    # Both orientations share the same depth. Heterozygosity is locus-specific
    # and must be applied after restoring the locus-by-barcode layout.
    table = betabinom.logpmf(
        pairs[:, None, :],
        pairs.sum(axis=1)[:, None, None],
        concentration * _AF_GRID[:, None],
        concentration * (1 - _AF_GRID[:, None]),
    )
    emissions = table[inverse.reshape(h1.shape)]
    emissions *= het[:, None, None, None]
    return emissions


def _fit_window_phase(e, tr, *, seed=41001, prior_sd=1.5, max_iterations=60):
    _, B, K, _ = e.shape
    common = e.sum(1)
    scores = np.array([_phase_forward_backward(common[:, k], tr)[0] for k in range(K)])
    k0 = int(np.argmax(scores[: K // 2 + 1]))
    q0 = _AF_GRID[k0]
    nullidx = np.full(B, k0)
    rng = np.random.default_rng(seed)
    starts = [
        nullidx,
        np.full(B, 10),
        np.argmin(
            abs(_AF_GRID[None, :] - expit(logit(q0) + rng.normal(0, 0.8, B))[:, None]),
            axis=1,
        ),
    ]
    penalty = -0.5 * ((logit(_AF_GRID) - logit(q0)) / prior_sd) ** 2
    best = None
    bar = np.arange(B)
    for start in starts:
        ix = start.copy()
        converged = False
        for _iteration in range(max_iterations):
            total = e[:, bar, ix].sum(1)
            ll, p = _phase_forward_backward(total, tr)
            expected = np.einsum("lbkh,lh->bk", e, p) + penalty[None, :]
            new = expected.argmax(1)
            if np.array_equal(ix, new):
                converged = True
                break
            ix = new
        ll, p = _phase_forward_backward(e[:, bar, ix].sum(1), tr)
        objective = ll + penalty[ix].sum()
        if best is None or objective > best[0]:
            best = (objective, ix.copy(), converged)
    return best[1], best[2]


def window_transitions(ix, physical, genetic_cm):
    """Compose physical links, falling back to map distances when unavailable."""
    if physical is not None:
        if np.all(np.diff(ix) == 1):
            return physical[ix[:-1]]
        return compress_phase(physical, ix)
    switch = -np.expm1(-2 * np.diff(genetic_cm[ix])) / 2
    tr = np.empty((len(switch), 2, 2))
    tr[:, 0, 0] = tr[:, 1, 1] = 1 - switch
    tr[:, 0, 1] = tr[:, 1, 0] = switch
    with np.errstate(divide="ignore"):
        return np.log(tr)


def orient_window(h1, h2, het, transitions):
    """Return usable loci and their haplotype orientation, or None on nonconvergence."""
    emissions = _window_emissions(h1, h2, het)
    states, converged = _fit_window_phase(emissions, transitions)
    if not converged:
        return None
    total = emissions[:, np.arange(len(states)), states].sum(1)
    _, posterior = _phase_forward_backward(total, transitions)
    good = (posterior.max(1) >= 0.9) & (het >= 0.9)
    return good, (posterior[good, 0] >= 0.5).astype(float)


def bootstrap_depths(ycell, ncell, bootstraps, rng):
    """Resample cells within one barcode to estimate effective depth by window."""
    size = ycell.shape[1]
    weights = rng.multinomial(size, np.full(size, 1 / size), size=bootstraps).T
    y, n = ycell.sum(1), ncell.sum(1)
    yy, nn = ycell @ weights, ncell @ weights
    hf = np.divide(y, n, out=np.full(len(n), np.nan), where=n > 0)
    draws = np.divide(yy, nn, out=np.full(nn.shape, np.nan), where=nn > 0)
    valid = np.isfinite(draws)
    ct = valid.sum(1)
    mean = np.divide(
        np.where(valid, draws, 0).sum(1),
        ct,
        out=np.zeros(len(n)),
        where=ct > 0,
    )
    var = np.divide(
        np.where(valid, (draws - mean[:, None]) ** 2, 0).sum(1),
        ct - 1,
        out=np.full(len(n), np.nan),
        where=ct > 1,
    )
    q = (y + 0.5) / (n + 1)
    effective = np.minimum(n, np.divide(q * (1 - q), var, out=n.copy(), where=var > 0))
    return n, hf, effective


def peak_log_likelihoods(hf, effective_reads, concentration):
    n = effective_reads[:, None]
    y = hf[:, None] * n
    a, b = concentration * PEAKS, concentration * (1 - PEAKS)
    peaks = (
        np.logaddexp(betaln(y + a, n - y + b), betaln(n - y + a, y + b))
        - betaln(a, b)
        - np.log(2)
    )
    return np.column_stack([peaks, betaln(y + 1, n - y + 1)[:, 0]])


def fit_peak_noise(hf, effective_reads, weight):
    """Fit the shared peak concentration with span-weighted mixture likelihood."""

    def objective(theta):
        ll = peak_log_likelihoods(hf, effective_reads, np.exp(theta[0])) + np.log(
            softmax(np.r_[theta[1:], 0.0])
        )
        return -np.average(logsumexp(ll, axis=1), weights=weight)

    fits = [
        minimize(
            objective,
            np.r_[np.log(k), np.zeros(4)],
            method="L-BFGS-B",
            bounds=[(np.log(5), np.log(5000))] + [(-12, 12)] * 4,
            options={"maxiter": 200, "ftol": 1e-11},
        )
        for k in (20, 100, 500)
    ]
    finite = [r for r in fits if np.isfinite(r.fun) and np.all(np.isfinite(r.x))]
    if not finite:
        return None, {"converged": False, "message": "No finite noise fit"}
    best = min(finite, key=lambda r: r.fun)
    k = float(np.exp(best.x[0]))
    return k, dict(
        concentration=k,
        converged=bool(best.success),
        message=str(best.message),
        objective=float(best.fun),
        at_boundary=bool(k <= 5.01 or k >= 4999),
        starts=[
            dict(
                converged=bool(r.success),
                objective=float(r.fun) if np.isfinite(r.fun) else None,
            )
            for r in fits
        ],
    )


def local_log_evidence(hf, effective_reads, concentration):
    """Robust peak scores relative to a diffuse background."""
    kernel = peak_log_likelihoods(hf, effective_reads, concentration)
    robust = np.logaddexp(np.log(0.9) + kernel[:, :4], np.log(0.1) + kernel[:, 4, None])
    return np.column_stack([robust, kernel[:, 4]]) - kernel[:, 4, None]


def ploidy_votes(log_evidence):
    """Use equal local priors. LOH and diffuse background both abstain."""
    p = softmax(log_evidence)
    return p[3], p[2], p[1], p[0] + p[4]
