"""Cohort phase fitting and held-out scoring with a spike at balanced AF."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit
from scipy.stats import betabinom

from .hmm import HMMEngine

_PHASE_AF_GRID = np.linspace(0.01, 0.99, 51)
_PHASE_AF_GRID.flags.writeable = False
_PHASE_BALANCED_INDEX = len(_PHASE_AF_GRID) // 2


def phase_emissions(h1_w, h2_w, het_w, conc, q_grid):

    n_w = h1_w + h2_w
    q_arr = np.asarray(q_grid, dtype=np.float64)
    out = np.zeros((*h1_w.shape, len(q_arr), 2), dtype=np.float64)
    nz_l, nz_b = np.nonzero((n_w > 0) & (het_w[:, None] != 0.0))
    if not len(nz_l):
        return out
    h1_nz = h1_w[nz_l, nz_b, None]
    n_nz = n_w[nz_l, nz_b, None]
    w_nz = het_w[nz_l, None]
    a = conc * q_arr[None, :]
    b = conc * (1.0 - q_arr[None, :])
    ll0 = w_nz * betabinom.logpmf(h1_nz, n_nz, a, b)
    out[nz_l, nz_b, :, 0] = ll0
    if np.allclose(q_arr + q_arr[::-1], 1.0, rtol=0.0, atol=1e-14):
        out[nz_l, nz_b, :, 1] = ll0[:, ::-1]
    else:
        h2_nz = h2_w[nz_l, nz_b, None]
        out[nz_l, nz_b, :, 1] = w_nz * betabinom.logpmf(h2_nz, n_nz, a, b)
    return out


def _fit_window_phase_spike(
    e,
    eng,
    q_grid,
    q_logit,
    *,
    prior_sd: float,
    spike_penalty: float,
    max_iterations: int,
    rng,
):
    """Spike-at-0.50 coordinate-ascent phase fit for one window.

    Returns ``(post, idx)`` if at least one barcode moves off ``q = 0.50``
    above ``spike_penalty``, else ``(None, None)``.
    """

    _, n_groups, _k, _ = e.shape
    bar = np.arange(n_groups)
    k_bal = _PHASE_BALANCED_INDEX

    # Spike at q = 0.50 (zero penalty) vs slab penalty for moving off balanced.
    penalty = -0.5 * (q_logit / prior_sd) ** 2 - spike_penalty
    penalty[k_bal] = 0.0

    common = e.sum(axis=1)
    scores = np.array(
        [eng.infer(common[:, k], marginals=False) for k in range(k_bal + 1)]
    )
    k0 = int(np.argmax(scores))
    q0 = q_grid[k0]
    starts = [
        np.full(n_groups, k_bal),
        np.full(n_groups, 10),
        np.argmin(
            np.abs(
                q_grid[None, :]
                - expit(logit(q0) + rng.normal(0.0, 0.8, n_groups))[:, None]
            ),
            axis=1,
        ),
    ]
    if k0 != k_bal:
        starts.insert(0, np.full(n_groups, k0))

    best = None
    for start in starts:
        idx = start.copy()
        for _ in range(max_iterations):
            if np.all(idx == k_bal):
                # Symmetric emissions at q = 0.50 carry no phase information.
                post = eng.infer(e[:, bar, idx].sum(axis=1))
                break
            post = eng.infer(e[:, bar, idx].sum(axis=1))
            expected = (
                np.einsum("lbkh,lh->bk", e, post.probabilities) + penalty[None, :]
            )
            new = expected.argmax(axis=1)
            if np.array_equal(idx, new):
                break
            idx = new
        post = eng.infer(e[:, bar, idx].sum(axis=1))
        obj = float(post.log_evidence) + float(penalty[idx].sum())
        if best is None or obj > best[0]:
            best = (obj, post, idx)

    if best is None or np.all(best[2] == k_bal):
        return None, None
    return best[1], best[2]


def _cv_heldout_phase_passes(
    post_train, idx_train, e_test, tr_w, init_phase, *, min_cv_gain: float
) -> bool:
    """Out-of-sample CV check for a learned window phase chain.

    Requires the learned ``(phase_chain, allele_freqs)`` from the training half
    to beat the balanced diploid null (``q = 0.50``) by at least ``min_cv_gain``
    nats on the held-out half, and never perform worse than the unbiased
    Beagle + read-backed phase transition prior at the same ``allele_freqs``.
    """

    n_groups = e_test.shape[1]
    bar = np.arange(n_groups)
    em_test = e_test[:, bar, idx_train].sum(axis=1)
    q_tr, log_tr = post_train.markov_parameters()
    ll_learned = float(HMMEngine(log_tr, q_tr[0]).infer(em_test, marginals=False))
    ll_null = float(e_test[:, :, _PHASE_BALANCED_INDEX, 0].sum())
    if (ll_learned - ll_null) < min_cv_gain:
        return False
    ll_prior = float(HMMEngine(tr_w, init_phase).infer(em_test, marginals=False))
    return (ll_learned - ll_prior) >= 0.0


_PHASE_LOGITS = logit(_PHASE_AF_GRID)
_INITIAL = np.log(np.array([0.5, 0.5]))


@dataclass(frozen=True)
class WindowPhaseModel:
    concentration: float
    prior_sd: float
    spike_penalty: float
    max_iterations: int

    def _fit(self, emissions, engine, rng):
        return _fit_window_phase_spike(
            emissions,
            engine,
            _PHASE_AF_GRID,
            _PHASE_LOGITS,
            prior_sd=self.prior_sd,
            spike_penalty=self.spike_penalty,
            max_iterations=self.max_iterations,
            rng=rng,
        )

    def fit(self, h1, h2, het, transitions, rng):
        """Return the fitted phase posterior, or None for a balanced window."""
        emissions = phase_emissions(h1, h2, het, self.concentration, _PHASE_AF_GRID)
        post, _ = self._fit(emissions, HMMEngine(transitions, _INITIAL), rng)
        return post

    def validates(self, first, second, het, transitions, rng, min_gain):
        """Check both train/test directions, stopping at the first failed prediction."""
        if any(float((a + b).sum()) <= 0 for a, b in (first, second)):
            return False
        engine = HMMEngine(transitions, _INITIAL)
        left, right = (
            phase_emissions(a, b, het, self.concentration, _PHASE_AF_GRID)
            for a, b in (first, second)
        )
        for train, test in ((left, right), (right, left)):
            post, idx = self._fit(train, engine, rng)
            if post is None or not _cv_heldout_phase_passes(
                post, idx, test, transitions, _INITIAL, min_cv_gain=min_gain
            ):
                return False
        return True
