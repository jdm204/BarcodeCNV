"""Reference-free shared-phase regional beta-binomial comparisons.

The AF grid is a numerical approximation, not an absolute CN state catalogue.
"""

import numpy as np
from numba import njit
from scipy.special import expit, logit
from scipy.stats import betabinom

Q = np.linspace(0.01, 0.99, 51)
Q.flags.writeable = False


@njit(cache=True)
def phase(e, tr):
    n = len(e)
    f = np.empty_like(e)
    pred = np.array([-np.log(2.0), -np.log(2.0)])
    score = 0.0
    for i in range(n):
        row = pred + e[i]
        s = np.logaddexp(row[0], row[1])
        score += s
        f[i] = row - s
        if i < n - 1:
            pred[0] = np.logaddexp(f[i, 0] + tr[i, 0, 0], f[i, 1] + tr[i, 1, 0])
            pred[1] = np.logaddexp(f[i, 0] + tr[i, 0, 1], f[i, 1] + tr[i, 1, 1])
    p = np.empty_like(e)
    back = np.zeros(2)
    for i in range(n - 1, -1, -1):
        row = f[i] + back
        s = np.logaddexp(row[0], row[1])
        p[i] = np.exp(row - s)
        if i > 0:
            row = e[i] + back
            back[0] = np.logaddexp(tr[i - 1, 0, 0] + row[0], tr[i - 1, 0, 1] + row[1])
            back[1] = np.logaddexp(tr[i - 1, 1, 0] + row[0], tr[i - 1, 1, 1] + row[1])
            back -= max(back)
    return score, p


def emissions(h1, h2, het, concentration=20.0):
    n = h1 + h2
    return np.stack(
        [
            het[:, None, None]
            * betabinom.logpmf(
                h[:, :, None], n[:, :, None], concentration * Q, concentration * (1 - Q)
            )
            for h in [h1, h2]
        ],
        axis=-1,
    )


def fit(e, tr, *, seed=41001, prior_sd=1.5, max_iterations=60):
    L, B, K, _ = e.shape
    common = e.sum(1)
    scores = np.array([phase(common[:, k], tr)[0] for k in range(K)])
    k0 = int(np.argmax(scores[: K // 2 + 1]))
    q0 = Q[k0]
    nullidx = np.full(B, k0)
    nullscore = scores[k0]
    rng = np.random.default_rng(seed)
    starts = [
        nullidx,
        np.full(B, 10),
        np.argmin(
            abs(Q[None, :] - expit(logit(q0) + rng.normal(0, 0.8, B))[:, None]), axis=1
        ),
    ]
    penalty = -0.5 * ((logit(Q) - logit(q0)) / prior_sd) ** 2
    best = None
    bar = np.arange(B)
    iters = []
    for start in starts:
        ix = start.copy()
        for _iteration in range(max_iterations):
            total = e[:, bar, ix].sum(1)
            ll, p = phase(total, tr)
            objective = ll + penalty[ix].sum()
            expected = np.einsum("lbkh,lh->bk", e, p) + penalty[None, :]
            new = expected.argmax(1)
            if np.array_equal(ix, new):
                break
            ix = new
        ll, p = phase(e[:, bar, ix].sum(1), tr)
        objective = ll + penalty[ix].sum()
        iters.append(_iteration + 1)
        if best is None or objective > best[0]:
            best = (objective, ix.copy(), ll, p)
    return (
        nullidx,
        best[1],
        dict(
            null_score=float(nullscore),
            alternative_score=float(best[2]),
            iterations=max(iters),
            converged=max(iters) < max_iterations,
        ),
    )


def predictive(train, test, tr, ix):
    bar = np.arange(train.shape[1])
    a = train[:, bar, ix].sum(1)
    b = test[:, bar, ix].sum(1)
    return phase(a + b, tr)[0] - phase(a, tr)[0]
