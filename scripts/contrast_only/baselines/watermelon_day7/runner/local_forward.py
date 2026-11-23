"""Cached reset transitions and a scaled forward sum with the original Viterbi recurrence."""

import numpy as np
from barcodecnv.local_clone_evidence import SharedGeneEvidence
from numba import njit

original = SharedGeneEvidence.score


@njit(cache=True)
def viterbi_forward(emission, mats, log_mats, prior):
    n, k = emission.shape
    path = np.empty(n, np.int64)
    back = np.empty((n, k), np.int64)
    v = np.log(prior) + emission[0]
    f = np.empty(k)
    work = np.empty(k)
    alt = np.empty(k)
    shift = np.max(emission[0])
    for i in range(k):
        f[i] = prior[i] * np.exp(emission[0, i] - shift)
    norm = np.sum(f)
    score = shift + np.log(norm)
    f /= norm
    for t in range(1, n):
        mx = np.max(emission[t])
        for j in range(k):
            a = 0.0
            best = -np.inf
            idx = 0
            for i in range(k):
                a += f[i] * mats[t - 1, i, j]
                b = v[i] + log_mats[t - 1, i, j]
                if b > best:
                    best = b
                    idx = i
            back[t, j] = idx
            alt[j] = best + emission[t, j]
            work[j] = a * np.exp(emission[t, j] - mx)
        norm = np.sum(work)
        if norm < 1e-200:
            return np.nan, path
        score += mx + np.log(norm)
        for j in range(k):
            f[j] = work[j] / norm
            v[j] = alt[j]
    path[-1] = np.argmax(v)
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return score, path


def score(self, emission, positions, split=False):
    if not hasattr(self, "matrix_cache"):
        self.matrix_cache = {}
    # Within one interval all spans are consecutive subsequences of the sorted gene vector.
    dist = np.diff(positions)
    key = (split, dist.tobytes())
    if key not in self.matrix_cache:
        st = np.exp(-dist / self.options.continuity_bp)
        mats = (
            st[:, None, None] * np.eye(self.k)
            + (1 - st[:, None, None]) * self.prior[None, None, :]
        )
        if split:
            mats = (mats[:, :, None, :, None] * mats[:, None, :, None, :]).reshape(
                len(dist), self.k**2, self.k**2
            )
        with np.errstate(divide="ignore"):
            logs = np.log(mats)
        if len(self.matrix_cache) >= 30:
            self.matrix_cache.pop(next(iter(self.matrix_cache)))
        self.matrix_cache[key] = mats, logs
    mats, logs = self.matrix_cache[key]
    prior = np.outer(self.prior, self.prior).ravel() if split else self.prior
    z, path = viterbi_forward(emission, mats, logs, prior)
    if not np.isfinite(z):
        return original(self, emission, positions, split)
    return z, path
