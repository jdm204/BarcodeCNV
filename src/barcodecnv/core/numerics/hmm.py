"""Small numerical adapter for dynamic HMMs, independent of the CN model.

SciPy supplies logsumexp for validation; Numba compiles the sequential recursions.
Well-connected chains use scaled probability arithmetic. Chains containing tiny
or zero transitions use log arithmetic, preserving paths that recover later.
No probability floor or transition regularisation is introduced.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.special import logsumexp


@njit(cache=True)
def _lse2(a, b):
    if a == -np.inf:
        return b
    if b == -np.inf:
        return a
    if a >= b:
        return a + np.log1p(np.exp(b - a))
    return b + np.log1p(np.exp(a - b))


@njit(cache=True)
def _logsum(a):
    m = np.max(a)
    if m == -np.inf:
        return m
    return m + np.log(np.exp(a - m).sum())


@njit(cache=True)
def _viterbi(e, tr, initial):
    """Max-product counterpart of the existing dynamic log-space recursion."""
    n, k = e.shape
    back = np.empty((n, k), np.int32)
    score = initial + e[0]
    for t in range(1, n):
        next_score = np.empty(k)
        for j in range(k):
            candidates = score + tr[t - 1, :, j]
            i = np.argmax(candidates)
            back[t, j] = i
            next_score[j] = candidates[i] + e[t, j]
        score = next_score
    path = np.empty(n, np.int32)
    path[-1] = np.argmax(score)
    best = score[path[-1]]
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path, best


@njit(cache=True)
def _forward(e, tr, initial, logarithmic):
    tmax, k = e.shape
    f = np.empty_like(e)
    pred = initial.copy()
    norm = 0.0
    for t in range(tmax):
        row = pred + e[t]
        z = _logsum(row)
        norm += z
        f[t] = row - z
        if t + 1 < tmax:
            for j in range(k):
                if logarithmic:
                    pred[j] = _logsum(f[t] + tr[t, :, j])
                else:
                    pred[j] = np.log(np.sum(np.exp(f[t]) * np.exp(tr[t, :, j])))
    return f, norm


@njit(cache=True)
def _smooth(f, e, tr, logarithmic):
    tmax, k = e.shape
    p = np.empty_like(e)
    beta = np.zeros(k)
    for t in range(tmax - 1, -1, -1):
        row = f[t] + beta
        p[t] = np.exp(row - _logsum(row))
        if t:
            potential = e[t] + beta
            potential -= np.max(potential)
            for i in range(k):
                if logarithmic:
                    beta[i] = _logsum(tr[t - 1, i, :] + potential)
                else:
                    beta[i] = np.log(
                        np.sum(np.exp(tr[t - 1, i, :]) * np.exp(potential))
                    )
            beta -= np.max(beta)
    return p


@njit(cache=True)
def _sample(f, tr, uniforms):
    draws, tmax = uniforms.shape
    paths = np.empty((draws, tmax), np.int32)
    k = f.shape[1]
    # All independent draws reuse the K backward conditionals at a position.
    # Keep only one position's table instead of a T × K × K cache.
    cdf = np.empty((k, k))
    for t in range(tmax - 1, -1, -1):
        for successor in range(k if t + 1 < tmax else 1):
            row = f[t].copy()
            if t + 1 < tmax:
                row += tr[t, :, successor]
            z = _logsum(row)
            cumulative = 0.0
            for j in range(k):
                cumulative += np.exp(row[j] - z) if z != -np.inf else 0.0
                cdf[successor, j] = cumulative
        for d in range(draws):
            successor = paths[d, t + 1] if t + 1 < tmax else 0
            state = k - 1
            for j in range(k):
                if uniforms[d, t] < cdf[successor, j]:
                    state = j
                    break
            paths[d, t] = state
    return paths


def _validate(emissions, transitions, initial):
    e, tr, ini = (
        np.asarray(x, dtype=np.float64) for x in (emissions, transitions, initial)
    )
    if e.ndim != 2 or not e.shape[0] or e.shape[1] < 2:
        raise ValueError("emissions must be a nonempty position × state matrix")
    t, k = e.shape
    if tr.shape != (t - 1, k, k) or ini.shape != (k,):
        raise ValueError("HMM axes disagree")
    for a in (e, tr, ini):
        if np.any(np.isnan(a)) or np.any(a == np.inf):
            raise ValueError("log potentials may be finite or -inf")
    if not np.isclose(logsumexp(ini), 0, atol=1e-10) or not np.allclose(
        logsumexp(tr, axis=2), 0, atol=1e-10
    ):
        raise ValueError("initial and transition probabilities must be normalized")
    return e, tr, ini


@dataclass(frozen=True)
class HMMPosterior:
    probabilities: np.ndarray
    log_evidence: float
    _filtered: np.ndarray
    _transitions: np.ndarray

    def markov_parameters(self):
        """Normalized log marginals and forward transitions of this posterior.

        Bayes' rule gives the reverse kernel from filtered probabilities and
        prior transitions. Run the existing forward recursion in reverse to
        recover log marginals, avoiding underflow from logging probabilities.
        Transitions out of zero-mass states are arbitrary normalized rows.
        """
        k = self._filtered.shape[1]
        reverse = self._filtered[:-1, :, None] + self._transitions
        normalizer = logsumexp(reverse, axis=1, keepdims=True)
        reverse = np.subtract(
            reverse,
            normalizer,
            out=np.full_like(reverse, -np.log(k)),
            where=np.isfinite(normalizer),
        )
        reverse = reverse.transpose(0, 2, 1)
        log_marginals = _forward(
            np.zeros_like(self._filtered), reverse[::-1], self._filtered[-1], True
        )[0][::-1].copy()
        forward = reverse.transpose(0, 2, 1) + log_marginals[1:, None, :]
        normalizer = logsumexp(forward, axis=2, keepdims=True)
        forward = np.subtract(
            forward,
            normalizer,
            out=np.full_like(forward, -np.log(k)),
            where=np.isfinite(normalizer),
        )
        return log_marginals, forward

    def sample_paths(self, draws=256, seed=None):
        if not isinstance(draws, (int, np.integer)) or draws < 0:
            raise ValueError("draws must be a nonnegative integer")
        rng = np.random.default_rng(seed)
        return _sample(
            self._filtered, self._transitions, rng.random((draws, len(self._filtered)))
        )


class HMMEngine:
    """Own fixed numerical priors, reusable for different emission matrices."""

    def __init__(self, log_transitions, log_initial):
        tr = np.array(log_transitions, dtype=float, copy=True)
        initial = np.array(log_initial, dtype=float, copy=True)
        _validate(np.zeros((len(tr) + 1, len(initial))), tr, initial)
        self.transitions, self.initial = tr, initial
        self.transitions.flags.writeable = self.initial.flags.writeable = False
        self.logarithmic = bool(
            np.any(tr < np.log(np.finfo(float).eps))
            or np.any(initial < np.log(np.finfo(float).eps))
        )

    def infer(self, emissions, *, marginals=True):
        e = np.asarray(emissions, dtype=float)
        if (
            e.shape != (len(self.transitions) + 1, len(self.initial))
            or np.any(np.isnan(e))
            or np.any(e == np.inf)
        ):
            raise ValueError("invalid emissions")
        filtered, evidence = _forward(
            e, self.transitions, self.initial, self.logarithmic
        )
        if not np.isfinite(evidence):
            raise ValueError(
                "observations have zero or nonfinite probability under this HMM"
            )
        if not marginals:
            return float(evidence)
        p = _smooth(filtered, e, self.transitions, self.logarithmic)
        if not np.all(np.isfinite(p)):
            raise ArithmeticError("nonfinite HMM marginals")
        p.flags.writeable = filtered.flags.writeable = False
        return HMMPosterior(p, float(evidence), filtered, self.transitions)

    def viterbi(self, emissions):
        """Return the joint MAP state path and its unnormalized log probability."""
        e = np.asarray(emissions, dtype=float)
        if (
            e.shape != (len(self.transitions) + 1, len(self.initial))
            or np.any(np.isnan(e))
            or np.any(e == np.inf)
        ):
            raise ValueError("invalid emissions")
        path, score = _viterbi(e, self.transitions, self.initial)
        if not np.isfinite(score):
            raise ValueError(
                "observations have zero or nonfinite probability under this HMM"
            )
        path.flags.writeable = False
        return path, float(score)


@njit(cache=True)
def _phase_scores(emission, transitions, phase_initial=None):
    """Integrate phase conditional on each constant regional CN state."""
    n, states, _ = emission.shape
    v = emission[0].copy()
    if phase_initial is None:
        v -= np.log(2.0)
    else:
        v += phase_initial
    for i in range(1, n):
        for s in range(states):
            a = (
                np.logaddexp(
                    v[s, 0] + transitions[i - 1, 0, 0],
                    v[s, 1] + transitions[i - 1, 1, 0],
                )
                + emission[i, s, 0]
            )
            b = (
                np.logaddexp(
                    v[s, 0] + transitions[i - 1, 0, 1],
                    v[s, 1] + transitions[i - 1, 1, 1],
                )
                + emission[i, s, 1]
            )
            v[s, 0], v[s, 1] = a, b
    return np.logaddexp(v[:, 0], v[:, 1])


@njit(cache=True)
def _phase_forward_backward(e, tr):
    """Exact two-state phase forward-backward log-evidence and posteriors."""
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


@njit(cache=True)
def _fb_and_exact_semimarkov_map(
    em_c: np.ndarray,
    ph_log_tr: np.ndarray,
    log_init: np.ndarray,
    sw_step: np.ndarray,
    is_sym: np.ndarray,
):
    """Exact 2*K Forward-Backward + exact phase-marginalised semi-Markov MAP DP.

    In the 2*K (state, phase) HMM, switching copy-number state resets phase to
    50:50. Therefore the phase-marginalised joint log-probability of any copy-state
    sequence factors exactly over its maximal constant-state runs [a, b], with
    phase initialised at 50:50 at each run boundary a. This O(K * T^2) DP finds
    the exact global MAP copy-state sequence over all K^T paths in milliseconds.
    """
    t_len = em_c.shape[0]
    k_states = em_c.shape[1]
    m_states = 2 * k_states
    log_half = -np.log(2.0)

    alpha = np.empty((t_len, m_states), dtype=np.float64)
    beta = np.zeros((t_len, m_states), dtype=np.float64)
    post_state = np.empty((t_len, k_states), dtype=np.float64)
    st_path = np.zeros(t_len, dtype=np.int32)
    ph_path = np.zeros(t_len, dtype=np.int32)
    if t_len == 0:
        return 0.0, st_path, ph_path, post_state

    for k in range(k_states):
        li = log_init[k] + log_half
        alpha[0, 2 * k] = li + em_c[0, k, 0]
        alpha[0, 2 * k + 1] = li + em_c[0, k, 1]

    tmp_in = np.empty(m_states, dtype=np.float64)
    for t in range(1, t_len):
        sw_diff = sw_step[t - 1] + log_half
        p00 = ph_log_tr[t - 1, 0, 0]
        p01 = ph_log_tr[t - 1, 0, 1]
        p10 = ph_log_tr[t - 1, 1, 0]
        p11 = ph_log_tr[t - 1, 1, 1]
        for k in range(k_states):
            i0 = 2 * k
            i1 = i0 + 1
            other_m = -np.inf
            for j in range(m_states):
                if j != i0 and j != i1:
                    other_m = _lse2(other_m, alpha[t - 1, j])
            sw_in = other_m + sw_diff
            stay0 = _lse2(alpha[t - 1, i0] + p00, alpha[t - 1, i1] + p10)
            stay1 = _lse2(alpha[t - 1, i0] + p01, alpha[t - 1, i1] + p11)
            alpha[t, i0] = _lse2(stay0, sw_in) + em_c[t, k, 0]
            alpha[t, i1] = _lse2(stay1, sw_in) + em_c[t, k, 1]

    log_ev = _logsum(alpha[t_len - 1])

    for t in range(t_len - 2, -1, -1):
        sw_diff = sw_step[t] + log_half
        p00 = ph_log_tr[t, 0, 0]
        p01 = ph_log_tr[t, 0, 1]
        p10 = ph_log_tr[t, 1, 0]
        p11 = ph_log_tr[t, 1, 1]
        for j in range(k_states):
            tmp_in[2 * j] = em_c[t + 1, j, 0] + beta[t + 1, 2 * j]
            tmp_in[2 * j + 1] = em_c[t + 1, j, 1] + beta[t + 1, 2 * j + 1]
        for k in range(k_states):
            i0 = 2 * k
            i1 = i0 + 1
            other_m = -np.inf
            for j in range(m_states):
                if j != i0 and j != i1:
                    other_m = _lse2(other_m, tmp_in[j])
            sw_out = other_m + sw_diff
            b0 = _lse2(p00 + tmp_in[i0], p01 + tmp_in[i1])
            b1 = _lse2(p10 + tmp_in[i0], p11 + tmp_in[i1])
            beta[t, i0] = _lse2(b0, sw_out)
            beta[t, i1] = _lse2(b1, sw_out)

    for t in range(t_len):
        for k in range(k_states):
            lp0 = alpha[t, 2 * k] + beta[t, 2 * k] - log_ev
            lp1 = alpha[t, 2 * k + 1] + beta[t, 2 * k + 1] - log_ev
            post_state[t, k] = np.exp(_lse2(lp0, lp1))

    dp = np.full((t_len, k_states), -np.inf, dtype=np.float64)
    bp_start = np.zeros((t_len, k_states), dtype=np.int32)
    bp_prev = np.full((t_len, k_states), -1, dtype=np.int32)
    enter = np.empty(k_states, dtype=np.float64)
    enter_prev = np.empty(k_states, dtype=np.int32)

    for a in range(t_len):
        if a == 0:
            for k in range(k_states):
                enter[k] = log_init[k]
                enter_prev[k] = -1
        elif k_states == 1:
            break
        else:
            sw = sw_step[a - 1]
            best1_k = -1
            best1_v = -np.inf
            best2_k = -1
            best2_v = -np.inf
            for j in range(k_states):
                v = dp[a - 1, j]
                if v > best1_v:
                    best2_v = best1_v
                    best2_k = best1_k
                    best1_v = v
                    best1_k = j
                elif v > best2_v:
                    best2_v = v
                    best2_k = j
            for k in range(k_states):
                if k == best1_k:
                    enter[k] = best2_v + sw
                    enter_prev[k] = best2_k
                else:
                    enter[k] = best1_v + sw
                    enter_prev[k] = best1_k

        for k in range(k_states):
            ent = enter[k]
            if ent == -np.inf:
                continue
            ep = enter_prev[k]
            if is_sym[k]:
                seg_ll = 0.0
                for b in range(a, t_len):
                    seg_ll += em_c[b, k, 0]
                    cand = ent + seg_ll
                    if cand > dp[b, k]:
                        dp[b, k] = cand
                        bp_start[b, k] = a
                        bp_prev[b, k] = ep
            else:
                f0 = log_half + em_c[a, k, 0]
                f1 = log_half + em_c[a, k, 1]
                cand = ent + _lse2(f0, f1)
                if cand > dp[a, k]:
                    dp[a, k] = cand
                    bp_start[a, k] = a
                    bp_prev[a, k] = ep
                for b in range(a + 1, t_len):
                    p00 = ph_log_tr[b - 1, 0, 0]
                    p01 = ph_log_tr[b - 1, 0, 1]
                    p10 = ph_log_tr[b - 1, 1, 0]
                    p11 = ph_log_tr[b - 1, 1, 1]
                    nf0 = _lse2(f0 + p00, f1 + p10) + em_c[b, k, 0]
                    nf1 = _lse2(f0 + p01, f1 + p11) + em_c[b, k, 1]
                    f0 = nf0
                    f1 = nf1
                    cand = ent + _lse2(f0, f1)
                    if cand > dp[b, k]:
                        dp[b, k] = cand
                        bp_start[b, k] = a
                        bp_prev[b, k] = ep

    best_k = 0
    best_v = dp[t_len - 1, 0]
    for k in range(1, k_states):
        if dp[t_len - 1, k] > best_v:
            best_v = dp[t_len - 1, k]
            best_k = k

    cur_b = t_len - 1
    cur_k = best_k
    while cur_b >= 0:
        seg_a = bp_start[cur_b, cur_k]
        for idx in range(seg_a, cur_b + 1):
            st_path[idx] = cur_k
        next_k = bp_prev[cur_b, cur_k]
        cur_b = seg_a - 1
        cur_k = next_k

    vit0 = em_c[0, st_path[0], 0] + log_half
    vit1 = em_c[0, st_path[0], 1] + log_half
    bp_p = np.zeros((t_len, 2), dtype=np.int32)
    for t in range(1, t_len):
        sk = st_path[t]
        if sk != st_path[t - 1]:
            c00 = vit0 + log_half
            c10 = vit1 + log_half
            c01 = c00
            c11 = c10
        else:
            p00 = ph_log_tr[t - 1, 0, 0]
            p01 = ph_log_tr[t - 1, 0, 1]
            p10 = ph_log_tr[t - 1, 1, 0]
            p11 = ph_log_tr[t - 1, 1, 1]
            c00 = vit0 + p00
            c10 = vit1 + p10
            c01 = vit0 + p01
            c11 = vit1 + p11
        if c00 >= c10:
            bp_p[t, 0] = 0
            nv0 = c00 + em_c[t, sk, 0]
        else:
            bp_p[t, 0] = 1
            nv0 = c10 + em_c[t, sk, 0]
        if c01 >= c11:
            bp_p[t, 1] = 0
            nv1 = c01 + em_c[t, sk, 1]
        else:
            bp_p[t, 1] = 1
            nv1 = c11 + em_c[t, sk, 1]
        vit0 = nv0
        vit1 = nv1

    ph_path[t_len - 1] = 0 if vit0 >= vit1 else 1
    for t in range(t_len - 2, -1, -1):
        ph_path[t] = bp_p[t + 1, ph_path[t + 1]]

    return log_ev, st_path, ph_path, post_state
