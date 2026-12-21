"""Independent-phase proposal scores. Only the paired marginal decides merges."""

from dataclasses import dataclass

import numpy as np
from numba import njit, prange
from scipy.special import logsumexp

from .logmath import lae, lse_add_n
from .regulatory import _mixture_log_mass, mixture_rule
from .segment_evidence_kernels import _build_unit_bridges, _fill_unit_step


@njit(cache=True, nogil=True)
def _isolated(b, h, em, ase, w, ph, starts, ends, eps):
    bridges = _build_unit_bridges(ph, starts, ends)
    k = em.shape[2]
    m = np.empty((k, 2, 2))
    out = np.empty((len(b), k))
    for i in range(len(b)):
        a = b[i]
        u = h[i]
        _fill_unit_step(
            m,
            em[a],
            ase[a],
            w,
            ph,
            starts[u],
            ends[u],
            bridges[u],
            eps > 0,
            np.log1p(-eps),
            np.log(eps) if eps else -np.inf,
        )
        for j in range(k):
            out[i, j] = np.logaddexp(
                np.logaddexp(m[j, 0, 0], m[j, 0, 1]),
                np.logaddexp(m[j, 1, 0], m[j, 1, 1]),
            ) - np.log(2.0)
    return out


@dataclass(frozen=True)
class UnitBatch:
    segment: int
    barcode: np.ndarray
    unit: np.ndarray
    isolated: np.ndarray
    omitted: np.ndarray


def unit_batch(
    segment,
    first,
    barcodes,
    loci,
    em,
    ase,
    weights,
    phase,
    starts,
    ends,
    eps,
    groups,
    prior,
    full,
    omitted,
):
    """Retain only observed barcode/unit pairs and remove orientation conditioning."""
    bc, unit = np.unique(
        np.stack((barcodes, np.searchsorted(ends, loci, side="right")), axis=1), axis=0
    ).T
    isolated = _isolated(bc, unit, em, ase, weights, phase, starts, ends, eps)

    def collapse(x):
        return np.column_stack(
            [
                logsumexp(x[:, q] + np.log(prior[q] / prior[q].sum()), axis=1)
                for q in groups
            ]
        )

    return UnitBatch(
        segment,
        bc + first,
        unit,
        collapse(isolated),
        collapse(omitted[bc, unit]) - collapse(full[bc]),
    )


@njit(cache=True, nogil=True)
def _unit_masses(values, edges, lp, h, w):
    return np.array(
        [
            _mixture_log_mass(values[edges[j] : edges[j + 1]], lp, h, w)
            for j in range(len(edges) - 1)
        ]
    )


@dataclass(frozen=True)
class ProposalUnits:
    segment: np.ndarray
    index: np.ndarray
    barcode: np.ndarray
    omitted: np.ndarray
    log_mass: np.ndarray

    @classmethod
    def build(cls, batches, prior):
        keys = np.concatenate(
            [
                np.column_stack((np.full(len(b.unit), b.segment), b.unit))
                for b in batches
            ]
        )
        unique, idx = np.unique(keys, axis=0, return_inverse=True)
        idx = idx.ravel()
        edges = np.r_[0, np.cumsum(np.bincount(idx))]
        values = np.concatenate([b.isolated for b in batches])[idx.argsort()]
        mass = _unit_masses(values, edges, np.log(prior), *mixture_rule(48))
        return cls(
            unique[:, 0],
            idx,
            np.concatenate([b.barcode for b in batches]),
            np.concatenate([b.omitted for b in batches]),
            mass,
        )

    def adjustment(self, fit, probability):
        """Approximate the regulatory prior by allowing at most one unit per segment."""
        x = fit.grid
        omission = np.zeros((len(self.segment), *x.shape[2:]))
        np.add.at(omission, (self.index, fit.membership[self.barcode]), self.omitted)
        delta = _omission_ratios(
            x,
            fit.weights,
            fit.log_prior,
            fit.parents,
            fit.children,
            fit.root,
            fit.reset,
            fit.stay,
            omission,
            self.segment,
        )
        sums = np.full(len(x), -np.inf)
        np.logaddexp.at(sums, self.segment, delta + self.log_mass)
        return np.logaddexp(0, sums + np.log(probability / (1 - probability))).sum()


@njit(cache=True, nogil=True)
def log_partition(x, w, lp, parent, child, root, eps, stay, v):
    q, k, s = x.shape
    up = np.empty((len(parent) + 1, s))
    total = -np.inf
    for i in range(q):
        if w[i] == -np.inf:
            continue
        up[:k] = x[i] + v
        up[k:] = 0
        for j in range(len(parent)):
            a = parent[j]
            b = child[j]
            y = eps[j] + lse_add_n(up[b], lp, s)
            for h in range(s):
                up[a, h] += lae(y, stay[j] + up[b, h])
        total = lae(total, w[i] + lse_add_n(up[root], lp, s))
    return total


@njit(cache=True, nogil=True)
def _offset_sum(x, w, p, pa, ch, root, ep, st, v, profile, baseline):
    q, k, s = x.shape
    up = np.empty((len(pa) + 1, s))
    total = -np.inf
    span = 0.0
    for a in range(k):
        span += np.max(v[a]) - np.min(v[a])
    threshold = -np.inf if baseline else np.max(profile) - span - 40
    for i in range(q):
        if w[i] == -np.inf or (not baseline and profile[i] < threshold):
            continue
        shift = w[i]
        for a in range(k):
            peak = -np.inf
            for b in range(s):
                peak = max(peak, x[i, a, b] + v[a, b])
            shift += peak
            for b in range(s):
                up[a, b] = np.exp(x[i, a, b] + v[a, b] - peak)
        up[k:] = 1.0
        for j in range(len(pa)):
            a = pa[j]
            b = ch[j]
            z = 0.0
            for m in range(s):
                z += p[m] * up[b, m]
            for m in range(s):
                up[a, m] *= ep[j] * z + st[j] * up[b, m]
        z = 0.0
        for m in range(s):
            z += p[m] * up[root, m]
        val = shift + np.log(z)
        if z < 1e-230 or not np.isfinite(val):
            val = log_partition(
                x[i : i + 1],
                w[i : i + 1],
                np.log(p),
                pa,
                ch,
                root,
                np.log(ep),
                np.log(st),
                v,
            )
        if baseline:
            profile[i] = val
        total = lae(total, val)
    return total


@njit(cache=True, parallel=True)
def _omission_ratios(x, w, lp, pa, ch, root, le, ls, v, rs):
    out = np.empty(len(rs))
    base = np.empty(len(x))
    profile = np.full(w.shape, -np.inf)
    p = np.exp(lp)
    ep = np.exp(le)
    st = np.exp(ls)
    zero = np.zeros((x.shape[2], x.shape[3]))
    for r in prange(len(x)):
        base[r] = _offset_sum(
            x[r], w[r], p, pa, ch, root, ep, st, zero, profile[r], True
        )
    for j in prange(len(rs)):
        r = rs[j]
        out[j] = (
            _offset_sum(x[r], w[r], p, pa, ch, root, ep, st, v[j], profile[r], False)
            - base[r]
        )
    return out
