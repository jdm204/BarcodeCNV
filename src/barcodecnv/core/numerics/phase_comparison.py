"""Batched shared-phase contraction marginals, conditional on the ordinary VB rates."""

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.special import logsumexp as lse

from .clone_tree_kernels import _scaled_pool, f81_vb_fit_rates
from .logmath import lae, lse_add
from .phase_guides import alleles
from .phase_tree import constrained
from .shared_phase import PhaseTree, _draw, _exact_paths, _initialize, _replace
from .tree_offsets import adaptive_rule
from .tree_scoring import (
    VB_MAX_ITERATIONS,
    VB_TOLERANCE,
    postorder_arrays,
    tree_partition_prior,
)


@dataclass(frozen=True)
class ComparisonFit:
    log_prior: np.ndarray
    parents: np.ndarray
    children: np.ndarray
    root: int
    reset: np.ndarray
    stay: np.ndarray
    score: float

    @classmethod
    def fit_variants(cls, grid, weights, trees, prior, options):
        """All topologies of one partition share the same scaled observations."""
        scaled = _scaled_pool(grid)
        return [
            cls.fit(grid, weights, t.z, t.edges, prior, options, scaled) for t in trees
        ]

    @classmethod
    def fit(cls, grid, weights, membership, edges, prior, options, scaled=None):
        pa, ch, root = postorder_arrays(edges, len(edges) + 1)
        lp = np.log(prior)
        score, reset, stay = f81_vb_fit_rates(
            grid,
            weights,
            lp,
            pa,
            ch,
            len(pa),
            len(pa) + 1,
            root,
            options.edge_prior_alpha,
            options.edge_prior_beta,
            VB_MAX_ITERATIONS,
            VB_TOLERANCE,
            scaled,
        )
        score += tree_partition_prior(
            membership, options.concentration, options.size_prior_weight
        )
        return cls(lp, pa, ch, root, reset, stay, score)

    def oriented(self, groups):
        rates = np.exp(self.reset - np.logaddexp(self.reset, self.stay))
        return PhaseTree.build(
            np.exp(self.log_prior),
            groups,
            np.column_stack((self.parents, self.children)),
            rates,
            self.root,
        )


@njit(cache=True, nogil=True)
def _integrate(x, lw, lp, rates, edges, roots, joins, v, wt):
    # x: K,Q,S. Form scaled leaf emissions once per offset and path.
    k, q, s = x.shape
    a = len(roots)
    up = np.empty((edges.shape[1] + 1, s))
    loc = np.empty((k, s))
    totals = np.full(a, -np.inf)
    pr = np.exp(lp)
    # A normalised F81 tree averages products of factors in [0, 1].
    # Allow for unnormalised priors by bounding each transition row sum.
    log_mass_bound = (edges.shape[1] + 1) * max(0.0, np.log(pr.sum()))
    le = np.log(rates)
    ls = np.log1p(-rates)
    for i in range(len(wt)):
        for j in range(q):
            shift = wt[i] + lw[j]
            if shift == -np.inf:
                continue
            for b in range(k):
                peak = -np.inf
                for h in range(s):
                    z = x[b, j, h] + v[i, b, h]
                    loc[b, h] = z
                    peak = max(peak, z)
                shift += peak
                for h in range(s):
                    loc[b, h] = np.exp(loc[b, h] - peak)
            for d in range(a):
                # Even the upper bound would be discarded by lae at -45.
                # Leave three extra nats of slack for rounding in the bound.
                if shift + log_mass_bound < totals[d] - 48.0:
                    continue
                up[:] = 1.0
                for b in range(k):
                    for h in range(s):
                        up[joins[d, b], h] *= loc[b, h]
                for edge in range(edges.shape[1]):
                    u, w = edges[d, edge]
                    if u < 0:
                        break
                    z = 0.0
                    for h in range(s):
                        z += pr[h] * up[w, h]
                    for h in range(s):
                        up[u, h] *= rates[d, edge] * z + (1 - rates[d, edge]) * up[w, h]
                z = 0.0
                for h in range(s):
                    z += pr[h] * up[roots[d], h]
                if z > 1e-220:
                    val = shift + np.log(z)
                else:
                    up[:] = 0.0
                    for b in range(k):
                        for h in range(s):
                            up[joins[d, b], h] += x[b, j, h] + v[i, b, h]
                    for edge in range(edges.shape[1]):
                        u, w = edges[d, edge]
                        if u < 0:
                            break
                        z = le[d, edge] + lse_add(up[w], lp)
                        for h in range(s):
                            up[u, h] += lae(z, ls[d, edge] + up[w, h])
                    val = wt[i] + lw[j] + lse_add(up[roots[d]], lp)
                totals[d] = lae(totals[d], val)
    return totals


@dataclass(frozen=True)
class ContractionBatch:
    """Incumbent first. Each alternative keeps membership or joins one pair."""

    models: tuple[PhaseTree, ...]
    pairs: tuple[tuple[int, int] | None, ...]
    edges: np.ndarray
    rates: np.ndarray
    roots: np.ndarray
    joins: np.ndarray

    @classmethod
    def build(cls, models, pairs, k):
        models, pairs = tuple(models), tuple(pairs)
        size = len(models)
        if not size or size != len(pairs) + 1:
            raise ValueError("Need one tree per alternative and one incumbent")
        edges = np.full(
            (size, max(len(m.edges) for m in models), 2), -1, dtype=np.int64
        )
        rates = np.full(edges.shape[:2], 0.5)
        joins = np.tile(np.arange(k), (size, 1))
        for i, model in enumerate(models):
            n = len(model.edges)
            edges[i, :n] = model.edges
            rates[i, :n] = model.rates
            if i and pairs[i - 1] is not None:
                a, b = pairs[i - 1]
                if not 0 <= a < b < k:
                    raise ValueError("Expected ordered observed groups")
                joins[i, b] = a
                joins[i, b + 1 :] -= 1
        return cls(
            models, pairs, edges, rates, np.array([m.root for m in models]), joins
        )

    def integrate(self, rna, lw, v, wt):
        return _integrate(
            rna,
            lw,
            self.models[0].log_prior,
            self.rates,
            self.edges,
            self.roots,
            self.joins,
            v,
            wt,
        )

    def guide_priors(self, states):
        """A merged state lifts uniquely to equal oriented states on both tips."""
        priors = np.full((len(self.models), len(states)), -np.inf)
        priors[0] = constrained(states, *self.models[0].args, copy_masses=False)[0]
        for i, pair in enumerate(self.pairs, 1):
            if pair is None:
                priors[i] = constrained(
                    states, *self.models[i].args, copy_masses=False
                )[0]
                continue
            a, b = pair
            keep = states[:, a] == states[:, b]
            if keep.any():
                reduced = np.ascontiguousarray(np.delete(states[keep], b, axis=1))
                priors[i, keep] = constrained(
                    reduced, *self.models[i].args, copy_masses=False
                )[0]
        return priors

    def segment_correction(
        self, r, record, *, z, pilot, pooled, profile, grid, weights, seed
    ):
        """Replace the pooled additive allele terms on both offset grids.

        Keep the pilot's normalization shift with the allele term so the
        remaining RNA likelihood has the same origin on both grids.
        """
        if not len(record.starts):
            return np.zeros(len(self.models))
        k = grid.shape[2]
        af = np.zeros(grid.shape[2:])
        np.add.at(af, z, pilot.alleles[:, r] + pilot.shift[:, r, None])
        offsets = PhaseOffsets(pilot.x, pilot.sd, pooled[r] - af, profile[:, r])
        rna = (grid[r] - af).transpose(1, 0, 2)[:, :, self.models[0].mapping]
        return self.correction(
            record, rna, weights[r], af, record.guide_inputs(z, k), [seed, r], offsets
        )

    def correction(self, record, rna, lw, af, inputs, seed, offsets=None, draws=128):
        """Replace additive allele evidence conditional on each tree's fitted rates."""
        model = self.models[0]
        base = self.integrate(rna, lw, af[:, model.mapping][None], np.zeros(1))
        if len(record.transitions) <= 4:
            paths, wt = _exact_paths(record)
            loci = np.arange(len(record.transitions))
            v = np.stack([alleles(paths, loci, e) for e in inputs[0]], axis=1)
            return self.integrate(rna, lw, v, wt) - base

        rng = np.random.default_rng(seed)
        guides = _initialize(model, rna, lw, af, inputs, rng, retain=draws // 2)
        v, paths, wt, ll = _draw(guides, model, inputs, draws, rng)
        _, ix, rev = np.unique(paths, axis=0, return_index=True, return_inverse=True)
        weights = np.full(len(ix), -np.inf)
        np.logaddexp.at(weights, rev.ravel(), wt)
        y = guides.states
        priors = self.guide_priors(y)
        # Non-invariant configurations represent both global orientations.
        priors += np.log(1.0 + (model.flip[y] != y).any(1))
        if offsets is not None:
            rna, lw = offsets.refine(
                model.mapping, y, priors, guides.normalizers, len(lw)
            )
        raw = self.integrate(rna, lw, v[ix], weights)
        sampled = lse(
            np.stack(np.split(ll[ix], 2, axis=1), axis=2) + weights[:, None, None],
            axis=(0, 2),
        ) - np.log(2)
        log_rna = lse(lw + sum(rna[b][:, col].T for b, col in enumerate(y.T)), axis=1)
        z = priors + log_rna
        return (
            _replace(raw, lse(z + sampled, axis=1), lse(z + guides.normalizers, axis=1))
            - base
        )


@dataclass(frozen=True)
class PhaseOffsets:
    """One segment's RNA curves at pilot knots, before orientation expansion."""

    x: np.ndarray
    sd: float
    rna: np.ndarray
    profile: np.ndarray

    def refine(self, mapping, states, priors, normalizers, count):
        """Cover peaks shifted by shared phase, preserving the additive envelope.

        At fixed oriented states the phase marginal is independent of offset.
        Reuse it to profile each tree cheaply on the original pilot knots.
        """
        curves = sum(self.rna[:, b, col].T for b, col in enumerate(mapping[states].T))
        curves += normalizers[:, None] - 0.5 * (self.x / self.sd) ** 2
        profile = _guide_envelope(self.profile, priors, curves)
        rule = adaptive_rule(self.x, profile[:, None], count, self.sd)
        idx = rule.left[0, :, None] + np.arange(4)
        grid = np.einsum("qi,qiks->kqs", rule.coefficients[0], self.rna[idx])
        return grid[:, :, mapping], rule.log_weights[:, 0]


def _guide_envelope(profile, priors, curves):
    """Maximise relative offset support across trees without a tree × guide × knot tensor."""
    envelope = profile.copy()
    peak = curves.max(axis=0)
    with np.errstate(invalid="ignore", divide="ignore", under="ignore"):
        basis = np.exp(curves - peak)
        for start in range(0, len(priors), 128):
            block = priors[start : start + 128]
            block = block[np.isfinite(block.max(axis=1))]
            if not len(block):
                continue
            # Each tree is normalised below, so its own prior shift cancels.
            block = block - block.max(axis=1, keepdims=True)
            # Segment workers already run in parallel. Avoid threaded BLAS.
            mass = np.einsum("tg,gq->tq", np.exp(block), basis)
            scores = np.log(mass) + peak
            for i in np.flatnonzero(~(mass > 1e-200).all(axis=1)):
                bad = ~(mass[i] > 1e-200)
                scores[i, bad] = lse(curves[:, bad] + block[i, :, None], axis=0)
            best = scores.max(axis=1, keepdims=True)
            relative = np.where(np.isfinite(best), scores - best, -np.inf)
            np.maximum(envelope, relative.max(axis=0), out=envelope)
    return envelope
