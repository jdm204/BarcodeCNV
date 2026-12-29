"""Clone-shared homolog orientation on a fixed F81 tree.

Condition on a trajectory (phase and one ASE flag per unit) to sum tree
states, or on oriented observed states to sum trajectories. The latter
integrals replace sampled contributions of the guides exactly.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import logsumexp as lse

from . import phase_guides as hmm
from . import phase_tree as tree


@dataclass(frozen=True)
class PhaseEvidence:
    transitions: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    outliers: np.ndarray
    epsilon: float
    barcode: np.ndarray
    locus: np.ndarray
    emissions: np.ndarray

    @classmethod
    def empty(cls, n_states, epsilon):
        """An RNA-only segment still occupies a slot in a dual tree."""
        return cls(
            np.empty((0, 2, 2)),
            np.empty(0, int),
            np.empty(0, int),
            np.empty(0),
            epsilon,
            np.empty(0, int),
            np.empty(0, int),
            np.empty((0, n_states, 2)),
        )

    def guide_inputs(self, z, k):
        """Arguments for guide likelihoods and sampling on this partition."""
        return (
            self.pooled(z, k),
            self.transitions,
            self.starts,
            self.ends,
            self.epsilon,
            self.outliers,
        )

    def pooled(self, z, k=None):
        result = np.zeros(
            (
                k if k is not None else z.max() + 1,
                len(self.transitions),
                self.emissions.shape[1],
                2,
            )
        )
        np.add.at(result, (z[self.barcode], self.locus), self.emissions)
        return result


@dataclass(frozen=True)
class PhaseTree:
    log_prior: np.ndarray
    mapping: np.ndarray
    flip: np.ndarray
    edges: np.ndarray
    rates: np.ndarray
    root: int

    @classmethod
    def build(cls, prior, groups, edges, rates, root):
        if len(groups) != len(prior) or any(
            len(group) not in (1, 2) for group in groups
        ):
            raise ValueError("Each unordered state must have one or two orientations")
        mapping = np.empty(sum(map(len, groups)), int)
        if not np.array_equal(np.sort(np.concatenate(groups)), np.arange(len(mapping))):
            raise ValueError(
                "Oriented state groups must partition the allele catalogue"
            )
        flip = np.empty_like(mapping)
        for i, indices in enumerate(groups):
            mapping[list(indices)] = i
            flip[list(indices)] = indices[::-1]
        oriented = prior[mapping] / np.bincount(mapping)[mapping]
        return cls(
            np.log(oriented),
            mapping,
            flip,
            np.asarray(edges, int).reshape(-1, 2),
            np.clip(rates, 1e-12, 1 - 1e-12),
            int(root),
        )

    @property
    def args(self):
        return self.log_prior, self.edges, self.rates, self.root


@dataclass(frozen=True)
class PhaseResult:
    probabilities: np.ndarray
    joint: np.ndarray
    conditional_alleles: np.ndarray
    placement: np.ndarray
    exact: bool


@dataclass(frozen=True)
class _Guides:
    states: np.ndarray
    normalizers: np.ndarray
    rna: np.ndarray
    copy: np.ndarray

    @property
    def scores(self):
        return lse(self.rna, axis=1) + self.normalizers

    def take(self, ix):
        return _Guides(
            self.states[ix], self.normalizers[ix], self.rna[ix], self.copy[ix]
        )

    @staticmethod
    def union(batches):
        """A canonical configuration must be integrated exactly only once."""
        states = np.concatenate([b.states for b in batches])
        _, ix = np.unique(states, axis=0, return_index=True)
        return _Guides(
            states[ix],
            np.concatenate([b.normalizers for b in batches])[ix],
            np.concatenate([b.rna for b in batches])[ix],
            np.concatenate([b.copy for b in batches])[ix],
        )


def _canonical(states, flip):
    first = (states != flip[states]).argmax(1)
    x = states[np.arange(len(states)), first]
    return np.unique(np.where((x > flip[x])[:, None], flip[states], states), axis=0)


def _guides(states, model, rna, lw, inputs):
    y = _canonical(states, model.flip)
    norm = hmm.guide_likelihoods(y, *inputs)
    lp, copy = tree.constrained(y, *model.args)
    copy -= lp[:, None]
    log_rna = lp[:, None] + lw + sum(rna[k][:, col].T for k, col in enumerate(y.T))
    return _Guides(y, norm, log_rna, copy)


def _select_guides(batch, model, rng):
    """Return the pilot mixture and the full ordering by integrated mass."""
    y, copy = batch.states, batch.copy
    score = batch.scores
    order = np.argsort(-score)
    # Recombine the two orientations before identifying the modal prior state.
    baseline = np.bincount(model.mapping, weights=np.exp(model.log_prior)).argmax()
    # Include the strongest copy alternatives even for near-certain changes.
    keep = np.unique(
        np.r_[
            order[:24],
            np.argsort(-(score[:, None] + copy), axis=0)[:4].ravel(),
            np.flatnonzero(
                (model.mapping[y] == baseline).all(1) & (y == y[:, :1]).all(1)
            ),
            rng.choice(len(y), min(len(y), 24), replace=False),
        ]
    )
    return batch.take(keep), order


def _draw_counts(score, n, rng):
    """Split draws evenly between defensive coverage and posterior mass."""
    uniform, remainder = divmod(n // 2, len(score))
    counts = np.full(len(score), uniform, int)
    if remainder:
        counts[rng.choice(len(score), remainder, replace=False)] += 1
    # Systematic resampling avoids donating all rounding errors to the mode.
    size = n - n // 2
    cdf = np.cumsum(np.exp(score - score.max()))
    points = (np.arange(size) + rng.random()) / size
    indices = np.searchsorted(cdf / cdf[-1], points, side="right")
    return counts + np.bincount(indices, minlength=len(score))


def _draw(guides, model, inputs, n, rng):
    em, P, a, b, eps, out = inputs
    y = guides.states
    counts = _draw_counts(guides.scores, n, rng)
    ids = np.repeat(np.arange(len(y)), counts)
    u = np.log(rng.random((n, len(P) + len(a))))
    odds = out + np.log(eps) - np.log1p(-eps) if eps else np.full(len(a), -np.inf)
    v, path = hmm.sample(em, P, a, b, odds, y, ids, u)
    configs = np.vstack((y, model.flip[y]))
    likelihood = sum(v[:, k, col] for k, col in enumerate(configs.T))
    with np.errstate(divide="ignore"):
        q = lse(
            likelihood + np.tile(np.log(counts / (2 * n)) - guides.normalizers, 2),
            axis=1,
        )
    return v, path, -q - np.log(n), likelihood


def _pilot(model, rna, lw, v, log_w, rng):
    """Draw configurations conditional on pilot paths and sampled offsets."""
    k, q, s = rna.shape
    n = len(v)
    up = np.zeros((len(model.edges) + 1, n, q, s))
    up[:k] = rna[:, None] + v.transpose(1, 0, 2)[:, :, None]
    for (a, b), r in zip(model.edges, model.rates):
        up[a] += np.logaddexp(
            np.log1p(-r) + up[b],
            np.log(r) + lse(up[b] + model.log_prior, axis=-1, keepdims=True),
        )
    mass = lw + lse(up[model.root] + model.log_prior, axis=-1)
    lp = lse(mass, axis=1) + log_w
    ix = np.r_[np.arange(n), rng.choice(n, n, p=np.exp(lp - lse(lp)))]

    def choose(x):
        return np.argmax(x + rng.gumbel(size=x.shape), axis=1)

    j = choose(mass[ix])
    y = np.empty((len(ix), len(up)), int)
    y[:, model.root] = choose(up[model.root, ix, j] + model.log_prior)
    for (a, b), r in zip(model.edges[::-1], model.rates[::-1]):
        transition = r * np.exp(model.log_prior) + (1 - r) * (
            y[:, a, None] == np.arange(s)
        )
        y[:, b] = choose(up[b, ix, j] + np.log(transition))
    return y[:, :k]


def _initialize(model, rna, lw, independent, inputs, rng, *, retain=0):
    k, q, s = rna.shape
    seeds = [np.broadcast_to(np.arange(s)[:, None], (s, k))]
    for data in (rna, rna + independent[:, None, model.mapping]):
        up = np.zeros((len(model.edges) + 1, q, s))
        up[:k] = data
        trace = []
        for (a, b), r in zip(model.edges, model.rates):
            choices = up[b, :, None, :] + np.log(
                (1 - r) * np.eye(s) + r * np.exp(model.log_prior)
            )
            trace.append(choices.argmax(2))
            up[a] += choices.max(2)
        y = np.empty((q, len(up)), int)
        y[:, model.root] = (up[model.root] + model.log_prior).argmax(1)
        for (a, b), indices in zip(model.edges[::-1], trace[::-1]):
            y[:, b] = indices[np.arange(q), y[:, a]]
        seeds.append(y[:, :k])
    y = _canonical(np.vstack(seeds), model.flip)
    # One-coordinate alternatives expose opposite homologs and missed singletons.
    candidates = [y]
    for c in range(k):
        trial = np.repeat(y, s, axis=0)
        trial[:, c] = np.tile(np.arange(s), len(y))
        candidates.append(trial)

    # A pilot may discard states with substantial integrated mass. Keep the
    # best across rounds for exact replacement in paired tree comparisons.
    archive = []

    def propose(states):
        batch = _guides(states, model, rna, lw, inputs)
        pilot, order = _select_guides(batch, model, rng)
        if retain:
            archive.append(batch.take(order[:retain]))
        return pilot

    guides = propose(np.vstack(candidates))
    for _ in range(2):
        v, _, weights, _ = _draw(guides, model, inputs, 256, rng)
        more = _pilot(model, rna, lw, v, weights, rng)
        guides = propose(np.vstack((guides.states, more)))
    if retain:
        pool = _Guides.union(archive)
        strongest = pool.take(np.argsort(-pool.scores)[:retain])
        # Preserve the final pilot's baseline, copy and defensive proposals.
        return _Guides.union([guides, strongest])
    return guides


def _exact_paths(data):
    paths = []
    weights = []
    for signs in product((0, 1), repeat=len(data.transitions)):
        if signs and signs[0]:
            continue
        p = sum(
            data.transitions[i, signs[i - 1], signs[i]] for i in range(1, len(signs))
        )
        if not np.isfinite(p):
            continue
        for flags in product((False, True), repeat=len(data.starts)):
            if any(flags) and not data.epsilon:
                continue
            path = list(signs)
            weight = p
            for i, flag in enumerate(flags):
                if flag:
                    path[data.starts[i] : data.ends[i]] = [-1] * (
                        data.ends[i] - data.starts[i]
                    )
                    weight += np.log(data.epsilon) + data.outliers[i]
                else:
                    weight += np.log1p(-data.epsilon)
            paths.append(path)
            weights.append(weight)
    return np.asarray(paths, np.int8), np.asarray(weights)


def _barcode_scores(data, paths, z, s):
    scores = np.zeros((len(z), len(paths), s))
    idx = np.full((len(z), len(data.transitions)), -1, int)
    idx[data.barcode, data.locus] = np.arange(len(data.locus))
    offsets = [0]
    units = []
    for i, row in enumerate(idx):
        live = np.flatnonzero(row >= 0)
        if len(live):
            scores[i] = hmm.alleles(paths, live, data.emissions[row[live]])
            units.extend(np.unique(np.searchsorted(data.ends, live, side="right")))
        offsets.append(len(units))
    return scores, idx, np.asarray(units, int), np.asarray(offsets)


def _replace(raw, sampled, exact):
    """Compute log(exp(raw) - exp(sampled) + exp(exact))."""
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(np.isneginf(sampled), -np.inf, sampled - raw)
        if np.any(ratio > 1e-6):
            raise ArithmeticError(
                "Sampled phase guide mass exceeds the full likelihood"
            )
        return np.logaddexp(exact, raw + np.log(-np.expm1(np.minimum(ratio, 0.0))))


def _correct(
    model, guides, inputs, data, z, brna, barcode_scores, weights, likelihood, raw
):
    y = guides.states
    factors = (
        np.stack(
            np.split(likelihood + weights[:, None] - np.log(2), 2, axis=1), axis=-1
        )
        .transpose(1, 0, 2)
        .copy()
    )
    mult = np.log(1.0 + (model.flip[y] != y).any(1))
    exact = guides.scores + mult
    sampled = lse(guides.rna, axis=1) + mult + lse(factors, axis=(1, 2))
    total, post, copy, moves = raw
    total = _replace(total, lse(sampled), lse(exact))
    copy = _replace(
        copy,
        lse(sampled[:, None] + guides.copy, axis=0),
        lse(exact[:, None] + guides.copy, axis=0),
    )
    for k, col in enumerate(model.mapping[y].T):
        for j in np.unique(col):
            post[k, j] = _replace(
                post[k, j], lse(sampled[col == j]), lse(exact[col == j])
            )
    if len(moves) and len(post) > 1:
        H, guide_emissions = hmm.cached(y, *inputs)
        af, idx, units, starts = barcode_scores
        ex, mc = hmm.correct(
            y,
            model.flip,
            model.mapping,
            H,
            guide_emissions,
            *inputs[1:],
            np.full(2, -np.log(2.0)),
            guides.normalizers,
            guides.rna + mult[:, None],
            z,
            brna,
            idx,
            data.emissions,
            units,
            starts,
            af,
            factors,
        )
        moves = _replace(moves, mc, ex)
    else:
        moves[:] = total
    return total, post, copy, moves


def evaluate(
    model, data, z, brna, lw, independent, *, seed=42, draws=512, placements=True
):
    """Return fixed-tree posterior states, branch contrasts and relative placement scores."""
    # After placement a fitted node can have no remaining members. Keep
    # its position in the tree with a constant likelihood for every state.
    k = len(independent)
    if k < 1 or np.any((z < 0) | (z >= k)):
        raise ValueError("Invalid observed node in phase tree")
    targets = z if placements else z[:0]
    s = len(model.log_prior)
    pooled = np.stack([brna[:, z == j].sum(1) for j in range(k)])
    rna = pooled[:, :, model.mapping]
    order = tree.tours(k, model.edges)
    empty = np.zeros((1, k, s))
    rna_z, _, rna_copy, _ = tree.integrate(
        rna, lw, empty, np.zeros(1), *model.args, order, z[:0], brna, empty
    )
    inputs = data.guide_inputs(z, k)
    if k == 1:
        states = np.arange(s)[:, None]
        log_scores = (
            hmm.guide_likelihoods(states, *inputs)
            + model.log_prior
            + lse(rna[0] + lw[:, None], axis=0)
        )
        probabilities = np.bincount(
            model.mapping,
            np.exp(log_scores - lse(log_scores)),
            minlength=brna.shape[-1],
        )
        return PhaseResult(
            probabilities[None, :],
            np.empty(0),
            np.empty(0),
            np.zeros((len(targets), 1)),
            True,
        )
    exact = len(data.transitions) <= 4
    if exact:
        paths, weights = _exact_paths(data)
    else:
        rng = np.random.default_rng(seed)
        guides = _initialize(model, rna, lw, independent, inputs, rng)
        pooled_scores, paths, weights, likelihood = _draw(
            guides, model, inputs, draws, rng
        )
    paths, first, rev = np.unique(paths, axis=0, return_index=True, return_inverse=True)
    merged = np.full(len(paths), -np.inf)
    np.logaddexp.at(merged, rev.ravel(), weights)
    if placements or exact:
        scores = _barcode_scores(data, paths, z, s)
        baf = scores[0].transpose(1, 0, 2)
        v = np.stack([baf[:, z == j].sum(1) for j in range(k)], axis=1)
    else:
        scores = None
        baf = empty
        v = pooled_scores[first]
    total, post, copy, moves = tree.integrate(
        rna,
        lw,
        v,
        merged,
        *model.args,
        order,
        targets,
        brna[:, :, model.mapping].copy() if placements else brna,
        baf,
    )
    post = np.stack(
        [lse(post[:, model.mapping == i], axis=1) for i in range(brna.shape[-1])],
        axis=1,
    )
    if not exact:
        total, post, copy, moves = _correct(
            model,
            guides,
            inputs,
            data,
            z,
            brna,
            scores,
            merged,
            likelihood[first],
            (total, post, copy, moves),
        )
    joint = np.log1p(-model.rates) + total - copy
    conditional = (total - copy) - (rna_z - rna_copy)
    probabilities = np.exp(post - total)
    if not (
        np.isfinite(moves).all()
        and np.isfinite(joint).all()
        and np.isfinite(conditional).all()
        and np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-7, rtol=0)
    ):
        raise ArithmeticError("Invalid shared-phase tree marginal")
    return PhaseResult(probabilities, joint, conditional, moves - total, exact)
