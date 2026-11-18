"""Evidence adapters for a shared boundary search.

Counts use additive segment emissions. Dual evidence retains a two-state phase
transfer matrix per CN state and segment; phase is never reset at a CN cut.
"""

from functools import lru_cache

import numpy as np
from scipy.special import logsumexp

from .count_boundary_transitions import fit_transitions
from .hmm import HMMEngine


class BoundaryChain:
    """A small HMM over segments, with an explicit numerical-to-CN state map."""

    def __init__(self, engine, emission, state_map, state_count):
        self.engine, self.emission = engine, emission
        self.state_map = np.asarray(state_map)
        self.posterior = engine.infer(emission)
        self.probabilities = np.stack(
            [
                self.posterior.probabilities[:, self.state_map == k].sum(1)
                for k in range(state_count)
            ],
            axis=1,
        )
        self.path = self.state_map[engine.viterbi(emission)[0]]

    def change_probability(self):
        marginals, transitions = self.posterior.markov_parameters()
        same = self.state_map[:, None] == self.state_map[None, :]
        return np.clip(
            1 - np.exp(marginals[:-1, :, None] + transitions)[:, same].sum(1), 0, 1
        )

    def event_probability(self, a, z, states):
        allowed = np.isin(self.state_map, states)
        mask = np.zeros_like(self.emission)
        mask[a:z, ~allowed] = -np.inf
        if a:
            mask[a - 1, allowed] = -np.inf
        if z < len(mask):
            mask[z, allowed] = -np.inf
        # Work in the normalized posterior chain. An impossible event is a
        # legitimate zero probability, not a failed observation likelihood.
        marginals, transitions = self.posterior.markov_parameters()
        forward = marginals[0] + mask[0]
        for j, tr in enumerate(transitions):
            forward = logsumexp(forward[:, None] + tr, axis=0) + mask[j + 1]
        return float(np.exp(min(0, logsumexp(forward))))


class CountsBoundaryEvidence:
    def __init__(self, emission, prior):
        from .shared_boundaries import _prefix

        self.prefix = _prefix(emission)
        self.n = emission.shape[1]
        self.prior = prior

    def focal_prefixes(self):
        return (self.prefix,)

    def fit(self, cuts, options, *, relocation_seed=None):
        return fit_transitions(
            np.diff(self.prefix[:, cuts], axis=1),
            self.prior,
            options,
            initial=relocation_seed,
        )

    def upper_bound(self, cuts):
        from .count_boundary_transitions import state_evidence_upper_bound

        return state_evidence_upper_bound(
            np.diff(self.prefix[:, cuts], axis=1), self.prior
        )

    def partition_upper_bound(self, cuts):
        """Tighter subset bound for scorers whose transition fits are expensive."""
        from .count_boundary_transitions import partition_evidence_upper_bound

        return partition_evidence_upper_bound(
            np.diff(self.prefix[:, cuts], axis=1), self.prior
        )

    def evidence(self, cuts, reset):
        from .shared_boundaries import _state_evidence

        return _state_evidence(self.prefix, np.asarray(cuts), self.prior, reset)

    def chains(self, cuts, resets):
        from .shared_boundaries import _engine

        engine = _engine(len(cuts) - 1, self.prior, resets)
        return [
            BoundaryChain(engine, e, np.arange(len(self.prior)), len(self.prior))
            for e in np.diff(self.prefix[:, cuts], axis=1)
        ]

    def local_evidence(self, a, z):
        return self.prefix[:, z] - self.prefix[:, a]


def _multiply(a, b):
    """Batched log-semiring 2 × 2 matrix product, preserving impossible paths."""
    return np.logaddexp(
        a[..., :, 0, None] + b[..., None, 0, :], a[..., :, 1, None] + b[..., None, 1, :]
    )


class PhaseProducts:
    """Linear-memory range products; query cost is logarithmic in marker count."""

    def __init__(self, leaves):
        self.size = 1 << (leaves.shape[0] - 1).bit_length()
        identity = np.full(leaves.shape[1:], -np.inf)
        identity[..., 0, 0] = identity[..., 1, 1] = 0
        self.identity = identity
        self.tree = np.broadcast_to(identity, (2 * self.size, *identity.shape)).copy()
        self.tree[self.size : self.size + len(leaves)] = leaves
        for i in range(self.size - 1, 0, -1):
            self.tree[i] = _multiply(self.tree[2 * i], self.tree[2 * i + 1])
        # Cache small segment operators, never full per-candidate marker arrays.
        self.product = lru_cache(maxsize=4096)(self._product)

    def _product(self, a, z):
        left, right = self.identity, self.identity
        a, z = a + self.size, z + self.size
        while a < z:
            if a % 2:
                left = _multiply(left, self.tree[a])
                a += 1
            if z % 2:
                z -= 1
                right = _multiply(self.tree[z], right)
            a, z = a // 2, z // 2
        return _multiply(left, right)


class DualBoundaryEvidence:
    def __init__(self, emission, prior, phase, phase_initial):
        self.n = emission.shape[1]
        self.prior = prior
        self.phase_initial = phase_initial
        # Remove only constants independent of BOTH CN and phase.
        self.emission = emission - emission.max(axis=(2, 3), keepdims=True)
        entry = np.concatenate((np.array([[[0.0, -np.inf], [-np.inf, 0.0]]]), phase))
        leaves = (
            entry[:, None, None, :, :]
            + self.emission.transpose(1, 0, 2, 3)[:, :, :, None, :]
        )
        self.products = PhaseProducts(leaves)

    def focal_prefixes(self):
        from .shared_boundaries import _prefix

        # Mix the marginal phase prior at each observation for proposal
        # ranking. The full phase transfer operators score every candidate.
        values = logsumexp(
            self.emission + self.phase_initial[None, :, None, :], axis=-1
        )
        return (_prefix(values),)

    def operators(self, cuts):
        return np.stack(
            [self.products.product(a, z) for a, z in zip(cuts, cuts[1:])], axis=1
        )

    def fit(self, cuts, options, *, relocation_seed=None):
        from .boundary_phase import fit_phase_transitions

        return fit_phase_transitions(
            self.operators(cuts),
            self.prior,
            self.phase_initial[0],
            options,
            initial=relocation_seed,
        )

    def upper_bound(self, cuts):
        from .boundary_phase import phase_evidence_upper_bound

        return phase_evidence_upper_bound(
            self.operators(cuts), self.prior, self.phase_initial[0]
        )

    def evidence(self, cuts, reset):
        from .boundary_phase import phase_evidence

        return phase_evidence(
            self.operators(cuts),
            self.prior,
            self.phase_initial[0],
            np.full(len(cuts) - 2, reset),
        )

    def local_evidence(self, a, z):
        # A local constant-state score starts with the phase prior AT its first
        # observation, not the entry transition from the preceding segment.
        e = self.emission[:, a]
        first = np.full((*e.shape, 2), -np.inf)
        first[..., 0, 0] = e[..., 0]
        first[..., 1, 1] = e[..., 1]
        operator = _multiply(first, self.products.product(a + 1, z))
        return logsumexp(
            operator + self.phase_initial[a][None, None, :, None], axis=(2, 3)
        )

    def chains(self, cuts, resets):
        operators = self.operators(cuts)
        k = len(self.prior)
        cn = (1 - resets[:, None, None]) * np.eye(k) + resets[
            :, None, None
        ] * self.prior
        with np.errstate(divide="ignore"):
            cn = np.log(cn)
        result = []
        for op in operators:
            # Integrate interior phase states, keeping phase at segment ends.
            initial = (
                np.log(self.prior)[:, None]
                + logsumexp(self.phase_initial[0][None, :, None] + op[0], axis=1)
            ).ravel()
            transitions = (
                cn[:, :, None, :, None] + op[1:].transpose(0, 2, 1, 3)[:, None]
            ).reshape(len(resets), 2 * k, 2 * k)
            # Backward normalization converts these evidence-bearing factors to
            # an ordinary posterior Markov chain for the existing HMM adapter.
            backward = np.zeros((len(cuts) - 1, 2 * k))
            for j in range(len(resets) - 1, -1, -1):
                backward[j] = logsumexp(transitions[j] + backward[j + 1][None], axis=1)
            tr = transitions + backward[1:, None, :]
            normal = logsumexp(tr, axis=2, keepdims=True)
            # Unreachable phase states can have no continuation under a hard
            # phase constraint. Their transition rows are arbitrary normalized
            # rows: no posterior mass enters them.
            tr = np.subtract(
                tr,
                normal,
                out=np.full_like(tr, -np.log(2 * k)),
                where=np.isfinite(normal),
            )
            ini = initial + backward[0]
            ini -= logsumexp(ini)
            engine = HMMEngine(tr, ini)
            result.append(
                BoundaryChain(
                    engine, np.zeros_like(backward), np.repeat(np.arange(k), 2), k
                )
            )
        return result
