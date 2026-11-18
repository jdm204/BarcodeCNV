"""Structured variational CN chains coupled by one donor-wide phase chain.

Each mixture component fixes phase states at selected markers, giving disjoint supports:
q(C,S) = sum_a w_a q_a(S | S[0]=a) product_b q_ab(C_b).
Both CN and phase chains retain their internal dependence. Coordinate ascent
maximizes an ELBO, not the exact marginal likelihood. The two initial-phase
components preserve orientation ambiguity without requiring symmetric priors
or zero allele bias. Reads enter one joint objective, never a posterior prior.

This backend currently accepts independent-reference count factors. Shared
reference effects need additional coupled latent updates; the old conditional
reference approximation is deliberately not accepted. Memory and each phase
update scale linearly with barcode count, unlike cohort_boundary's oracle.
"""

import logging
from copy import copy
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import logsumexp

from .boundary_evidence import CountsBoundaryEvidence
from .count_boundary_transitions import (
    TransitionFit,
    _backward,
    _lse,
    fit_transitions,
    reset_log_prior,
    state_evidence,
)
from .hmm import HMMEngine

LOG = logging.getLogger("barcodecnv")


@njit(cache=True, nogil=True)
def _component_scores_gradient(emissions, prior, resets):
    """Exact log normalizers and reset derivatives for each phase component."""
    components, barcodes, segments, _ = emissions.shape
    values = np.empty(components)
    gradients = np.zeros((components, segments - 1))
    lp = np.log(prior)
    for a in range(components):
        e = emissions[a]
        values[a] = 0.0
        back = _backward(e, lp, resets)
        for b in range(barcodes):
            forward = lp + e[b, 0]
            scale = _lse(forward)
            values[a] += scale
            forward -= scale
            for j, r in enumerate(resets):
                right = e[b, j + 1] + back[b, j + 1]
                keep, redraw = _lse(forward + right), _lse(lp + right)
                if abs(keep - redraw) >= 1e-12:
                    scale = max(keep, redraw)
                    keep, redraw = np.exp(keep - scale), np.exp(redraw - scale)
                    gradients[a, j] += (redraw - keep) / ((1 - r) * keep + r * redraw)
                forward = np.logaddexp(np.log1p(-r) + forward, np.log(r) + lp)
                forward += e[b, j + 1]
                scale = _lse(forward)
                values[a] += scale
                forward -= scale
    return values, gradients


@njit(cache=True, nogil=True)
def _probability_chain_messages(emissions, prior, resets):
    """Scaled recursion for well-connected chains, with no inner-loop exp.

    Emissions are exp(log emission - row max), prepared once per partition.
    Use only when every redraw times prior probability is well above machine
    epsilon. Redraws replenish every state; near-zero reset chains use the log
    kernel so weak paths that recover later are retained. No floor is applied.
    """
    components, barcodes, segments, _ = emissions.shape
    values = np.zeros((components, barcodes))
    gradients = np.zeros((components, segments - 1))
    for a in range(components):
        e = emissions[a]
        back = np.ones_like(e)
        for b in range(barcodes):
            for j in range(segments - 2, -1, -1):
                right = e[b, j + 1] * back[b, j + 1]
                redraw = np.sum(prior * right)
                v = (1 - resets[j]) * right + resets[j] * redraw
                back[b, j] = v / np.max(v)
            forward = prior * e[b, 0]
            scale = forward.sum()
            values[a, b] += np.log(scale)
            forward /= scale
            for j, r in enumerate(resets):
                right = e[b, j + 1] * back[b, j + 1]
                keep, redraw = np.sum(forward * right), np.sum(prior * right)
                gradients[a, j] += (redraw - keep) / ((1 - r) * keep + r * redraw)
                forward = ((1 - r) * forward + r * prior) * e[b, j + 1]
                scale = forward.sum()
                values[a, b] += np.log(scale)
                forward /= scale
    return values, gradients


@njit(cache=True, nogil=True)
def _component_probability_scores_gradient(emissions, offsets, prior, resets):
    values, gradients = _probability_chain_messages(emissions, prior, resets)
    return values.sum(axis=1) + offsets, gradients


@njit(cache=True, nogil=True)
def _probability_chain_scores(emissions, prior, resets):
    values = np.zeros(emissions.shape[:2])
    for a in range(emissions.shape[0]):
        for b in range(emissions.shape[1]):
            forward = prior * emissions[a, b, 0]
            scale = forward.sum()
            values[a, b] = np.log(scale)
            forward /= scale
            for j, r in enumerate(resets):
                forward = ((1 - r) * forward + r * prior) * emissions[a, b, j + 1]
                scale = forward.sum()
                values[a, b] += np.log(scale)
                forward /= scale
    return values


def _normalized_segments(emission):
    maximum = emission.max(axis=-1, keepdims=True)
    return np.exp(emission - maximum), maximum.sum(axis=(2, 3))


def _collapsed_reset_data(emission, zeros):
    """Cache normalized constant-CN runs and each zero-cut redraw alternative."""
    retained = np.flatnonzero(~np.asarray(zeros))

    def collapse(indices):
        cuts = np.r_[0, indices + 1, emission.shape[2]]
        values = np.stack(
            [emission[:, :, a:z].sum(axis=2) for a, z in zip(cuts, cuts[1:])], axis=2
        )
        return _normalized_segments(values)

    probabilities, offsets = collapse(retained)
    zero_indices = np.flatnonzero(zeros)
    alternative_indices = np.empty((len(zero_indices), len(retained) + 1), dtype=int)
    alternatives = np.empty(
        (len(zero_indices), *emission.shape[:2], len(retained) + 2, emission.shape[3])
    )
    alternative_offsets = np.empty((len(zero_indices), *emission.shape[:2]))
    for i, j in enumerate(zero_indices):
        indices = np.sort(np.r_[retained, j])
        alternative_indices[i] = indices
        alternatives[i], alternative_offsets[i] = collapse(indices)
    return (
        retained,
        probabilities,
        offsets,
        zero_indices,
        alternative_indices,
        alternatives,
        alternative_offsets,
    )


@njit(cache=True, nogil=True)
def _collapsed_scores_gradient(data, prior, resets, constants):
    (
        retained,
        probabilities,
        offsets,
        zero_indices,
        alternative_indices,
        alternatives,
        alternative_offsets,
    ) = data
    barcode_values, gradients = _probability_chain_messages(
        probabilities, prior, resets[retained]
    )
    barcode_values += offsets
    values = barcode_values.sum(axis=1)
    weights = constants + values
    weights -= _lse(weights)
    gradient = np.empty(len(resets))
    for j, cut in enumerate(retained):
        gradient[cut] = np.sum(np.exp(weights) * gradients[:, j])
    barcodes = barcode_values.shape[1]
    for i, cut in enumerate(zero_indices):
        indices = alternative_indices[i]
        alt_resets = resets[indices].copy()
        alt_resets[indices == cut] = 1
        alternative = (
            _probability_chain_scores(alternatives[i], prior, alt_resets)
            + alternative_offsets[i]
        )
        # d log L_b / dr at zero = L_b(r=1)/L_b(r=0) - 1.
        # Mix the *weighted* ratios in log space before exponentiation, retaining
        # rare components whose zero-reset likelihood is extremely small.
        log_total = _lse((weights[:, None] + alternative - barcode_values).ravel())
        gradient[cut] = barcodes * np.expm1(log_total - np.log(barcodes))
    return values, gradient


@njit(cache=True, nogil=True)
def _log_mixture_scores_gradient(emissions, prior, resets, constants):
    """Log-space fallback, mixing derivative magnitudes before exponentiation.

    A component can have vanishing mass and an enormous reset derivative.
    Multiplying an underflowed weight by an overflowed derivative would produce
    0*inf even when their contribution to the cohort gradient is ordinary.
    """
    components, barcodes, segments, _ = emissions.shape
    values = np.array([state_evidence(e, prior, resets).sum() for e in emissions])
    weights = constants + values
    weights -= _lse(weights)
    positive, negative = np.full(segments - 1, -np.inf), np.full(segments - 1, -np.inf)
    lp = np.log(prior)
    for a in range(components):
        e = emissions[a]
        back = _backward(e, lp, resets)
        for b in range(barcodes):
            forward = lp + e[b, 0]
            forward -= _lse(forward)
            for j, r in enumerate(resets):
                right = e[b, j + 1] + back[b, j + 1]
                keep, redraw = _lse(forward + right), _lse(lp + right)
                if abs(keep - redraw) >= 1e-12:
                    difference = max(keep, redraw) + np.log(
                        -np.expm1(-abs(keep - redraw))
                    )
                    normal = np.logaddexp(np.log1p(-r) + keep, np.log(r) + redraw)
                    term = weights[a] + difference - normal
                    if redraw > keep:
                        positive[j] = np.logaddexp(positive[j], term)
                    else:
                        negative[j] = np.logaddexp(negative[j], term)
                forward = (
                    np.logaddexp(np.log1p(-r) + forward, np.log(r) + lp) + e[b, j + 1]
                )
                forward -= _lse(forward)
    gradient = np.zeros(segments - 1)
    for j in range(segments - 1):
        p, n = positive[j], negative[j]
        if p != n:
            size = max(p, n) + np.log(-np.expm1(-abs(p - n)))
            gradient[j] = (1 if p > n else -1) * np.exp(size)
    return values, gradient


class ConditionalPhaseEvidence:
    """Boundary ELBO with phase distributions fixed and CN chains integrated.

    The component constants include phase prior/entropy and initial phase mass.
    State-independent offsets removed by CountsBoundaryEvidence are restored
    per component before mixing, so absolute ELBOs remain comparable.
    """

    def __init__(self, emissions, prior, constants):
        self.components = tuple(CountsBoundaryEvidence(e, prior) for e in emissions)
        self.constants = np.asarray(constants) + emissions.max(-1).sum(axis=(1, 2))
        self.n, self.prior = emissions.shape[2], prior
        self._seeds = {}

    def focal_prefixes(self):
        return tuple(c.prefix for c in self.components)

    def seed(self, cuts, resets):
        """Retain the preceding iterate as a candidate; never lower its objective."""
        self._seeds[tuple(cuts)] = np.array(resets, copy=True)

    def segment_emissions(self, cuts):
        return np.stack([np.diff(c.prefix[:, cuts], axis=1) for c in self.components])

    def component_evidence(self, cuts, resets):
        segments = self.segment_emissions(cuts)
        resets = np.broadcast_to(np.asarray(resets, float), (len(cuts) - 2,))
        return self.constants + np.array(
            [state_evidence(e, self.prior, resets).sum() for e in segments]
        )

    def evidence(self, cuts, resets):
        return np.array([_lse(self.component_evidence(cuts, resets))])

    def upper_bound(self, cuts):
        return np.array(
            [
                _lse(
                    self.constants
                    + [c.partition_upper_bound(cuts).sum() for c in self.components]
                )
            ]
        )

    def fit(self, cuts, options, *, relocation_seed=None):
        count = len(cuts) - 2
        if not count or not options.learn_reset_probabilities:
            resets = np.full(count, options.reset_probability)
            return TransitionFit(self.evidence(cuts, resets), resets, 0, True, 0)
        segments = self.segment_emissions(cuts)
        alpha, beta = options.reset_prior
        # One component has the existing exact scalar coordinate optimizer.
        if len(self.components) == 1:
            fit = fit_transitions(segments[0], self.prior, options)
            starts = [fit.resets]
        else:
            starts = [np.full(count, r) for r in (options.reset_probability, 0.8)]
        if relocation_seed is not None:
            starts.append(relocation_seed)
        if tuple(cuts) in self._seeds:
            starts.append(self._seeds[tuple(cuts)])
        lower, upper = (0 if alpha == 1 else 1e-12), (1 if beta == 1 else 1 - 1e-12)
        maxima = segments.max(axis=-1, keepdims=True)
        probabilities = np.exp(segments - maxima)
        offsets = maxima.sum(axis=(1, 2, 3))

        @lru_cache(maxsize=4)
        def collapsed(zeros):
            return _collapsed_reset_data(segments, zeros)

        anchor = 0.0

        def objective(resets):
            if resets.min() * self.prior.min() > 1e-10:
                values, gradients = _component_probability_scores_gradient(
                    probabilities, offsets, self.prior, resets
                )
                component = self.constants + values
                normal = _lse(component)
                gradient = np.exp(component - normal) @ gradients
            elif self.prior.min() > 1e-10 and np.all(
                resets[resets > 0] * self.prior.min() > 1e-10
            ):
                values, gradient = _collapsed_scores_gradient(
                    collapsed(tuple(resets == 0)), self.prior, resets, self.constants
                )
                normal = _lse(self.constants + values)
            else:
                values, gradient = _log_mixture_scores_gradient(
                    segments, self.prior, resets, self.constants
                )
                normal = _lse(self.constants + values)
            value = normal + reset_log_prior(resets, alpha, beta)
            if alpha > 1:
                gradient += (alpha - 1) / resets
            if beta > 1:
                gradient -= (beta - 1) / (1 - resets)
            return anchor - value, -gradient

        # L-BFGS's relative stopping rule must not depend on an arbitrary
        # observation constant (absolute log likelihoods can be millions).
        anchor = -objective(np.full(count, options.reset_probability))[0]

        best, best_score = None, -np.inf
        for start in starts:
            start = np.clip(start, lower, upper)
            result = minimize(
                objective,
                start,
                jac=True,
                method="L-BFGS-B",
                bounds=[(lower, upper)] * count,
                options={
                    "ftol": options.reset_score_tolerance,
                    "gtol": options.reset_tolerance,
                    "maxiter": options.reset_max_iterations,
                    "maxls": 40,
                },
            )
            for resets, converged, iterations in (
                (start, False, 0),
                (result.x, bool(result.success), int(result.nit)),
            ):
                evidence = self.evidence(cuts, resets)
                log_prior = float(reset_log_prior(resets, alpha, beta))
                score = evidence[0] + log_prior
                if score > best_score + 1e-10 or (
                    abs(score - best_score) <= 1e-10 and converged
                ):
                    best_score = score
                    best = TransitionFit(
                        evidence, resets.copy(), log_prior, converged, iterations
                    )
        return best

    def chains(self, cuts, resets):
        return tuple(tuple(c.chains(cuts, resets)) for c in self.components)


@dataclass(frozen=True)
class VariationalCohortPosterior:
    """A mixture of CN/phase chain products, not a single marginal Markov chain."""

    cuts: tuple
    component_weights: np.ndarray
    cn_chains: tuple
    phase_chains: tuple
    log_evidence_lower_bound: float
    phase_anchors: tuple = ()

    @property
    def chain_segment_probabilities(self):
        values = np.array(
            [[c.probabilities for c in chains] for chains in self.cn_chains]
        )
        return np.einsum("a,abjk->bjk", self.component_weights, values)

    @property
    def barcode_probabilities(self):
        return np.repeat(self.chain_segment_probabilities, np.diff(self.cuts), axis=1)

    @property
    def phase_probabilities(self):
        return np.einsum(
            "a,ams->ms",
            self.component_weights,
            [p.probabilities for p in self.phase_chains],
        )

    def cohort_evidence(self, model, grid, marker_indices, *, barcode_mask=None):
        """Report cohort agreement in segment states and signed changes across cuts."""
        from .cohort_evidence import cohort_evidence

        return cohort_evidence(
            self, model, grid, marker_indices, barcode_mask=barcode_mask
        )

    def change_probabilities(self):
        cn = np.zeros((len(self.cn_chains[0]), self.cuts[-1] - 1))
        phase = np.zeros(self.cuts[-1] - 1)
        for weight, chains, ph in zip(
            self.component_weights, self.cn_chains, self.phase_chains
        ):
            cn[:, np.asarray(self.cuts[1:-1], dtype=int) - 1] += weight * np.array(
                [c.change_probability() for c in chains]
            )
            marginals, transitions = ph.markov_parameters()
            pairs = np.exp(marginals[:-1, :, None] + transitions)
            phase += weight * (pairs[:, 0, 1] + pairs[:, 1, 0])
        return cn, phase

    def event_probability(self, barcode, start_segment, stop_segment, states):
        """Approximate maximal-run probability; endpoints index segments."""
        return float(
            sum(
                w * c[barcode].event_probability(start_segment, stop_segment, states)
                for w, c in zip(self.component_weights, self.cn_chains)
            )
        )


@dataclass(frozen=True)
class VariationalCohortFit:
    cuts: tuple
    score: float
    transitions: TransitionFit
    posterior: VariationalCohortPosterior
    trace: tuple
    converged: bool
    search: object


class VariationalCohortEvidence:
    """One chromosome/domain with independent depth and shared donor phase.

    ``infer`` holds boundaries/reset strengths fixed. ``search`` alternates
    phase updates with conditional boundary search, warm-starting the partition.
    Both use disjoint initial-phase components and expose an ELBO trace.
    Convergence is local, and finite emissions are currently required.
    """

    def __init__(self, emission, prior, phase_transitions, phase_initial=None):
        e, prior = np.asarray(emission, float), np.asarray(prior, float)
        if (
            e.ndim != 4
            or min(e.shape) < 1
            or e.shape[-1] != 2
            or not np.isfinite(e).all()
        ):
            raise ValueError(
                "emissions require finite barcode × marker × CN × phase values"
            )
        if (
            prior.shape != (e.shape[2],)
            or not np.isfinite(prior).all()
            or np.any(prior <= 0)
            or not np.isclose(prior.sum(), 1)
        ):
            raise ValueError("CN prior must be positive and normalized")
        initial = (
            np.full(2, -np.log(2))
            if phase_initial is None
            else np.asarray(phase_initial, float)
        )
        process = HMMEngine(phase_transitions, initial)
        if len(process.transitions) != e.shape[1] - 1:
            raise ValueError("phase transitions disagree with marker axis")
        self.offset = float(e.max(axis=(2, 3)).sum())
        self.emission = e - e.max(axis=(2, 3), keepdims=True)
        self.prior, self.n = prior.copy(), e.shape[1]
        self.initial = initial.copy()
        self.phases, self.initial_weights = [], []
        self.anchors = []
        for a in np.flatnonzero(np.isfinite(initial)):
            anchor = np.full(2, -np.inf)
            anchor[a] = 0
            self.phases.append(HMMEngine(phase_transitions, anchor))
            self.initial_weights.append(initial[a])
            self.anchors.append(((0, int(a)),))
        self.initial_weights = np.array(self.initial_weights)
        self.marker_indices = np.arange(self.n)

    @classmethod
    def from_data(
        cls,
        data,
        model,
        parameters,
        depth_options,
        *,
        marker_indices=None,
        phase_initial=None,
    ):
        from .joint import JointWorkspace
        from .model import HaplotypeCNModel
        from .phase_paths import compress_phase

        if not isinstance(model, HaplotypeCNModel):
            raise TypeError("shared-phase inference requires a haplotype model")
        if (
            depth_options.reference_error_sd != 0
            or depth_options.reference_outlier_probability != 0
            or depth_options.rescue_zero_reference
        ):
            raise ValueError(
                "variational shared phase currently requires independent-reference depth factors"
            )
        ix = (
            np.arange(len(data.grid))
            if marker_indices is None
            else np.asarray(marker_indices)
        )
        if (
            ix.ndim != 1
            or not len(ix)
            or not np.issubdtype(ix.dtype, np.integer)
            or np.any(ix < 0)
            or np.any(ix >= len(data.grid))
            or np.any(np.diff(ix) <= 0)
        ):
            raise ValueError("marker indices must be ordered and in range")
        if len({data.grid.chrom[i] for i in ix}) != 1:
            raise ValueError("shared phase must fit a single chromosome domain")
        workspace = JointWorkspace(data, model, parameters, depth_options=depth_options)
        emission = np.stack([e[ix] for e in workspace.emissions(parameters)])
        result = cls(
            emission,
            model.initial,
            compress_phase(workspace.phase_transitions, ix),
            phase_initial,
        )
        result.marker_indices = ix.copy()
        return result

    def _initial_phase(self):
        return tuple(engine.infer(np.zeros((self.n, 2))) for engine in self.phases)

    def _conditional(self, phase, constants):
        expected = np.array(
            [
                np.einsum("b m k s,m s->b m k", self.emission, p.probabilities)
                for p in phase
            ]
        )
        return ConditionalPhaseEvidence(expected, self.prior, constants + self.offset)

    def _component_emission(self, component):
        return self.emission

    def _update_phase(self, chains, cuts):
        phase, constants = [], []
        for a, (cn, engine) in enumerate(zip(chains, self.phases)):
            # Contraction per segment avoids materializing a marker-sized copy
            # of every CN posterior at both orientation components.
            emission = np.empty((self.n, 2))
            p = np.array([c.probabilities for c in cn])
            factors = self._component_emission(a)
            for j, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
                emission[lo:hi] = np.einsum("bk,bmks->ms", p[:, j], factors[:, lo:hi])
            posterior = engine.infer(emission)
            phase.append(posterior)
            constants.append(
                self.initial_weights[a]
                + posterior.log_evidence
                - np.sum(posterior.probabilities * emission)
            )
        return tuple(phase), np.array(constants)

    def _phase_constants(self, phase):
        """Negative KL to the phase prior, including each sector's prior mass."""
        constants = []
        for mass, posterior, engine in zip(self.initial_weights, phase, self.phases):
            marginal, transition = posterior.markov_parameters()
            first = np.exp(marginal[0])
            pairs = np.exp(marginal[:-1, :, None] + transition)
            active_first, active_pairs = first > 0, pairs > 0
            value = mass + np.sum(
                first[active_first]
                * (engine.initial[active_first] - marginal[0, active_first])
            )
            value += np.sum(
                pairs[active_pairs]
                * (engine.transitions[active_pairs] - transition[active_pairs])
            )
            constants.append(value)
        return np.array(constants)

    def _flip_phase(self, phase, start):
        """A variational proposal, not an additional observation or phase prior."""
        flipped = []
        order = np.tile([0, 1], (self.n, 1))
        order[start:] = [1, 0]
        for posterior in phase:
            marginal, transition = posterior.markov_parameters()
            shifted = transition[
                np.arange(self.n - 1)[:, None, None],
                order[:-1, :, None],
                order[1:, None, :],
            ]
            flipped.append(HMMEngine(shifted, marginal[0]).infer(np.zeros((self.n, 2))))
        return tuple(flipped)

    def _joint_phase_moves(self, phase, cuts, score, options):
        """Escape a CN homolog flip which locks phase in a coordinate optimum.

        Propose phase suffix flips near each CN cut, with and without deleting
        that cut. Score the complete ELBO including the phase-prior cost; the
        fixed-phase pruning bounds do not apply to these joint proposals.
        Gene-only zero-switch links cannot host a phase flip.
        """
        from .shared_boundaries import _BoundarySearch

        eligible = (
            np.flatnonzero(np.isfinite(self.phases[0].transitions).all((1, 2))) + 1
        )
        proposals, best = set(), None
        for j, cut in enumerate(cuts[1:-1], 1):
            nearest = np.searchsorted(eligible, cut)
            for flip in eligible[max(0, nearest - 1) : nearest + 1]:
                for candidate in (cuts, cuts[:j] + cuts[j + 1 :]):
                    proposals.add((candidate, int(flip)))
        # Stable order preserves serial/parallel reproducibility.
        for candidate, flip in sorted(proposals):
            shifted = self._flip_phase(phase, flip)
            constants = self._phase_constants(shifted)
            if not np.isfinite(constants).all():
                continue
            scorer = self._conditional(shifted, constants)
            search = _BoundarySearch(scorer, self.prior, options)
            value = search.score(candidate)
            if value > score + 1e-8:
                score = value
                best = (candidate, shifted, constants, search, flip)
        return best

    def _cuts(self, cuts):
        if (
            len(cuts) < 2
            or any(
                isinstance(c, bool) or not isinstance(c, (int, np.integer))
                for c in cuts
            )
            or cuts[0] != 0
            or cuts[-1] != self.n
            or np.any(np.diff(cuts) <= 0)
        ):
            raise ValueError("cuts must partition the assessed marker domain")
        return tuple(cuts)

    def _posterior(self, scorer, phase, cuts, resets):
        scores = scorer.component_evidence(cuts, resets)
        evidence = float(logsumexp(scores))
        return VariationalCohortPosterior(
            cuts,
            np.exp(scores - evidence),
            scorer.chains(cuts, resets),
            phase,
            evidence,
            tuple(self.anchors),
        )

    def _split_component(self, phase, component, marker):
        """Split a variational component into two disjoint phase-anchor sectors.

        Conditioning its old phase law preserves the complete old variational
        distribution. Subsequent CN updates can therefore only raise the bound.
        Each child's prior is the original genetic prior conditioned on its
        anchors, with the anchor probability paid once in its component mass.
        """
        engines, masses, children, anchors = [], [], [], []
        marginal, transitions = phase[component].markov_parameters()
        posterior_engine = HMMEngine(transitions, marginal[0])
        for state in (0, 1):
            mask = np.zeros((self.n, 2))
            mask[marker, 1 - state] = -np.inf
            prior = self.phases[component].infer(mask)
            p, tr = prior.markov_parameters()
            engines.append(HMMEngine(tr, p[0]))
            masses.append(self.initial_weights[component] + prior.log_evidence)
            children.append(posterior_engine.infer(mask))
            anchors.append(tuple(sorted((*self.anchors[component], (marker, state)))))
        result = copy(self)
        result.phases = self.phases[:component] + engines + self.phases[component + 1 :]
        result.initial_weights = np.concatenate(
            (
                self.initial_weights[:component],
                masses,
                self.initial_weights[component + 1 :],
            )
        )
        result.anchors = (
            self.anchors[:component] + anchors + self.anchors[component + 1 :]
        )
        child_phase = phase[:component] + tuple(children) + phase[component + 1 :]
        return result, child_phase

    def _best_split(self, phase, cuts, resets, candidates, scorer):
        """Choose a bounded anchor proposal by its complete, unpruned ELBO.

        Phase-independent sites cannot separate competing CN/phase explanations.
        A coarse grid on informative sites and sites adjoining existing CN cuts
        limit the proposal cost. No component is dropped or treated as certain.
        """
        strength = np.ptp(self.emission[..., 1] - self.emission[..., 0], axis=2).max(
            axis=0
        )
        active = np.flatnonzero(strength > 1e-12)
        if not len(active):
            return None
        proposed = set(
            active[
                np.linspace(0, len(active) - 1, min(candidates, len(active)), dtype=int)
            ]
        )
        for cut in cuts[1:-1]:
            j = np.searchsorted(active, cut)
            proposed.update(active[max(0, j - 1) : j + 1])
        best, best_score = None, -np.inf
        scores = scorer.component_evidence(cuts, resets)
        constants = self._phase_constants(phase)
        for a, engine in enumerate(self.phases):
            other_score = logsumexp(np.delete(scores, a))
            prior = engine.infer(np.zeros((self.n, 2)))
            log_probability, _ = prior.markov_parameters()
            anchored = {m for m, _ in self.anchors[a]}
            for marker in sorted(proposed - anchored):
                if not np.isfinite(log_probability[marker]).all():
                    continue
                work, child_phase = self._split_component(phase, a, int(marker))
                # All other components are unchanged. Avoid rebuilding their
                # marker × barcode × state prefixes for every anchor proposal.
                children = copy(work)
                children.phases = work.phases[a : a + 2]
                children.initial_weights = work.initial_weights[a : a + 2]
                children.anchors = work.anchors[a : a + 2]
                local_phase = child_phase[a : a + 2]
                child_constants = children._phase_constants(local_phase)
                child_scorer = children._conditional(local_phase, child_constants)
                score = np.logaddexp(
                    other_score, child_scorer.evidence(cuts, resets)[0]
                )
                if score > best_score + 1e-10:
                    full_constants = np.concatenate(
                        (constants[:a], child_constants, constants[a + 1 :])
                    )
                    best, best_score = (work, child_phase, full_constants), score
        return best

    def _relax(
        self,
        phase,
        constants,
        cuts,
        resets,
        max_iterations,
        tolerance,
        max_phase_components,
        phase_split_candidates,
    ):
        trace, converged = [], False
        while True:
            for iteration in range(max_iterations + 1):
                scorer = self._conditional(phase, constants)
                posterior = self._posterior(scorer, phase, cuts, resets)
                trace.append(posterior.log_evidence_lower_bound)
                if len(trace) > 1:
                    self._check_ascent(trace[-2], trace[-1])
                LOG.debug(
                    "Fixed geometry, %d phase sectors, nuisance update %d, ELBO %.8f",
                    len(phase),
                    iteration,
                    trace[-1],
                )
                if iteration and trace[-1] - trace[-2] <= tolerance:
                    converged = True
                    break
                if iteration < max_iterations:
                    phase, constants = self._update_phase(posterior.cn_chains, cuts)
            if not converged or len(self.phases) >= max_phase_components:
                break
            split = self._best_split(
                phase, cuts, resets, phase_split_candidates, scorer
            )
            if split is None:
                break
            work, phase, constants = split
            self.phases, self.initial_weights, self.anchors = (
                work.phases,
                work.initial_weights,
                work.anchors,
            )
            converged = False
        return posterior, phase, constants, tuple(trace), converged

    def infer(
        self,
        cuts,
        resets,
        *,
        max_iterations=100,
        tolerance=1e-7,
        max_phase_components=2,
        phase_split_candidates=16,
    ):
        """Fixed-partition inference, optionally refining the phase mixture.

        ``max_phase_components`` bounds a tree of disjoint anchor sectors. More
        components preserve or improve the ELBO but do not certify accuracy.
        With every phase path separated, CN chains are conditionally independent
        and the result is exact. Fits own their component trees; calls do not
        mutate this workspace or change subsequent fits' starting conditions.
        """
        self._validate_iteration_options(max_iterations, tolerance)
        self._validate_components(max_phase_components, phase_split_candidates)
        cuts = self._cuts(cuts)
        resets = np.asarray(resets, float)
        if (
            resets.shape != (len(cuts) - 2,)
            or not np.isfinite(resets).all()
            or np.any((resets < 0) | (resets > 1))
        ):
            raise ValueError("one reset probability is required per cut")
        phase, constants = self._initial_phase(), self.initial_weights.copy()
        work = copy(self)
        posterior, _, _, trace, converged = work._relax(
            phase,
            constants,
            cuts,
            resets,
            max_iterations,
            tolerance,
            max_phase_components,
            phase_split_candidates,
        )
        return posterior, trace, converged

    @staticmethod
    def _validate_components(max_phase_components, phase_split_candidates):
        for value, minimum in ((max_phase_components, 2), (phase_split_candidates, 1)):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(
                    "phase component budget must be >= 2 and split candidates >= 1"
                )

    @staticmethod
    def _check_ascent(previous, current):
        if current < previous - 1e-7 - 1e-12 * max(abs(current), abs(previous)):
            raise ArithmeticError("variational objective decreased")

    @staticmethod
    def _validate_iteration_options(max_iterations, tolerance):
        if (
            isinstance(max_iterations, bool)
            or not isinstance(max_iterations, int)
            or max_iterations < 1
            or not np.isfinite(tolerance)
            or tolerance <= 0
        ):
            raise ValueError("positive iterations and tolerance are required")

    def search(
        self,
        options,
        *,
        max_iterations=30,
        tolerance=1e-6,
        initial_cuts=None,
        phase_max_iterations=100,
        max_phase_components=2,
        phase_split_candidates=16,
        on_iteration=None,
    ):
        self._validate_components(max_phase_components, phase_split_candidates)
        return copy(self)._search(
            options,
            max_iterations=max_iterations,
            tolerance=tolerance,
            initial_cuts=initial_cuts,
            phase_max_iterations=phase_max_iterations,
            max_phase_components=max_phase_components,
            phase_split_candidates=phase_split_candidates,
            on_iteration=on_iteration,
        )

    def _search(
        self,
        options,
        *,
        max_iterations,
        tolerance,
        initial_cuts,
        phase_max_iterations,
        max_phase_components,
        phase_split_candidates,
        on_iteration,
    ):
        from .shared_boundaries import _BoundarySearch

        self._validate_iteration_options(max_iterations, tolerance)
        self._validate_iteration_options(phase_max_iterations, tolerance)
        cuts = (0, self.n) if initial_cuts is None else self._cuts(initial_cuts)
        phase, constants = self._initial_phase(), self.initial_weights.copy()
        transitions, trace = None, []
        converged = False
        for iteration in range(max_iterations):
            LOG.info(
                "Native phase: boundary pass %d, %d components, %d markers",
                iteration + 1,
                len(self.phases),
                self.n,
            )
            scorer = self._conditional(phase, constants)
            if transitions is not None:
                scorer.seed(cuts, transitions.resets)
            search = _BoundarySearch(scorer, self.prior, options)
            cuts, moves, local_converged = search.fit(cuts)
            score = search.score(cuts)
            joint_move = (
                self._joint_phase_moves(phase, cuts, score, options)
                if local_converged
                else None
            )
            if joint_move is not None:
                cuts, phase, constants, search, flip = joint_move
                score = search.score(cuts)
                moves.append(
                    dict(
                        move="joint_phase_flip", phase_cut=flip, cuts=cuts, score=score
                    )
                )
                local_converged = False
            transitions = search.transitions(cuts)
            trace.append(
                dict(
                    iteration=iteration,
                    score=score,
                    cuts=cuts,
                    moves=moves,
                    configurations_scored=len(search.cache),
                    boundary_converged=local_converged,
                    transition_converged=transitions.converged,
                )
            )
            posterior = self._posterior(search.scorer, phase, cuts, transitions.resets)
            LOG.info(
                "Native phase: pass %d score %.6f, %d cuts, %d configurations",
                iteration + 1,
                score,
                len(cuts) - 2,
                len(search.cache),
            )
            if on_iteration is not None:
                on_iteration(dict(trace[-1]))
            if len(trace) > 1:
                self._check_ascent(trace[-2]["score"], score)
                if (
                    score - trace[-2]["score"] <= tolerance
                    and cuts == trace[-2]["cuts"]
                    and local_converged
                    and transitions.converged
                ):
                    converged = True
                    break
            if iteration + 1 < max_iterations:
                # Settle cheap phase/CN coordinates before another full cut
                # neighborhood. Repeating that expensive search for each tiny
                # phase update wastes most of the runtime on stable partitions.
                posterior, phase, constants, phase_trace, phase_converged = self._relax(
                    phase,
                    constants,
                    cuts,
                    transitions.resets,
                    phase_max_iterations,
                    tolerance,
                    max_phase_components,
                    phase_split_candidates,
                )
                trace[-1]["phase_iterations"] = len(phase_trace) - 1
                trace[-1]["phase_converged"] = phase_converged
                trace[-1]["phase_components"] = len(self.phases)
        return VariationalCohortFit(
            cuts, score, transitions, posterior, tuple(trace), converged, search
        )
