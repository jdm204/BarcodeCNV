"""Exact small-cohort reference for coupled shared-boundary inference.

CN states form a Cartesian cohort state; dual evidence adds ONE donor-wide
phase variable. Gene-shared count effects are integrated before state inference.
CN cuts retain the phase process and opposite-homolog gains remain distinct.
The existing boundary search is reused, but receives one cohort log likelihood,
not an invented additive decomposition into barcode likelihoods.

State enumeration is exponential and explicitly budgeted. This is the numerical
reference for a scalable coupled backend, not a whole-genome implementation.
Reset profiling solves each conditional polynomial problem; coordinate ascent
over several resets still has only a local-optimum guarantee.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
from numpy.polynomial import Polynomial
from scipy.special import logsumexp, xlog1py, xlogy

from .boundary_evidence import PhaseProducts
from .count_boundary_transitions import TransitionFit, reset_log_prior
from .data import owned
from .hmm import HMMEngine
from .joint_reference import JointDepthLikelihood
from .model import HaplotypeCNModel, allele_terms
from .phase_paths import compress_phase, prior_phase_process
from .total_cn import TotalCNModel


def _best_reset(log_coefficients, current, alpha, beta):
    """Maximize log(sum c_m r^m (1-r)^(B-m)) plus a Beta log prior.

    Unlike independent-barcode emissions, the coupled conditional objective
    need not be concave. Evaluate every real stationary point and both endpoints.
    The old value is always retained, so numerical root error cannot lower it.
    """
    count = len(log_coefficients) - 1
    coefficients = np.exp(log_coefficients - np.max(log_coefficients))
    r, stay = Polynomial([0, 1]), Polynomial([1, -1])
    p = sum(c * r**m * stay ** (count - m) for m, c in enumerate(coefficients))
    derivative = r * stay * p.deriv() + Polynomial([alpha - 1, -(alpha + beta - 2)]) * p
    candidates = [current, 0.0, 1.0]
    for root in derivative.roots():
        if abs(root.imag) < 1e-8 and 0 < root.real < 1:
            candidates.append(float(root.real))
    m = np.arange(count + 1)

    def objective(value):
        return float(
            logsumexp(log_coefficients + xlogy(m, value) + xlog1py(count - m, -value))
            + xlogy(alpha - 1, value)
            + xlog1py(beta - 1, -value)
        )

    best, score = current, objective(current)
    for candidate in candidates[1:]:
        proposed = objective(candidate)
        if proposed > score + 1e-12:
            best, score = candidate, proposed
    return best


@dataclass(frozen=True)
class CohortPosterior:
    """Joint posterior on assessed markers; barcode marginals are for reporting.

    The phase marginal generally is not a Markov chain after marginalizing CN.
    Its adjacent switch probabilities are diagnostics, not independent phase
    evidence to multiply into a second analysis of the same observations.
    """

    joint: object
    log_evidence: float
    configurations: np.ndarray
    phase_count: int
    state_count: int
    map_states: np.ndarray

    @property
    def barcode_probabilities(self):
        p = self.joint.probabilities.reshape(
            -1, len(self.configurations), self.phase_count
        ).sum(2)
        return np.array(
            [
                np.stack(
                    [
                        p[:, self.configurations[:, b] == k].sum(1)
                        for k in range(self.state_count)
                    ],
                    axis=1,
                )
                for b in range(self.configurations.shape[1])
            ]
        )

    @property
    def phase_probabilities(self):
        return self.joint.probabilities.reshape(
            -1, len(self.configurations), self.phase_count
        ).sum(1)

    def change_probabilities(self):
        """Barcode CN changes and donor phase switches on successive markers."""
        marginals, transition = self.joint.markov_parameters()
        pair = np.exp(marginals[:-1, :, None] + transition)
        state = np.repeat(self.configurations, self.phase_count, axis=0)
        cn = np.array(
            [
                pair[:, state[:, b, None] != state[None, :, b]].sum(1)
                for b in range(state.shape[1])
            ]
        )
        phase = np.tile(np.arange(self.phase_count), len(self.configurations))
        switch = pair[:, phase[:, None] != phase[None, :]].sum(1)
        return cn, switch

    def event_probability(self, barcode, start, stop, states, *, maximal=True):
        """Probability of a barcode's constant-configuration run, with peers integrated."""
        if not 0 <= barcode < self.configurations.shape[
            1
        ] or not 0 <= start < stop <= len(self.joint.probabilities):
            raise ValueError("event barcode or marker interval is invalid")
        states = np.asarray(states)
        if (
            states.ndim != 1
            or not len(states)
            or np.any(~np.isin(states, np.arange(self.state_count)))
        ):
            raise ValueError("event states must index the model")
        allowed = np.repeat(
            np.isin(self.configurations[:, barcode], states), self.phase_count
        )
        q, tr = self.joint.markov_parameters()
        mask = np.zeros_like(q)
        mask[start:stop, ~allowed] = -np.inf
        if maximal and start:
            mask[start - 1, allowed] = -np.inf
        if maximal and stop < len(mask):
            mask[stop, allowed] = -np.inf
        forward = q[0] + mask[0]
        for j, transition in enumerate(tr):
            forward = logsumexp(forward[:, None] + transition, axis=0) + mask[j + 1]
        return float(np.exp(min(0.0, logsumexp(forward))))


@dataclass(frozen=True)
class ExactCohortFit:
    cuts: tuple
    score: float
    transitions: TransitionFit
    posterior: CohortPosterior
    trace: tuple
    converged: bool


class ExactCohortEvidence:
    """Cartesian CN factors and one continuous phase process on a single domain."""

    def __init__(
        self,
        log_potentials,
        prior,
        barcode_count,
        *,
        phase_transitions=None,
        phase_initial=None,
        max_states=512,
    ):
        if (
            isinstance(barcode_count, bool)
            or not isinstance(barcode_count, (int, np.integer))
            or barcode_count < 1
        ):
            raise ValueError("barcode_count must be a positive integer")
        prior = np.asarray(prior, float)
        if (
            prior.ndim != 1
            or len(prior) < 2
            or not np.isfinite(prior).all()
            or np.any(prior < 0)
            or not np.isclose(prior.sum(), 1)
        ):
            raise ValueError(
                "cohort state prior must be a normalized probability vector"
            )
        values = np.asarray(log_potentials, float)
        if values.ndim == 2:
            values = values[..., None]
        c = len(prior) ** barcode_count
        if (
            values.ndim != 3
            or values.shape[1] != c
            or values.shape[2] not in (1, 2)
            or not len(values)
        ):
            raise ValueError(
                "cohort potentials must cover marker × Cartesian CN × phase"
            )
        n, _, f = values.shape
        if c * f > max_states:
            raise ValueError(
                f"exact cohort backend needs {c * f} states, exceeding budget {max_states}"
            )
        if values.size > 5_000_000:
            raise ValueError(
                "exact cohort potential table exceeds the small-problem budget"
            )
        if (
            np.isnan(values).any()
            or np.isposinf(values).any()
            or not np.isfinite(values.max((1, 2))).all()
        ):
            raise ValueError("each cohort marker requires a finite likelihood")
        self.n, self.phase_count, self.barcode_count = n, f, int(barcode_count)
        self.prior = owned(prior, float)
        self.configurations = owned(
            list(product(range(len(prior)), repeat=barcode_count)), int, ndim=2
        )
        with np.errstate(divide="ignore"):
            self.log_prior = np.log(prior)[self.configurations].sum(1)
        if f == 1:
            if phase_transitions is not None or phase_initial is not None:
                raise ValueError("counts-only cohort evidence has no phase inputs")
            phase_transitions, phase_initial = np.zeros((n - 1, 1, 1)), np.zeros(1)
        else:
            if phase_transitions is None:
                raise ValueError("dual cohort evidence requires the donor phase prior")
            phase_initial = (
                np.full(2, -np.log(2.0)) if phase_initial is None else phase_initial
            )
            # Validate normalized priors without adding observed phase posteriors.
            HMMEngine(phase_transitions, phase_initial)
        self.phase = owned(phase_transitions, float, ndim=3)
        self.phase_initial = owned(phase_initial, float)
        if self.phase.shape != (n - 1, f, f) or self.phase_initial.shape != (f,):
            raise ValueError("phase prior axes must match the assessed marker grid")
        self.offsets = values.max((1, 2))
        self.emission = values - self.offsets[:, None, None]
        if f == 1:
            finite = np.isfinite(self.emission[:, :, 0])
            self.prefix = np.vstack(
                [
                    np.zeros((1, c)),
                    np.cumsum(np.where(finite, self.emission[:, :, 0], 0), axis=0),
                ]
            )
            self.impossible_prefix = np.vstack(
                [np.zeros((1, c), int), np.cumsum(~finite, axis=0)]
            )
        else:
            entry = np.concatenate(
                [np.array([[[0.0, -np.inf], [-np.inf, 0.0]]]), self.phase]
            )
            self.products = PhaseProducts(
                entry[:, None, :, :] + self.emission[:, :, None, :]
            )
        # Coefficients of the joint transition as a polynomial in redraw count.
        components = np.full((barcode_count + 1, c, c), -np.inf)
        components[0] = 0
        for b in range(barcode_count):
            equal = self.configurations[:, b, None] == self.configurations[None, :, b]
            stay = np.where(equal, 0.0, -np.inf)
            with np.errstate(divide="ignore"):
                redraw = np.log(prior[self.configurations[:, b]])[None, :]
            updated = np.full_like(components, -np.inf)
            updated[: b + 1] = components[: b + 1] + stay
            updated[1 : b + 2] = np.logaddexp(
                updated[1 : b + 2], components[: b + 1] + redraw
            )
            components = updated
        self.log_components = components
        self.relaxed_transition = np.zeros((c, c))
        for b in range(barcode_count):
            same = self.configurations[:, b, None] == self.configurations[None, :, b]
            with np.errstate(divide="ignore"):
                self.relaxed_transition += np.log(
                    np.maximum(same, prior[self.configurations[:, b]][None, :])
                )
        self.marker_indices = np.arange(n)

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
        max_states=512,
        outlier_center="cohort",
    ):
        """Build count/allele factors once; supplied calibration remains explicit."""
        dual = isinstance(model, HaplotypeCNModel)
        if not dual and not isinstance(model, TotalCNModel):
            raise TypeError("cohort inference requires a counts or haplotype model")
        if not dual and len(data.alleles.group):
            raise ValueError("counts-only cohort model cannot consume allele records")
        b, k, f = len(data.group_ids), len(model.states), 2 if dual else 1
        if k**b * f > max_states:
            raise ValueError(
                f"exact cohort backend needs {k**b * f} states, exceeding budget {max_states}"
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
            raise ValueError("assessed marker indices must be ordered and in range")
        if len({data.grid.chrom[i] for i in ix}) != 1:
            raise ValueError(
                "cohort boundary evidence must cover a single chromosome domain"
            )
        if len(ix) * k**b * f > 5_000_000:
            raise ValueError(
                "exact cohort potential table exceeds the small-problem budget"
            )
        configurations = np.array(list(product(range(k), repeat=b)))
        folds, inverse = np.unique(
            model.depth_folds[configurations], axis=0, return_inverse=True
        )
        depth = JointDepthLikelihood(
            data, model, depth_options, outlier_center=outlier_center
        )
        emission = np.zeros((len(ix), len(configurations), f))
        local = {int(marker): i for i, marker in enumerate(ix)}
        for gene, marker in enumerate(depth.markers):
            if int(marker) in local:
                values = np.array(
                    [
                        depth.gene_log_likelihood(gene, fold, parameters)
                        for fold in folds
                    ]
                )
                emission[local[int(marker)]] += values[inverse, None]
        phase = None
        if dual:
            phase = compress_phase(prior_phase_process(data, model), ix)
            terms = allele_terms(data, model, parameters)
            for record, marker in enumerate(data.loci.marker[data.alleles.locus]):
                if int(marker) in local:
                    barcode = data.alleles.group[record]
                    emission[local[int(marker)]] += terms[
                        record, configurations[:, barcode]
                    ]
        result = cls(
            emission,
            model.initial,
            b,
            phase_transitions=phase,
            phase_initial=phase_initial,
            max_states=max_states,
        )
        result.marker_indices = owned(ix, int)
        result.data, result.model, result.parameters = data, model, parameters
        return result

    def _cuts(self, cuts):
        cuts = np.asarray(cuts)
        if (
            cuts.ndim != 1
            or not np.issubdtype(cuts.dtype, np.integer)
            or len(cuts) < 2
            or cuts[0] != 0
            or cuts[-1] != self.n
            or np.any(np.diff(cuts) <= 0)
        ):
            raise ValueError("cuts must partition the complete assessed marker domain")
        return cuts

    def operators(self, cuts):
        cuts = self._cuts(cuts)
        if self.phase_count == 1:
            value = np.diff(self.prefix[cuts], axis=0)
            value[np.diff(self.impossible_prefix[cuts], axis=0) > 0] = -np.inf
            return value[:, :, None, None]
        return np.stack(
            [self.products.product(int(a), int(z)) for a, z in zip(cuts, cuts[1:])]
        )

    def _transition(self, reset):
        m = np.arange(self.barcode_count + 1)
        weights = xlogy(m, reset) + xlog1py(self.barcode_count - m, -reset)
        return logsumexp(self.log_components + weights[:, None, None], axis=0)

    def _initial(self, operator):
        return self.log_prior[:, None] + logsumexp(
            self.phase_initial[None, :, None] + operator, axis=1
        )

    @staticmethod
    def _advance(left, operator, transition):
        return logsumexp(
            left[:, None, :, None]
            + transition[:, :, None, None]
            + operator[None, :, :, :],
            axis=(0, 2),
        )

    def _score(self, operators, resets, *, relaxed=False):
        forward = self._initial(operators[0])
        for j, op in enumerate(operators[1:]):
            tr = self.relaxed_transition if relaxed else self._transition(resets[j])
            forward = self._advance(forward, op, tr)
        return float(logsumexp(forward))

    def evidence(self, cuts, reset):
        operators = self.operators(cuts)
        resets = np.broadcast_to(np.asarray(reset, float), (len(operators) - 1,))
        if not np.isfinite(resets).all() or np.any((resets < 0) | (resets > 1)):
            raise ValueError("reset strengths must be probabilities")
        return np.array([self._score(operators, resets) + self.offsets.sum()])

    def upper_bound(self, cuts):
        return np.array(
            [self._score(self.operators(cuts), None, relaxed=True) + self.offsets.sum()]
        )

    def fit(self, cuts, options):
        operators = self.operators(cuts)
        count = len(operators) - 1
        if not options.learn_reset_probabilities or not count:
            resets = np.full(count, options.reset_probability)
            return TransitionFit(self.evidence(cuts, resets), resets, 0.0, True, 0)
        alpha, beta = options.reset_prior
        best, best_score = None, -np.inf
        for start in (options.reset_probability, 0.8):
            resets = np.full(count, start)
            previous = self._score(operators, resets) + reset_log_prior(
                resets, alpha, beta
            )
            converged = False
            for _iteration in range(1, options.reset_max_iterations + 1):
                backward = np.zeros(
                    (len(operators), len(self.configurations), self.phase_count)
                )
                for j in range(count - 1, -1, -1):
                    backward[j] = logsumexp(
                        self._transition(resets[j])[:, :, None, None]
                        + operators[j + 1][None, :, :, :]
                        + backward[j + 1][None, :, None, :],
                        axis=(1, 3),
                    )
                forward = self._initial(operators[0])
                change = 0.0
                for j in range(count):
                    cavity = logsumexp(
                        forward[:, None, :, None]
                        + operators[j + 1][None, :, :, :]
                        + backward[j + 1][None, :, None, :],
                        axis=(2, 3),
                    )
                    coefficients = logsumexp(
                        self.log_components + cavity[None, :, :], axis=(1, 2)
                    )
                    value = _best_reset(coefficients, resets[j], alpha, beta)
                    change = max(change, abs(value - resets[j]))
                    resets[j] = value
                    forward = self._advance(
                        forward, operators[j + 1], self._transition(value)
                    )
                score = float(logsumexp(forward) + reset_log_prior(resets, alpha, beta))
                if (
                    change <= options.reset_tolerance
                    or abs(score - previous) <= options.reset_score_tolerance
                ):
                    converged = True
                    break
                previous = score
            lp = float(reset_log_prior(resets, alpha, beta))
            evidence = np.array([self._score(operators, resets) + self.offsets.sum()])
            if best is None or evidence.sum() + lp > best_score + 1e-10:
                best = TransitionFit(evidence, resets.copy(), lp, converged, _iteration)
                best_score = evidence.sum() + lp
        return best

    def posterior(self, cuts, resets):
        """Full marker posterior, including phase and dependencies between barcodes."""
        cuts = self._cuts(cuts)
        resets = np.broadcast_to(np.asarray(resets, float), (len(cuts) - 2,))
        if not np.isfinite(resets).all() or np.any((resets < 0) | (resets > 1)):
            raise ValueError("reset strengths must be probabilities")
        c, f = len(self.configurations), self.phase_count
        if (self.n - 1) * (c * f) ** 2 > 5_000_000:
            raise ValueError(
                "full exact cohort posterior exceeds the small-problem budget"
            )
        strengths = np.zeros(self.n - 1)
        strengths[cuts[1:-1] - 1] = resets
        transition = np.array(
            [
                (
                    self._transition(r)[:, None, :, None]
                    + self.phase[j][None, :, None, :]
                ).reshape(c * f, c * f)
                for j, r in enumerate(strengths)
            ]
        ).reshape(self.n - 1, c * f, c * f)
        initial = (self.log_prior[:, None] + self.phase_initial).ravel()
        engine = HMMEngine(transition, initial)
        emission = self.emission.reshape(self.n, c * f)
        joint = engine.infer(emission)
        path = engine.viterbi(emission)[0]
        return CohortPosterior(
            joint,
            joint.log_evidence + float(self.offsets.sum()),
            self.configurations,
            f,
            len(self.prior),
            self.configurations[path // f].T,
        )

    def local_joint_likelihood(self, start, stop):
        """Constant regional CN patterns, with the donor phase prior integrated."""
        if not 0 <= start < stop <= self.n:
            raise ValueError("regional marker interval is invalid")
        if self.phase_count == 1:
            ll = self.prefix[stop] - self.prefix[start]
            ll[self.impossible_prefix[stop] > self.impossible_prefix[start]] = -np.inf
        else:
            # Exclude the entry transition into the regional start marker.
            first = np.full((len(self.configurations), 2, 2), -np.inf)
            first[:, 0, 0], first[:, 1, 1] = (
                self.emission[start, :, 0],
                self.emission[start, :, 1],
            )
            from .boundary_evidence import _multiply

            operator = _multiply(first, self.products.product(start + 1, stop))
            initial = self.phase_initial.copy()
            for transition in self.phase[:start]:
                initial = logsumexp(initial[:, None] + transition, axis=0)
            ll = logsumexp(operator + initial[None, :, None], axis=(1, 2))
        return ll + self.offsets[start:stop].sum()

    def search(self, options):
        """Use the existing shared-cut search with the coupled cohort objective."""
        from .shared_boundaries import _BoundarySearch

        search = _BoundarySearch(self, self.prior, options)
        cuts, trace, converged = search.fit()
        fitted = search.transitions(cuts)
        return ExactCohortFit(
            cuts,
            search.score(cuts),
            fitted,
            self.posterior(cuts, fitted.resets),
            tuple(trace),
            converged,
        )

    def region_likelihood(self, start, stop):
        """Expose the coupled regional factor, never independent barcode messages."""
        from .cohort_region import CoupledRegionLikelihood

        return CoupledRegionLikelihood(
            self.local_joint_likelihood(start, stop), self.configurations, self.prior
        )
