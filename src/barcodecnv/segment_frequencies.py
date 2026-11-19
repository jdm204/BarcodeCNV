"""MAP regularization of segment redraw distributions at fixed boundaries.

A clone starts from q[0] and redraws from q[j] at a reset into segment j.
The regularizer is -strength * KL(pi || q[j]) once per segment. The reset
Beta density is relative to its mode, consistent with shared-boundary scoring.
"""

import hashlib
import logging
import pickle
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.special import logsumexp

from .count_boundary_transitions import _lse, reset_log_prior

LOG = logging.getLogger("barcodecnv")


@njit(cache=True)
def _messages(e, q, resets):
    """One CN chain's integrated score and expected draws into each state."""
    jcount, states = e.shape
    forward = np.zeros_like(e)
    row = np.log(q[0]) + e[0]
    score = _lse(row)
    forward[0] = row - score
    for j in range(1, jcount):
        r = resets[j - 1]
        pred = np.logaddexp(np.log1p(-r) + forward[j - 1], np.log(r) + np.log(q[j]))
        row = pred + e[j]
        normal = _lse(row)
        score += normal
        forward[j] = row - normal
    draws = np.empty_like(e)
    back = np.zeros(states)
    for j in range(jcount - 1, -1, -1):
        smoothed = forward[j] + back
        smoothed -= _lse(smoothed)
        if j == 0:
            draws[j] = np.exp(smoothed)
            break
        r = resets[j - 1]
        redraw = np.log(r) + np.log(q[j])
        stay = np.log1p(-r)
        pred = np.logaddexp(stay + forward[j - 1], redraw)
        draws[j] = np.exp(smoothed + redraw - pred)
        right = e[j] + back
        back = np.logaddexp(stay + right, _lse(redraw + right))
        back -= _lse(back)
    return score, draws


@njit(cache=True, nogil=True)
def _expected_draws(emissions, constants, q, resets):
    components, barcodes, segments, states = emissions.shape
    scores = constants.copy()
    counts = np.zeros((components, segments, states))
    for a in range(components):
        for b in range(barcodes):
            ll, draws = _messages(emissions[a, b], q, resets)
            scores[a] += ll
            counts[a] += draws
    value = _lse(scores)
    total = np.zeros_like(q)
    for a in range(components):
        total += np.exp(scores[a] - value) * counts[a]
    return value, total


@dataclass(frozen=True)
class RedrawProfile:
    frequencies: np.ndarray
    resets: np.ndarray
    log_evidence: float
    frequency_penalty: float
    reset_penalty: float
    trace: tuple
    converged: bool

    @property
    def score(self):
        return self.log_evidence + self.frequency_penalty + self.reset_penalty


@njit(cache=True, nogil=True)
def _scaled_expected_draws(emissions, constants, q, resets, representatives=None):
    """Probability-space messages for well-connected redraw chains."""
    components, barcodes, segments, states = emissions.shape
    scores = constants.copy()
    counts = np.zeros((components, segments, states))
    forward = np.empty((segments, states))
    back = np.empty(states)
    scales = np.empty(segments)
    for a in range(components):
        if representatives is not None and representatives[a] != a:
            counts[a] = counts[representatives[a]]
            continue
        for b in range(barcodes):
            for j in range(segments):
                scale = 0.0
                for k in range(states):
                    pred = (
                        q[0, k]
                        if j == 0
                        else (
                            (1 - resets[j - 1]) * forward[j - 1, k]
                            + resets[j - 1] * q[j, k]
                        )
                    )
                    forward[j, k] = pred * emissions[a, b, j, k]
                    scale += forward[j, k]
                increment = np.log(scale)
                scores[a] += increment
                # Reuse the message, preserving the order of additions to each
                # phase sector's own score even if their offsets differ.
                if representatives is not None:
                    for h in range(a + 1, components):
                        if representatives[h] == a:
                            scores[h] += increment
                scales[j] = scale
                for k in range(states):
                    forward[j, k] /= scale
            back[:] = 1.0
            for j in range(segments - 1, 0, -1):
                r = resets[j - 1]
                total_redraw = 0.0
                for k in range(states):
                    back[k] *= emissions[a, b, j, k] / scales[j]
                    draw = r * q[j, k] * back[k]
                    counts[a, j, k] += draw
                    total_redraw += draw
                for k in range(states):
                    back[k] = (1 - r) * back[k] + total_redraw
            for k in range(states):
                counts[a, 0, k] += forward[0, k] * back[k]
    value = _lse(scores)
    total = np.zeros_like(q)
    for a in range(components):
        total += np.exp(scores[a] - value) * counts[a]
    return value, total


def profile_redraws(
    emissions,
    constants,
    prior,
    frequencies,
    resets,
    *,
    strength=1.0,
    reset_prior=(1.0, 2.0),
    max_iterations=250,
    tolerance=1e-7,
    accelerate=False,
):
    """EM on the conditional cohort likelihood. Integrate CN and phase-component membership.

    Expected draw counts include a latent redraw to the same genotype, and
    remain zero at a fixed zero reset. The first segment has one draw per
    chain. Optional Anderson acceleration uses up to five ordinary EM residuals
    to propose a feasible step. It must improve the ordinary step’s full
    penalized score. Convergence is
    still checked on an ordinary EM update.
    """
    e, constants, prior = (
        np.asarray(emissions, float),
        np.asarray(constants, float),
        np.asarray(prior, float),
    )
    q = np.array(frequencies, float, copy=True)
    r = np.array(resets, float, copy=True)
    if (
        e.ndim != 4
        or min(e.shape) < 1
        or not np.isfinite(e).all()
        or constants.shape != (len(e),)
        or not np.isfinite(constants).all()
    ):
        raise ValueError(
            "expected finite component, barcode, segment and state emissions"
        )
    if (
        prior.shape != (e.shape[-1],)
        or not np.all(prior > 0)
        or not np.isclose(prior.sum(), 1)
        or q.shape != e.shape[2:]
        or not np.all(q > 0)
        or not np.allclose(q.sum(1), 1)
        or r.shape != (len(q) - 1,)
        or not np.all((r >= 0) & (r <= 1))
    ):
        raise ValueError("invalid state distributions or resets")
    if (
        not np.isfinite(strength)
        or strength <= 0
        or not isinstance(max_iterations, int)
        or max_iterations < 1
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError(
            "positive regularization, iteration budget and tolerance are required"
        )
    a, b = np.asarray(reset_prior, float) - 1
    if not np.isfinite([a, b]).all() or min(a, b) < 0:
        raise ValueError("reset Beta shapes must be finite and at least one")
    mode = a / (a + b) if a + b else 0.5
    active = np.any(np.ptp(e, axis=-1) != 0, axis=(0, 2))
    constants = constants + e[..., 0][:, ~active, :].sum(axis=(1, 2))
    e = e[:, active]
    if not np.any(active):
        value = float(logsumexp(constants))
        return RedrawProfile(
            np.broadcast_to(prior, q.shape).copy(),
            np.full_like(r, mode),
            value,
            0.0,
            0.0,
            (value,),
            True,
        )
    starts = [r]
    if np.any((r == 0) | (r == 1)):
        starts.append(np.full_like(r, 0.5))
    fits = [
        _profile_one(
            e,
            constants,
            prior,
            q,
            start,
            strength,
            a,
            b,
            max_iterations,
            tolerance,
            accelerate,
        )
        for start in starts
    ]
    return max(fits, key=lambda f: f.score)


def frequency_log_prior(prior, frequencies, strength):
    """Dirichlet log density relative to its mode, once per segment."""
    return float(strength * np.sum(prior * (np.log(frequencies) - np.log(prior))))


def _redraw_coordinates(q, r):
    # Square-root coordinates give each categorical distribution unit norm.
    return np.sqrt(np.concatenate((q.ravel(), r, 1 - r)))


def _anderson_redraws(outputs, residuals, shape):
    """Extrapolate ordinary EM outputs by least squares on recent residuals."""
    differences = np.diff(residuals, axis=0).T
    try:
        coefficients = np.linalg.lstsq(differences, residuals[-1], rcond=1e-8)[0]
    except np.linalg.LinAlgError:
        return None
    direction = coefficients @ np.diff(outputs, axis=0)
    segments, states = shape
    # Upper bound on the distance between any two feasible encoded models.
    if not np.linalg.norm(direction) <= 2 * np.sqrt(segments):
        return None
    values = np.square(outputs[-1] - direction)
    split = segments * states
    q = values[:split].reshape(shape)
    redraw, stay = np.split(values[split:], 2)
    if np.any(q <= 0) or np.any(redraw + stay <= 0):
        return None
    return q / q.sum(1, keepdims=True), redraw / (redraw + stay)


def _identical_components(emissions):
    """Map exactly equal scaled CN likelihoods to their first phase sector."""
    if len(emissions) < 2:
        return None
    representatives = np.arange(len(emissions))
    for h in range(1, len(emissions)):
        for a in range(h):
            if representatives[a] == a and np.array_equal(emissions[h], emissions[a]):
                representatives[h] = a
                break
    return (
        representatives
        if np.any(representatives != np.arange(len(emissions)))
        else None
    )


@njit(cache=True, nogil=True)
def _ordinary_profile(
    e,
    constants,
    scaled,
    offsets,
    representatives,
    q,
    r,
    prior,
    strength,
    a,
    b,
    max_iterations,
    tolerance,
):
    """Run ordinary frequency EM in one compiled loop for a candidate layout."""
    trace = []
    log_prior = np.log(prior)
    pseudo = strength * prior
    for step in range(max_iterations + 1):
        minimum_reset = np.min(r) if len(r) else 1.0
        if q.min() * minimum_reset > 1e-135:
            ll, draws = _scaled_expected_draws(scaled, offsets, q, r, representatives)
        else:
            ll, draws = _expected_draws(e, constants, q, r)
        qp = strength * np.sum(prior * (np.log(q) - log_prior))
        rp = reset_log_prior(r, 1 + a, 1 + b)
        score = ll + qp + rp
        if step and score < trace[-1] - 1e-7:
            raise ArithmeticError("redraw profile objective decreased")
        converged = step > 0 and score - trace[-1] <= tolerance
        trace.append(score)
        if converged or step == max_iterations:
            return q, r, ll, qp, rp, trace, converged
        q = draws + pseudo
        r = np.empty(len(q) - 1)
        for j in range(len(q)):
            q[j] /= q[j].sum()
            if j:
                r[j - 1] = min(
                    1.0, max(0.0, (draws[j].sum() + a) / (e.shape[1] + a + b))
                )
    raise RuntimeError("invalid redraw iteration budget")


def _profile_one(
    e,
    constants,
    prior,
    q,
    r,
    strength,
    a,
    b,
    max_iterations,
    tolerance,
    accelerate=False,
):
    trace = []
    maxima = e.max(-1, keepdims=True)
    scaled = np.ascontiguousarray(np.exp(e - maxima))
    offsets = constants + maxima.sum(axis=(1, 2, 3))
    representatives = _identical_components(scaled)

    if not accelerate:
        q, r, ll, qp, rp, history, ok = _ordinary_profile(
            e,
            constants,
            scaled,
            offsets,
            representatives,
            np.ascontiguousarray(q),
            r,
            prior,
            strength,
            a,
            b,
            max_iterations,
            tolerance,
        )
        return RedrawProfile(q, r, ll, qp, rp, tuple(history), ok)

    def evaluate(q, r):
        # Positive redraws give the scaled forward normalizer a floor of
        # r_min*q_min. Use log space at an endpoint or very small floor.
        if q.min() * r.min(initial=1.0) > 1e-135:
            ll, draws = _scaled_expected_draws(scaled, offsets, q, r, representatives)
        else:
            ll, draws = _expected_draws(e, constants, q, r)
        qp = frequency_log_prior(prior, q, strength)
        rp = reset_log_prior(r, 1 + a, 1 + b)
        return ll + qp + rp, ll, qp, rp, draws

    previous_input = None
    outputs, residuals = [], []
    for step in range(max_iterations + 1):
        score, ll, qp, rp, draws = evaluate(q, r)
        if trace and score < trace[-1] - 1e-7:
            raise ArithmeticError("redraw profile objective decreased")
        ok = bool(trace) and score - trace[-1] <= tolerance
        if ok or step == max_iterations:
            trace.append(float(score))
            return RedrawProfile(q, r, ll, float(qp), float(rp), tuple(trace), ok)
        point = _redraw_coordinates(q, r)
        if previous_input is not None:
            outputs.append(point)
            residuals.append(point - previous_input)
            if len(outputs) > 5:
                del outputs[0], residuals[0]
            if len(outputs) > 1:
                trial = _anderson_redraws(outputs, residuals, q.shape)
                if trial is not None:
                    trial_score, _, _, _, trial_draws = evaluate(*trial)
                    if trial_score > score:
                        q, r = trial
                        score, draws = trial_score, trial_draws
                        point = _redraw_coordinates(q, r)
        previous_input = point
        trace.append(float(score))
        q = draws + strength * prior
        q /= q.sum(1, keepdims=True)
        r = np.clip((draws[1:].sum(1) + a) / (e.shape[1] + a + b), 0, 1)


def _profiled_posterior(
    work, conditional, emissions, phase, profile, cuts, strength, reset_prior
):
    from .boundary_evidence import BoundaryChain
    from .cohort_reference import SharedReferencePosterior
    from .hmm import HMMEngine

    q, r = profile.frequencies, profile.resets
    trans = (1 - r[:, None, None]) * np.eye(len(work.prior))[None] + r[
        :, None, None
    ] * q[1:, None, :]
    with np.errstate(divide="ignore"):
        engine = HMMEngine(np.log(trans), np.log(q[0]))
    states = np.arange(len(work.prior))
    chains = tuple(
        tuple(BoundaryChain(engine, e, states, len(states)) for e in component)
        for component in emissions
    )
    scores = conditional.constants + np.array(
        [sum(c.posterior.log_evidence for c in block) for block in chains]
    )
    score = logsumexp(scores)
    if not np.isclose(score, profile.log_evidence, rtol=1e-12, atol=1e-8):
        raise ArithmeticError("profile score and reconstructed CN chain disagree")
    return SharedReferencePosterior(
        cuts=cuts,
        component_weights=np.exp(scores - score),
        cn_chains=chains,
        phase_chains=phase,
        log_evidence_lower_bound=score,
        phase_anchors=tuple(work.anchors),
        reference_factors=tuple(work._reference_for(a) for a in work.anchors),
        profiled_frequencies=profile.frequencies.copy(),
        redraw_strength=strength,
        reset_prior=tuple(reset_prior),
        clone_labels=work._labels,
        barcode_to_clone=tuple(map(int, work._membership))
        if work._membership is not None
        else (),
        ase_factors=tuple(work._ase_for(a) for a in work.anchors)
        if work.ase is not None
        else (),
    )


def refit_frequencies(
    work,
    posterior,
    resets,
    *,
    strength=1.0,
    reset_prior=(1.0, 2.0),
    initial_frequencies=None,
    max_iterations=100,
    tolerance=1e-7,
    phase_inner_iterations=0,
):
    """Alternate fixed-cut MAP frequency/reset profiling with gene/phase updates.

    Keep the supplied donor phase sector geometry. Each clone contributes one
    CN chain. The conditional evidence and the frequency/transition penalties
    are reported separately. For dual data, phase_inner_iterations permits
    extra CN, phase, ASE and frequency steps with the gene reference fixed
    before each full coordinate update. Each step scores the same objective.
    """
    work._validate_iteration_options(max_iterations, tolerance)
    mapping = tuple(work._membership) if work._membership is not None else ()
    if mapping != posterior.barcode_to_clone or work._labels != posterior.clone_labels:
        raise ValueError("posterior and workspace clone partitions must match")
    if (work.ase is not None) != bool(posterior.ase_factors):
        raise ValueError("posterior and workspace ASE models must match")
    if posterior.dosage_sectors:
        raise ValueError("profile requires unrestricted CN paths")
    cuts = posterior.cuts
    work = work._restore(posterior)
    if initial_frequencies is None:
        initial_frequencies = posterior.profiled_frequencies
    q = (
        np.broadcast_to(work.prior, (len(cuts) - 1, len(work.prior))).copy()
        if initial_frequencies is None
        else np.asarray(initial_frequencies)
    )
    phase = posterior.phase_chains
    return _relax_frequencies(
        work,
        phase,
        cuts,
        q,
        resets,
        strength,
        reset_prior,
        max_iterations,
        tolerance,
        phase_inner_iterations=phase_inner_iterations,
    )


def _relax_frequencies(
    work,
    phase,
    cuts,
    q,
    resets,
    strength,
    reset_prior,
    max_iterations,
    tolerance,
    *,
    phase_inner_iterations=0,
):
    """Optimize a restored workspace under its current clone membership."""
    if (
        isinstance(phase_inner_iterations, (bool, np.bool_))
        or not isinstance(phase_inner_iterations, (int, np.integer))
        or phase_inner_iterations < 0
    ):
        raise ValueError("phase_inner_iterations must be a nonnegative integer")
    inner_budget = (
        phase_inner_iterations if len(work.reference.depth.data.alleles.group) else 0
    )
    constants = work._phase_constants(phase)
    trace = []

    def profile_step(phase, constants, q, resets):
        conditional = work._conditional(phase, constants)
        e = conditional.segment_emissions(cuts)
        fit = profile_redraws(
            e,
            conditional.constants,
            work.prior,
            q,
            resets,
            strength=strength,
            reset_prior=reset_prior,
            tolerance=tolerance / 10,
        )
        post = _profiled_posterior(
            work, conditional, e, phase, fit, cuts, strength, reset_prior
        )
        return post, fit

    for i in range(max_iterations + 1):
        post, fit = profile_step(phase, constants, q, resets)
        if trace:
            work._check_ascent(trace[-1], fit.score)
        trace.append(fit.score)
        LOG.debug(
            "Fixed geometry, %d segments, frequency and nuisance update %d, score %.8f",
            len(cuts) - 1,
            i,
            fit.score,
        )
        done = i and trace[-1] - trace[-2] <= tolerance and fit.converged
        if done or i == max_iterations:
            return post, fit, tuple(trace), bool(done)
        # Let allele evidence settle before paying for a new RNA integral at
        # every gene. Convergence above is checked only after a full update.
        for _ in range(inner_budget):
            phase, constants = work._update_phase(
                post.cn_chains, cuts, update_reference=False
            )
            post, next_fit = profile_step(phase, constants, fit.frequencies, fit.resets)
            work._check_ascent(fit.score, next_fit.score)
            improvement = next_fit.score - fit.score
            fit = next_fit
            if fit.converged and improvement <= tolerance:
                break
        q, resets = fit.frequencies, fit.resets
        phase, constants = work._update_phase(post.cn_chains, cuts)


def _shared_path_upper_bound(emissions, constants):
    """Bound any common distribution over CN paths, separately per phase sector.

    Subtract each barcode/segment maximum so all likelihood factors are <= 1.
    Dropping all but two segments upper-bounds every path. Their joint state
    probabilities can now be any common mixture W, relaxing the chain law.
    For positive t_b, AM-GM bounds the log likelihood by sum(log t_b) plus
    B log(max_ij sum_b L_b(i,j)/t_b / B). Each trial W supplies valid t_b
    even before EM converges. The frequency and reset penalties are <= 0.
    """
    bounds = []
    for component in emissions:
        maxima = component.max(axis=-1)
        relative = np.exp(component - maxima[..., None])
        # Retain segments where forcing the same genotype loses the most
        # normalized barcode likelihood. Any choice gives a valid bound.
        ranks = np.argsort(relative.sum(axis=0).max(axis=-1), kind="stable")
        left = relative[:, ranks[0]]
        barcodes = len(left)
        right = relative[:, ranks[1]] if len(ranks) > 1 else np.ones((barcodes, 1))
        w = np.full(
            (left.shape[1], right.shape[1]), 1 / (left.shape[1] * right.shape[1])
        )
        correction = 0.0
        for _ in range(4):
            predicted = ((left @ w) * right).sum(axis=1)
            gradients = left.T @ (right / predicted[:, None])
            correction = min(
                correction,
                np.log(predicted).sum() + barcodes * np.log(gradients.max() / barcodes),
            )
            w = w * (gradients / barcodes)
            # Keep a positive prediction even for an extremely unlikely pair.
            w = (1 - 1e-10) * w + 1e-10 / w.size
        bounds.append(maxima.sum() + correction)
    return float(logsumexp(constants + bounds))


def _initial_draw_upper_bound(emissions, constants, prior, strength, target):
    """Relax the path jointly on segment zero and one other segment.

    The row marginal of the joint path distribution W is exactly the first
    redraw law q[0]. Its regularizer adds fractional category observations of
    weight strength * prior. At any strictly positive trial W, weighted AM-GM
    bounds the optimized objective by the trial score plus total weight times
    log(maximum mixture derivative / total weight). Other segments' relative
    likelihoods are at most one. Both their regularizers and the reset prior
    are nonpositive. Each phase sector may optimize its own relaxed W.
    """
    bounds = constants.copy()
    sectors = []
    for a, component in enumerate(emissions):
        maxima = component.max(axis=-1)
        bounds[a] += maxima.sum()
        relative = np.exp(component - maxima[..., None])
        left = relative[:, 0]
        if relative.shape[1] > 1:
            second = np.argmin(relative[:, 1:].sum(axis=0).max(axis=-1)) + 1
            right = relative[:, second]
        else:
            right = np.ones((len(left), 1))
        w = np.full(
            (left.shape[1], right.shape[1]), 1 / (left.shape[1] * right.shape[1])
        )
        sectors.append((left, right, w))
    offsets = bounds.copy()
    attained = np.empty_like(offsets)
    total = emissions.shape[1] + strength
    pseudo = strength * prior
    for step in range(32):
        for a, (left, right, w) in enumerate(sectors):
            row = w.sum(axis=1)
            predicted = ((left @ w) * right).sum(axis=1)
            grad = left.T @ (right / predicted[:, None]) + (pseudo / row)[:, None]
            trial = np.log(predicted).sum() + pseudo @ np.log(row / prior)
            attained[a] = offsets[a] + trial
            limit = attained[a] + total * np.log(grad.max() / total)
            bounds[a] = min(bounds[a], limit)
            w *= grad / total
            w *= 1 - 1e-10
            w += 1e-10 / w.size
        # A feasible relaxed score above target proves that even its optimum
        # cannot prune this candidate. Keep the valid upper bound for caching.
        if step == 0 or (step + 1) % 4 == 0:
            if (
                np.logaddexp.reduce(attained) >= target
                or np.logaddexp.reduce(bounds) < target
            ):
                break
    return float(np.logaddexp.reduce(bounds))


class _ConditionalRedrawSearch:
    """Search adapter for a fixed set of phase and gene-scale distributions."""

    def __init__(
        self, conditional, strength, cuts, incumbent, *, accelerate_profiles=False
    ):
        self.accelerate_profiles = accelerate_profiles
        self.conditional, self.strength = conditional, strength
        self.n, self.prior = conditional.n, conditional.prior
        self.constants = conditional.constants
        self.cuts, self.incumbent = cuts, incumbent
        barcodes = conditional.focal_prefixes()[0].shape[0]
        log_states = np.log(len(self.prior))
        # Uniform weights on any state pair retain at least 1/K² of each
        # barcode’s normalized maximum. The first-law regularizer, if
        # included, costs strength * KL(prior || uniform) exactly once.
        self.uniform_pair_cost = 2 * barcodes * log_states + strength * np.sum(
            self.prior * (np.log(self.prior) + log_states)
        )

    def focal_prefixes(self):
        return self.conditional.focal_prefixes()

    def upper_bound(self, cuts):
        # Every stochastic CN path is bounded by independently maximizing each
        # segment's emission. Both normalized parameter penalties are <= 0.
        e = self.conditional.segment_emissions(cuts)
        return np.array([logsumexp(self.conditional.constants + e.max(-1).sum((1, 2)))])

    def refined_upper_bound(self, cuts, *, target, unrestricted):
        if unrestricted - self.uniform_pair_cost >= target:
            return unrestricted
        e = self.conditional.segment_emissions(cuts)
        bound = _shared_path_upper_bound(e, self.constants)
        if bound >= target:
            bound = min(
                bound,
                _initial_draw_upper_bound(
                    e, self.constants, self.prior, self.strength, target
                ),
            )
        return bound

    def profile(self, cuts, options, *, relocation_seed=None):
        e = self.conditional.segment_emissions(cuts)
        q = np.broadcast_to(self.prior, e.shape[2:])
        r = np.full(len(cuts) - 2, options.reset_probability)
        starts = [(q, r)]
        if cuts == self.cuts:
            starts.append((self.incumbent.frequencies, self.incumbent.resets))
        if relocation_seed is not None:
            starts.append((relocation_seed.frequencies, relocation_seed.resets))
        return max(
            (
                profile_redraws(
                    e,
                    self.conditional.constants,
                    self.prior,
                    q0,
                    r0,
                    strength=self.strength,
                    reset_prior=options.reset_prior,
                    max_iterations=options.reset_max_iterations,
                    tolerance=options.reset_score_tolerance,
                    accelerate=self.accelerate_profiles,
                )
                for q0, r0 in starts
            ),
            key=lambda f: f.score,
        )

    def fit(self, cuts, options, *, relocation_seed=None):
        from .count_boundary_transitions import TransitionFit

        fit = self.profile(cuts, options, relocation_seed=relocation_seed)
        return TransitionFit(
            np.array([fit.log_evidence]),
            fit.resets,
            fit.frequency_penalty + fit.reset_penalty,
            fit.converged,
            len(fit.trace) - 1,
        )


@dataclass(frozen=True)
class FrequencySearchFit:
    posterior: object
    profile: RedrawProfile
    score: float
    trace: tuple
    converged: bool

    @property
    def cuts(self):
        return self.posterior.cuts


def _settled_start_key(post, fit, converged):
    """Identity within one domain and search policy, after the initial nuisance fit.

    These are the latent laws restored by the next search step and the
    incumbent frequency profile used in ranking and testing convergence.
    Protocol 5 streams array buffers into the digest without concatenating
    chromosome-sized arrays. The key is private to one multistart invocation.
    """
    state = (
        post.cuts,
        post.phase_anchors,
        post.phase_chains,
        post.reference_factors,
        post.ase_factors,
        fit.frequencies,
        fit.resets,
        fit.score,
        converged,
    )
    buffers = []
    digest = hashlib.sha256(
        pickle.dumps(state, protocol=5, buffer_callback=buffers.append)
    )
    for buf in buffers:
        digest.update(buf.raw())
    return digest.digest()


def search_frequencies(
    work,
    posterior,
    resets,
    options,
    *,
    strength=1.0,
    max_iterations=30,
    tolerance=1e-6,
    initial_frequencies=None,
    on_iteration=None,
    phase_inner_iterations=0,
    accelerate_profiles=False,
    profile_reference_edges=False,
    _settled_starts=None,
):
    """Search observed gaps, alternating cut moves with native nuisance refits.

    The input provides a nuisance start and can be a single full-domain segment.
    Phase-sector support and any supplied clone partition stay fixed. Each
    candidate profiles its own normalized state frequencies and reset strengths.
    """
    from .shared_boundaries import _BoundarySearch

    work._validate_iteration_options(max_iterations, tolerance)
    if not options.learn_reset_probabilities:
        raise ValueError("frequency search requires learn_reset_probabilities")
    post, fit, _, ok = refit_frequencies(
        work,
        posterior,
        resets,
        strength=strength,
        reset_prior=options.reset_prior,
        initial_frequencies=initial_frequencies,
        tolerance=tolerance,
        phase_inner_iterations=phase_inner_iterations,
    )
    penalty = options.boundary_penalty
    score = fit.score - penalty * (len(post.cuts) - 2)
    trace = [dict(cuts=post.cuts, score=score, nuisance_converged=ok)]
    if on_iteration is not None:
        on_iteration(dict(trace[-1]))
    key = None
    if _settled_starts is not None:
        if len(post.cuts) == 2:
            key = _settled_start_key(post, fit, ok)
            if key in _settled_starts:
                previous = _settled_starts[key]
                if on_iteration is not None:
                    on_iteration(
                        dict(
                            cuts=previous.cuts,
                            score=previous.score,
                            reused_equivalent_start=True,
                            converged=previous.converged,
                        )
                    )
                return previous
        # Retain at most one completed search across initializations.
        _settled_starts.clear()
    for _ in range(max_iterations):
        current = work._restore(post)
        phase = post.phase_chains
        conditional = current._conditional(phase, current._phase_constants(phase))
        adapter = _ConditionalRedrawSearch(
            conditional,
            strength,
            post.cuts,
            fit,
            accelerate_profiles=accelerate_profiles,
        )
        search = _BoundarySearch(adapter, work.prior, options)
        cuts, moves, local_ok = search.fit(post.cuts)
        candidate = search.profile(cuts)
        fitted = _profiled_posterior(
            current,
            conditional,
            conditional.segment_emissions(cuts),
            phase,
            candidate,
            cuts,
            strength,
            options.reset_prior,
        )
        new_post, new_fit, _, ok = refit_frequencies(
            current,
            fitted,
            candidate.resets,
            strength=strength,
            reset_prior=options.reset_prior,
            tolerance=tolerance,
            phase_inner_iterations=phase_inner_iterations,
        )
        new_score = new_fit.score - penalty * (len(cuts) - 2)
        work._check_ascent(score, search.score(cuts))
        work._check_ascent(search.score(cuts), new_score)
        trace.append(
            dict(
                cuts=cuts,
                score=new_score,
                moves=moves,
                conditional_score=search.score(cuts),
                configurations_scored=len(search.cache),
                configurations_pruned=len(search.pruned),
                nuisance_converged=ok,
            )
        )
        done = local_ok and ok and cuts == post.cuts and new_score - score <= tolerance
        if done and profile_reference_edges:
            from .reference_edges import best_reference_relocation

            proposed, gain = best_reference_relocation(work, new_post, tolerance)
            if proposed != cuts:
                # Transport the segment CN laws to the new marker ownership before
                # reoptimizing gene scales. Restoring the old marker-conditioned
                # scales here would reintroduce the placement bias under review.
                aligned = work._restore(new_post)
                phase, _ = aligned._update_phase(new_post.cn_chains, proposed)
                new_post, new_fit, _, ok = _relax_frequencies(
                    aligned,
                    phase,
                    proposed,
                    new_fit.frequencies,
                    new_fit.resets,
                    strength,
                    options.reset_prior,
                    150,
                    tolerance,
                    phase_inner_iterations=phase_inner_iterations,
                )
                improved = new_fit.score - penalty * (len(proposed) - 2)
                work._check_ascent(new_score + gain, improved)
                new_score = improved
                trace.append(
                    dict(
                        cuts=proposed,
                        score=improved,
                        profiled_reference_gain=gain,
                        nuisance_converged=ok,
                    )
                )
                done = False
        if on_iteration is not None:
            on_iteration(dict(trace[-1]))
        post, fit, score = new_post, new_fit, new_score
        if done:
            break
    result = FrequencySearchFit(post, fit, score, tuple(trace), done)
    if key is not None:
        _settled_starts[key] = result
    return result
