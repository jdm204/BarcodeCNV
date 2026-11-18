"""Structured shared phase: objective, approximation error and geometry checks."""

from itertools import product

import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative
from scipy.special import logsumexp
from test_cohort_boundary import TinyHaplotype, mirrored_data

from barcodecnv.cohort_boundary import ExactCohortEvidence
from barcodecnv.cohort_variational import (
    ConditionalPhaseEvidence,
    VariationalCohortEvidence,
    _component_scores_gradient,
)
from barcodecnv.count_boundary_transitions import state_evidence
from barcodecnv.depth_controls import DepthOptions
from barcodecnv.model import Parameters
from barcodecnv.shared_boundaries import SharedBoundaryOptions, _BoundarySearch


def exact(emission, prior, phase, initial=None):
    b, _, k, _ = emission.shape
    configurations = np.array(list(product(range(k), repeat=b)))
    joint = sum(
        emission[j, :, configurations[:, j]].transpose(1, 0, 2) for j in range(b)
    )
    return ExactCohortEvidence(
        joint, prior, b, phase_transitions=phase, phase_initial=initial
    )


@pytest.mark.parametrize("resets", [[0, 0], [0.25, 0.7], [1, 1]])
def test_reset_gradient_matches_finite_differences(resets):
    e = np.random.default_rng(13).normal(size=(2, 3, 3, 2))
    prior = np.array([0.8, 0.2])
    values, gradient = _component_scores_gradient(e, prior, np.array(resets))
    for a in range(2):
        assert values[a] == pytest.approx(
            state_evidence(e[a], prior, np.array(resets)).sum()
        )
    numerical = approx_derivative(
        lambda r: np.array([state_evidence(a, prior, r).sum() for a in e]),
        np.array(resets, float),
        bounds=(0, 1),
    )
    np.testing.assert_allclose(gradient, numerical, atol=1e-7)


@pytest.mark.parametrize("seed", range(5))
def test_elbo_is_monotone_below_exact_likelihood_with_asymmetric_phase(seed):
    rng = np.random.default_rng(seed)
    emission = rng.normal(size=(2, 4, 2, 2))
    prior = np.array([0.7, 0.3])
    phase = np.log(np.broadcast_to([[0.8, 0.2], [0.1, 0.9]], (3, 2, 2)))
    initial = np.log([0.8, 0.2])
    work = VariationalCohortEvidence(emission, prior, phase, initial)
    result, trace, converged = work.infer((0, 2, 4), [0.3], max_iterations=200)
    truth = exact(emission, prior, phase, initial).posterior((0, 2, 4), [0.3])
    assert converged
    assert np.min(np.diff(trace)) >= -1e-9
    assert result.log_evidence_lower_bound <= truth.log_evidence + 1e-9
    np.testing.assert_allclose(result.barcode_probabilities.sum(-1), 1)
    np.testing.assert_allclose(result.phase_probabilities.sum(-1), 1)
    # Broad uncertainty is expected to leave a nonzero variational gap.
    assert truth.log_evidence - result.log_evidence_lower_bound > 0.001


def test_no_allele_information_is_exact_and_does_not_change_phase_prior():
    rng = np.random.default_rng(78)
    emission = np.repeat(rng.normal(size=(3, 5, 2, 1)), 2, axis=3)
    prior = np.array([0.8, 0.2])
    phase = np.log(np.broadcast_to([[0.9, 0.1], [0.3, 0.7]], (4, 2, 2)))
    initial = np.log([0.7, 0.3])
    work = VariationalCohortEvidence(emission, prior, phase, initial)
    result, _, converged = work.infer((0, 2, 5), [0.4])
    truth = exact(emission, prior, phase, initial).posterior((0, 2, 5), [0.4])
    assert converged
    assert result.log_evidence_lower_bound == pytest.approx(
        truth.log_evidence, abs=1e-10
    )
    np.testing.assert_allclose(
        result.barcode_probabilities, truth.barcode_probabilities, atol=1e-10
    )
    np.testing.assert_allclose(
        result.phase_probabilities, truth.phase_probabilities, atol=1e-10
    )
    for approx, expected in zip(
        result.change_probabilities(), truth.change_probabilities()
    ):
        np.testing.assert_allclose(approx, expected, atol=1e-10)
    assert result.event_probability(0, 1, 2, [1]) == pytest.approx(
        truth.event_probability(0, 2, 5, [1]), abs=1e-10
    )


def test_deterministic_phase_is_exact_including_unknown_global_orientation():
    rng = np.random.default_rng(19)
    emission = rng.normal(size=(2, 4, 2, 2))
    prior = np.array([0.8, 0.2])
    with np.errstate(divide="ignore"):
        phase = np.log(np.broadcast_to(np.eye(2), (3, 2, 2)))
    result, _, converged = VariationalCohortEvidence(emission, prior, phase).infer(
        (0, 1, 4), [0.2]
    )
    truth = exact(emission, prior, phase).posterior((0, 1, 4), [0.2])
    assert converged
    assert result.log_evidence_lower_bound == pytest.approx(
        truth.log_evidence, abs=1e-10
    )
    np.testing.assert_allclose(
        result.barcode_probabilities, truth.barcode_probabilities, atol=1e-10
    )
    np.testing.assert_allclose(
        result.phase_probabilities, truth.phase_probabilities, atol=1e-10
    )


def test_flat_barcode_and_observation_constants_are_invariant():
    rng = np.random.default_rng(119)
    emission = rng.normal(size=(2, 5, 2, 2))
    prior = np.array([0.8, 0.2])
    phase = np.log(np.broadcast_to([[0.9, 0.1], [0.1, 0.9]], (4, 2, 2)))
    first, _, _ = VariationalCohortEvidence(emission, prior, phase).infer(
        (0, 3, 5), [0.3]
    )
    extended = np.concatenate([emission, np.zeros((1, 5, 2, 2))])
    shifts = rng.normal(size=(3, 5, 1, 1)) * 100
    second, _, _ = VariationalCohortEvidence(extended + shifts, prior, phase).infer(
        (0, 3, 5), [0.3]
    )
    assert second.log_evidence_lower_bound - shifts.sum() == pytest.approx(
        first.log_evidence_lower_bound, abs=1e-9
    )
    np.testing.assert_allclose(
        second.barcode_probabilities[:2], first.barcode_probabilities, atol=1e-9
    )
    np.testing.assert_allclose(
        second.barcode_probabilities[2], np.broadcast_to(prior, (5, 2)), atol=1e-10
    )
    np.testing.assert_allclose(
        second.phase_probabilities, first.phase_probabilities, atol=1e-9
    )


def test_conditional_phase_reset_fit_and_upper_bound():
    rng = np.random.default_rng(121)
    emission = rng.normal(size=(2, 4, 6, 2)) * 2
    constants = np.array([-1.0, -3.0])
    prior = np.array([0.8, 0.2])
    scorer = ConditionalPhaseEvidence(emission, prior, constants)
    options = SharedBoundaryOptions(search_threads=1)
    cuts = (0, 3, 6)
    fitted = scorer.fit(cuts, options)
    assert fitted.converged
    grid = np.linspace(0, 0.999, 1001)
    scores = np.array([scorer.evidence(cuts, [r])[0] + np.log1p(-r) for r in grid])
    assert fitted.evidence[0] + fitted.log_prior >= scores.max() - 1e-7
    assert scorer.upper_bound(cuts)[0] >= fitted.evidence[0] - 1e-9
    # Independent enumeration of the two phase components, including offsets.
    segments = np.stack([emission[:, :, :3].sum(2), emission[:, :, 3:].sum(2)], axis=2)
    expected = logsumexp(
        constants + [state_evidence(e, prior, fitted.resets).sum() for e in segments]
    )
    assert fitted.evidence[0] == pytest.approx(expected, abs=1e-10)


def test_mirrored_gains_retain_global_orientation_uncertainty_and_shared_switch():
    data = mirrored_data()
    model = TinyHaplotype(depth_family="nb")
    options = DepthOptions(outlier_probability=0)
    work = VariationalCohortEvidence.from_data(data, model, Parameters(0), options)
    posterior, trace, converged = work.infer((0, 4), [])
    truth = ExactCohortEvidence.from_data(
        data, model, Parameters(0), options
    ).posterior((0, 4), [])
    assert converged
    assert posterior.log_evidence_lower_bound <= truth.log_evidence + 1e-9
    np.testing.assert_allclose(posterior.phase_probabilities, 0.5, atol=1e-9)
    assert posterior.change_probabilities()[1][1] > 0.8
    # Each orientation component keeps the two barcodes on opposite homologs.
    for chains in posterior.cn_chains:
        assert {int(c.probabilities[0].argmax()) for c in chains} == {1, 2}
    assert np.min(np.diff(trace)) > -1e-8


@pytest.mark.parametrize("threads", [1, 2])
def test_native_search_recovers_shared_event_and_profiles_same_objective(threads):
    raw = np.full((3, 8, 2, 2), -12.0)
    raw[:, :, 0, :] = 0
    raw[:2, 2:5, 0, :] = -12
    raw[:2, 2:5, 1, :] = 0
    prior = np.array([0.8, 0.2])
    phase = np.log(np.broadcast_to([[0.99, 0.01], [0.01, 0.99]], (7, 2, 2)))
    options = SharedBoundaryOptions(search_threads=threads)
    work = VariationalCohortEvidence(raw, prior, phase)
    result = work.search(options)
    assert result.converged
    assert result.cuts == (0, 2, 5, 8)
    truth = exact(raw, prior, phase)
    expected = truth.fit(result.cuts, options)
    assert result.transitions.evidence[0] == pytest.approx(
        expected.evidence[0], abs=1e-7
    )
    np.testing.assert_allclose(result.transitions.resets, expected.resets, atol=1e-5)
    np.testing.assert_allclose(
        result.posterior.barcode_probabilities.argmax(-1),
        [[0, 0, 1, 1, 1, 0, 0, 0]] * 2 + [[0] * 8],
    )
    assert result.trace[-1]["score"] >= result.trace[0]["score"] - 1e-8
    # The final complete original neighborhood was examined, conditional on q(S).
    for cuts, _ in result.search.neighbors(result.cuts):
        assert (
            not result.search.can_improve(cuts, result.score)
            or result.search.score(cuts) <= result.score + 1e-8
        )


def test_search_warm_start_validation_and_no_regression():
    raw = np.random.default_rng(5).normal(size=(2, 6, 2))
    prior = np.array([0.8, 0.2])
    options = SharedBoundaryOptions(search_threads=1)
    work = _BoundarySearch(raw, prior, options)
    result, trace, _ = work.fit((0, 2, 4, 6))
    assert trace[0]["cuts"] == (0, 2, 4, 6)
    assert work.score(result) >= trace[0]["score"]
    for bad in ((1, 6), (0, 7), (0, 2, 2, 6), (0, 2.5, 6), (False, 6)):
        with pytest.raises(ValueError, match="initial cuts"):
            work.fit(bad)


def test_shared_reference_approximation_cannot_silently_enter_native_phase():
    with pytest.raises(ValueError, match="independent-reference"):
        VariationalCohortEvidence.from_data(
            mirrored_data(),
            TinyHaplotype(),
            Parameters(0.1),
            DepthOptions.cohort_robust(),
        )


def test_reported_elbo_equals_joint_expectation_minus_variational_entropy():
    rng = np.random.default_rng(163)
    emission = rng.normal(size=(2, 3, 2, 2))
    prior = np.array([0.7, 0.3])
    phase = np.log(np.broadcast_to([[0.9, 0.1], [0.2, 0.8]], (2, 2, 2)))
    initial = np.log([0.4, 0.6])
    result, _, _ = VariationalCohortEvidence(emission, prior, phase, initial).infer(
        (0, 1, 3), [0.25]
    )
    total, mass = 0.0, 0.0
    for component, (cn, ph) in enumerate(zip(result.cn_chains, result.phase_chains)):
        cn_laws = [c.posterior.markov_parameters() for c in cn]
        phase_marg, phase_tr = ph.markov_parameters()
        for paths in product(list(product(range(2), repeat=2)), repeat=2):
            cn_logq = sum(
                m[0, p[0]] + t[0, p[0], p[1]] for p, (m, t) in zip(paths, cn_laws)
            )
            cn_logp = sum(
                np.log(prior[p[0]]) + np.log(0.75 * (p[0] == p[1]) + 0.25 * prior[p[1]])
                for p in paths
            )
            for s in product(range(2), repeat=3):
                logq = (
                    np.log(result.component_weights[component])
                    + cn_logq
                    + phase_marg[0, s[0]]
                    + sum(phase_tr[j, a, b] for j, (a, b) in enumerate(zip(s, s[1:])))
                )
                if not np.isfinite(logq):
                    continue
                logp = (
                    cn_logp
                    + initial[s[0]]
                    + sum(phase[j, a, b] for j, (a, b) in enumerate(zip(s, s[1:])))
                )
                logp += sum(
                    emission[b, j, paths[b][0 if j == 0 else 1], s[j]]
                    for b in range(2)
                    for j in range(3)
                )
                mass += np.exp(logq)
                total += np.exp(logq) * (logp - logq)
    assert mass == pytest.approx(1, abs=1e-10)
    assert total == pytest.approx(result.log_evidence_lower_bound, abs=1e-10)


def test_search_allele_only_event_and_sparse_carrier_use_shared_phase():
    # Rich carriers favor opposite homologs, and share a donor switch inside
    # the event. The sparse barcode has one allele observation on each side.
    raw = np.zeros((3, 9, 3, 2))
    raw[:, :2, 1:] = -12
    raw[:, 7:, 1:] = -12
    for b, strength in enumerate((10.0, 10.0, 3.0)):
        for j in range(2, 7):
            if b == 2 and j not in (3, 5):
                continue
            orientation = (b == 1) ^ (j >= 4)
            raw[b, j, 0] = -strength
            raw[b, j, 1, int(orientation)] = 0
            raw[b, j, 1, 1 - int(orientation)] = -2 * strength
            raw[b, j, 2] = raw[b, j, 1, ::-1]
    prior = np.array([0.8, 0.1, 0.1])
    phase = np.log(np.broadcast_to([[0.995, 0.005], [0.005, 0.995]], (8, 2, 2)))
    options = SharedBoundaryOptions(search_threads=1)
    work = VariationalCohortEvidence(raw, prior, phase)
    result = work.search(options)
    assert result.converged
    assert result.cuts == (0, 2, 7, 9)
    assert result.posterior.change_probabilities()[1][3] > 0.9
    # Gain orientation is uncertain globally; its total posterior is not.
    assert result.posterior.barcode_probabilities[2, 3:6, 1:].sum(-1).min() > 0.9


@pytest.mark.parametrize("switch", [0.1, 0.5])
def test_separating_all_phase_paths_recovers_exact_joint_posterior(switch):
    rng = np.random.default_rng(244)
    raw = rng.normal(size=(2, 4, 2, 2)) * 3
    prior = np.array([0.8, 0.2])
    phase = np.log(
        np.broadcast_to([[1 - switch, switch], [switch, 1 - switch]], (3, 2, 2))
    )
    initial = np.log([0.7, 0.3])
    work = VariationalCohortEvidence(raw, prior, phase, initial)
    result, trace, converged = work.infer((0, 2, 4), [0.2], max_phase_components=16)
    truth = exact(raw, prior, phase, initial).posterior((0, 2, 4), [0.2])
    assert converged
    assert len(result.phase_anchors) == 16
    assert all(len(anchors) == 4 for anchors in result.phase_anchors)
    assert len(set(result.phase_anchors)) == 16
    assert np.min(np.diff(trace)) >= -1e-8
    assert result.log_evidence_lower_bound == pytest.approx(
        truth.log_evidence, abs=1e-9
    )
    np.testing.assert_allclose(
        result.barcode_probabilities, truth.barcode_probabilities, atol=1e-9
    )
    np.testing.assert_allclose(
        result.phase_probabilities, truth.phase_probabilities, atol=1e-9
    )
    for a, b in zip(result.change_probabilities(), truth.change_probabilities()):
        np.testing.assert_allclose(a, b, atol=1e-9)
    assert result.event_probability(1, 1, 2, [1]) == pytest.approx(
        truth.event_probability(1, 2, 4, [1]), abs=1e-9
    )
    # An inference call must not retain a fitted component tree on the input.
    assert len(work.phases) == 2
    again, repeated_trace, _ = work.infer((0, 2, 4), [0.2], max_phase_components=16)
    np.testing.assert_allclose(again.component_weights, result.component_weights)
    np.testing.assert_allclose(repeated_trace, trace)


def test_phase_component_refinement_resolves_the_failed_accuracy_case():
    raw = np.random.default_rng(2).normal(size=(3, 6, 3, 2)) * 3
    prior = np.array([0.7, 0.2, 0.1])
    phase = np.log(np.broadcast_to([[0.9, 0.1], [0.1, 0.9]], (5, 2, 2)))
    initial = np.log([0.6, 0.4])
    work = VariationalCohortEvidence(raw, prior, phase, initial)
    truth = exact(raw, prior, phase, initial).posterior((0, 2, 4, 6), [0.2, 0.6])
    bounds = []
    for budget in (2, 4, 8):
        result, _, converged = work.infer(
            (0, 2, 4, 6), [0.2, 0.6], max_phase_components=budget
        )
        assert converged
        assert len(result.component_weights) == budget
        bounds.append(result.log_evidence_lower_bound)
    assert np.min(np.diff(bounds)) > -1e-8
    assert truth.log_evidence - bounds[0] > 4.9
    assert truth.log_evidence - bounds[-1] < truth.log_evidence - bounds[0]


def test_phase_sectors_with_impossible_switches_are_never_duplicated():
    raw = np.random.default_rng(10).normal(size=(2, 4, 2, 2))
    prior = np.array([0.7, 0.3])
    transitions = np.array([np.eye(2), [[0.9, 0.1], [0.1, 0.9]], np.eye(2)])
    with np.errstate(divide="ignore"):
        phase = np.log(transitions)
    result, _, converged = VariationalCohortEvidence(raw, prior, phase).infer(
        (0, 4), [], max_phase_components=16
    )
    truth = exact(raw, prior, phase).posterior((0, 4), [])
    assert converged
    assert len(result.component_weights) == 4
    assert result.log_evidence_lower_bound == pytest.approx(
        truth.log_evidence, abs=1e-9
    )
    np.testing.assert_allclose(
        result.phase_probabilities, truth.phase_probabilities, atol=1e-9
    )


def test_mixture_refinement_participates_in_boundary_search_without_mutating_input():
    raw = np.zeros((2, 7, 3, 2))
    raw[:, :2, 1:] = -15
    raw[:, 5:, 1:] = -15
    for b in range(2):
        for j in range(2, 5):
            orientation = b ^ (j >= 3)
            raw[b, j, 0] = -10
            raw[b, j, 1, orientation] = 0
            raw[b, j, 1, 1 - orientation] = -20
            raw[b, j, 2] = raw[b, j, 1, ::-1]
    prior = np.array([0.8, 0.1, 0.1])
    phase = np.log(np.broadcast_to([[0.995, 0.005], [0.005, 0.995]], (6, 2, 2)))
    work = VariationalCohortEvidence(raw, prior, phase)
    updates = []
    result = work.search(
        SharedBoundaryOptions(search_threads=1),
        max_phase_components=8,
        on_iteration=updates.append,
    )
    assert result.converged
    assert result.cuts == (0, 2, 5, 7)
    assert len(result.posterior.component_weights) == 8
    assert len(work.phases) == 2
    assert updates[-1]["cuts"] == result.cuts
    assert np.min(np.diff([r["score"] for r in updates])) > -1e-8
    truth = exact(raw, prior, phase).posterior(result.cuts, result.transitions.resets)
    assert result.posterior.log_evidence_lower_bound <= truth.log_evidence + 1e-9
    np.testing.assert_allclose(
        result.posterior.barcode_probabilities, truth.barcode_probabilities, atol=0.005
    )
    np.testing.assert_allclose(result.posterior.phase_probabilities, 0.5, atol=0.005)


@pytest.mark.parametrize("scale", [1.0, 100.0, 10000.0])
@pytest.mark.parametrize("resets", [[1e-6, 0.2, 0.9], [0.2, 0.7, 1.0]])
def test_scaled_reset_kernel_matches_log_recursion_including_tiny_emissions(
    scale, resets
):
    from barcodecnv.cohort_variational import _component_probability_scores_gradient

    rng = np.random.default_rng(71)
    e = rng.normal(size=(3, 4, 4, 5)) * scale
    prior = np.array([0.6, 0.1, 0.1, 0.1, 0.1])
    maximum = e.max(axis=-1, keepdims=True)
    probabilities = np.exp(e - maximum)
    offsets = maximum.sum(axis=(1, 2, 3))
    values, gradient = _component_probability_scores_gradient(
        probabilities, offsets, prior, np.array(resets)
    )
    expected, derivative = _component_scores_gradient(e, prior, np.array(resets))
    np.testing.assert_allclose(values, expected, atol=1e-8, rtol=1e-12)
    np.testing.assert_allclose(gradient, derivative, atol=1e-8, rtol=1e-9)


def test_log_mixture_gradient_retains_vanishing_component_that_can_recover():
    from barcodecnv.cohort_variational import (
        _collapsed_reset_data,
        _collapsed_scores_gradient,
        _log_mixture_scores_gradient,
    )

    e = np.zeros((2, 1, 2, 2))
    e[1, 0] = [[0, -1000], [-1000, 0]]
    prior = np.array([0.5, 0.5])
    constants = np.full(2, -np.log(2))
    for r in (0.0, 1e-200, 0.2, 1.0):
        values, gradient = _log_mixture_scores_gradient(
            e, prior, np.array([r]), constants
        )
        # Component 1's likelihood is approximately r/4 + exp(-1000).
        # At r=0 its weight underflows but its *weighted* derivative is 1/4.
        assert logsumexp(constants + values) == pytest.approx(
            np.log(0.5 * (1 + r / 4)), abs=1e-10
        )
        assert gradient[0] == pytest.approx(0.25 / (1 + r / 4), abs=1e-10)
    _, collapsed_gradient = _collapsed_scores_gradient(
        _collapsed_reset_data(e, (True,)), prior, np.array([0.0]), constants
    )
    assert collapsed_gradient[0] == pytest.approx(0.25, abs=1e-10)
    scorer = ConditionalPhaseEvidence(e, prior, constants)
    fitted = scorer.fit((0, 1, 2), SharedBoundaryOptions(search_threads=1))
    assert fitted.converged
    assert fitted.resets[0] == 0
    assert fitted.evidence[0] == pytest.approx(-np.log(2), abs=1e-10)


@pytest.mark.parametrize("scale", [1.0, 1000.0])
def test_collapsed_zero_reset_scores_and_gradients_match_full_log_chain(scale):
    from barcodecnv.cohort_variational import (
        _collapsed_reset_data,
        _collapsed_scores_gradient,
        _log_mixture_scores_gradient,
    )

    raw = np.random.default_rng(206).normal(size=(3, 4, 4, 3)) * scale
    prior = np.array([0.7, 0.2, 0.1])
    constants = np.array([-3.0, -0.5, -20.0])
    for reset in product((0.0, 0.2, 1.0), repeat=3):
        resets = np.array(reset)
        data = _collapsed_reset_data(raw, tuple(resets == 0))
        with np.errstate(over="ignore"):
            values, gradient = _collapsed_scores_gradient(
                data, prior, resets, constants
            )
        expected, derivative = _log_mixture_scores_gradient(
            raw, prior, resets, constants
        )
        np.testing.assert_allclose(values, expected, atol=1e-8, rtol=1e-12)
        np.testing.assert_allclose(gradient, derivative, atol=1e-8, rtol=1e-9)
