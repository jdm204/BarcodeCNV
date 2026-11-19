from itertools import product

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from test_gene_ase import build

from barcodecnv.cohort_partition import ConditionalPartitionDomain
from barcodecnv.segment_frequencies import _messages, profile_redraws, refit_frequencies


def test_expected_redraw_counts_include_redraws_to_the_previous_state():
    prior = np.array([[0.7, 0.3], [0.4, 0.6], [0.1, 0.9]])
    e = np.array([[-1.0, -3.0], [0.0, 0.3], [-4.0, 0.0]])
    for r in [np.array([0.0, 1.0]), np.array([0.25, 0.75])]:
        mass = 0.0
        expected = np.zeros_like(e)
        for path in product(range(2), repeat=3):
            for redraw in product([0, 1], repeat=2):
                w = prior[0, path[0]] * np.exp(e[np.arange(3), path].sum())
                for j, drew in enumerate(redraw, 1):
                    w *= (
                        r[j - 1] * prior[j, path[j]]
                        if drew
                        else (1 - r[j - 1]) * (path[j] == path[j - 1])
                    )
                mass += w
                expected[0, path[0]] += w
                for j, drew in enumerate(redraw, 1):
                    expected[j, path[j]] += w * drew
        value, draws = _messages(e, prior, r)
        assert value == pytest.approx(np.log(mass))
        np.testing.assert_allclose(draws, expected / mass, atol=1e-12)


@pytest.mark.parametrize("accelerate", [False, True])
def test_profile_agrees_with_direct_maximization_and_ignores_flat_barcodes(accelerate):
    e = np.array(
        [
            [[[0, -1], [-3, 0]], [[0, -2], [-2, 0]], [[0, -2], [-1, 0]]],
            [[[-1, 0], [0, -1]], [[-1, 0], [0, -2]], [[-2, 0], [0, -1]]],
        ],
        float,
    )
    const = np.log([0.8, 0.2])
    pi = np.array([0.75, 0.25])
    q = np.tile(pi, (2, 1))
    strength = 1.7
    fit = profile_redraws(
        e,
        const,
        pi,
        q,
        [0],
        strength=strength,
        max_iterations=3000,
        tolerance=1e-12,
        accelerate=accelerate,
    )

    def score(param):
        qs = expit(param[:2])
        dist = np.stack((qs, 1 - qs), axis=1)
        r = expit(param[2])
        transition = (1 - r) * np.eye(2) + r * dist[1]
        comp = [
            sum(
                logsumexp(
                    row[0, :, None]
                    + np.log(dist[0])[:, None]
                    + np.log(transition)
                    + row[1]
                )
                for row in block
            )
            for block in e
        ]
        return (
            logsumexp(const + comp)
            + strength * np.sum(pi * np.log(dist / pi))
            + np.log1p(-r)
        )

    best = -min(
        minimize(lambda x: -score(x), x).fun
        for x in ([0, 0, 0], [2, -2, 2], [-1, 1, -2])
    )
    assert fit.converged and fit.score == pytest.approx(best, abs=1e-6)
    assert np.all(np.diff(fit.trace) >= -1e-9)
    flat = np.broadcast_to(np.array([0.3, -0.4])[:, None, None, None], (2, 20, 2, 2))
    joined = profile_redraws(
        np.concatenate((e, flat), axis=1),
        const - flat[:, :, 0, 0].sum(1) * 2,
        pi,
        q,
        [0],
        strength=strength,
        max_iterations=3000,
        tolerance=1e-12,
        accelerate=accelerate,
    )
    np.testing.assert_allclose(joined.frequencies, fit.frequencies, atol=1e-10)
    np.testing.assert_allclose(joined.resets, fit.resets, atol=1e-10)


def test_accelerated_profile_checks_an_ordinary_step_after_extrapolating():
    rng = np.random.default_rng(369)
    emission = rng.normal(size=(2, 20, 6, 4))
    prior = np.array([0.45, 0.3, 0.2, 0.05])
    q = np.tile(prior, (6, 1))
    r = np.full(5, 0.25)
    args = emission, np.log([0.55, 0.45]), prior
    fast = profile_redraws(
        *args, q, r, tolerance=1e-11, max_iterations=1000, accelerate=True
    )
    assert fast.converged and np.all(np.diff(fast.trace) >= -1e-8)
    np.testing.assert_allclose(fast.frequencies.sum(1), 1)
    assert np.all((fast.resets >= 0) & (fast.resets <= 1))
    checked = profile_redraws(*args, fast.frequencies, fast.resets, tolerance=1e-11)
    assert checked.converged and abs(checked.score - fast.score) < 1e-8
    limited = profile_redraws(
        *args, q, r, max_iterations=3, tolerance=1e-14, accelerate=True
    )
    assert not limited.converged and len(limited.trace) == 4


def test_frequency_refit_retains_phase_ase_and_disallows_incompatible_postprocessing():
    _, w = build([1] * 4)
    p = w.infer((0, 2, 4), [0.3])[0]
    post, profile, trace, ok = refit_frequencies(w, p, [0.3])
    assert ok and np.min(np.diff(trace)) >= -1e-7
    assert np.allclose(profile.frequencies.sum(1), 1)
    assert len(post.ase_factors) == len(p.ase_factors)
    assert post.log_evidence_lower_bound == pytest.approx(profile.log_evidence)
    domain = ConditionalPartitionDomain.from_posterior(w, post, profile.resets)
    assert domain.parameter_penalty == pytest.approx(
        profile.reset_penalty + profile.frequency_penalty
    )
    with pytest.raises(ValueError, match="fixed model state prior"):
        w.refine_dosage(post, profile.resets)


def test_state_independent_chain_preserves_component_offsets_and_prior_modes():
    e = np.broadcast_to(np.array([1.0, -1.0])[:, None, None, None], (2, 3, 4, 2))
    pi = np.array([0.1, 0.9])
    q = np.full((4, 2), 0.5)
    fit = profile_redraws(e, [0, 1], pi, q, [0, 0.3, 1], reset_prior=(2, 4))
    np.testing.assert_allclose(fit.frequencies, np.broadcast_to(pi, q.shape))
    np.testing.assert_allclose(fit.resets, 0.25)
    assert fit.score == pytest.approx(logsumexp([12, 1 - 12]))


@pytest.mark.parametrize("ase", [False, True])
def test_phase_inner_iterations_return_a_stationary_full_reference_fit(ase):
    from test_cohort_boundary import TinyHaplotype, mirrored_data

    from barcodecnv import DepthOptions
    from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
    from barcodecnv.model import Parameters

    model = TinyHaplotype(depth_family="nb")
    work = SharedReferenceCohortEvidence.from_data(
        mirrored_data(),
        model,
        Parameters(0),
        DepthOptions(reference_error_sd=0.35, outlier_probability=0),
        phase_initial=[0, -np.inf],
        allele_hosts=[0, 0, 1, 1] if ase else None,
        ase_probability=0.03 if ase else 0,
    )
    phase = work._initial_phase()
    cuts = (0, 2, 4)
    start = work._posterior(
        work._conditional(phase, work.initial_weights), phase, cuts, [0.25]
    )
    kwargs = dict(tolerance=1e-8)
    regular, base, _, base_ok = refit_frequencies(work, start, [0.25], **kwargs)
    fast, fitted, trace, ok = refit_frequencies(
        work, start, [0.25], phase_inner_iterations=8, **kwargs
    )
    assert base_ok and ok and np.all(np.diff(trace) >= -1e-7)
    # Run ordinary unrestricted coordinate updates from the accelerated fit.
    # This catches accidental early stopping with the expression factors stale.
    _, checked, _, stationary = refit_frequencies(work, fast, fitted.resets, **kwargs)
    assert stationary and checked.score == pytest.approx(fitted.score, abs=1e-7, rel=0)
    assert fitted.score == pytest.approx(base.score, abs=1e-6, rel=0)
    np.testing.assert_allclose(
        fast.barcode_probabilities, regular.barcode_probabilities, atol=1e-4
    )
    assert np.all(np.isfinite(fast.reference_factors[0].expected_log_likelihood))
    with pytest.raises(ValueError, match="nonnegative integer"):
        refit_frequencies(work, start, [0.25], phase_inner_iterations=-1)


def test_unseeded_frequency_search_finds_a_shared_event_and_charges_each_cut_once():
    from test_cohort_reference import counts_data

    from barcodecnv import DepthOptions, api
    from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
    from barcodecnv.segment_frequencies import search_frequencies
    from barcodecnv.workspaces import DepthParameters

    counts = counts_data([[80, 80, 40, 40, 80, 80]] * 4 + [[80] * 6])
    work = SharedReferenceCohortEvidence.from_data(
        counts,
        api.TotalCNModel3States(depth_family="nb"),
        DepthParameters(0.005),
        DepthOptions(outlier_probability=0, likelihood_threads=1),
    )
    post, _, _ = work.infer((0, 6), [])
    opts = api.SharedBoundaryOptions(search_threads=1, boundary_penalty=2)
    result = search_frequencies(work, post, [], opts)
    assert result.cuts == (0, 2, 4, 6)
    assert result.converged
    assert result.score == pytest.approx(
        result.profile.score - 2 * opts.boundary_penalty
    )
    assert np.all(np.diff([t["score"] for t in result.trace]) >= -1e-7)
    modes = result.posterior.barcode_probabilities.argmax(-1)
    assert modes[0, 2] != modes[0, 0] and modes[-1, 2] == modes[-1, 0]


def test_scaled_redraw_counts_match_log_messages_with_extreme_emissions():
    from barcodecnv.segment_frequencies import _expected_draws, _scaled_expected_draws

    rng = np.random.default_rng(3201)
    e = -rng.uniform(0, 1200, size=(2, 3, 4, 5))
    const = np.array([100, -25], dtype=float)
    q = rng.dirichlet(np.ones(5), size=4)
    r = np.array([0.001, 0.5, 1.0])
    maxima = e.max(-1, keepdims=True)
    actual = _scaled_expected_draws(
        np.exp(e - maxima), const + maxima.sum((1, 2, 3)), q, r
    )
    expect = _expected_draws(e, const, q, r)
    for a, b in zip(actual, expect):
        np.testing.assert_allclose(a, b, atol=1e-10)


def test_frequency_search_rechecks_each_accepted_common_geometry_as_a_distinct_start():
    from test_cohort_reference import counts_data

    from barcodecnv import DepthOptions, api
    from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
    from barcodecnv.workspaces import DepthParameters

    work = SharedReferenceCohortEvidence.from_data(
        counts_data([[80, 80, 40, 40]] * 4),
        api.TotalCNModel3States(depth_family="nb"),
        DepthParameters(0.005),
        DepthOptions(outlier_probability=0, likelihood_threads=1),
    )
    opts = api.SharedBoundaryOptions(search_threads=1, boundary_penalty=2)
    result = work.search_redraws(opts, common_counts_start=True)
    scores = result.posterior.initialization_scores
    starts = {
        s["initial_cuts"]
        for s in scores
        if s["initialization"].startswith("common_counts")
    }
    assert starts == {(0, 4), (0, 2, 4)}
    assert result.score == max(t["score"] for t in scores)
    assert result.cuts == (0, 2, 4)


def test_equivalent_settled_starts_share_search_and_record_provenance(monkeypatch):
    from dataclasses import replace

    from test_cohort_reference import counts_data

    from barcodecnv import DepthOptions, api
    from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
    from barcodecnv.segment_frequencies import _settled_start_key
    from barcodecnv.workspaces import DepthParameters

    work = SharedReferenceCohortEvidence.from_data(
        counts_data([[80, 80, 40, 40]] * 4),
        api.TotalCNModel3States(depth_family="nb"),
        DepthParameters(0.005),
        DepthOptions(outlier_probability=0, likelihood_threads=1),
    )
    options = api.SharedBoundaryOptions(search_threads=1, boundary_penalty=2)
    _, start, cuts, resets, q = next(work._frequency_starts(options, 1, False))
    monkeypatch.setattr(
        work,
        "_frequency_starts",
        lambda *args: (
            (name, start, cuts, resets, q) for name in ("first", "duplicate")
        ),
    )
    rows = []
    result = work.search_redraws(options, on_iteration=rows.append)
    a, b = result.posterior.initialization_scores
    assert b["reused_start"] == "first" and a["score"] == b["score"]
    assert [
        row["initialization"] for row in rows if row.get("reused_equivalent_start")
    ] == ["duplicate"]
    assert all(
        row["initialization"] == "first"
        for row in rows
        if "configurations_scored" in row
    )
    # Close scores and equal cuts alone do not identify equal starting laws.
    post, profile = result.posterior, result.profile
    key = _settled_start_key(post, profile, True)
    ref = post.reference_factors[0]
    terms = ref.expected_log_likelihood.copy()
    terms.flat[0] = np.nextafter(terms.flat[0], np.inf)
    changed = replace(
        post, reference_factors=(replace(ref, expected_log_likelihood=terms),)
    )
    assert _settled_start_key(changed, profile, True) != key


def test_focal_pair_move_preserves_intermediate_common_starts():
    from test_cohort_reference import counts_data

    from barcodecnv import DepthOptions, api
    from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
    from barcodecnv.workspaces import DepthParameters

    counts = [[80] * 4 + [40] * 4 + [120] * 4] * 4
    work = SharedReferenceCohortEvidence.from_data(
        counts_data(counts),
        api.TotalCNModel3States(depth_family="nb"),
        DepthParameters(0.005),
        DepthOptions(outlier_probability=0, likelihood_threads=1),
    )
    options = api.SharedBoundaryOptions(
        pair_candidates=2, focal_candidates=12, search_threads=1, boundary_penalty=2
    )
    focal = work.common_counts().search(options)
    assert [row["cuts"] for row in focal.trace] == [(0, 12), (0, 4, 8, 12)]
    common_starts = [
        cuts
        for name, _, cuts, _, _ in work._frequency_starts(options, 1, True)
        if name.startswith("common_counts")
    ]
    assert common_starts == [(0, 12), (0, 8, 12), (0, 4, 8, 12)]


@pytest.mark.parametrize("reset", [1e-18, 1e-65, 1e-128])
def test_scaled_draws_preserve_paths_recovering_after_a_tiny_reset(reset):
    from barcodecnv.segment_frequencies import _expected_draws, _scaled_expected_draws

    # Deliberately favor opposite states after each cut. Later data can make
    # an initially negligible path important even with an extremely rare redraw.
    e = np.array(
        [
            [[[0.0, -830], [-1100.0, 0.0], [0.0, -880.0], [-945.0, 0.0]]],
            [[[0.0, -940], [-970.0, 0.0], [0.0, -890.0], [-1100.0, 0.0]]],
        ]
    )
    q = np.array([[0.7, 0.3], [0.01, 0.99], [0.6, 0.4], [0.95, 0.05]])
    r = np.array([reset, 0.44, reset])
    constants = np.array([0.0, -0.5])
    maximum = e.max(-1, keepdims=True)
    result = _scaled_expected_draws(
        np.exp(e - maximum), constants + maximum.sum((1, 2, 3)), q, r
    )
    expected = _expected_draws(e, constants, q, r)
    for actual, truth in zip(result, expected):
        np.testing.assert_allclose(actual, truth, atol=2e-10, rtol=1e-12)


def test_shared_path_certificate_bounds_arbitrary_complete_path_mixtures():
    from scipy.special import logsumexp

    from barcodecnv.segment_frequencies import _shared_path_upper_bound

    rng = np.random.default_rng(360)
    for segments in (1, 2, 4):
        configs = np.array(list(product(range(3), repeat=segments)))
        for strength in (0.0, 2.0, 900.0):
            e = rng.normal(size=(2, 5, segments, 3)) * strength
            c = np.array([1.0, -3.0])
            bound = _shared_path_upper_bound(e, c)
            original = logsumexp(c + e.max(-1).sum((1, 2)))
            assert bound <= original + 1e-10
            # The relaxation must even dominate distributions which cannot be
            # represented by any fitted redraw chain, including point masses.
            ll = np.stack([e[:, :, s, configs[:, s]] for s in range(segments)], axis=2)
            paths = ll.sum(axis=2)
            for prior in (
                rng.dirichlet(np.ones(len(configs)), 2),
                np.eye(len(configs))[[0, -1]],
            ):
                with np.errstate(divide="ignore"):
                    independent = logsumexp(paths + np.log(prior)[:, None], axis=-1)
                assert bound + 1e-9 >= logsumexp(c + independent.sum(axis=1))
    # A shared path cannot maximize both contradictory, nearly certain barcodes.
    opposite = np.array([[[[0.0, -500.0]], [[-500.0, 0.0]]]])
    assert _shared_path_upper_bound(opposite, np.zeros(1)) == pytest.approx(
        -2 * np.log(2)
    )


def test_initial_draw_bound_includes_regularization_for_every_shared_path_law():
    from itertools import product

    from barcodecnv.segment_frequencies import _initial_draw_upper_bound

    rng = np.random.default_rng(208)
    for j in (1, 2, 4):
        k = 3
        paths = np.array(list(product(range(k), repeat=j)))
        e = rng.normal(0, 7, (2, 7, j, k))
        c = np.array([-0.8, 0.3])
        prior = np.array([0.05, 0.65, 0.30])
        for strength in (0.1, 3.0, 20.0):
            for target in (-np.inf, 5000):
                bound = _initial_draw_upper_bound(e, c, prior, strength, target)
                for _ in range(8):
                    weights = rng.dirichlet(np.ones(len(paths)) * 0.7, size=2)
                    scores = []
                    for a, law in enumerate(weights):
                        log_l = e[a][:, np.arange(j)[:, None], paths.T].sum(axis=1)
                        root = np.bincount(paths[:, 0], weights=law, minlength=k)
                        scores.append(
                            c[a]
                            + logsumexp(log_l + np.log(law), axis=1).sum()
                            + strength * (prior @ np.log(root / prior))
                        )
                    assert bound >= logsumexp(scores) - 1e-9


def test_uniform_pair_certificate_only_skips_bounds_that_cannot_prune():
    from barcodecnv.cohort_variational import ConditionalPhaseEvidence
    from barcodecnv.segment_frequencies import _ConditionalRedrawSearch

    rng = np.random.default_rng(1109)
    prior = np.array([0.01, 0.04, 0.15, 0.80])
    base = ConditionalPhaseEvidence(rng.normal(0, 9, (3, 7, 8, 4)), prior, np.zeros(3))
    for strength in (0.2, 12):
        adapter = _ConditionalRedrawSearch(base, strength, (), None)
        for cuts in ((0, 8), (0, 2, 8), (0, 3, 5, 8)):
            e = base.segment_emissions(cuts)
            upper = adapter.upper_bound(cuts).item()
            floor = upper - adapter.uniform_pair_cost
            maxima = e.max(axis=-1)
            uniform_log_like = logsumexp(e - maxima[..., None], axis=-1) - np.log(
                len(prior)
            )
            penalty = strength * np.sum(prior * np.log(1 / (len(prior) * prior)))
            for j in range(e.shape[2]):
                for k in range(j, e.shape[2]):
                    trial = uniform_log_like[:, :, j].sum(axis=1)
                    if k != j:
                        trial += uniform_log_like[:, :, k].sum(axis=1)
                    attainable = logsumexp(
                        base.constants + maxima.sum(axis=(1, 2)) + trial + penalty
                    )
                    assert attainable >= floor - 1e-10
            assert (
                adapter.refined_upper_bound(cuts, target=floor, unrestricted=upper)
                == upper
            )


def test_equal_scaled_components_reuse_cn_messages_without_changing_phase_weight_sums():
    from barcodecnv.segment_frequencies import (
        _identical_components,
        _scaled_expected_draws,
    )

    rng = np.random.default_rng(4412)
    first, second = rng.uniform(0.01, 1, (2, 8, 5, 4))
    distinct = first.copy()
    distinct[0, 0, 0] = np.nextafter(first[0, 0, 0], 1.0)
    e = np.array([first, second, first, distinct, second, first])
    c = np.array([91.001, 101.923, 96.315, 100.731, 83.429, 101.852])
    q = rng.dirichlet(np.ones(4), size=5)
    r = rng.uniform(0.05, 0.9, 4)
    assert _identical_components(e[:2]) is None
    representatives = _identical_components(e)
    np.testing.assert_array_equal(representatives, [0, 1, 0, 3, 1, 0])
    ordinary = _scaled_expected_draws(e, c, q, r)
    reused = _scaled_expected_draws(e, c, q, r, representatives)
    for reference, actual in zip(ordinary, reused):
        np.testing.assert_array_equal(actual, reference)
