"""Joint CN/phase enumeration checks and shared-cut search reference cases."""

from dataclasses import dataclass, replace
from itertools import product

import numpy as np
import pytest
from scipy.special import logsumexp, xlog1py, xlogy
from test_reference_depth import _make_counts_bundle

from barcodecnv import DepthOptions, api
from barcodecnv.cohort_boundary import ExactCohortEvidence, _best_reset
from barcodecnv.count_boundary_transitions import (
    fit_transitions,
    reset_log_prior,
    state_evidence,
)
from barcodecnv.data import AlleleCounts, Loci
from barcodecnv.model import HaplotypeCNModel, Parameters, State
from barcodecnv.shared_boundaries import SharedBoundaryOptions
from barcodecnv.workspaces import DepthParameters


def enumerate_paths(
    emission, prior, barcode_count, cuts, resets, phase=None, initial=None
):
    """Enumerate CN segments and every phase path independently of engine operators."""
    if emission.ndim == 2:
        emission = emission[..., None]
    n, c, f = emission.shape
    configs = np.array(list(product(range(len(prior)), repeat=barcode_count)))
    if phase is None:
        phase = np.zeros((n - 1, 1, 1))
    if initial is None:
        initial = np.full(f, -np.log(f))
    phase_paths = list(product(range(f), repeat=n))
    cn_paths, ps_paths, logs = [], [], []
    for cn in product(range(c), repeat=len(cuts) - 1):
        marker_cn = np.repeat(cn, np.diff(cuts))
        value = np.log(prior[configs[cn[0]]]).sum()
        for j, (a, b) in enumerate(zip(cn, cn[1:])):
            transition = (1 - resets[j]) * (configs[a] == configs[b]) + resets[
                j
            ] * prior[configs[b]]
            with np.errstate(divide="ignore"):
                value += np.log(transition).sum()
        for ph in phase_paths:
            score = value + initial[ph[0]] + emission[np.arange(n), marker_cn, ph].sum()
            score += sum(phase[i, a, b] for i, (a, b) in enumerate(zip(ph, ph[1:])))
            cn_paths.append(marker_cn)
            ps_paths.append(ph)
            logs.append(score)
    logs = np.array(logs)
    return (
        configs[np.array(cn_paths)],
        np.array(ps_paths),
        np.exp(logs - logsumexp(logs)),
        logsumexp(logs),
    )


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("reset", [0.0, 0.37, 1.0])
def test_joint_evidence_marginals_changes_and_events_match_enumeration(dual, reset):
    rng = np.random.default_rng(244)
    n, b, k, f = 3, 2, 2, 2 if dual else 1
    prior = np.array([0.75, 0.25])
    raw = rng.normal(size=(n, k**b, f))
    phase = (
        np.log([[[0.8, 0.2], [0.3, 0.7]], [[0.9, 0.1], [0.1, 0.9]]]) if dual else None
    )
    initial = np.log([0.7, 0.3]) if dual else None
    engine = ExactCohortEvidence(
        raw, prior, b, phase_transitions=phase, phase_initial=initial
    )
    cuts, resets = (0, 1, 3), np.array([reset])
    cp, pp, weights, expected = enumerate_paths(
        raw, prior, b, cuts, resets, phase, initial
    )
    assert engine.evidence(cuts, resets)[0] == pytest.approx(expected, abs=1e-11)
    posterior = engine.posterior(cuts, resets)
    assert posterior.log_evidence == pytest.approx(expected, abs=1e-11)
    for barcode, marker, state in product(range(b), range(n), range(k)):
        assert posterior.barcode_probabilities[barcode, marker, state] == pytest.approx(
            weights[cp[:, marker, barcode] == state].sum(), abs=1e-11
        )
    for marker, state in product(range(n), range(f)):
        assert posterior.phase_probabilities[marker, state] == pytest.approx(
            weights[pp[:, marker] == state].sum(), abs=1e-11
        )
    cn_change, phase_change = posterior.change_probabilities()
    for j in range(n - 1):
        assert phase_change[j] == pytest.approx(
            weights[pp[:, j] != pp[:, j + 1]].sum(), abs=1e-11
        )
        for barcode in range(b):
            assert cn_change[barcode, j] == pytest.approx(
                weights[cp[:, j, barcode] != cp[:, j + 1, barcode]].sum(), abs=1e-11
            )
    event = (cp[:, 0, 0] != 1) & np.all(cp[:, 1:, 0] == 1, axis=1)
    assert posterior.event_probability(0, 1, 3, [1]) == pytest.approx(
        weights[event].sum(), abs=1e-11
    )
    # Phase continues through both segments, never restarting at the CN cut.
    assert engine.upper_bound(cuts)[0] >= expected - 1e-10


def test_independent_limit_matches_existing_transition_fit_and_scores():
    rng = np.random.default_rng(104)
    raw = rng.normal(size=(3, 5, 2))
    raw[0, :2, 0] += 4
    raw[0, 2:, 1] += 4
    prior = np.array([0.8, 0.2])
    configs = np.array(list(product(range(2), repeat=3)))
    joint = sum(raw[b, :, configs[:, b]].T for b in range(3))
    engine = ExactCohortEvidence(joint, prior, 3)
    cuts = (0, 2, 4, 5)
    segments = np.stack([raw[:, a:z].sum(1) for a, z in zip(cuts, cuts[1:])], axis=1)
    for resets in ([0.0, 0.0], [0.2, 0.7], [1.0, 1.0]):
        assert engine.evidence(cuts, resets)[0] == pytest.approx(
            state_evidence(segments, prior, np.array(resets)).sum(), abs=1e-10
        )
    options = SharedBoundaryOptions(search_threads=1)
    a, b = engine.fit(cuts, options), fit_transitions(segments, prior, options)
    assert a.converged and b.converged
    np.testing.assert_allclose(a.resets, b.resets, atol=1e-6)
    assert a.evidence.sum() + a.log_prior == pytest.approx(
        b.evidence.sum() + b.log_prior, abs=1e-9
    )


@pytest.mark.parametrize("shapes", [(1.0, 1.0), (1.0, 2.0), (2.0, 4.0)])
def test_coupled_reset_polynomial_optimization_checks_all_modes(shapes):
    rng = np.random.default_rng(732)
    for count in (2, 4, 6):
        for _ in range(6):
            coefficients = rng.normal(scale=5, size=count + 1)
            r = _best_reset(coefficients, 0.15, *shapes)
            grid = np.linspace(0, 1, 5001)
            m = np.arange(count + 1)

            def objective(x, coefficients=coefficients, m=m, count=count):
                return (
                    logsumexp(
                        coefficients
                        + xlogy(m, np.asarray(x)[..., None])
                        + xlog1py(count - m, -np.asarray(x)[..., None]),
                        axis=-1,
                    )
                    + xlogy(shapes[0] - 1, x)
                    + xlog1py(shapes[1] - 1, -np.asarray(x))
                )

            assert objective(r) >= np.max(objective(grid)) - 1e-9


@pytest.mark.parametrize("threads", [1, 2])
def test_shared_cut_search_recovers_event_using_joint_reference_likelihood(threads):
    counts = np.full((2, 8), 800)
    counts[0, 2:5] = 1200
    data = _make_counts_bundle(
        counts, np.full(8, 0.001), [800_000, 800_000]
    ).bundle.prepared()
    work = ExactCohortEvidence.from_data(
        data,
        api.TotalCNModel3States(depth_family="nb"),
        DepthParameters(0),
        DepthOptions(reference_error_sd=0.35, outlier_probability=0),
    )
    result = work.search(SharedBoundaryOptions(centromeres=(), search_threads=threads))
    assert result.converged and result.transitions.converged
    assert result.cuts == (0, 2, 5, 8)
    assert result.posterior.map_states[0].tolist() == [1, 1, 2, 2, 2, 1, 1, 1]
    assert result.posterior.map_states[1].tolist() == [1] * 8
    cp, _, weights, _ = enumerate_paths(
        work.emission + work.offsets[:, None, None],
        work.prior,
        2,
        result.cuts,
        result.transitions.resets,
    )
    event = (cp[:, 1, 0] != 2) & np.all(cp[:, 2:5, 0] == 2, axis=1) & (cp[:, 5, 0] != 2)
    probability = result.posterior.event_probability(0, 2, 5, [2])
    assert probability == pytest.approx(weights[event].sum(), abs=1e-10)
    # Only five flanking reference genes: common absolute shifts retain some
    # uncertainty even with deep counts. Do not demand artificial certainty.
    assert probability > 0.9
    # The objective is one cohort likelihood, not a sum of barcode messages.
    assert result.transitions.evidence.shape == (1,)
    assert result.posterior.log_evidence == pytest.approx(
        result.transitions.evidence[0], abs=1e-9
    )


@dataclass(frozen=True)
class TinyHaplotype(HaplotypeCNModel):
    @property
    def states(self):
        return (
            State("diploid", 1, 1, 1, 0),
            State("gain", 2, 1, 1.5, 1),
            State("gain", 1, 2, 1.5, 1),
        )

    @property
    def initial(self):
        return np.array([0.8, 0.1, 0.1])


def mirrored_data():
    data = _make_counts_bundle(
        np.full((2, 4), 150), np.full(4, 0.001), [100_000, 100_000]
    ).bundle.prepared()
    a = np.array([160, 160, 80, 80, 80, 80, 160, 160])
    return replace(
        data,
        loci=Loci(np.arange(4), data.grid.start, np.arange(4) * 0.005),
        alleles=AlleleCounts(
            np.repeat([0, 1], 4), np.tile(np.arange(4), 2), a, 240 - a, np.ones(8)
        ),
    )


def test_one_donor_phase_process_recovers_switch_despite_mirrored_gains():
    data = mirrored_data()
    model = TinyHaplotype(depth_family="nb")
    options = DepthOptions(reference_error_sd=0.35, outlier_probability=0)
    work = ExactCohortEvidence.from_data(
        data, model, Parameters(0), options, phase_initial=[0, -np.inf]
    )
    result = work.search(SharedBoundaryOptions(centromeres=(), search_threads=1))
    assert result.cuts == (0, 4)
    assert result.posterior.map_states.tolist() == [[1] * 4, [2] * 4]
    cn_change, phase_change = result.posterior.change_probabilities()
    assert cn_change.max() < 1e-10
    _, phase_paths, weights, _ = enumerate_paths(
        work.emission + work.offsets[:, None, None],
        work.prior,
        2,
        result.cuts,
        [],
        work.phase,
        work.phase_initial,
    )
    expected = weights[phase_paths[:, 1] != phase_paths[:, 2]].sum()
    assert phase_change[1] == pytest.approx(expected, abs=1e-10)
    assert phase_change[1] > 0.8
    assert np.max(phase_change[[0, 2]]) < 0.01
    # No orientation anchor: the global label gauge stays symmetric, but the
    # shared phase switch remains identifiable. Summing signed HF would cancel.
    unanchored = ExactCohortEvidence.from_data(data, model, Parameters(0), options)
    post = unanchored.posterior((0, 4), [])
    np.testing.assert_allclose(post.phase_probabilities, 0.5, atol=1e-10)
    np.testing.assert_allclose(post.change_probabilities()[1], phase_change, atol=1e-10)
    assert post.log_evidence == pytest.approx(result.posterior.log_evidence, abs=1e-10)


@pytest.mark.parametrize("dual", [False, True])
def test_constant_region_scores_use_phase_prior_at_region_start(dual):
    rng = np.random.default_rng(7)
    prior = np.array([0.7, 0.3])
    raw = rng.normal(size=(4, 4, 2 if dual else 1))
    phase = (
        np.log(np.broadcast_to([[0.8, 0.2], [0.1, 0.9]], (3, 2, 2))) if dual else None
    )
    initial = np.log([0.9, 0.1]) if dual else None
    work = ExactCohortEvidence(
        raw, prior, 2, phase_transitions=phase, phase_initial=initial
    )
    expected = []
    for config in range(4):
        if dual:
            start = logsumexp(initial[:, None] + phase[0], axis=0)
            scores = [
                start[a] + phase[1, a, b] + raw[1, config, a] + raw[2, config, b]
                for a, b in product(range(2), repeat=2)
            ]
            expected.append(logsumexp(scores))
        else:
            expected.append(raw[1:3, config, 0].sum())
    np.testing.assert_allclose(work.local_joint_likelihood(1, 3), expected, atol=1e-11)


def test_zero_weight_barcode_preserves_joint_evidence_and_fitted_strengths():
    counts = np.array([[80, 120, 80], [80, 80, 80]])
    data = _make_counts_bundle(
        counts, np.full(3, 0.001), [80_000, 80_000]
    ).bundle.prepared()
    model = api.TotalCNModel3States(depth_family="nb")
    options = DepthOptions(outlier_probability=0, reference_error_sd=0.35)
    before = ExactCohortEvidence.from_data(data, model, DepthParameters(0), options)
    g = data.genes
    data = replace(
        data,
        group_ids=(*data.group_ids, "flat"),
        exposures=np.r_[data.exposures, 1_000_000],
        genes=replace(
            g,
            group=np.r_[g.group, [2, 2, 2]],
            marker=np.r_[g.marker, [0, 1, 2]],
            gene=np.r_[g.gene, [0, 1, 2]],
            count=np.r_[g.count, [9000, 0, 80]],
            expected=np.r_[g.expected, [1000] * 3],
            weight=np.r_[g.weight, [0] * 3],
        ),
    )
    after = ExactCohortEvidence.from_data(data, model, DepthParameters(0), options)
    cut = (0, 1, 2, 3)
    np.testing.assert_allclose(
        before.evidence(cut, 0.2), after.evidence(cut, 0.2), atol=1e-10
    )
    fit_options = SharedBoundaryOptions(search_threads=1)
    a, b = before.fit(cut, fit_options), after.fit(cut, fit_options)
    np.testing.assert_allclose(a.resets, b.resets, atol=1e-6)
    np.testing.assert_allclose(a.evidence, b.evidence, atol=1e-9)
    np.testing.assert_allclose(
        before.posterior(cut, a.resets).barcode_probabilities,
        after.posterior(cut, b.resets).barcode_probabilities[:2],
        atol=1e-7,
    )


def test_state_budget_and_invalid_axes_fail_before_expensive_factor_build(monkeypatch):
    from barcodecnv.joint_reference import JointDepthLikelihood

    data = _make_counts_bundle(
        np.ones((4, 2), int), np.full(2, 0.001), np.full(4, 1000)
    ).bundle.prepared()

    def forbidden(*args, **kwargs):
        pytest.fail(
            "exact state-budget rejection happened after evaluating gene factors"
        )

    monkeypatch.setattr(JointDepthLikelihood, "gene_log_likelihood", forbidden)
    with pytest.raises(ValueError, match="exceeding budget"):
        ExactCohortEvidence.from_data(
            data, api.TotalCNModel6States(), DepthParameters(0.1), DepthOptions()
        )
    work = ExactCohortEvidence(np.zeros((3, 4)), [0.8, 0.2], 2)
    for cut in ([1, 3], [0, 3, 3], [0, 1.5, 3], [0, 2]):
        with pytest.raises(ValueError, match="cuts must partition"):
            work.evidence(cut, 0.1)
    for reset in (-0.1, 1.1, np.nan):
        with pytest.raises(ValueError, match="reset strengths"):
            work.evidence((0, 1, 3), reset)


def test_impossible_state_in_one_segment_does_not_poison_later_segments():
    raw = np.array([[-np.inf, 0], [0, 0], [0, 2.0]])
    work = ExactCohortEvidence(raw, [0.8, 0.2], 1)
    np.testing.assert_allclose(work.local_joint_likelihood(1, 3), [0, 2])
    _, _, _, expected = enumerate_paths(raw, work.prior, 1, (0, 1, 3), [1.0])
    assert work.evidence((0, 1, 3), 1)[0] == pytest.approx(expected, abs=1e-11)
    assert work.posterior((0, 1, 3), [1.0]).log_evidence == pytest.approx(
        expected, abs=1e-11
    )


@pytest.mark.parametrize("dual", [False, True])
def test_coupled_transition_profiles_match_direct_coordinate_objectives(dual):
    rng = np.random.default_rng(825)
    raw = rng.normal(scale=3, size=(3, 9, 2 if dual else 1))
    phase = (
        np.log(np.broadcast_to([[0.9, 0.1], [0.2, 0.8]], (2, 2, 2))) if dual else None
    )
    engine = ExactCohortEvidence(raw, [0.15, 0.7, 0.15], 2, phase_transitions=phase)
    options = SharedBoundaryOptions(reset_prior=(2.0, 3.0), search_threads=1)
    cuts = (0, 1, 2, 3)
    fitted = engine.fit(cuts, options)
    assert fitted.converged
    optimum = fitted.evidence[0] + fitted.log_prior
    for j in range(2):
        for r in np.linspace(0, 1, 101):
            resets = fitted.resets.copy()
            resets[j] = r
            score = engine.evidence(cuts, resets)[0] + reset_log_prior(
                resets, *options.reset_prior
            )
            assert score <= optimum + 1e-7
    assert engine.upper_bound(cuts)[0] >= optimum - 1e-10
