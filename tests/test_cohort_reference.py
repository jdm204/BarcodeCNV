"""Continuous shared reference: model invariants, ELBO and coupled inference."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import digamma, gammaln, logsumexp
from scipy.stats import norm
from test_cohort_boundary import TinyHaplotype, mirrored_data
from test_joint_reference import factor
from test_reference_depth import _make_counts_bundle

from barcodecnv import DepthOptions, api
from barcodecnv.cohort_boundary import ExactCohortEvidence
from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
from barcodecnv.joint_reference import JointDepthLikelihood, _log_quadrature
from barcodecnv.model import Parameters
from barcodecnv.reference_variational import SharedReferenceFactors
from barcodecnv.shared_boundaries import SharedBoundaryOptions
from barcodecnv.workspaces import DepthParameters


def test_public_boundary_fit_on_wholly_reference_free_counts():
    prepared = _make_counts_bundle(
        np.array([[2, 0, 30], [2, 0, 0], [2, 0, 0]]), np.zeros(3), [100] * 3
    )
    kwargs = dict(
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0),
        options=SharedBoundaryOptions(search_threads=1, focal_candidates=2),
    )
    depth = DepthOptions(outlier_probability=0, rescue_zero_reference=True)
    [(work, fit)] = api.iter_cohort_boundary_fits(
        prepared, depth_options=depth, **kwargs
    )
    np.testing.assert_array_equal(work.marker_indices, [0, 2])
    assert fit.converged
    groups = api.group_cohort_fits(prepared, [(work, fit)])
    assert groups.converged
    assert groups.memberships.barcode.tolist() == list(prepared.bundle.barcodes)
    assert len(groups.history) and groups.score == groups.history[-1]["score"]
    [(w, post, resets)] = groups.domains
    np.testing.assert_array_equal(w._membership, post.barcode_to_clone)
    assert post.cuts == fit.cuts and len(resets) == len(fit.cuts) - 2
    with pytest.raises(ValueError, match="overlap"):
        api.group_cohort_fits(prepared, [(work, fit)] * 2)
    with pytest.raises(ValueError, match="converged boundary"):
        api.group_cohort_fits(prepared, [(work, replace(fit, converged=False))])
    other = _make_counts_bundle(
        np.array([[3, 0, 30], [2, 0, 0], [2, 0, 0]]), np.zeros(3), [100] * 3
    )
    with pytest.raises(ValueError, match="observations differ"):
        api.group_cohort_fits(other, [(work, fit)])
    empty = api.infer_cohort(
        prepared, depth_options=replace(depth, rescue_zero_reference=False), **kwargs
    )
    assert empty.domains == () and empty.history == () and empty.score is None
    assert empty.memberships.group.tolist() == [0, 0, 0]


def test_public_dual_fit_uses_observed_snps_when_gene_rescue_is_off():
    import pandas as pd
    from test_shared_boundaries import dual_prepared

    cn = np.ones((2, 3), int)
    h1 = np.array([[8, 0, 3], [2, 0, 2]])
    prepared = dual_prepared(cn, h1, h1[:, ::-1], reference=np.zeros(3))
    grid = prepared.bundle.grid
    annotation = pd.DataFrame(
        [("host", grid.chrom[0], grid.start[0], grid.end[-1])],
        columns=["gene", "chromosome", "start", "end"],
    )
    result = api.infer_cohort(
        prepared,
        parameters=Parameters(0),
        model=api.HaplotypeCNModel1(depth_family="nb"),
        options=SharedBoundaryOptions(search_threads=1, focal_candidates=2),
        depth_options=DepthOptions(0),
        ase_probability=0.03,
        ase_annotation=annotation,
    )
    [(work, post, resets)] = result.domains
    np.testing.assert_array_equal(work.marker_indices, [0, 2])
    assert len(work.ase.units) == 2 and result.converged
    assert post.ase_factors and len(resets) == len(post.cuts) - 2


def test_continuous_quadrature_resolves_narrow_separated_modes_and_moments():
    def density(t):
        return np.logaddexp(
            np.log(0.3) + norm.logpdf(t, -2, 0.001),
            np.log(0.7) + norm.logpdf(t, 2, 0.003),
        )

    nodes, weights, log_z, moments = _log_quadrature(
        density, [-2, 2], lambda t: np.stack([t, t**2], axis=1)
    )
    assert log_z == pytest.approx(0, abs=1e-9)
    assert weights.sum() == pytest.approx(1)
    assert weights[nodes < 0].sum() == pytest.approx(0.3, abs=1e-9)
    np.testing.assert_allclose(moments, [0.8, 4 + 0.3e-6 + 0.7 * 9e-6], atol=1e-9)


@pytest.mark.parametrize("family", ["nb", "pln"])
def test_dosage_tail_relative_likelihood_is_normalized_and_scale_invariant(family):
    likelihoods = []
    for a in range(4):
        base = factor(
            [a, 3 - a],
            reference=False,
            family=family,
            options=DepthOptions(
                outlier_probability=0.05,
                rescue_zero_reference=True,
                likelihood_threads=1,
            ),
        )
        work = JointDepthLikelihood(
            base.data, base.model, base.options, outlier_center="dosage"
        )
        p = DepthParameters(0.1)
        value = work.gene_log_likelihood(0, [0.5, 1.5], p)
        likelihoods.append(value)
        assert work.gene_log_likelihood(0, [2, 6], p) == pytest.approx(value, abs=1e-9)
    assert logsumexp(likelihoods) == pytest.approx(0, abs=2e-8)


@pytest.mark.parametrize("family", ["nb", "pln"])
@pytest.mark.parametrize(
    "reference,tau,eps_gene",
    [(True, 0.35, 0.05), (True, 0, 0), (True, 0, 0.05), (False, 0, 0)],
)
def test_deterministic_cn_reference_update_matches_joint_integral(
    family, reference, tau, eps_gene
):
    base = factor(
        [40, 80],
        reference=reference,
        family=family,
        options=DepthOptions(
            outlier_probability=0.05,
            reference_error_sd=tau,
            reference_outlier_probability=eps_gene,
            rescue_zero_reference=True,
            likelihood_threads=1,
        ),
    )
    work = JointDepthLikelihood(
        base.data, base.model, base.options, outlier_center="dosage"
    )
    parameters = DepthParameters(0.1)
    updater = SharedReferenceFactors(
        base.data, base.model, parameters, base.options, [0]
    )
    states = [1, 2]
    probabilities = np.eye(len(work.model.states))[states]
    expected, result = updater.gene_update(0, probabilities)
    truth = work.gene_log_likelihood(0, work.model.depth_folds[states], parameters)
    assert result.log_normalizer == pytest.approx(truth, abs=2e-8)
    assert result.constant + (probabilities * expected).sum() == pytest.approx(
        truth, abs=2e-8
    )
    assert result.weights.sum() == pytest.approx(1)


def test_uncertain_cn_relative_poisson_update_matches_analytic_gamma_distribution():
    base = factor([5, 12], reference=False, exposures=[10_000, 20_000])
    updater = SharedReferenceFactors(
        base.data, base.model, DepthParameters(0), base.options, [0]
    )
    probabilities = np.array([[0, 0.2, 0.5, 0.3, 0, 0], [0, 0.1, 0.8, 0.1, 0, 0]])
    expected, result = updater.gene_update(0, probabilities)
    y = base.counts[:, 0]
    rate = np.array([1 / 3, 2 / 3])[:, None] * base.model.depth_folds
    a = (rate * probabilities).sum()
    total = y.sum()
    mean_t, mean_exp_t = digamma(total) - np.log(a), total / a
    truth = (
        y[:, None] * (mean_t + np.log(rate))
        - mean_exp_t * rate
        - gammaln(y[:, None] + 1)
    )
    log_z = (
        (y[:, None] * np.log(rate) * probabilities).sum()
        - gammaln(y + 1).sum()
        + gammaln(total + 1)
        - total * np.log(a)
    )
    np.testing.assert_allclose(expected, truth, atol=1e-8)
    assert result.log_normalizer == pytest.approx(log_z, abs=1e-8)
    assert result.constant + (probabilities * expected).sum() == pytest.approx(
        log_z, abs=1e-8
    )
    assert result.weights @ result.nodes == pytest.approx(mean_t, abs=1e-8)
    assert result.weights @ np.exp(result.nodes) == pytest.approx(mean_exp_t, abs=1e-8)


def counts_data(counts, reference=True):
    counts = np.asarray(counts)
    return _make_counts_bundle(
        counts,
        np.full(counts.shape[1], 0.001 if reference else 0),
        np.full(counts.shape[0], 80_000),
    ).bundle.prepared()


def test_fixed_reference_limit_matches_exact_cn_chain_and_workspace_is_reusable():
    data = counts_data([[60, 80, 120], [80, 80, 100]])
    model, parameters = (
        api.TotalCNModel3States(depth_family="nb"),
        DepthParameters(0.05),
    )
    options = DepthOptions(outlier_probability=0, likelihood_threads=1)
    work = SharedReferenceCohortEvidence.from_data(data, model, parameters, options)
    result, trace, converged = work.infer((0, 1, 3), [0.2])
    truth = ExactCohortEvidence.from_data(data, model, parameters, options).posterior(
        (0, 1, 3), [0.2]
    )
    assert converged and not work._reference
    np.testing.assert_allclose(
        result.barcode_probabilities, truth.barcode_probabilities, atol=1e-10
    )
    assert result.log_evidence_lower_bound == pytest.approx(
        truth.log_evidence, abs=1e-9
    )
    assert np.min(np.diff(trace)) >= -1e-9
    again, _, _ = work.infer((0, 1, 3), [0.2])
    np.testing.assert_array_equal(
        result.barcode_probabilities, again.barcode_probabilities
    )
    subset = SharedReferenceCohortEvidence.from_data(
        data, model, parameters, options, marker_indices=[1, 2]
    )
    assert subset.reference.depth.shape == (2, 2)
    sub, _, _ = subset.infer((0, 2), [])
    sub_truth = ExactCohortEvidence.from_data(
        data, model, parameters, options, marker_indices=[1, 2]
    ).posterior((0, 2), [])
    np.testing.assert_allclose(
        sub.barcode_probabilities, sub_truth.barcode_probabilities, atol=1e-10
    )


@pytest.mark.parametrize("reference", [False, True])
def test_coupled_cn_elbo_is_below_joint_enumeration(reference):
    data = counts_data([[60, 110, 75], [90, 80, 85]], reference=reference)
    model, parameters = api.TotalCNModel3States(depth_family="nb"), DepthParameters(0.1)
    options = DepthOptions.cohort_robust(likelihood_threads=1)
    result, trace, converged = SharedReferenceCohortEvidence.from_data(
        data, model, parameters, options
    ).infer((0, 1, 3), [0.3])
    truth = ExactCohortEvidence.from_data(
        data, model, parameters, options, outlier_center="dosage"
    ).posterior((0, 1, 3), [0.3])
    assert converged
    assert np.min(np.diff(trace)) >= -1e-7
    assert result.log_evidence_lower_bound <= truth.log_evidence + 1e-7
    assert result.reference_factors[0].genes
    np.testing.assert_allclose(result.barcode_probabilities.sum(-1), 1)


@pytest.mark.parametrize("depth,expected", [(80, (0, 8)), (800, (0, 2, 5, 8))])
@pytest.mark.parametrize("reference", [False, True])
def test_shared_reference_search_recovers_supported_event_endpoints(
    depth, expected, reference
):
    counts = np.full((2, 8), depth)
    counts[0, 2:5] = 3 * depth // 2
    data = _make_counts_bundle(
        counts, np.full(8, 0.001 if reference else 0), [1000 * depth] * 2
    ).bundle.prepared()
    model, parameters = api.TotalCNModel3States(depth_family="nb"), DepthParameters(0)
    options = DepthOptions(
        reference_error_sd=0.35,
        outlier_probability=0,
        likelihood_threads=1,
        rescue_zero_reference=True,
    )
    work = SharedReferenceCohortEvidence.from_data(data, model, parameters, options)
    result = work.search(
        SharedBoundaryOptions(search_threads=1, centromeres=()), max_iterations=15
    )
    assert result.converged
    assert result.cuts == expected
    assert not work._reference
    assert result.score == max(
        s["score"] for s in result.posterior.initialization_scores
    )
    assert all(
        b["score"] >= a["score"] - 1e-7 for a, b in zip(result.trace, result.trace[1:])
    )


def test_clean_twofold_contrast_recovers_cn4_and_cn2_with_shared_reference():
    data = counts_data(np.tile([[160], [80]], (1, 40)))
    model = api.TotalCNModel6States(depth_family="nb")
    work = SharedReferenceCohortEvidence.from_data(
        data,
        model,
        DepthParameters(0.05),
        DepthOptions.cohort_robust(likelihood_threads=1),
    )
    result, trace, converged = work.infer((0, 40), [], max_iterations=100)
    assert converged
    best = result.barcode_probabilities[:, 0].argmax(1)
    assert tuple(model.copy_numbers[k] for k in best) == (4, 2)
    assert np.min(np.diff(trace)) >= -1e-7


def test_dual_shared_reference_and_phase_refinement_preserve_the_elbo():
    data = mirrored_data()
    model, parameters = TinyHaplotype(depth_family="nb"), Parameters(0.05)
    options = DepthOptions(
        reference_error_sd=0.35, outlier_probability=0, likelihood_threads=1
    )
    work = SharedReferenceCohortEvidence.from_data(data, model, parameters, options)
    result, trace, converged = work.infer(
        (0, 2, len(data.grid)), [0.3], max_phase_components=8
    )
    truth = ExactCohortEvidence.from_data(data, model, parameters, options).posterior(
        (0, 2, len(data.grid)), [0.3]
    )
    assert converged and not work._reference
    assert len(result.reference_factors) == len(result.component_weights)
    assert np.min(np.diff(trace)) >= -1e-7
    assert result.log_evidence_lower_bound <= truth.log_evidence + 1e-7


def test_relative_single_observed_barcode_has_no_reference_or_cn_information():
    data = counts_data([[40, 100], [80, 50]], reference=False)
    data = replace(
        data, genes=replace(data.genes, weight=(data.genes.group == 0).astype(float))
    )
    model = api.TotalCNModel3States(depth_family="nb")
    work = SharedReferenceCohortEvidence.from_data(
        data,
        model,
        DepthParameters(0.05),
        DepthOptions.cohort_robust(likelihood_threads=1),
    )
    result, _, converged = work.infer((0, 2), [])
    assert converged
    assert result.log_evidence_lower_bound == pytest.approx(0, abs=1e-10)
    np.testing.assert_allclose(
        result.barcode_probabilities, np.broadcast_to(model.initial, (2, 2, 3))
    )


def test_dosage_sectors_preserve_mass_at_fixed_reference_and_anchors():
    data = counts_data([[75, 90, 130], [80, 80, 100]])
    model = api.TotalCNModel3States(depth_family="nb")
    work = SharedReferenceCohortEvidence.from_data(
        data, model, DepthParameters(0.08), DepthOptions(outlier_probability=0)
    )
    base, _, _ = work.infer((0, 1, 3), [0.24])
    post, diagnostics = work.refine_dosage(base, [0.24], anchor=(0, 1))
    assert all(d["converged"] for d in diagnostics)
    assert post.log_evidence_lower_bound == pytest.approx(
        base.log_evidence_lower_bound, abs=1e-9
    )
    np.testing.assert_allclose(
        post.barcode_probabilities, base.barcode_probabilities, atol=1e-10
    )
    assert post.event_probability(0, 1, 2, [2]) == pytest.approx(
        base.event_probability(0, 1, 2, [2]), abs=1e-10
    )
    for (_, segment, fold), chains in zip(post.dosage_sectors, post.cn_chains):
        assert chains[0].probabilities[
            segment, model.depth_folds == fold
        ].sum() == pytest.approx(1)


def test_reference_pln_interpolation_matches_independent_adaptive_values():
    from barcodecnv.depth import poilog_logpmf
    from barcodecnv.reference_pln import reference_pln

    rng = np.random.default_rng(1773)
    y = np.array([0, 1, 9, 32, 300])[:, None]
    t = rng.uniform(-15, 12, (5, 90))
    for sd in (0.17, 1.2, 3.0):
        exact = poilog_logpmf(y, np.exp(t), sd, threads=1)
        np.testing.assert_allclose(
            reference_pln(y, t, sd, 1), exact, rtol=1e-13, atol=2e-10
        )


def test_projected_gene_curve_preserves_dosage_weights_and_exact_fallback():
    from barcodecnv.reference_curve import GeneScaleCurve

    def terms(t):
        t = np.asarray(t)
        # The narrow oscillations deliberately fail the independent grid check.
        slow = -np.logaddexp(0, 2 * t)
        fast = np.where(t > 0, np.sin(1000 * t), 0)
        values = np.stack((slow, slow, slow + fast), axis=-1)
        return np.stack((values, 1.5 * values), axis=-2)

    weights = np.array([[0.3, 0.2, 0.5], [0.1, 0.7, 0.2]])
    curve = GeneScaleCurve(terms, [0], [1, 1, 2], 2)
    assert (curve.tile_rows == -1).any() and (curve.tile_rows >= 0).any()
    average, moments = curve.functions(weights)
    t = np.array([-30, -4, -0.78, 0.42, 5.67, 18.2])
    np.testing.assert_allclose(moments(t), terms(t), atol=1e-10)
    truth = (terms(t) * weights).sum((1, 2))
    np.testing.assert_allclose(average(t), truth, atol=1e-10)
    assert average(t[3]) == pytest.approx(truth[3], abs=1e-10)


def test_reference_pln_reuses_accurate_count_rate_tiles_and_handles_sparse_keys():
    from barcodecnv.depth import poilog_logpmf
    from barcodecnv.reference_pln import _coefficients, reference_pln

    # These wide-outlier rate intervals triggered raw numerical integration at
    # nearly every query on the Watermelon chr9 benchmark.
    counts = np.array([0, 0, 1, 2, 137, 1])[:, None]
    starts = np.array([-14, 5, -4, -32, -1, -75])[:, None]
    t = starts + np.linspace(0.01, 0.99, 81)
    truth = poilog_logpmf(
        counts, np.exp(t), 3.0, threads=1, backend="scipy", relative_tolerance=1e-12
    )
    cold = reference_pln(counts, t, 3.0, 1)
    np.testing.assert_allclose(cold, truth, rtol=1e-13, atol=2e-10)
    np.testing.assert_array_equal(reference_pln(counts, t, 3.0, 1), cold)
    for count, start in zip(counts[:4, 0], starts[:4, 0]):
        assert np.isfinite(_coefficients(count, start, 3.0)).all()


def test_only_identical_cn_laws_share_a_reference_update(monkeypatch):
    from types import SimpleNamespace

    data = mirrored_data()
    model = TinyHaplotype(depth_family="nb")
    work = SharedReferenceCohortEvidence.from_data(
        data, model, Parameters(0.05), DepthOptions(reference_error_sd=0.35)
    )
    assert len(work.anchors) == 2
    cuts = (0, len(data.grid))
    p = np.broadcast_to(
        model.initial, (len(data.group_ids), 1, len(model.states))
    ).copy()

    def chains(p):
        return tuple(SimpleNamespace(probabilities=x) for x in p)

    original = work.reference.update
    calls = []

    def update(p, cuts):
        calls.append(p.copy())
        return original(p, cuts)

    monkeypatch.setattr(work.reference, "update", update)
    work._update_phase((chains(p), chains(p.copy())), cuts)
    a, b = work.anchors
    assert len(calls) == 1 and work._reference[a] is work._reference[b]
    shifted = p.copy()
    shifted[0, 0, 0] += 1e-11
    shifted[0, 0, 1] -= 1e-11
    work._update_phase((chains(p), chains(shifted)), cuts)
    assert len(calls) == 3 and work._reference[a] is not work._reference[b]
    np.testing.assert_array_equal(calls[-1], shifted)
