"""Review regressions and acceptance gates for the replacement reference model.

The strict xfails are unresolved mathematical contracts of the opt-in
conditional approximation, not tolerances to relax when tuning real-data runs.
Run with --runxfail to see their numerical failures. Defaults must remain on
the baseline shared-boundary path until a coupled replacement passes them.
"""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.stats import norm
from test_reference_depth import _make_counts_bundle

from barcodecnv import DepthOptions, api
from barcodecnv.cli import _inference_settings, parser
from barcodecnv.model import nb_logpmf
from barcodecnv.reference_depth import (
    ReferenceApproximationWarning,
    ReferenceDepthCache,
    _reference_scatter,
    gene_shared_emissions,
)
from barcodecnv.region_states import assess_region_states
from barcodecnv.workspaces import DepthParameters

pytestmark = pytest.mark.filterwarnings(
    "ignore:The conditional shared-reference approximation:"
    "barcodecnv.reference_depth.ReferenceApproximationWarning"
)


def _constant_cohort(barcodes, counts=80, genes=40, zero_reference=False):
    rho = np.full(genes, 0.001)
    if zero_reference:
        rho[10:] = 0
    return _make_counts_bundle(
        np.full((barcodes, genes), counts), rho, np.full(barcodes, 80_000.0)
    )


def _working(data, model, options):
    return gene_shared_emissions(
        ReferenceDepthCache(data, options), DepthParameters(0.05), model
    )


def _shared_nb_log_likelihood(counts, means, *, alpha=0.05, tau=0.35):
    """Independent small-problem oracle: one shared mean-one lognormal effect.

    Adaptive quadrature around the integrand mode avoids fixed-node failure
    as barcode count grows. There are no outlier terms in this comparison.
    """

    def integrand(q):
        return float(
            norm.logpdf(q, loc=-(tau**2) / 2, scale=tau)
            + nb_logpmf(counts, means * np.exp(q), alpha).sum()
        )

    optimum = minimize_scalar(lambda q: -integrand(q), bounds=(-8, 8), method="bounded")
    assert optimum.success
    mode, height = optimum.x, -optimum.fun
    mass, error = quad(
        lambda q: np.exp(integrand(q) - height),
        mode - 8,
        mode + 8,
        epsabs=1e-11,
        epsrel=1e-11,
        limit=200,
    )
    assert error < 1e-8 * mass
    return height + np.log(mass)


def test_api_and_cli_defaults_do_not_enable_failed_reference_approximation():
    assert (
        not api.InferenceOptions().resolved_depth_options().uses_gene_shared_reference
    )
    args = parser().parse_args(["infer", "prepared.h5", "--out", "result"])
    _, inference = _inference_settings(vars(args), "counts")
    assert isinstance(inference, api.InferenceOptions)
    assert inference.depth_reference_error_sd == 0
    assert inference.depth_reference_outlier_probability == 0
    assert not inference.rescue_zero_reference


def test_explicit_reference_approximation_warns_about_known_failures():
    data = _constant_cohort(2).bundle.prepared()
    with pytest.warns(ReferenceApproximationWarning, match="known CN"):
        ReferenceDepthCache(data, DepthOptions.cohort_robust())


def test_regional_reconstruction_rejects_a_changed_reference_likelihood_version():
    calls = api.fit_shared_boundaries(
        _constant_cohort(2, genes=12),
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0.05),
        options=api.SharedBoundaryOptions(centromeres=(), search_threads=1),
        depth_options=DepthOptions.cohort_robust(likelihood_threads=1),
    )
    old = replace(
        calls,
        metadata={
            **calls.metadata,
            "depth_reference_model": "conditional_cohort_total_plus_contrast_v1",
        },
    )
    with pytest.raises(
        ValueError, match="different shared-reference likelihood version"
    ):
        assess_region_states(old)
    np.testing.assert_allclose(
        assess_region_states(calls).log_likelihoods,
        calls.state_evidence.log_likelihoods,
        atol=1e-10,
    )


@pytest.mark.parametrize("family", ["nb", "pln"])
def test_default_boundary_path_calls_clean_twofold_gain_and_rebuilds_evidence(family):
    prep = _make_counts_bundle(
        np.tile([[160], [80]], (1, 40)), np.full(40, 0.001), [80_000, 80_000]
    )
    model = api.TotalCNModel6States(depth_family=family)
    calls = api.fit_shared_boundaries(
        prep,
        model=model,
        parameters=DepthParameters(0.05),
        options=api.SharedBoundaryOptions(centromeres=(), search_threads=1),
    )
    assert (
        calls.metadata["depth_reference_model"] == "independent_reference_emissions_v1"
    )
    assert calls.search.iloc[-1].cuts == (0, 40)
    np.testing.assert_array_equal(
        np.asarray(model.copy_numbers)[calls.probabilities[:, 20].argmax(1)], [4, 2]
    )
    rebuilt = assess_region_states(calls)
    np.testing.assert_allclose(
        rebuilt.log_likelihoods, calls.state_evidence.log_likelihoods, atol=1e-10
    )


@pytest.mark.parametrize("shared_markers", [False, True])
def test_gene_ids_and_record_order_do_not_determine_reference_scatter(shared_markers):
    prep = _constant_cohort(6, genes=80)
    counts = prep.bundle.expression.toarray()
    counts[40:] *= 3
    prep = _make_counts_bundle(counts.T, np.full(80, 0.001), np.full(6, 80_000))
    data = prep.bundle.prepared()
    if shared_markers:
        data = replace(data, genes=replace(data.genes, marker=data.genes.marker // 2))
    order = np.column_stack([np.arange(40), np.arange(40, 80)]).ravel()
    relabel = np.argsort(order)
    perm = np.random.default_rng(123).permutation(len(data.genes.count))
    other = replace(
        data,
        genes=replace(
            data.genes,
            **{
                key: getattr(data.genes, key)[perm]
                for key in ("group", "marker", "count", "expected", "weight")
            },
            gene=relabel[data.genes.gene][perm],
        ),
    )
    options = DepthOptions(
        outlier_probability=0, reference_error_sd=0.35, likelihood_threads=1
    )
    model = api.TotalCNModel6States(depth_family="nb")
    a = _working(data, model, options)
    b = _working(other, model, options)
    np.testing.assert_allclose(
        a - a.max(-1, keepdims=True), b - b.max(-1, keepdims=True), atol=1e-10
    )


def test_reference_scatter_does_not_difference_across_chromosomes():
    data = _constant_cohort(2, genes=20).bundle.prepared()
    data = replace(
        data,
        grid=replace(data.grid, chrom=tuple(f"chr{i}" for i in range(20))),
        genes=replace(data.genes, count=np.tile([80, 800], 20)),
    )
    options = DepthOptions.cohort_robust(likelihood_threads=1)
    cache = ReferenceDepthCache(data, options)
    assert _reference_scatter(cache, 0.05, 0) == options.reference_error_sd


@pytest.mark.parametrize("barcodes", [2, 20, 60])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Open workstream 1: fixed cohort fold injects an absolute anchor into rho=0 genes",
)
def test_zero_reference_likelihood_is_invariant_to_common_cn_scaling(barcodes):
    data = _constant_cohort(barcodes, zero_reference=True).bundle.prepared()
    model = api.TotalCNModel3States(depth_family="nb")
    values = _working(data, model, DepthOptions.cohort_robust(likelihood_threads=1))
    # All CN2 versus all CN3 have identical exposure-weighted fold proportions.
    # Priors may distinguish them, but the reference-free likelihood must not.
    log_lr = (values[:, 10:, 1] - values[:, 10:, 2]).sum()
    assert log_lr == pytest.approx(0, abs=1e-8)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Open workstream 1: contrast terms replicate the shared absolute reference evidence",
)
def test_clonal_information_matches_shared_effect_oracle_across_cohort_sizes():
    options = DepthOptions(
        outlier_probability=0, reference_error_sd=0.35, likelihood_threads=1
    )
    model = api.TotalCNModel3States(depth_family="nb")
    actual, expected = [], []
    for barcodes in (2, 10, 20, 60):
        data = _constant_cohort(barcodes, counts=120).bundle.prepared()
        values = _working(data, model, options)
        actual.append(float((values[:, :, 2] - values[:, :, 1]).sum()))
        y = np.full(barcodes, 120)
        expected.append(
            40
            * (
                _shared_nb_log_likelihood(y, np.full(barcodes, 120.0))
                - _shared_nb_log_likelihood(y, np.full(barcodes, 80.0))
            )
        )
    # Even a permissive 10% approximation error is exceeded by orders of magnitude.
    np.testing.assert_allclose(actual, expected, rtol=0.1, atol=0.1)


def test_joint_shared_effect_oracle_prefers_cn4_cn2_for_clean_twofold_gain():
    model = api.TotalCNModel6States(depth_family="nb")
    scores = np.empty((6, 6))
    for i, j in product(range(6), repeat=2):
        scores[i, j] = (
            40
            * _shared_nb_log_likelihood(
                np.array([160, 80]), 80 * model.depth_folds[[i, j]]
            )
            + np.log(model.initial[[i, j]]).sum()
        )
    best = np.unravel_index(scores.argmax(), scores.shape)
    assert tuple(model.copy_numbers[i] for i in best) == (4, 2)
    c2, c4, c5 = (model.copy_numbers.index(c) for c in (2, 4, 5))
    assert scores[c4, c2] - scores[c5, c2] > 7


@pytest.mark.parametrize("family", ["nb", "pln"])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Open workstream 1: the overall cohort mean is incorrectly used as the peer mean",
)
def test_experimental_reference_calls_cn4_cn2_for_clean_twofold_gain(family):
    prep = _make_counts_bundle(
        np.tile([[160], [80]], (1, 40)), np.full(40, 0.001), [80_000, 80_000]
    )
    model = api.TotalCNModel6States(depth_family=family)
    calls = api.fit_shared_boundaries(
        prep,
        model=model,
        parameters=DepthParameters(0.05),
        options=api.SharedBoundaryOptions(centromeres=(), search_threads=1),
        depth_options=DepthOptions.cohort_robust(likelihood_threads=1),
    )
    np.testing.assert_array_equal(
        np.asarray(model.copy_numbers)[calls.probabilities[:, 20].argmax(1)], [4, 2]
    )
