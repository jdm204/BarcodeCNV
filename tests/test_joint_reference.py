"""Numerical contracts for genuinely coupled reference/relative count factors."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import multinomial, norm
from test_reference_depth import _make_counts_bundle

from barcodecnv import DepthOptions, api
from barcodecnv.joint_reference import JointDepthLikelihood, _log_integral
from barcodecnv.model import depth_emissions, nb_logpmf
from barcodecnv.workspaces import DepthParameters


def factor(counts, *, reference=True, family="nb", exposures=None, options=None):
    counts = np.asarray(counts, int)
    if counts.ndim == 1:
        counts = counts[:, None]
    b, g = counts.shape
    if exposures is None:
        exposures = np.full(b, 80_000.0)
    data = _make_counts_bundle(
        counts, np.full(g, 0.001 if reference else 0.0), exposures
    ).bundle.prepared()
    model = api.TotalCNModel6States(depth_family=family)
    if options is None:
        options = DepthOptions(
            outlier_probability=0,
            reference_error_sd=0.35,
            rescue_zero_reference=True,
            likelihood_threads=1,
        )
    return JointDepthLikelihood(data, model, options)


def independent_oracle(y, means, alpha=0.05, tau=0.35):
    """Direct q-space quadrature, independently of production total-scale code."""

    def log_density(q):
        return (
            norm.logpdf(q, -(tau**2) / 2, tau)
            + nb_logpmf(y, means * np.exp(q), alpha).sum()
        )

    opt = minimize_scalar(lambda q: -log_density(q), bounds=(-8, 8), method="bounded")
    mass, error = quad(
        lambda q: np.exp(log_density(q) + opt.fun),
        opt.x - 8,
        opt.x + 8,
        epsabs=0,
        epsrel=1e-10,
        limit=200,
    )
    assert opt.success and error < 1e-8 * mass
    return -opt.fun + np.log(mass)


def test_adaptive_integral_retains_separated_narrow_mixture_modes():
    # A fixed quadrature grid can miss either high-depth peak entirely.
    def density(x):
        return np.logaddexp(
            np.log(0.3) + norm.logpdf(x, -2, 0.001),
            np.log(0.7) + norm.logpdf(x, 2, 0.003),
        )

    result = _log_integral(density, [-2, 2])
    assert result.log_value == pytest.approx(0, abs=1e-8)
    assert result.relative_error < 1e-8


@pytest.mark.parametrize("barcodes", [2, 10, 20, 60])
def test_reference_information_matches_adaptive_shared_effect_oracle(barcodes):
    work = factor(np.full(barcodes, 120))
    parameters = DepthParameters(0.05)
    actual, expected = [], []
    for fold in (1, 1.5):
        actual.append(work.gene_log_likelihood(0, np.full(barcodes, fold), parameters))
        expected.append(
            independent_oracle(np.full(barcodes, 120), np.full(barcodes, 80 * fold))
        )
    np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=0)
    assert actual[1] - actual[0] < 0.9  # Saturates near 0.875 nats per gene.


def test_clonal_information_remains_bounded_with_both_outlier_components():
    values = []
    for barcodes in (2, 10, 60):
        work = factor(
            np.full(barcodes, 120),
            options=DepthOptions.cohort_robust(likelihood_threads=1),
        )
        p = DepthParameters(0.05)
        values.append(
            work.gene_log_likelihood(0, np.full(barcodes, 1.5), p)
            - work.gene_log_likelihood(0, np.ones(barcodes), p)
        )
    assert 0 < values[0] < values[1] < values[2] < 0.9
    assert values[2] - values[1] < 0.05


@pytest.mark.parametrize("family", ["nb", "pln"])
@pytest.mark.parametrize("contamination", [False, True])
def test_zero_reference_factors_have_no_common_scale_anchor(family, contamination):
    options = DepthOptions(
        outlier_probability=0.05 if contamination else 0,
        rescue_zero_reference=True,
        likelihood_threads=1,
    )
    work = factor(
        [30, 100, 9],
        reference=False,
        exposures=[20_000, 90_000, 5_000],
        family=family,
        options=options,
    )
    folds = np.array([1.5, 1, 0.5])
    original = work.gene_log_likelihood(0, folds, DepthParameters(0.1, mu=0.7))
    for scale in (0.25, 1.5, 7):
        changed = work.gene_log_likelihood(
            0, folds * scale, DepthParameters(0.1, mu=-0.9)
        )
        assert changed == pytest.approx(original, abs=1e-9)


@pytest.mark.parametrize("family", ["nb", "pln"])
@pytest.mark.parametrize("contamination", [False, True])
def test_reference_free_allocation_distribution_is_normalized(family, contamination):
    options = DepthOptions(
        outlier_probability=0.05 if contamination else 0,
        rescue_zero_reference=True,
        likelihood_threads=1,
    )
    likelihoods = []
    for a in range(5):
        work = factor(
            [a, 4 - a],
            reference=False,
            exposures=[50_000, 80_000],
            family=family,
            options=options,
        )
        likelihoods.append(
            work.gene_log_likelihood(0, [0.5, 1.5], DepthParameters(0.2))
        )
    assert logsumexp(likelihoods) == pytest.approx(0, abs=2e-8)


def test_relative_poisson_limit_matches_multinomial_exactly():
    work = factor([2, 4, 1], reference=False, exposures=[10_000, 20_000, 5_000])
    folds = np.array([1.5, 1, 0.5])
    rates = work.data.exposures * folds
    expected = multinomial.logpmf([2, 4, 1], 7, rates / rates.sum())
    got = work.gene_integral(0, folds, DepthParameters(0))
    assert got.log_value == pytest.approx(expected, abs=1e-12)
    assert got.evaluations == 0


@pytest.mark.parametrize("family", ["nb", "pln"])
def test_zero_reference_equal_counts_remain_clonally_neutral_in_large_cohort(family):
    work = factor(np.full(60, 80), reference=False, family=family)
    parameters = DepthParameters(0.05)
    a = work.gene_log_likelihood(0, np.ones(60), parameters)
    b = work.gene_log_likelihood(0, np.full(60, 1.5), parameters)
    assert a == pytest.approx(b, abs=1e-8)


@pytest.mark.parametrize("family", ["nb", "pln"])
def test_clean_twofold_gain_joint_state_enumeration(family):
    work = factor(
        [160, 80],
        family=family,
        options=DepthOptions.cohort_robust(likelihood_threads=1),
    )
    model, parameters = work.model, DepthParameters(0.05)
    scores = np.empty((6, 6))
    for a, b in product(range(6), repeat=2):
        # Forty identical genes, with the state prior counted once per barcode.
        scores[a, b] = (
            40 * work.gene_log_likelihood(0, model.depth_folds[[a, b]], parameters)
            + np.log(model.initial[[a, b]]).sum()
        )
    best = np.unravel_index(scores.argmax(), scores.shape)
    assert tuple(model.copy_numbers[i] for i in best) == (4, 2)


def test_coupled_likelihood_cannot_be_represented_by_independent_barcode_emissions():
    work = factor([160, 80])
    p = DepthParameters(0.05)
    interaction = (
        work.gene_log_likelihood(0, [1.5, 1.5], p)
        - work.gene_log_likelihood(0, [1.5, 1], p)
        - work.gene_log_likelihood(0, [1, 1.5], p)
        + work.gene_log_likelihood(0, [1, 1], p)
    )
    assert abs(interaction) > 0.5


@pytest.mark.parametrize("family", ["nb", "pln"])
def test_zero_reference_error_reduces_to_independent_inlier_likelihood(family):
    options = DepthOptions(outlier_probability=0, likelihood_threads=1)
    work = factor([[20, 150], [70, 80]], family=family, options=options)
    states = np.array([[2, 4], [2, 2]])
    p = DepthParameters(0.08, mu=-0.1)
    independent = depth_emissions(work.data, p, work.model, outlier_probability=0)
    expected = np.take_along_axis(independent, states[..., None], axis=-1).sum()
    assert work.score(states, p) == pytest.approx(expected, abs=1e-10)


def test_gene_id_relabeling_barcode_permutation_and_flat_barcode_invariance():
    work = factor(
        [[80, 120, 60], [160, 80, 9], [60, 10, 100]], exposures=[80_000, 50_000, 70_000]
    )
    p = DepthParameters(0.05)
    states = np.array([[2, 3, 2], [4, 2, 1], [2, 1, 3]])
    score = work.score(states, p)
    relabel = np.array([2, 0, 1])
    data = replace(
        work.data, genes=replace(work.data.genes, gene=relabel[work.data.genes.gene])
    )
    changed = JointDepthLikelihood(data, work.model, work.options)
    assert changed.score(states, p) == pytest.approx(score, abs=1e-10)
    permutation = np.array([2, 0, 1])
    data = replace(
        work.data,
        exposures=work.data.exposures[permutation],
        genes=replace(
            work.data.genes, group=np.argsort(permutation)[work.data.genes.group]
        ),
    )
    changed = JointDepthLikelihood(data, work.model, work.options)
    assert changed.score(states[permutation], p) == pytest.approx(score, abs=1e-8)
    # Adding a genuinely missing (zero-weight) barcode cannot change the score.
    g = work.data.genes
    data = replace(
        work.data,
        group_ids=(*work.data.group_ids, "flat"),
        exposures=np.r_[work.data.exposures, 90_000],
        genes=replace(
            g,
            group=np.r_[g.group, [3, 3, 3]],
            marker=np.r_[g.marker, [0, 1, 2]],
            gene=np.r_[g.gene, [0, 1, 2]],
            count=np.r_[g.count, [0, 0, 0]],
            expected=np.r_[g.expected, [90, 90, 90]],
            weight=np.r_[g.weight, [0, 0, 0]],
        ),
    )
    changed = JointDepthLikelihood(data, work.model, work.options)
    assert changed.score(np.vstack([states, [2, 2, 2]]), p) == pytest.approx(
        score, abs=1e-10
    )


def test_reference_scale_offset_invariance_including_contamination():
    work = factor(
        [120, 70, 300], options=DepthOptions.cohort_robust(likelihood_threads=1)
    )
    scale = 2.75
    other = JointDepthLikelihood(
        replace(
            work.data,
            genes=replace(work.data.genes, expected=work.data.genes.expected * scale),
        ),
        work.model,
        work.options,
    )
    original = work.gene_log_likelihood(0, [1.5, 1, 2], DepthParameters(0.05, 0.1))
    changed = other.gene_log_likelihood(
        0, [1.5, 1, 2], DepthParameters(0.05, 0.1 - np.log(scale))
    )
    assert original == pytest.approx(changed, abs=1e-9)


def test_relative_only_reference_comparison_matches_reference_free_factor():
    ref, no_ref = factor([20, 40, 80]), factor([20, 40, 80], reference=False)
    p = DepthParameters(0.05)
    assert ref.gene_log_likelihood(
        0, [1, 2, 4], p, relative_only=True
    ) == pytest.approx(no_ref.gene_log_likelihood(0, [1, 2, 4], p), abs=1e-10)


def test_reference_free_no_information_cases_and_invalid_inputs():
    for counts in ([80], [0, 0, 0]):
        work = factor(counts, reference=False)
        assert (
            work.gene_log_likelihood(0, np.ones(len(counts)), DepthParameters(0.1)) == 0
        )
    work = factor([10, 20], reference=False)
    missing = replace(work.data, exposures=None)
    with pytest.raises(ValueError, match="requires barcode exposures"):
        JointDepthLikelihood(missing, work.model, work.options).gene_log_likelihood(
            0, [1, 1], DepthParameters(0.1)
        )
    with pytest.raises(ValueError, match="binary observation weights"):
        JointDepthLikelihood(
            replace(work.data, genes=replace(work.data.genes, weight=[1, 0.5])),
            work.model,
            work.options,
        )
    for folds in ([1], [1, 0], [1, np.nan]):
        with pytest.raises(ValueError, match="joint gene folds"):
            work.gene_log_likelihood(0, folds, DepthParameters(0.1))
    for states in (np.array([[2], [2.5]]), np.array([[2], [6]]), np.array([2, 2])):
        with pytest.raises(ValueError, match="joint states"):
            work.score(states, DepthParameters(0.1))


def test_gene_identity_and_duplicate_records_are_explicit():
    work = factor([[10, 20], [30, 40]])
    with pytest.raises(ValueError, match="explicit gene identifiers"):
        JointDepthLikelihood(
            replace(work.data, genes=replace(work.data.genes, gene=None)),
            work.model,
            work.options,
        )
    with pytest.raises(ValueError, match="one genomic marker"):
        JointDepthLikelihood(
            replace(work.data, genes=replace(work.data.genes, gene=[0, 0, 0, 0])),
            work.model,
            work.options,
        )
    # A zero-weight duplicate must not contribute counts to an active record.
    g = work.data.genes
    with pytest.raises(ValueError, match="one record per barcode and gene"):
        JointDepthLikelihood(
            replace(
                work.data,
                genes=replace(
                    g,
                    group=np.r_[g.group, 0],
                    marker=np.r_[g.marker, 0],
                    gene=np.r_[g.gene, 0],
                    count=np.r_[g.count, 999],
                    expected=np.r_[g.expected, 80],
                    weight=np.r_[g.weight, 0],
                ),
            ),
            work.model,
            work.options,
        )


def test_reference_poisson_limit_matches_joint_poisson_mixture():
    work = factor([20, 40, 80])
    folds = np.array([0.5, 1, 2])
    alpha_zero = work.gene_log_likelihood(0, folds, DepthParameters(0))
    expected = independent_oracle(np.array([20, 40, 80]), 80 * folds, alpha=0)
    assert alpha_zero == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("family", ["nb", "pln"])
def test_zero_reference_joint_allocation_for_three_barcodes(family):
    ll = []
    options = DepthOptions.cohort_robust(likelihood_threads=1)
    for a in range(4):
        for b in range(4 - a):
            work = factor(
                [a, b, 3 - a - b],
                reference=False,
                family=family,
                exposures=[20_000, 50_000, 10_000],
                options=options,
            )
            ll.append(work.gene_log_likelihood(0, [0.5, 1, 2], DepthParameters(0.1)))
    assert logsumexp(ll) == pytest.approx(0, abs=2e-8)
