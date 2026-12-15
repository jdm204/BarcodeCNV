"""Correlated phase transfer checked against independently enumerated paths."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from _helpers import joint_depth_example as example
from _helpers import switched_prepared
from scipy.special import logsumexp

from barcodecnv import api
from barcodecnv.calling.depth_controls import DepthOptions
from barcodecnv.calling.fitting import FitOptions
from barcodecnv.calling.joint import JointWorkspace, fit_joint_depth, infer_joint
from barcodecnv.calling.model import Parameters, allele_terms, depth_emissions
from barcodecnv.calling.phase_paths import PhasePathPosterior
from barcodecnv.core.numerics.hmm import HMMEngine
from barcodecnv.io.data import AlleleCounts, Grid


def enumerate_phase(e, tr, initial):
    paths = np.array(list(product(range(2), repeat=len(e))))
    logw = np.array(
        [
            initial[p[0]]
            + e[np.arange(len(e)), p].sum()
            + sum(tr[t, p[t], p[t + 1]] for t in range(len(e) - 1))
            for p in paths
        ]
    )
    return paths, logw - logsumexp(logw)


def fitted_paths(e=None, stay=0.98):
    e = np.array([[-0.2, -2.0], [-1.5, -0.1]]) if e is None else np.asarray(e)
    tr = np.tile(np.log([[stay, 1 - stay], [1 - stay, stay]]), (len(e) - 1, 1, 1))
    post = HMMEngine(tr, np.log([0.5, 0.5])).infer(e)
    return PhasePathPosterior.from_blocks(len(e), [(np.arange(len(e)), post)]), e, tr


@pytest.mark.parametrize("extreme", [False, True])
def test_posterior_markov_law_preserves_entire_path_distribution(extreme):
    e = np.array([[-0.2, -1.3], [-1.4, -0.1], [-0.3, -0.8]])
    tr = np.log(np.array([[[0.95, 0.05], [0.1, 0.9]], [[0.8, 0.2], [0.05, 0.95]]]))
    initial = np.log([0.7, 0.3])
    if extreme:
        e[0, 1] = -1200  # Rare mass must survive in log space.
        e[2, 0] = -np.inf  # Also exercise exactly unreachable states.
        tr[0, 1] = [-np.inf, 0]
    paths, expected = enumerate_phase(e, tr, initial)
    q, transition = HMMEngine(tr, initial).infer(e).markov_parameters()
    actual = np.array(
        [
            q[0, p[0]] + transition[0, p[0], p[1]] + transition[1, p[1], p[2]]
            for p in paths
        ]
    )
    np.testing.assert_allclose(actual, expected, atol=2e-12)
    if extreme:
        assert np.isfinite(q[0, 1]) and q[0, 1] < -1000
    # A single-locus posterior has no transitions, including hard phase.
    one = HMMEngine(np.empty((0, 2, 2)), np.log([0.5, 0.5])).infer([[0, -np.inf]])
    qm, tm = one.markov_parameters()
    np.testing.assert_array_equal(qm, [[0, -np.inf]])
    assert tm.shape == (0, 2, 2)


def test_joint_cn_path_transfer_matches_complete_enumeration():
    d, m, params = (
        example(),
        api.HaplotypeCNModel1(depth_family="nb"),
        Parameters(0.3),
    )
    phase_paths, train, tr = fitted_paths()
    paths, weights = enumerate_phase(train, tr, np.log([0.5, 0.5]))
    cn = m.cn_transitions(d.grid)[0]
    depth = depth_emissions(d, params, m)[0]
    terms = allele_terms(d, m, params)
    all_paths, logs = [], []
    for c0, c1 in product(range(len(m.states)), repeat=2):
        for z, w in zip(paths, weights):
            all_paths.append((c0, c1))
            logs.append(
                np.log(m.initial[c0])
                + cn[c0, c1]
                + w
                + depth[0, c0]
                + depth[1, c1]
                + terms[0, c0, z[0]]
                + terms[1, c1, z[1]]
            )
    probability = np.exp(logs - logsumexp(logs))
    all_paths = np.array(all_paths)
    expected = np.array(
        [
            [probability[all_paths[:, t] == c].sum() for c in range(len(m.states))]
            for t in range(2)
        ]
    )
    work = JointWorkspace(
        d, m, params, depth_options=DepthOptions(0), phase_paths=phase_paths
    )
    actual = work.infer(params)
    np.testing.assert_allclose(actual.probabilities[0], expected, atol=1e-12)
    assert work.infer(params, marginals=False) == pytest.approx(
        logsumexp(logs), abs=1e-12
    )
    assert actual.log_evidence[0] == pytest.approx(logsumexp(logs), abs=1e-12)
    # Changing the physical prior cannot change a fully transferred phase law.
    altered = infer_joint(
        d,
        replace(m, phase_switch_rate_per_cm=1000),
        params,
        depth_options=DepthOptions(0),
        phase_paths=phase_paths,
    )
    np.testing.assert_allclose(altered.probabilities, actual.probabilities, atol=1e-12)


def test_identical_snp_marginals_do_not_erase_phase_correlations():
    d, m, p = example(), api.HaplotypeCNModel1(depth_family="nb"), Parameters(0.3)
    independent, _, _ = fitted_paths(np.zeros((2, 2)), stay=0.5)
    correlated, _, _ = fitted_paths(np.zeros((2, 2)), stay=0.999)
    np.testing.assert_allclose(independent.probabilities, correlated.probabilities)
    a = infer_joint(d, m, p, phase_paths=independent)
    b = infer_joint(d, m, p, phase_paths=correlated)
    assert abs(a.log_evidence[0] - b.log_evidence[0]) > 0.1
    # Without allele observations, normalized phase contributes no evidence.
    empty = replace(d, alleles=AlleleCounts([], [], [], [], []))
    before = infer_joint(empty, m, p)
    after = infer_joint(empty, m, p, phase_paths=correlated)
    np.testing.assert_allclose(after.log_evidence, before.log_evidence, atol=1e-12)
    np.testing.assert_allclose(after.probabilities, before.probabilities, atol=1e-12)


@pytest.mark.parametrize("between_snps", [False, True])
def test_region_cut_uses_phase_marginal_at_cut_and_preserves_saved_evidence(
    between_snps,
):
    paths, _, _ = fitted_paths()
    prepared = switched_prepared()
    if between_snps:
        # Move the second SNP one marker right; the region begins between SNPs.
        b = prepared.bundle
        from barcodecnv.prep.evidence import prepared_from_bundle

        b = replace(
            b, loci=replace(b.loci, marker=[1, 3], position=[2_000_000, 4_000_000])
        )
        prepared = prepared_from_bundle(b, kind="dual")
    model = api.HaplotypeCNModel1(depth_family="nb")
    p = Parameters(0.3)
    result = api.fit_shared_boundaries(
        prepared,
        regions=(("chr1", 2_999_999, 4_000_000),),
        model=model,
        parameters=p,
        depth_options=DepthOptions(0),
        phase_paths=paths,
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=100.0),
    )
    data = prepared.bundle.prepared()
    depth = depth_emissions(data, p, model)
    allele = allele_terms(data, model, p)
    # Only SNP 2 is inside this region: its posterior marginal is the exact
    # cropped distribution regardless of the unknown preceding orientation.
    for barcode in range(len(data.group_ids)):
        ix = (data.alleles.group == barcode) & (data.alleles.locus == 1)
        ll = depth[barcode, 2:4].sum(0) + logsumexp(
            paths.log_marginals[1] + allele[ix][0], axis=1
        )
        lp = ll + np.log(model.initial)
        np.testing.assert_allclose(
            result.probabilities[barcode, 2], np.exp(lp - logsumexp(lp)), atol=1e-12
        )
    np.testing.assert_allclose(
        replace(result, state_evidence=None).assess_regions().log_likelihoods,
        result.state_evidence.log_likelihoods,
        atol=1e-12,
    )
    assert result.phase_paths is paths


def test_phase_blocks_gaps_gene_only_markers_and_serialization(tmp_path):
    first, _, _ = fitted_paths()
    post = HMMEngine(first.log_transitions, first.log_marginals[0]).infer(
        np.zeros((2, 2))
    )
    paths = PhasePathPosterior.from_blocks(5, [([0, 1], post), ([3, 4], post)])
    assert np.isnan(paths.log_marginals[2]).all()
    assert np.isnan(paths.log_transitions[1:3]).all()
    path = tmp_path / "phase.npz"
    paths.save(path)
    restored = PhasePathPosterior.load(path)
    np.testing.assert_array_equal(restored.log_marginals, paths.log_marginals)
    np.testing.assert_array_equal(restored.log_transitions, paths.log_transitions)
    with pytest.raises(ValueError, match="disjoint"):
        PhasePathPosterior.from_blocks(3, [([0, 1], post), ([1, 2], post)])
    # Inserting a marker without observations must not change SNP phase/CN.
    d = example()
    inserted = replace(
        d,
        grid=Grid(("chr1",) * 3, [1, 500001, 1000001], [1, 500001, 1000001]),
        genes=replace(d.genes, marker=[0, 2]),
        loci=replace(d.loci, marker=[0, 2]),
    )
    m, p = api.HaplotypeCNModel1(depth_family="nb"), Parameters(0.3)
    a = infer_joint(d, m, p, phase_paths=first)
    b = infer_joint(inserted, m, p, phase_paths=first)
    np.testing.assert_allclose(a.probabilities, b.probabilities[:, [0, 2]], atol=1e-12)


def test_phase_path_correlations_invalidate_calibration_checkpoint(tmp_path):
    a, _, _ = fitted_paths(np.zeros((2, 2)), stay=0.9)
    b, _, _ = fitted_paths(np.zeros((2, 2)), stay=0.5)
    opts = FitOptions(calibration_checkpoint=str(tmp_path / "fit.json"))
    d, m = example(), api.HaplotypeCNModel1(depth_family="nb")
    fit_joint_depth(d, m, options=opts, phase_paths=a)
    with pytest.raises(ValueError, match="checkpoint does not match"):
        fit_joint_depth(d, m, options=opts, phase_paths=b)


@pytest.mark.parametrize(
    "q_grid",
    [
        np.array([0.05, 0.25, 0.5, 0.75, 0.95]),
        np.array([0.1, 0.3, 0.5, 0.85]),
    ],
)
def test_phase_emissions_sparse_and_symmetric_matches_dense(q_grid):
    from scipy.stats import betabinom

    from barcodecnv.core.numerics.window_phase import phase_emissions

    rng = np.random.default_rng(1234)
    w, g = 25, 12
    n = np.where(rng.random((w, g)) < 0.25, rng.integers(1, 15, size=(w, g)), 0)
    h1 = rng.integers(0, np.maximum(n, 1))
    h1 = np.where(n > 0, h1, 0)
    h2 = n - h1
    het = np.where(rng.random(w) < 0.8, rng.uniform(0.5, 1.0, size=w), 0.0)
    conc = 40.0

    got = phase_emissions(h1, h2, het, conc, q_grid)

    a = np.maximum(q_grid * conc, 1e-6)
    b = np.maximum((1.0 - q_grid) * conc, 1e-6)
    expected = np.empty_like(got)
    expected[:, :, :, 0] = het[:, None, None] * betabinom.logpmf(
        h1[:, :, None], n[:, :, None], a[None, None, :], b[None, None, :]
    )
    expected[:, :, :, 1] = het[:, None, None] * betabinom.logpmf(
        h1[:, :, None], n[:, :, None], b[None, None, :], a[None, None, :]
    )
    np.testing.assert_allclose(got, expected, rtol=1e-13, atol=1e-13)
