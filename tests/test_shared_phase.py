"""Shared-phase transfer: uncertainty, mirrored gains, and saved-call semantics."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from _helpers import _synthetic_dual_bundle
from scipy.sparse import csc_matrix
from scipy.special import logsumexp
from test_cli import example_bundle
from test_joint_depth import example

from barcodecnv import (
    HaplotypeCNModelLarge,
    InferenceOptions,
    api,
    infer,
    with_reference,
)
from barcodecnv.calling.depth_controls import DepthOptions
from barcodecnv.calling.fitting import FitOptions
from barcodecnv.calling.joint import JointWorkspace, fit_joint_depth, infer_joint
from barcodecnv.calling.model import Parameters, allele_terms, depth_emissions
from barcodecnv.calling.phase_paths import infer_shared_phase_paths
from barcodecnv.io.data import AlleleCounts, Loci
from barcodecnv.prep.evidence import prepared_from_bundle


@pytest.mark.parametrize("q", [[1.0, 0.0], [0.8, 0.15], [0.5, 0.5]])
def test_shared_phase_matches_enumerated_soft_phase_and_cn_paths(q):
    d = example()
    # Population evidence must not be counted a second time at transferred sites.
    m = api.HaplotypeCNModel1(depth_family="nb")
    p = Parameters(0.3)
    depth = depth_emissions(d, p, m)[0]
    allele = allele_terms(d, m, p)
    tr = m.cn_transitions(d.grid)[0]
    paths = np.array(list(product(range(len(m.states)), repeat=2)))
    logs = []
    for c0, c1 in paths:
        likelihood = np.log(m.initial[c0]) + tr[c0, c1]
        for t, c in enumerate((c0, c1)):
            # Direct probability mixture, not rounded HF or expected log likelihood.
            likelihood += depth[t, c] + np.log(
                q[t] * np.exp(allele[t, c, 0]) + (1 - q[t]) * np.exp(allele[t, c, 1])
            )
        logs.append(likelihood)
    weights = np.exp(logs - logsumexp(logs))
    expected = np.array(
        [
            [weights[paths[:, t] == c].sum() for c in range(len(m.states))]
            for t in range(2)
        ]
    )
    work = JointWorkspace(d, m, p, depth_options=DepthOptions(0), shared_phase=q)
    actual = work.infer(p)
    np.testing.assert_allclose(actual.probabilities[0], expected, atol=1e-12)
    assert actual.log_evidence[0] == pytest.approx(logsumexp(logs), abs=1e-12)
    # The fast calibration score must use the same marginalization.
    assert work.infer(p, marginals=False) == pytest.approx(logsumexp(logs), abs=1e-12)


def test_missing_shared_phase_retains_original_hmm_and_no_counts_add_no_evidence():
    d, m, p = example(), api.HaplotypeCNModel1(depth_family="nb"), Parameters(0.3)
    original = infer_joint(d, m, p)
    missing = infer_joint(d, m, p, shared_phase=[np.nan, np.nan])
    np.testing.assert_array_equal(original.probabilities, missing.probabilities)
    np.testing.assert_array_equal(original.log_evidence, missing.log_evidence)
    empty = replace(d, alleles=AlleleCounts([], [], [], [], []))
    # Finite, partially missing, and hard probabilities must all normalize.
    for q in ([0.9, 0.1], [1.0, np.nan], [np.nan, 0.0]):
        actual = infer_joint(empty, m, p, shared_phase=q)
        expected = infer_joint(empty, m, p)
        np.testing.assert_allclose(
            actual.probabilities, expected.probabilities, atol=1e-12
        )
        np.testing.assert_allclose(
            actual.log_evidence, expected.log_evidence, atol=1e-12
        )


def switched_prepared():
    b = example_bundle()
    # Two adjacent loci with an input phase switch; two barcodes amplify opposite
    # homologs. Start at an internal grid marker to exercise regional resets.
    h1 = np.full((2, len(b.cell_ids)), 3)
    h2 = h1.copy()
    for group, first, second in ((0, 4, 2), (1, 2, 4)):
        selected = b.membership == group
        h1[:, selected] = np.array([first, second])[:, None]
        h2[:, selected] = np.array([second, first])[:, None]
    b = replace(
        b,
        expression=csc_matrix(np.full(b.expression.shape, 20)),
        loci=Loci([1, 2], [2_000_000, 3_000_000], [0, 0.00001]),
        het=np.ones(2),
        h1=csc_matrix(h1),
        h2=csc_matrix(h2),
    )
    return prepared_from_bundle(b, kind="dual")


def test_regional_call_uses_shared_phase_allows_mirrored_gains_and_rebuilds():
    prepared = switched_prepared()
    model = api.HaplotypeCNModel1(depth_family="nb")
    parameters = Parameters(0.3)
    settings = dict(
        regions=(("chr1", 1_999_999, 3_000_000),),
        model=model,
        parameters=parameters,
        depth_options=DepthOptions(0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=100.0),
    )
    result = api.fit_shared_boundaries(prepared, shared_phase=[0.99, 0.01], **settings)
    original = api.fit_shared_boundaries(prepared, shared_phase=None, **settings)
    uncertain = api.fit_shared_boundaries(prepared, shared_phase=[0.5, 0.5], **settings)
    hard = api.fit_shared_boundaries(prepared, shared_phase=[1, 0], **settings)
    gain = next(i for i, s in enumerate(model.states) if (s.h1, s.h2) == (2, 1))
    mirror = next(i for i, s in enumerate(model.states) if (s.h1, s.h2) == (1, 2))
    for first, second in ((0, 1), (1, 0)):
        chosen = gain if first == 0 else mirror
        other = mirror if first == 0 else gain
        assert (
            result.probabilities[first, 1, chosen]
            > result.probabilities[first, 1, other]
        )
        assert (
            result.probabilities[second, 1, other]
            > result.probabilities[second, 1, chosen]
        )
    # Direct constant-state likelihoods provide an independent integration check.
    data = prepared.bundle.prepared()
    terms = allele_terms(data, model, parameters)
    depths = depth_emissions(data, parameters, model)
    q = np.array([0.99, 0.01])
    for group in (0, 1):
        e = terms[data.alleles.group == group]
        ll = depths[group, 1:3].sum(0) + np.log(
            q[:, None] * np.exp(e[:, :, 0]) + (1 - q[:, None]) * np.exp(e[:, :, 1])
        ).sum(0)
        post = ll + np.log(model.initial)
        np.testing.assert_allclose(
            result.probabilities[group, 1], np.exp(post - logsumexp(post)), atol=1e-12
        )
    state = result.state_evidence.state_labels
    gi, di = state.index("2+1"), state.index("1+1")

    def gain_log_lr(calls):
        ll = calls.state_evidence.log_likelihoods[0, 0]
        return ll[gi] - ll[di]

    assert gain_log_lr(result) > gain_log_lr(original) + 1
    assert gain_log_lr(hard) > gain_log_lr(result) > gain_log_lr(uncertain)
    np.testing.assert_allclose(
        replace(result, state_evidence=None).assess_regions().log_likelihoods,
        result.state_evidence.log_likelihoods,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        replace(original, state_evidence=None).assess_regions().log_likelihoods,
        original.state_evidence.log_likelihoods,
        atol=1e-12,
    )
    swapped = api.fit_shared_boundaries(prepared, shared_phase=1 - q, **settings)
    np.testing.assert_allclose(
        swapped.state_evidence.log_likelihoods,
        result.state_evidence.log_likelihoods,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        swapped.probabilities[:, :, gain], result.probabilities[:, :, mirror]
    )


@pytest.mark.parametrize("correlated", [False, True])
def test_regional_calibration_receives_shared_phase(monkeypatch, correlated):
    import barcodecnv.calling.joint as joint

    prepared = switched_prepared()
    shared_phase = [0.8, 0.1]
    phase_paths = None
    if correlated:
        from barcodecnv.calling.hmm import HMMEngine
        from barcodecnv.calling.phase_paths import PhasePathPosterior

        post = HMMEngine(np.log([[[0.9, 0.1], [0.1, 0.9]]]), np.log([0.5, 0.5])).infer(
            [[0, -2], [-1, 0]]
        )
        phase_paths = PhasePathPosterior.from_blocks(2, [([0, 1], post)])
        shared_phase = None

    def fitted(
        data, model, *, options, depth_options, shared_phase=None, phase_paths=None
    ):
        if correlated:
            assert shared_phase is None
            np.testing.assert_array_equal(
                phase_paths.log_transitions, post.markov_parameters()[1]
            )
        else:
            np.testing.assert_array_equal(shared_phase, [0.8, 0.1])
            assert phase_paths is None
        # A real dataclass is required by calling's serialized diagnostics.
        from barcodecnv.calling.fitting import DispersionFit

        p = Parameters(0.3)
        return DispersionFit(p, p, True, False, 0, ())

    monkeypatch.setattr(joint, "fit_joint_depth", fitted)
    result = api.fit_shared_boundaries(
        prepared,
        regions=(("chr1", 1_999_999, 3_000_000),),
        model=api.HaplotypeCNModel1(depth_family="nb"),
        shared_phase=shared_phase,
        phase_paths=phase_paths,
        options=api.SharedBoundaryOptions(centromeres=()),
    )
    assert result.metadata["calibration_scope"] == "whole_sample"


def test_shared_phase_changes_invalidate_calibration_checkpoint(tmp_path):
    d = example()
    m = api.HaplotypeCNModel1(depth_family="nb")
    options = FitOptions(calibration_checkpoint=str(tmp_path / "fit.json"))
    fit_joint_depth(d, m, options=options, shared_phase=[0.9, 0.1])
    with pytest.raises(ValueError, match="checkpoint does not match"):
        fit_joint_depth(d, m, options=options, shared_phase=[0.8, 0.2])


def test_infer_shared_phase_paths_keeps_imbalanced_and_rejects_diploid():
    model = HaplotypeCNModelLarge(baseline_ploidy=2)

    prep_gain = _synthetic_dual_bundle(seed=101, diploid_only=False)
    pp, stats = infer_shared_phase_paths(
        prep_gain, model, max_iterations=30, seed=42, return_stats=True
    )
    assert pp is not None
    assert stats["windows_kept"] >= 1
    assert stats["windows_kept"] < stats["windows_total"]
    probs = pp.probabilities
    assert probs.shape == (len(prep_gain.bundle.loci.marker),)
    # Gained half (SNPs 24..47) carries finite learned phase; balanced start is dropped
    assert np.isfinite(probs[24:]).any()
    assert np.isnan(probs[:12]).all()

    prep_dip = _synthetic_dual_bundle(seed=202, diploid_only=True)
    pp_dip, stats_dip = infer_shared_phase_paths(
        prep_dip, model, max_iterations=30, seed=42, return_stats=True
    )
    assert pp_dip is None
    assert stats_dip["windows_kept"] == 0
    assert stats_dip["loci_covered"] == 0


def test_shared_phase_can_be_disabled():
    prep = with_reference(_synthetic_dual_bundle(seed=104), "self")
    res = infer(
        prep,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            shared_phase=False, search_threads=2, likelihood_threads=2
        ),
    )
    resolved = res.metadata["resolved"]
    assert resolved["shared_phase_requested"] is False
    assert resolved["shared_phase_used"] is False
    assert resolved["phase_paths_used"] is False
    assert resolved["shared_phase_windows_kept"] == 0
    assert res.calls.shared_phase is None
