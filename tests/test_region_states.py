"""Evidence of heterogeneity must not be confused with missing information."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from scipy.special import betaln, logsumexp
from test_cli import example_bundle

from barcodecnv import api
from barcodecnv.calling.depth_controls import DepthOptions
from barcodecnv.calling.region_states import (
    RegionStateEvidence,
    _phase_scores,
    _two_state_comparison,
)
from barcodecnv.calling.workspaces import DepthParameters
from barcodecnv.prep.evidence import prepared_from_bundle


def sample_calls(regions=None):
    return api.fit_shared_boundaries(
        prepared_from_bundle(example_bundle()),
        regions=regions,
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0.1),
        depth_options=DepthOptions(0),
        options=api.SharedBoundaryOptions(centromeres=()),
    )


def evidence(x, labels=None):
    b, r, s = x.shape
    return RegionStateEvidence(
        barcodes=tuple(f"B{i}" for i in range(b)),
        state_labels=tuple(labels or map(str, range(s))),
        chromosomes=("chr1",) * r,
        starts=np.arange(r) * 100 + 1,
        ends=np.arange(r) * 100 + 100,
        marker_starts=np.arange(r),
        marker_stops=np.arange(r) + 1,
        log_likelihoods=x,
    )


def test_state_and_frequency_integration_matches_enumeration_and_ignores_flat_barcodes():
    x = np.random.default_rng(12).normal(size=(5, 2, 3))
    actual, _ = _two_state_comparison(x)
    scores = []
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        scores.append(
            logsumexp(
                [
                    sum(x[i, 0, b if z else a] for i, z in enumerate(path))
                    + betaln(sum(path) + 1, 6 - sum(path))
                    for path in product([0, 1], repeat=5)
                ]
            )
        )
    expected = logsumexp(scores) - np.log(3) - (logsumexp(x[:, 0].sum(0)) - np.log(3))
    assert actual[0] == pytest.approx(expected, abs=1e-12)
    augmented, _ = _two_state_comparison(np.concatenate([x, np.zeros((11, 2, 3))]))
    np.testing.assert_allclose(actual, augmented, atol=1e-12)


def test_phase_integral_matches_all_paths():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(4, 3, 2))
    tr = rng.uniform(size=(3, 2, 2))
    tr = np.log(tr / tr.sum(-1, keepdims=True))
    expected = [
        logsumexp(
            [
                -np.log(2)
                + sum(x[i, s, z] for i, z in enumerate(path))
                + sum(tr[i, path[i], path[i + 1]] for i in range(3))
                for path in product([0, 1], repeat=4)
            ]
        )
        for s in range(3)
    ]
    np.testing.assert_allclose(_phase_scores(x, tr), expected, atol=1e-12)


def test_flat_data_remains_unresolved_and_single_informative_dissenter_is_protected():
    x = np.zeros((12, 1, 3))
    empty = evidence(x)
    assert empty.metrics_table().status.item() == "unresolved"
    assert not empty.marker_mask(1).any()
    assert empty.marker_mask(1, region_filter="nonclonal").all()
    x[:10, 0] = [-50, 0, -50]
    shared = evidence(x)
    assert shared.metrics_table().status.item() == "shared_state_supported"
    x[10, 0] = [0, -50, -50]
    dissent = evidence(x)
    assert dissent.metrics_table().status.item() == "difference_supported"
    assert dissent.metrics_table().informative_oppose.item() >= 1


def test_equal_total_cn_loh_contrast_survives_and_results_are_owned(tmp_path):
    x = np.full((8, 1, 2), -40.0)
    x[:4, 0, 0] = 0
    x[4:, 0, 1] = 0
    obj = evidence(x, ["2+0", "1+1"])
    x[:] = 0
    table = obj.metrics_table()
    assert table.status.item() == "difference_supported"
    table.loc[0, "status"] = "corrupted"
    assert obj.metrics_table().status.item() == "difference_supported"
    assert not obj.log_likelihoods.flags.writeable
    obj.save(tmp_path / "evidence")
    np.testing.assert_array_equal(
        np.load(tmp_path / "evidence/likelihoods.npz")["log_likelihoods"],
        obj.log_likelihoods,
    )
    import matplotlib.pyplot as plt

    plt.close(obj.plot_scores())


@pytest.mark.parametrize(
    "policy,expected_segments",
    [("supported", [0]), ("nonclonal", [0, 2]), ("all", [0, 1, 2])],
)
def test_region_mask_policies_preserve_internal_exclusions_for_reporting(
    policy, expected_segments
):
    calls = sample_calls()
    assert len(calls.segments) == 3
    old = calls.assess_regions()
    x = np.zeros_like(old.log_likelihoods)
    x[:4, 0] = [0, -50, -50]
    x[4:, 0] = [-50, 0, -50]  # difference
    x[:, 1] = [-50, 0, -50]  # shared
    # third interval uninformative
    calls = replace(calls, state_evidence=replace(old, log_likelihoods=x))
    mask = calls.region_mask(region_filter=policy)
    expected = np.zeros(len(calls.assessed), dtype=bool)
    for seg_index in expected_segments:
        expected[np.asarray(calls.segments.iloc[seg_index].marker_indices, int)] = True
    np.testing.assert_array_equal(mask, expected)


def test_no_supported_regions_reporting_and_filter_validation(tmp_path):
    calls = sample_calls()
    old = calls.assess_regions()
    calls = replace(
        calls,
        state_evidence=replace(old, log_likelihoods=np.zeros_like(old.log_likelihoods)),
    )
    assert not calls.region_mask(region_filter="supported").any()
    assert calls.region_mask(region_filter="all").any()
    calls.save(tmp_path / "calls")
    assert (tmp_path / "calls/region_evidence.tsv").is_file()
    assert set(calls.barcode_cn_table().region_status) <= {"unresolved", "unassessed"}
    with pytest.raises(ValueError, match="region_filter"):
        calls.region_mask(region_filter="typo")


def test_region_evidence_context_key_includes_allele_and_phase_transition_params():
    """Changing allele concentration, switch rate, or phase log_transitions invalidates cache key."""
    from types import SimpleNamespace

    from barcodecnv.calling.model import HaplotypeCNModel1, Parameters
    from barcodecnv.calling.phase_paths import PhasePathPosterior
    from barcodecnv.calling.region_states import region_evidence_context_key

    prep_stub = SimpleNamespace(
        bundle=SimpleNamespace(reference_fractions=np.array([0.5, 0.5])),
        provenance={},
    )
    params = Parameters(0.1)
    m1 = HaplotypeCNModel1(allele_concentration=10.0, phase_switch_rate_per_cm=0.01)
    m2 = HaplotypeCNModel1(allele_concentration=25.0, phase_switch_rate_per_cm=0.01)
    m3 = HaplotypeCNModel1(allele_concentration=10.0, phase_switch_rate_per_cm=0.05)

    lm = np.log(np.array([[0.5, 0.5], [0.5, 0.5]]))
    pp1 = PhasePathPosterior(
        log_marginals=lm,
        log_transitions=np.log(np.array([[[0.99, 0.01], [0.01, 0.99]]])),
    )
    pp2 = PhasePathPosterior(
        log_marginals=lm,
        log_transitions=np.log(np.array([[[0.80, 0.20], [0.20, 0.80]]])),
    )

    k1 = region_evidence_context_key(prep_stub, params, m1, phase_paths=pp1)
    k2 = region_evidence_context_key(prep_stub, params, m2, phase_paths=pp1)
    k3 = region_evidence_context_key(prep_stub, params, m3, phase_paths=pp1)
    k4 = region_evidence_context_key(prep_stub, params, m1, phase_paths=pp2)
    assert len({k1, k2, k3, k4}) == 4
