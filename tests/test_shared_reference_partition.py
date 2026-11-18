"""One genotype chain per clone, with phase and reference inferred across barcodes."""

from itertools import product

import numpy as np
import pytest
from scipy.special import logsumexp
from test_cohort_boundary import TinyHaplotype, mirrored_data
from test_cohort_reference import counts_data

from barcodecnv import DepthOptions, api
from barcodecnv.cohort_boundary import ExactCohortEvidence
from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
from barcodecnv.model import Parameters
from barcodecnv.workspaces import DepthParameters


def test_fixed_partition_two_segment_chain_against_exhaustive_clone_paths():
    data = counts_data([[155, 60], [75, 90], [110, 80]])
    model = api.TotalCNModel3States(depth_family="nb")
    pars = DepthParameters(0.05)
    opts = DepthOptions(outlier_probability=0)
    work = SharedReferenceCohortEvidence.from_data(data, model, pars, opts)
    labels = [90, 3, 90]
    cuts, resets = (0, 1, 2), [0.23]
    grouped = work.with_partition(labels)
    post, _, converged = grouped.infer(cuts, resets)
    oracle = ExactCohortEvidence.from_data(data, model, pars, opts)
    regions = [oracle.region_likelihood(i, i + 1) for i in range(2)]
    # Enumerate both independent clone chains; each observation uses its clone's state.
    states = np.array(list(product(range(3), repeat=2)))
    barcode_states = states[:, [1, 0, 1]]
    indices = np.ravel_multi_index(barcode_states.T, (3, 3, 3))
    r = resets[0]
    trans = (1 - r) * np.eye(3) + r * model.initial
    ll = (
        np.log(model.initial[states]).sum(1)[:, None]
        + np.log(trans[states[:, None], states[None, :]]).sum(-1)
        + regions[0].log_likelihoods[indices, None]
        + regions[1].log_likelihoods[None, indices]
    )
    evidence = logsumexp(ll)
    probabilities = np.exp(ll - evidence)
    assert converged and post.clone_labels == (3, 90)
    assert post.barcode_to_clone == (1, 0, 1)
    assert post.log_evidence_lower_bound == pytest.approx(evidence, abs=1e-8)
    for b, g in enumerate(post.barcode_to_clone):
        first, second = states[:, g, None], states[None, :, g]
        for k in range(3):
            want = [(probabilities * (x == k)).sum() for x in (first, second)]
            np.testing.assert_allclose(post.barcode_probabilities[b, :, k], want)
            assert post.event_probability(b, 1, 2, [k]) == pytest.approx(
                probabilities[(first != k) & (second == k)].sum()
            )
        assert post.change_probabilities()[0][b, 0] == pytest.approx(
            probabilities[first != second].sum()
        )
    refined, diagnostics = grouped.refine_dosage(post, resets, anchor=(2, 1))
    assert all(d["converged"] for d in diagnostics)
    assert refined.barcode_to_clone == post.barcode_to_clone
    np.testing.assert_allclose(
        refined.barcode_probabilities, post.barcode_probabilities
    )
    with pytest.raises(ValueError, match="partitions must match"):
        work.refine_dosage(post, resets)
    for bad in [[90, 3], [0, 1, 1], [1.1, 2.2, 3.3]]:
        with pytest.raises(ValueError, match="clone label"):
            work.with_partition(bad)


@pytest.mark.parametrize("dual", [False, True])
def test_shared_nuisance_partition_bound_against_exact_evidence(dual):
    data = mirrored_data() if dual else counts_data([[65, 75], [150, 130]])
    model = (TinyHaplotype if dual else api.TotalCNModel3States)(depth_family="nb")
    pars = Parameters(0.05) if dual else DepthParameters(0.05)
    opts = DepthOptions(outlier_probability=0, reference_error_sd=0.35)
    work = SharedReferenceCohortEvidence.from_data(data, model, pars, opts)
    end = len(data.grid)
    region = ExactCohortEvidence.from_data(data, model, pars, opts).region_likelihood(
        0, end
    )
    for labels in ([3, 3], [1, 2]):
        post, trace, converged = work.with_partition(labels).infer((0, end), [])
        assert converged and np.all(np.diff(trace) >= -1e-7)
        assert post.log_evidence_lower_bound <= region.log_evidence(labels) + 1e-8
        np.testing.assert_allclose(post.barcode_probabilities.sum(-1), 1)
    independent, _, _ = work.infer((0, end), [])
    np.testing.assert_allclose(
        post.barcode_probabilities, independent.barcode_probabilities
    )
    assert post.log_evidence_lower_bound == pytest.approx(
        independent.log_evidence_lower_bound
    )
