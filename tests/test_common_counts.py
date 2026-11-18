import numpy as np
import pytest
from scipy.special import logsumexp
from test_cohort_reference import counts_data

from barcodecnv import DepthOptions, api
from barcodecnv.cohort_boundary import ExactCohortEvidence
from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
from barcodecnv.workspaces import DepthParameters


@pytest.mark.parametrize("reference", [False, True])
def test_common_counts_integrates_gene_scale_before_the_clone_path(reference):
    data = counts_data([[35, 130, 120], [40, 110, 100]], reference)
    model = api.TotalCNModel3States(depth_family="nb")
    options = DepthOptions.cohort_robust(likelihood_threads=1)
    par = DepthParameters(0.05)
    work = SharedReferenceCohortEvidence.from_data(data, model, par, options)
    common = work.common_counts()
    oracle = ExactCohortEvidence.from_data(
        data, model, par, options, outlier_center="dosage"
    )
    state = np.arange(3)
    config = np.ravel_multi_index((state, state), (3, 3))
    exact = np.stack(
        [oracle.region_likelihood(i, i + 1).log_likelihoods[config] for i in range(3)]
    )
    np.testing.assert_allclose(common.site_log_likelihood, exact, atol=3e-8, rtol=0)
    r = 0.24
    joint = (
        np.log(model.initial)[:, None]
        + exact[0, :, None]
        + np.log((1 - r) * np.eye(3) + r * model.initial)
        + exact[1:].sum(0)[None, :]
    )
    truth = logsumexp(joint)
    cuts = (0, 1, 3)
    assert common.component_evidence(cuts, [r])[0] == pytest.approx(truth, abs=1e-8)
    post, _, _ = work.with_partition([1, 1]).infer(cuts, [r], common_counts_start=True)
    assert post.log_evidence_lower_bound <= truth + 1e-8
    assert any(
        s["initialization"] == "common_counts" for s in post.initialization_scores
    )
    if not reference:
        np.testing.assert_allclose(
            np.ptp(common.site_log_likelihood, axis=-1), 0.0, atol=1e-10
        )
    opts = api.SharedBoundaryOptions(centromeres=(), search_threads=1)
    result = work.search(opts, common_counts_start=True)
    assert (
        result.score
        >= max(s["score"] for s in result.posterior.initialization_scores) - 1e-8
    )
    assert not work._reference
