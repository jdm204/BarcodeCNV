from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from test_cohort_reference import counts_data
from test_gene_ase import build

from barcodecnv import DepthOptions, api
from barcodecnv.cohort_partition import (
    ConditionalPartitionDomain,
    fit_joint_clones,
    group_conditional_domains,
)
from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
from barcodecnv.workspaces import DepthParameters


def counts_work():
    counts = np.tile([[120], [120], [80], [80], [0]], (1, 8))
    data = counts_data(counts)
    data = replace(
        data, genes=replace(data.genes, weight=(data.genes.group != 4).astype(float))
    )
    return SharedReferenceCohortEvidence.from_data(
        data,
        api.TotalCNModel3States(depth_family="nb"),
        DepthParameters(0),
        DepthOptions(outlier_probability=0),
    )


def test_unchanged_nuisance_partition_scores_match_refitted_all_partitions():
    work = counts_work()
    cuts, resets = (0, 3, 6, 8), [0, 0.7]
    src = work.infer(cuts, resets)[0]
    frozen = ConditionalPartitionDomain.from_posterior(work, src, resets)
    opts = api.CloneProfileOptions(size_prior_weight=0)
    fit = group_conditional_domains([frozen], opts)
    best = -np.inf
    for z in product([1, 2], repeat=4):
        labels = np.r_[z, 3]
        p = work.with_partition(labels).infer(cuts, resets)[0]
        score = frozen.constants + sum(
            frozen.clone_scores(np.flatnonzero(labels == g)) for g in np.unique(labels)
        )
        assert score[0] == pytest.approx(p.log_evidence_lower_bound, abs=1e-8)
        best = max(best, p.log_evidence_lower_bound)
    assert fit["score"] == pytest.approx(best)
    assert fit["groups"].tolist() == [1, 1, 2, 2, 0]
    joint = fit_joint_clones([(work, src, resets)], opts, common_start=True)
    assert joint["converged"]
    assert [s["start"] for s in joint["initializations"]] == ["supplied", "common"]
    assert all(s["groups"] == 2 for s in joint["initializations"])
    assert sum(s["selected"] for s in joint["initializations"]) == 1
    np.testing.assert_array_equal(joint["groups"], fit["groups"])
    assert joint["score"] == pytest.approx(best)
    with pytest.raises(ValueError, match="overlap"):
        fit_joint_clones([(work, src, resets)] * 2, opts)


def test_native_phase_ase_coordinate_partition_refits_never_lower_the_bound():
    _, work = build([1, 1, 1, 1])
    p = work.infer((0, 4), [])[0]
    report = fit_joint_clones(
        [(work, p, [])], api.CloneProfileOptions(size_prior_weight=0)
    )
    assert report["converged"]
    assert report["score"] >= p.log_evidence_lower_bound - 1e-7
    assert all(
        row["score"] >= row["conditional_score"] - 1e-7 for row in report["history"]
    )
    assert np.all(np.diff([row["score"] for row in report["history"]]) >= -1e-7)
    assert report["posteriors"][0].ase_factors


def test_profiled_partition_integrates_paths_and_refits_frequencies_per_clone():
    from scipy.special import logsumexp

    from barcodecnv.segment_frequencies import refit_frequencies

    work = counts_work()
    cuts = (0, 4, 8)
    start = work.infer(cuts, [0.4])[0]
    post, profile, _, _ = refit_frequencies(
        work, start, [0.4], strength=2.5, reset_prior=(2.0, 3.0)
    )
    domain = ConditionalPartitionDomain.from_posterior(work, post, profile.resets)
    q, r = profile.frequencies, profile.resets[0]
    transition = (1 - r) * np.eye(q.shape[1]) + r * q[1]
    for members in ([0], [0, 1], [0, 2, 4]):
        e = domain.emissions[:, members].sum(1)
        exact = logsumexp(
            np.log(q[0])[None, :, None]
            + np.log(transition)[None]
            + e[:, 0, :, None]
            + e[:, 1, None, :],
            axis=(1, 2),
        )
        np.testing.assert_allclose(domain.clone_scores(members), exact, atol=1e-9)
    opts = api.CloneProfileOptions(size_prior_weight=0)
    grouped = fit_joint_clones([(work, post, profile.resets)], opts)
    assert grouped["converged"] and grouped["groups"].tolist() == [1, 1, 2, 2, 0]
    # After merging identical barcode profiles each clone contributes one
    # state-chain draw. The empty barcode is excluded from the parameter fit.
    updated = grouped["posteriors"][0]
    assert updated.inferred_groups == (1, 1, 2, 2, 0)
    evidence = updated.cohort_evidence(
        work.reference.depth.model, work.reference.depth.data.grid, work.marker_indices
    )
    assert (evidence.assessed_barcodes == 4).all()
    assert (evidence.assessed_chains == 2).all()
    assert np.max(abs(updated.profiled_frequencies - q)) > 0.01
    assert updated.redraw_strength == 2.5 and updated.reset_prior == (2, 3)
    penalty = ConditionalPartitionDomain.from_posterior(
        work, updated, grouped["resets"][0]
    ).parameter_penalty
    assert grouped["score"] == pytest.approx(updated.log_evidence_lower_bound + penalty)
    assert np.all(np.diff([t["score"] for t in grouped["history"]]) >= -1e-7)


def test_profiled_dual_partition_retains_gene_ase_and_phase():
    from barcodecnv.segment_frequencies import refit_frequencies

    _, work = build([1, 1, 1, 1])
    p = work.infer((0, 4), [])[0]
    p, fit, _, _ = refit_frequencies(work, p, [])
    report = fit_joint_clones(
        [(work, p, [])], api.CloneProfileOptions(size_prior_weight=0)
    )
    assert report["converged"]
    assert report["score"] >= fit.score - 1e-7
    assert report["posteriors"][0].ase_factors
    np.testing.assert_allclose(report["posteriors"][0].phase_probabilities.sum(1), 1)
