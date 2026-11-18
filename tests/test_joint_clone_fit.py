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
    joint = fit_joint_clones([(work, src, resets)], opts)
    assert joint["converged"]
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
