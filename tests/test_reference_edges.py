from dataclasses import replace

import numpy as np
from test_cohort_boundary import TinyHaplotype, mirrored_data

from barcodecnv import DepthOptions
from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
from barcodecnv.model import Parameters
from barcodecnv.reference_edges import reference_edge_profiles


def test_profiled_edge_changes_match_rebuilding_all_gene_and_allele_factors():
    data = mirrored_data()
    counts = data.genes.count.copy()
    counts[(data.genes.marker < 2) & (data.genes.group == 0)] = 70
    g = data.genes
    data = replace(
        data,
        genes=replace(g, count=counts, expected=np.where(g.marker == 2, 0, g.expected)),
    )
    w = SharedReferenceCohortEvidence.from_data(
        data,
        TinyHaplotype(depth_family="nb"),
        Parameters(0.04),
        DepthOptions(0, reference_error_sd=0.13, rescue_zero_reference=True),
    )
    post, _, ok = w.infer((0, 2, 4), [0.7])
    assert ok

    def direct(cuts):
        value = 0.0
        for i, mass in enumerate(post.component_weights):
            q = np.stack([c.probabilities for c in post.cn_chains[i]])
            mix = np.repeat(q, np.diff(cuts), axis=1)
            gene = w.reference.update(q, cuts)
            alleles = np.einsum(
                "bmks,ms->bmk", w.emission, post.phase_chains[i].probabilities
            )
            value += mass * (
                gene.constant + np.sum(mix * (gene.expected_log_likelihood + alleles))
            )
        return value

    [(cut, gaps, delta)] = reference_edge_profiles(w, post)
    assert cut == 1 and gaps.tolist() == [1, 2, 3]
    expected = [direct((0, gap, 4)) - direct(post.cuts) for gap in gaps]
    assert max(abs(np.asarray(expected))) > 0.1
    np.testing.assert_allclose(delta, expected, atol=1e-8)


def test_single_clone_relative_only_genes_cannot_localize_a_common_transition():
    import pandas as pd
    from test_reference_depth import _make_counts_bundle

    from barcodecnv import api
    from barcodecnv.reference_edges import identifiable_gap_ranges
    from barcodecnv.workspaces import DepthParameters

    prep = _make_counts_bundle(
        np.tile([50, 70, 180, 90, 130, 155], (2, 1)),
        [0.001, 0, 0, 0, 0.001, 0.001],
        [80000, 80000],
    )
    work = SharedReferenceCohortEvidence.from_data(
        prep.bundle.prepared(),
        api.TotalCNModel3States(depth_family="nb"),
        DepthParameters(0.05),
        DepthOptions(0, rescue_zero_reference=True),
    )
    grouped = work.with_partition([1, 1])
    post, _, ok = grouped.infer((0, 2, 6), [0.5])
    assert ok
    genes = pd.DataFrame(
        dict(
            gene=prep.bundle.gene_ids,
            chromosome="chr1",
            start=prep.bundle.grid.start,
            end=prep.bundle.grid.end,
        )
    )
    for gap in (1, 2, 3, 4):
        p = replace(post, cuts=(0, gap, 6))
        np.testing.assert_array_equal(
            identifiable_gap_ranges(grouped, p), [[0, 0], [1, 4], [6, 6]]
        )
        report = api.cohort_gene_calls(prep, grouped, p, genes)
        assert set(report.whole_gene_calls().gene) == {"g0", "g4", "g5"}
        cuts = api.review_cohort_region(prep, grouped, p).evidence.query(
            "kind == 'cut'"
        )
        assert list(zip(cuts.start, cuts.end)) == [(151000, 749999)]
    individual, _, ok = work.infer((0, 2, 6), [0.5])
    assert ok
    np.testing.assert_array_equal(identifiable_gap_ranges(work, individual)[1], [2, 2])
    # Two ordered cut positions share a plateau. The middle segment can have
    # no guaranteed marker even though every legal placement has three segments.
    two, _, ok = grouped.infer((0, 2, 3, 6), [0.5, 0.5])
    assert ok
    np.testing.assert_array_equal(
        identifiable_gap_ranges(grouped, two), [[0, 0], [1, 3], [2, 4], [6, 6]]
    )
    report = api.cohort_gene_calls(prep, grouped, two, genes)
    assert set(report.whole_gene_calls().gene) == {"g0", "g4", "g5"}
