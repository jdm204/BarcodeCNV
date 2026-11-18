import numpy as np
import pandas as pd
import pytest
from test_reference_depth import _make_counts_bundle
from test_shared_boundaries import dual_prepared

from barcodecnv import DepthOptions, Parameters, api
from barcodecnv.reference import ReferencePanel
from barcodecnv.workspaces import DepthParameters


def test_native_baseline_refit_separates_training_holdout_and_altered_genes():
    # Both CN fitting and the expression panel have known truth here.
    matrix = np.array(
        [
            [3, 1],
            [1, 3],
            [4, 1],
            [1, 4],
            [3, 1],
            [1, 3],
            [6, 1],
            [7, 1],
            [8, 1],
            [6, 1],
            [8, 1],
            [7, 1],
        ],
        float,
    )
    # Measured genes account for half of each whole-assay exposure at baseline.
    matrix /= 2 * matrix.sum(0)
    n = len(matrix)
    genes = tuple(f"g{i}" for i in range(n))
    panel = ReferencePanel(
        "panel",
        "hg38",
        "test",
        (*genes, "background"),
        ("a", "b"),
        np.vstack((matrix, [0.5, 0.5])),
        pd.DataFrame(),
        {},
    )
    rates = matrix @ np.array([0.7, 0.3])
    counts = np.tile(np.round(80000 * rates), (2, 1))
    counts[:, 6:] *= 1.5
    prepared = _make_counts_bundle(np.rint(counts).astype(int), rates, [80000] * 2)
    grid = prepared.bundle.grid
    annotations = pd.DataFrame(
        dict(gene=genes, chromosome=grid.chrom, start=grid.start, end=grid.end)
    )
    regions = [
        ("chr1", int(grid.start[a]) - 1, int(grid.end[b])) for a, b in [(0, 5), (6, 11)]
    ]
    res = api.infer_cohort(
        prepared,
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0),
        options=api.SharedBoundaryOptions(search_threads=1),
        depth_options=DepthOptions(reference_error_sd=0, outlier_probability=0),
        regions=regions,
    )
    hold = [("chr1", int(grid.start[4]) - 1, int(grid.end[5]))]
    out = api.refit_cohort_reference(
        res, annotations, reference_panel=panel, holdout_regions=hold, min_cpm=0
    )
    audit = out.audit["baseline_refit"]
    assert out.audit["fitting_gene_ids"] == list(genes[:4])
    assert audit["holdout"]["gene_ids"] == list(genes[4:6])
    assert set(audit["holdout"]["control_training_gene_ids"]) == set(
        genes[:4] + genes[6:]
    )
    assert out.weights["a"] == pytest.approx(0.7, abs=1e-3)
    assert audit["holdout"]["baseline_refit"] < 1e-6
    assert (
        audit["holdout"]["all_assessed_refit"]
        > audit["holdout"]["baseline_refit"] + 0.001
    )
    assert set(out.profile) == set(panel.genes) and out.panel is panel
    modified = api.with_reference(prepared, out)
    np.testing.assert_allclose(
        modified.bundle.reference_fractions, matrix @ list(out.weights.values())
    )
    np.testing.assert_array_equal(prepared.bundle.reference_fractions, rates)
    with pytest.raises(ValueError, match="reference panel"):
        api.refit_cohort_reference(res, annotations)
    with pytest.raises(ValueError, match="two expressed genes"):
        api.refit_cohort_reference(
            res, annotations, reference_panel=panel, holdout_regions=regions
        )


def test_dual_refit_excludes_copy_neutral_loh():
    cn = np.full((2, 6), 2)
    h1 = np.full(cn.shape, 100)
    h2 = h1.copy()
    h1[:, 3:], h2[:, 3:] = 198, 2
    prepared = dual_prepared(cn, h1, h2)
    grid = prepared.bundle.grid
    genes = prepared.bundle.gene_ids
    annotations = pd.DataFrame(
        dict(gene=genes, chromosome=grid.chrom, start=grid.start, end=grid.end)
    )
    regions = [
        ("chr1", int(grid.start[a]) - 1, int(grid.end[b])) for a, b in [(0, 2), (3, 5)]
    ]
    result = api.infer_cohort(
        prepared,
        model=api.HaplotypeCNModel1(depth_family="nb"),
        parameters=Parameters(0),
        regions=regions,
        depth_options=DepthOptions(reference_error_sd=0, outlier_probability=0),
    )
    work, posterior, _ = result.domains[1]
    ref = work.reference.depth
    evidence = posterior.cohort_evidence(ref.model, grid, work.marker_indices)
    segment = evidence.loc[evidence.kind == "segment"].set_index("measure")
    assert segment.loc["total_cn", "p_common_baseline_or_unchanged"] > 0.95
    assert segment.loc["haplotype_cn", "p_common_baseline_or_unchanged"] < 0.05
    panel = ReferencePanel(
        "panel",
        prepared.genome,
        "test",
        genes,
        ("a", "b"),
        np.tile([[0.1, 0.2], [0.2, 0.1], [0.2, 0.2]], (2, 1)),
        pd.DataFrame(),
        {},
    )
    fit = api.refit_cohort_reference(result, annotations, reference_panel=panel)
    assert fit.audit["fitting_gene_ids"] == list(genes[:3])
    assert fit.audit["baseline_refit"]["baseline_measure"] == "haplotype_cn"
