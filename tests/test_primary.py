"""The CNA denominator and marker set must refer to the same chromosomes."""

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_matrix

from barcodecnv import api
from barcodecnv.cells.cell_assignment import CellAssignmentSchema
from barcodecnv.io.expression import ExpressionInput
from barcodecnv.io.loading import load_cells


def sample(extra):
    genes = pd.DataFrame(
        dict(
            gene=["a", "x", "y", "mito", "alt", "twenty"],
            gene_name=["a", "x", "y", "MT-A", "alt", "twenty"],
            chromosome=["1", "X", "Y", "MT", "GL000194.1", "20"],
            position=[100] * 6,
        )
    )
    counts = csc_matrix([[10, 20], [1, 1], [2, 2], [extra, 0], [0, extra], [5, 6]])
    # Partial assay: seven UMIs of unobserved depth per cell.
    expression = ExpressionInput(
        counts,
        ("a", "x", "y", "MT-A", "alt", "twenty"),
        ("c1", "c2"),
        np.asarray(counts.sum(axis=0)).ravel() + 7,
        ("b1", "b2"),
    )
    return genes, expression


def test_primary_exposure_preserves_unobserved_depth_and_matches_assignment(tmp_path):
    genes, expr = sample(10000)
    _, clean = sample(0)
    profile = dict(a=0.1, x=0.05, y=0.05, mito=0.4, alt=0.1)
    prep = api.preprocess(expr, genes=genes, reference=profile)
    base = api.preprocess(clean, genes=genes, reference=profile)
    b = prep.bundle
    assert b.grid.chrom == ("chr1", "chr20", "chrX", "chrY")
    np.testing.assert_array_equal(b.libraries, [25, 36])
    np.testing.assert_array_equal(b.libraries, base.bundle.libraries)
    np.testing.assert_allclose(b.reference_fractions, [0.2, 0, 0.1, 0.1])
    np.testing.assert_array_equal(
        b.expression.toarray(), base.bundle.expression.toarray()
    )
    np.testing.assert_array_equal(expr.libraries, [10025, 10036])
    prep.write(tmp_path / "bundle.h5")
    loaded = api.load_prepared(tmp_path / "bundle.h5")
    again = api.with_reference(loaded, profile)
    np.testing.assert_array_equal(again.bundle.libraries, b.libraries)
    np.testing.assert_allclose(again.bundle.reference_fractions, b.reference_fractions)
    schema = CellAssignmentSchema(
        (("chr1", 1, 200),),
        ("a",),
        (0,),
        (),
        nonprimary_features=prep.provenance["nonprimary_features"],
    )
    for target in (expr, loaded.to_expression()):
        np.testing.assert_array_equal(schema.project(target).libraries, b.libraries)


def test_mouse_and_imported_alleles_obey_assembly():
    genes, expr = sample(100)
    labels = expr.cell_table(require_barcodes=True)
    mouse = load_cells(expr, labels, genes, genome="mm10")
    assert mouse.grid.chrom == ("chr1", "chrX", "chrY")
    np.testing.assert_array_equal(mouse.libraries, [20, 30])
    alleles = pd.DataFrame(
        dict(
            cell="c1",
            chromosome=["chrM", "KI270711.1", "X"],
            position=1,
            genetic_cm=[None, None, 0.1],
            h1=1,
            h2=2,
        )
    )
    prep = api.preprocess(expr, genes=genes, alleles=alleles)
    assert prep.alleles.chromosomes == ("chrX",)
    np.testing.assert_array_equal(prep.bundle.libraries, [25, 36])


def test_no_primary_depth_is_explicit():
    genes, _ = sample(0)
    expr = ExpressionInput(
        csc_matrix([[0], [100]]), ("a", "mito"), ("c",), [100], ("b",)
    )
    with pytest.raises(ValueError, match="no primary library depth"):
        api.preprocess(expr, genes=genes)


def test_reference_fit_removes_nonprimary_mass_per_profile():
    from barcodecnv.prep.reference import ReferencePanel, fit_reference

    genes, _ = sample(0)
    panel = ReferencePanel(
        "panel",
        "hg38",
        "test",
        ("a", "x", "mito"),
        ("p", "q"),
        np.array([[0.4, 0.2], [0.1, 0.6], [0.5, 0.2]]),
        None,
        {},
    )
    fits = [
        fit_reference(
            panel,
            panel.genes,
            [525, 475, mt],
            genes,
            genome="hg38",
            min_cpm=0,
            method="global",
        )
        for mt in (0, 100000)
    ]
    assert fits[0].weights == fits[1].weights
    assert fits[0].profile == pytest.approx(
        {"a": 0.525, "x": 0.475, "mito": 0}, abs=1e-5
    )
    assert fits[0].audit["fitting_gene_ids"] == ["a", "x"]


@pytest.mark.parametrize("previous", [None, 0.01])
def test_imported_counts_remap_grid_and_recompute_self_reference(previous):
    from dataclasses import replace

    from barcodecnv.io.data import Grid
    from barcodecnv.prep.evidence import prepared_from_bundle, with_self_reference

    genes, expr = sample(1000)
    clean = api.preprocess(expr, genes=genes)
    b = clean.bundle
    # Simulate a legacy bundle with an extra mitochondrial row and the old
    # whole-assay profile. The two cells have very different mitochondrial loads.
    from scipy.sparse import vstack

    legacy = replace(
        b,
        grid=Grid((*b.grid.chrom, "chrMT"), [100] * 5, [100] * 5),
        gene_ids=(*b.gene_ids, "mito"),
        gene_markers=np.arange(5),
        libraries=b.libraries + [1000, 0],
        expression=vstack([b.expression, csc_matrix([[1000, 0]])]),
        reference_fractions=[0.1, 0.1, 0.1, 0.1, 0.5],
    )
    imported = prepared_from_bundle(
        legacy,
        provenance={
            "reference": {"kind": "cohort_self_reference", "pseudocount": previous}
        },
    )
    expected = with_self_reference(clean, pseudocount=previous or 0.0)
    assert imported.bundle.grid.same_as(b.grid)
    np.testing.assert_allclose(
        imported.bundle.reference_fractions, expected.bundle.reference_fractions
    )


def test_imported_physical_links_do_not_bridge_removed_contigs():
    from barcodecnv.prep.evidence import AlleleObservations

    transitions = np.log(np.tile([[0.99, 0.01], [0.01, 0.99]], (4, 1, 1)))
    alleles = AlleleObservations(
        ("a",),
        ("chr1", "chr1", "chrMT", "chrX", "chrX"),
        [100, 200, 100, 100, 200],
        [0.1, 0.2, 0.1, 0.1, 0.2],
        csc_matrix([[1], [2], [3], [4], [5]]),
        csc_matrix((5, 1)),
        np.ones(5),
        transitions,
    )
    filtered = alleles.primary_only("hg38")
    np.testing.assert_array_equal(filtered.h1.toarray().ravel(), [1, 2, 4, 5])
    np.testing.assert_allclose(
        filtered.physical_transitions[[0, 2]], transitions[[0, 3]]
    )
    np.testing.assert_allclose(filtered.physical_transitions[1], np.log(0.5))
