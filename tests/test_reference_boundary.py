"""Measurement preparation and reference operations are independently reusable."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from test_cli import preprocessing_inputs as preprocessing_inputs
from test_cli import raw_inputs as raw_inputs
from test_expression_api import objects

from barcodecnv import api
from barcodecnv.depth_controls import DepthOptions
from barcodecnv.evidence import prepared_from_bundle
from barcodecnv.loading import load_cells
from barcodecnv.workspaces import DepthParameters


def inputs():
    adata, labels, genes, panel = objects()
    expression = api.from_anndata(
        adata, lineage_barcodes=labels, library_size_key="total"
    )
    return api.CountsEvidence(expression), genes, panel


def test_preparation_needs_no_reference(tmp_path, monkeypatch):
    from barcodecnv import reference

    counts, genes, _ = inputs()

    def forbidden(*args, **kwargs):
        pytest.fail(
            "measurement-only preparation tried provisioning or reference fitting"
        )

    monkeypatch.setattr(api.ResourceStore, "ensure", forbidden)
    monkeypatch.setattr(reference, "fit_from_expression", forbidden)
    prepared = api.preprocess(counts, genes=genes)
    assert prepared.reference_fit is None
    assert not prepared.bundle.reference_fractions.any()
    prepared.save(tmp_path / "measurements")
    restored = api.load_prepared(tmp_path / "measurements")
    assert restored.provenance == prepared.provenance
    # A partial reference must not remove measurement genes.
    attached = api.with_reference(restored, {restored.bundle.gene_ids[0]: 0.01})
    np.testing.assert_array_equal(
        attached.bundle.expression.toarray(), prepared.bundle.expression.toarray()
    )
    assert attached.bundle.grid.same_as(prepared.bundle.grid)
    assert (
        attached.provenance["preparation_key"] == prepared.provenance["preparation_key"]
    )
    assert not restored.bundle.reference_fractions.any()
    assert attached.output_directory is None


def test_explicit_fit_attach_and_call_match_previous_composition(tmp_path):
    counts, genes, panel = inputs()
    prepared = api.preprocess(counts, genes=genes)
    fitted = api.fit_reference(prepared, reference_panel=panel)
    raw_fit = api.fit_reference(counts.expression, genes=genes, reference_panel=panel)
    assert fitted.profile == raw_fit.profile
    assert fitted.weights == raw_fit.weights
    attached = api.with_reference(prepared, fitted)
    attached.save(tmp_path / "attached")
    restored = api.load_prepared(tmp_path / "attached")
    assert restored.reference_fit.audit == fitted.audit
    assert restored.provenance == attached.provenance
    old_bundle = load_cells(
        counts.expression,
        counts.expression.cell_table(),
        genes,
        reference=fitted.profile,
    )
    options = dict(
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0.1),
        depth_options=DepthOptions(0),
        options=api.SharedBoundaryOptions(centromeres=()),
    )
    before = api.fit_shared_boundaries(prepared_from_bundle(old_bundle), **options)
    after = api.fit_shared_boundaries(prepared, reference=fitted, **options)
    np.testing.assert_allclose(
        after.probabilities[:, after.assessed],
        before.probabilities[:, before.assessed],
        atol=1e-12,
    )
    assert not prepared.bundle.reference_fractions.any()
    with pytest.raises(ValueError, match="requires an external reference"):
        api.fit_shared_boundaries(prepared, **options)


def test_missing_reference_genes_supply_no_depth_likelihood():
    counts, genes, _ = inputs()
    prepared = api.preprocess(counts, genes=genes)
    profile = {prepared.bundle.gene_ids[0]: 0.002}
    expression = prepared.bundle.expression.copy()
    expression.data = expression.data.copy()
    expression[1, :] = 0  # This retained gene is absent from the reference.
    changed = replace(prepared, bundle=replace(prepared.bundle, expression=expression))
    strict_options = dict(
        reference=profile,
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0.1),
        depth_options=DepthOptions(rescue_zero_reference=False),
        options=api.SharedBoundaryOptions(centromeres=()),
    )
    original = api.fit_shared_boundaries(prepared, **strict_options)
    again = api.fit_shared_boundaries(changed, **strict_options)
    np.testing.assert_allclose(
        original.probabilities, again.probabilities, atol=1e-12, equal_nan=True
    )
    rescued = api.fit_shared_boundaries(
        prepared,
        reference=profile,
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0.1),
        depth_options=DepthOptions.cohort_robust(),
        options=api.SharedBoundaryOptions(centromeres=()),
    )
    unexpressed = api.fit_shared_boundaries(
        changed,
        reference=profile,
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0.1),
        depth_options=DepthOptions.cohort_robust(),
        options=api.SharedBoundaryOptions(centromeres=()),
    )
    assert rescued.assessed[1]
    assert not unexpressed.assessed[1]


def test_reference_changes_do_not_invalidate_prepared_counts(monkeypatch):
    counts, genes, panel = inputs()
    prepared = api.preprocess(counts, genes=genes)

    def forbidden(*args, **kwargs):
        pytest.fail("reference replacement repeated measurement preparation")

    monkeypatch.setattr(api, "_load_counts", forbidden)
    attached = api.preprocess(
        counts,
        genes=genes,
        reuse=prepared,
        reference_panel=panel,
        options=api.PreprocessingOptions(reference_min_cpm=3),
    )
    replacement = api.preprocess(
        counts,
        genes=genes,
        reuse=attached,
        reference={g: 0.003 for g in attached.bundle.gene_ids},
    )
    assert replacement.reference_fit is None
    np.testing.assert_allclose(replacement.bundle.reference_fractions, 0.003)
    np.testing.assert_allclose(attached.bundle.reference_fractions, 0.002)
    assert not prepared.bundle.reference_fractions.any()
    assert (
        replacement.provenance["preparation_key"]
        == prepared.provenance["preparation_key"]
    )


def test_reference_free_dual_roundtrip_and_replacement(
    tmp_path, preprocessing_inputs, monkeypatch
):
    counts, genes, panel = inputs()
    prepared = api.preprocess(counts, genes=genes)
    dual = api.preprocess(
        api.DualEvidence(counts, api.BamSource(tmp_path / "cached.bam")),
        reuse=prepared,
        resources=api.Resources.from_paths(genes=genes, genetic_map=tmp_path / "maps"),
        options=api.PreprocessingOptions(chromosomes=("1", "2", "3")),
        cellsnp_dir=tmp_path / "cellsnp",
        phased_vcf=tmp_path / "phased.vcf.gz",
        out=tmp_path / "native",
    )
    loaded = api.load_prepared(tmp_path / "native")
    assert not loaded.bundle.reference_fractions.any()
    np.testing.assert_array_equal(
        loaded.bundle.expression.toarray(), prepared.bundle.expression.toarray()
    )

    def forbidden(*args, **kwargs):
        pytest.fail("reference attachment repeated allele preprocessing")

    monkeypatch.setattr("barcodecnv.preprocessing.preprocess_bam", forbidden)
    fitted = api.fit_reference(loaded, reference_panel=panel)
    attached = api.with_reference(loaded, fitted)
    assert attached.alleles is loaded.alleles
    assert attached.ploidy is loaded.ploidy
    assert attached.output_directory is None
    attached.save(tmp_path / "referenced")
    restored = api.load_prepared(tmp_path / "referenced")
    np.testing.assert_array_equal(
        restored.bundle.h1.toarray(), dual.bundle.h1.toarray()
    )
    assert restored.provenance == attached.provenance
    assert restored.reference_fit.profile == fitted.profile


def test_pipeline_retains_configured_default_panel(monkeypatch):
    counts, genes, panel = inputs()
    resources = api.Resources.from_paths(genes=genes)
    resources = replace(resources, reference_panel=panel)

    def forbidden(*args, **kwargs):
        pytest.fail("configured local pipeline tried provisioning")

    monkeypatch.setattr(api.ResourceStore, "ensure", forbidden)
    result = api.run_pipeline(
        counts,
        resources=resources,
        inference=api.InferenceOptions(),
    )
    assert result.calls.prepared.reference_fit.profile == dict(
        zip(panel.genes, panel.expression[:, 0])
    )


@pytest.mark.parametrize("kind", ["profile", "panel"])
def test_cli_attaches_reference_to_prepared_input(tmp_path, monkeypatch, kind):
    from test_reference import write_panel

    from barcodecnv.cli import main

    counts, genes, panel = inputs()
    prepared = api.preprocess(counts, genes=genes)
    prepared.save(tmp_path / "prepared")
    if kind == "profile":
        path = tmp_path / "reference.tsv"
        pd.DataFrame({"gene": panel.genes, "fraction": panel.expression[:, 0]}).to_csv(
            path, sep="\t", index=False
        )
        flag = "--reference"
    else:
        path = tmp_path / "panel"
        write_panel(path, panel.genes, np.repeat(panel.expression, 2, axis=1))
        flag = "--reference-panel"
    # Exercise parsing/loading/attachment, without repeating the inference suite.
    received = []
    monkeypatch.setattr(
        api, "infer", lambda prepared, **kwargs: received.append(prepared)
    )
    assert (
        main(
            [
                "infer",
                str(tmp_path / "prepared/prepared.h5"),
                flag,
                str(path),
                "--out",
                str(tmp_path / "result"),
            ]
        )
        == 0
    )
    assert received[0].bundle.reference_fractions.sum() > 0
    assert not api.load_prepared(tmp_path / "prepared").bundle.reference_fractions.any()


@pytest.mark.parametrize("profile", [{"absent": 0.2}, {"gene": -1}, {"gene": 2}])
def test_attachment_rejects_unusable_profiles(profile):
    counts, genes, _ = inputs()
    prepared = api.preprocess(counts, genes=genes)
    with pytest.raises(ValueError):
        api.with_reference(prepared, profile)
    assert not prepared.bundle.reference_fractions.any()
