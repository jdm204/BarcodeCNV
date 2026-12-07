"""User-facing handoffs: resource handles, retained fits and labelled tables."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from test_cli import example_bundle
from test_cli import preprocessing_inputs as preprocessing_inputs
from test_cli import raw_inputs as raw_inputs
from test_expression_api import objects
from test_reference import write_panel

from barcodecnv import api
from barcodecnv.calling.results import SignalResult


def test_setup_handles_feed_staged_workflow(
    tmp_path, preprocessing_inputs, monkeypatch
):
    from barcodecnv.prep import resources as provisioning

    config = tmp_path / "config.json"
    panel_path = tmp_path / "panel"
    adata, labels, _, panel = objects()
    write_panel(panel_path, list(panel.genes), np.repeat(panel.expression, 2, axis=1))
    config.write_text(
        json.dumps(
            dict(
                schema="barcodecnv-resources",
                schema_version=1,
                genome="hg38",
                chromosomes=["1", "2", "3"],
                resources={
                    "genes": "genes.tsv",
                    "genetic_map": "maps",
                },
                expression_panels={"normal": "panel"},
            )
        )
    )
    # Exercise the setup return boundary with an already provisioned fixture cache.
    # This does not test installation or network downloads.
    monkeypatch.setattr(provisioning, "setup", lambda **kwargs: config)
    resources = api.setup(
        api.CountsEvidence(
            api.from_anndata(adata, lineage_barcodes=labels, library_size_key="total")
        ),
        store=api.ResourceStore(tmp_path),
    )
    assert resources.config_path == config
    assert resources.genes == tmp_path / "genes.tsv"
    assert resources.reference_panel is None
    assert resources.expression_panels == {"normal": panel_path}
    assert api.load_resources(config) == resources
    assert len(resources.load_genes()) == 60
    np.testing.assert_array_equal(
        resources.load_reference_panel("normal").expression,
        np.repeat(panel.expression, 2, axis=1),
    )
    expression = api.from_anndata(
        adata, lineage_barcodes=labels, library_size_key="total"
    )
    fitted = api.fit_reference(
        expression,
        genes=resources.genes,
        reference_panel=resources.expression_panels["normal"],
    )
    assert list(fitted.weights.values()) == [0.5, 0.5]
    prepared = api.preprocess(
        api.DualEvidence(
            api.CountsEvidence(expression), api.BamSource(tmp_path / "cached.bam")
        ),
        reference=fitted,
        options=api.PreprocessingOptions(chromosomes=resources.chromosomes),
        cellsnp_dir=tmp_path / "cellsnp",
        phased_vcf=tmp_path / "phased.vcf.gz",
        resources=resources,
    )
    assert prepared.reference_fit is fitted
    assert prepared.provenance["workspace"]["retained"] is False
    fitted.save(tmp_path / "fit")
    saved = pd.read_csv(tmp_path / "fit/weights.tsv", sep="\t")
    assert saved.weight.tolist() == [0.5, 0.5]


def test_count_preparation_retains_new_fit_and_can_export_after_inference(
    tmp_path, monkeypatch
):
    from barcodecnv.prep import reference

    adata, labels, genes, panel = objects()
    expression = api.from_anndata(
        adata, lineage_barcodes=labels, library_size_key="total"
    )
    prepared = api.preprocess(expression, genes=genes, reference_panel=panel)
    assert prepared.reference_fit.weights == {"normal": 1.0}
    assert prepared.provenance["command"] == "preprocess"
    assert prepared.output_directory is None

    def forbidden(*args, **kwargs):
        pytest.fail("consuming/exporting prepared results must not refit the reference")

    monkeypatch.setattr(reference, "fit_from_expression", forbidden)
    result = api.infer(
        prepared,
        options=api.InferenceOptions(),
    )
    assert result.calls.prepared is prepared
    assert result.calls.prepared.reference_fit is prepared.reference_fit
    prepared.save(tmp_path / "prepared")
    result.save(tmp_path / "inferred")
    assert not (tmp_path / "inferred/calls/prepared.h5").exists()
    restored = api.load_prepared(tmp_path / "prepared/prepared.h5")
    assert restored.reference_fit.weights == {"normal": 1.0}
    assert restored.provenance == prepared.provenance
    reloaded = api.load_result(
        tmp_path / "inferred", prepared=tmp_path / "prepared/prepared.h5"
    )
    assert reloaded.calls.prepared.reference_fit.weights == {"normal": 1.0}
    assert reloaded.calls.prepared.provenance == prepared.provenance


@pytest.mark.parametrize("one_barcode", [False, True])
def test_signal_has_inspectable_results_and_exports_without_recomputing(
    tmp_path, monkeypatch, one_barcode
):
    bundle = example_bundle()
    if one_barcode:
        bundle = replace(bundle, barcode_labels=("one",) * len(bundle.cell_ids))
    result = api.signal(bundle, permutations=19)
    assert isinstance(result, SignalResult)
    assert (result.pvalue is None) == one_barcode
    assert result.scores.joint == result.scores.depth + result.scores.allele
    assert result.null_table().columns.tolist() == ["joint", "depth", "allele"]
    assert len(result.null_table()) == (0 if one_barcode else 19)

    def forbidden(*args, **kwargs):
        pytest.fail("plot/save must consume stored permutations")

    monkeypatch.setattr(api, "barcode_signal_test", forbidden)
    figure = result.plot()
    try:
        result.save(tmp_path / "signal")
        assert plt.fignum_exists(figure.number)
        saved = json.loads((tmp_path / "signal/signal.json").read_text())
        assert saved["pvalue"] == result.pvalue
        assert saved["scores"]["joint"] == result.scores.joint
        pd.testing.assert_frame_equal(
            pd.read_csv(tmp_path / "signal/signal_null.csv"),
            result.null_table(),
            check_dtype=False,
        )
    finally:
        plt.close(figure)


def test_labelled_tables_align_with_probability_axes_and_are_owned(tmp_path):
    from barcodecnv.calling.workspaces import DepthParameters
    from barcodecnv.prep.evidence import prepared_from_bundle

    calls = api.fit_shared_boundaries(
        prepared_from_bundle(example_bundle()),
        regions=(("chr1", 0, 10_000_001),),
        parameters=DepthParameters(0.1),
        options=api.SharedBoundaryOptions(centromeres=()),
    )
    result = api.group_clones(calls)
    bundle = calls.prepared.bundle
    members = result.groups_table()
    assert members.barcode.tolist() == list(bundle.barcodes)
    table = calls.barcode_cn_table()
    last = table[table.barcode == bundle.barcodes[-1]]
    assert last.gene.tolist() == list(bundle.gene_ids)
    expected = calls.copy_number_probabilities[-1, bundle.gene_markers] @ np.array(
        calls.model.copy_numbers
    )
    np.testing.assert_allclose(last.expected_total_cn, expected)
    members.loc[:, "group"] = -123
    table.loc[:, "expected_total_cn"] = -123
    assert (result.groups >= 0).all()
    np.testing.assert_allclose(
        calls.barcode_cn_table().iloc[-len(bundle.gene_ids) :].expected_total_cn,
        expected,
    )
    out = result.save(tmp_path / "saved", plots=False, segmentation=True)
    saved = pd.read_csv(
        out / "segmentation/barcode_cn.tsv.gz", sep="\t", dtype={"barcode": str}
    )
    pd.testing.assert_frame_equal(saved, calls.barcode_cn_table(), check_dtype=False)
