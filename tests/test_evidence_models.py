"""Independent numerical checks and counts-to-dual workflow boundaries."""

import json
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp
from scipy.stats import nbinom
from test_cli import example_bundle
from test_cli import preprocessing_inputs as preprocessing_inputs
from test_cli import raw_inputs as raw_inputs
from test_expression_api import objects
from whole_genome_fixture import WholeGenomeOptions, whole_genome_result

from barcodecnv import api
from barcodecnv.data import AlleleCounts, GeneCounts, Grid, Loci, PreparedCounts
from barcodecnv.depth_controls import DepthOptions
from barcodecnv.evidence import prepared_from_bundle
from barcodecnv.workspaces import DepthParameters


@pytest.mark.parametrize(
    "model_type", [api.TotalCNModel3States, api.TotalCNModel6States]
)
@pytest.mark.parametrize("ploidy", [2, 3])
def test_total_cn_marginals_against_enumerated_nb_paths(model_type, ploidy):
    # Independent NB emissions, explicit transition probabilities and enumeration.
    counts = np.array([30, 18, 20])
    pos = np.array([1, 20_000_001, 40_000_001])
    data = PreparedCounts(
        Grid(("chr1",) * 3, pos, pos),
        ("b",),
        GeneCounts([0, 0, 0], [0, 1, 2], counts, [30.0, 30.0, 30.0], [1.0, 1.0, 1.0]),
        AlleleCounts([], [], [], [], []),
        Loci([], [], [], []),
    )
    model = model_type(baseline_ploidy=ploidy, depth_family="nb")
    got = model.compile(data, depth_options=DepthOptions(0)).infer(DepthParameters(0.1))
    n = len(model.states)
    prior = np.full(n, 0.2 / (n - 1))
    prior[model.copy_numbers.index(ploidy)] = 0.8
    persistence = np.exp(-20_000_000 / 30_000_000)
    transition = (1 - persistence) * np.tile(prior, (n, 1)) + persistence * np.eye(n)
    means = 30 * np.maximum(model.copy_numbers, 0.1) / ploidy
    emission = nbinom.logpmf(counts[:, None], 10, 10 / (10 + means))
    paths = np.array(list(product(range(n), repeat=3)))
    weights = np.array(
        [
            np.log(prior[a])
            + np.log(transition[a, b])
            + np.log(transition[b, c])
            + emission[0, a]
            + emission[1, b]
            + emission[2, c]
            for a, b, c in paths
        ]
    )
    normalizer = logsumexp(weights)
    weights = np.exp(weights - normalizer)
    expected = np.array(
        [[weights[paths[:, t] == state].sum() for state in range(n)] for t in range(3)]
    )
    np.testing.assert_allclose(got.probabilities[0], expected, atol=1e-12)
    np.testing.assert_allclose(got.log_evidence, [normalizer], atol=1e-12)
    np.testing.assert_allclose(got.copy_number_probabilities[0], expected, atol=1e-12)
    assert not hasattr(got, "phase")


@pytest.mark.parametrize("clone_method", ["depth_spectral", "hierarchical"])
def test_counts_pipeline_never_calls_allele_code_and_exports_only_total_cn(
    tmp_path, monkeypatch, clone_method
):
    from barcodecnv import preprocessing, workspaces

    adata, labels, genes, panel = objects()
    counts = api.CountsEvidence(
        api.from_anndata(adata, lineage_barcodes=labels, library_size_key="total")
    )

    def forbidden(*a, **k):
        pytest.fail("counts pipeline invoked allele fitting/provisioning")

    monkeypatch.setattr(preprocessing, "preprocess_bam", forbidden)
    monkeypatch.setattr(workspaces, "fit_phase_and_dispersion", forbidden)
    monkeypatch.setattr(api.ResourceStore, "ensure", forbidden)
    result = api.run_pipeline(
        counts,
        genes=genes,
        reference_panel=panel,
        model=api.TotalCNModel6States(),
        inference=api.InferenceOptions(
            bootstraps=8, extension_bootstraps=8, clone_method=clone_method
        ),
    )
    assert not list(tmp_path.iterdir())
    assert isinstance(result, api.CountsCloneGroupingResult)
    assert result.method == clone_method
    assert result.metadata["options"]["clone_method"] == clone_method
    for name in ("phase", "hf_features", "haplotype_copy_numbers"):
        assert not hasattr(result.calls, name)
    result.save(tmp_path / "report")
    metadata = json.loads((tmp_path / "report/calls/calling.json").read_text())
    assert metadata["kind"] == "counts"
    assert metadata["model"]["type"] == "TotalCNModel6States"
    restored = api.load_prepared(tmp_path / "report/calls/discovery/prepared.h5")
    fitted = result.calls.discovery.prepared.reference_fit
    assert restored.reference_fit.audit == fitted.audit
    assert restored.reference_fit.weights == fitted.weights
    assert restored.reference_fit.profile == fitted.profile
    pd.testing.assert_frame_equal(restored.reference_fit.panel.metadata, panel.metadata)
    np.testing.assert_array_equal(
        restored.reference_fit.panel.expression, panel.expression
    )


def test_upgrade_reuses_counts_and_reference_after_disk_roundtrip(
    tmp_path, preprocessing_inputs, monkeypatch
):
    from barcodecnv import reference

    adata, labels, genes, panel = objects()
    expression = api.from_anndata(
        adata, lineage_barcodes=labels, library_size_key="total"
    )
    counts = api.CountsEvidence(expression)
    prepared = api.preprocess(counts, genes=genes, reference_panel=panel)
    prepared.save(tmp_path / "counts")
    loaded = api.load_prepared(tmp_path / "counts")

    def forbidden(*a, **k):
        pytest.fail("BAM upgrade refitted counts/reference")

    monkeypatch.setattr(reference, "fit_from_expression", forbidden)
    monkeypatch.setattr(api, "_load_counts", forbidden)
    result = api.preprocess(
        api.DualEvidence(counts, api.BamSource(tmp_path / "cached.bam")),
        reuse=loaded,
        resources=api.Resources.from_paths(genes=genes, genetic_map=tmp_path / "maps"),
        options=api.PreprocessingOptions(chromosomes=("1", "2", "3")),
        cellsnp_dir=tmp_path / "cellsnp",
        phased_vcf=tmp_path / "phased.vcf.gz",
    )
    assert result.counts is loaded
    assert result.reference_fit is loaded.reference_fit
    np.testing.assert_array_equal(
        result.bundle.expression.toarray(), loaded.bundle.expression.toarray()
    )
    assert len(result.bundle.loci) == 3
    result.save(tmp_path / "dual")
    restored = api.load_prepared(tmp_path / "dual")
    assert isinstance(restored, api.PreparedDualEvidence)
    np.testing.assert_array_equal(
        restored.bundle.h1.toarray(), result.bundle.h1.toarray()
    )
    assert restored.provenance == result.provenance


@pytest.mark.parametrize(
    "changed", ["counts", "mapping", "libraries", "genes", "reference", "settings"]
)
def test_reuse_invalidated_before_native_work(tmp_path, monkeypatch, changed):
    from barcodecnv import preprocessing

    adata, labels, genes, panel = objects()
    counts = api.CountsEvidence(
        api.from_anndata(adata, lineage_barcodes=labels, library_size_key="total")
    )
    prepared = api.preprocess(counts, genes=genes, reference_panel=panel)

    def forbidden(*a, **k):
        pytest.fail("invalid reuse reached BAM processing")

    monkeypatch.setattr(preprocessing, "preprocess_bam", forbidden)
    monkeypatch.setattr(api.ResourceStore, "ensure", forbidden)
    if changed == "counts":
        adata.X.data[0] += 1
    if changed == "mapping":
        labels.loc[0, "barcode"] = "different"
    if changed == "libraries":
        adata.obs["total"] += 1
    if changed == "genes":
        genes.loc[0, "position"] += 1
    kwargs = {}
    if changed == "reference":
        kwargs["reference"] = {**prepared.reference_fit.profile, "outside": 0.7}
    if changed == "settings":
        kwargs["options"] = api.PreprocessingOptions(reference_min_cpm=3)
    updated = api.CountsEvidence(
        api.from_anndata(adata, lineage_barcodes=labels, library_size_key="total")
    )
    with pytest.raises(ValueError, match="reused counts differ"):
        api.preprocess(
            api.DualEvidence(updated, api.BamSource(tmp_path / "absent.bam")),
            reuse=prepared,
            genes=genes,
            cellsnp_dir=tmp_path / "reused",
            **kwargs,
        )


def test_incompatible_evidence_rejected_before_provisioning(tmp_path, monkeypatch):
    adata, labels, _, _ = objects()
    counts = api.CountsEvidence(
        api.from_anndata(adata, lineage_barcodes=labels, library_size_key="total")
    )

    def forbidden(*a, **k):
        pytest.fail("incompatible model reached provisioning")

    monkeypatch.setattr(api.ResourceStore, "ensure", forbidden)
    for evidence, model, options in (
        (counts, api.HaplotypeCNModel1(), api.InferenceOptions()),
        (
            api.DualEvidence(counts, api.BamSource("absent.bam")),
            api.TotalCNModel3States(),
            api.InferenceOptions(),
        ),
    ):
        with pytest.raises(ValueError, match="requires"):
            api.run_pipeline(
                evidence, model=model, inference=options, out=tmp_path / "out"
            )
        assert not (tmp_path / "out").exists()


def test_incremental_resource_store_preserves_counts_assets(tmp_path, monkeypatch):
    from barcodecnv import preprocessing, resources

    adata, labels, _, _ = objects()
    counts = api.CountsEvidence(
        api.from_anndata(adata, lineage_barcodes=labels, library_size_key="total")
    )
    dual = api.DualEvidence(counts, api.BamSource(tmp_path / "reads.bam"))
    fetched, tools, panels = [], [], []

    def download(url, path, **kwargs):
        if not path.exists():
            fetched.append(path.name)
            path.write_text(url)
        return path

    def expression(root, name):
        p = root / name
        if not p.exists():
            p.mkdir()
            fetched.append(name)
        return p

    monkeypatch.setattr(resources, "download", download)
    monkeypatch.setattr(resources, "ensure_expression_panel", expression)
    monkeypatch.setattr(
        resources, "ensure_tools", lambda *a: tools.append(True) or ({}, {})
    )
    monkeypatch.setattr(resources, "ensure_maps", lambda archive, root: root / "maps")
    monkeypatch.setattr(
        resources, "ensure_panel", lambda root, chrom, *a: panels.append(chrom)
    )
    monkeypatch.setattr(preprocessing, "resolve_resource", lambda path, *a: path)
    store = api.ResourceStore(tmp_path)
    first = api.setup(counts, store=store, chromosomes=("1",))
    assert fetched == [resources.ASSETS["genes"][1], "b-cells-v1"]
    assert not tools and not panels
    contents = first.genes.read_bytes()
    second = api.setup(dual, store=store, chromosomes=("1",))
    assert second.genes == first.genes and second.genes.read_bytes() == contents
    assert fetched.count(resources.ASSETS["genes"][1]) == 1
    assert fetched.count("b-cells-v1") == 1
    assert tools == [True] and panels == ["1"]
    api.setup(counts, store=store, chromosomes=("1",))
    config = json.loads(second.config_path.read_text())
    assert config["chromosomes"] == ["1"] and "phasing_panel" in config["resources"]
    assert tools == [True] and panels == ["1"]
    assert second.cache_root == tmp_path


def test_dual_and_counts_saved_inputs_select_different_defaults(tmp_path):
    data = example_bundle()
    for kind in ("dual", "counts"):
        prepared_from_bundle(data, kind=kind).save(tmp_path / kind)
        restored = api.load_prepared(tmp_path / kind)
        assert restored.kind == kind
        assert api._model_for(restored, None).evidence_kind == kind


def test_counts_cli_selects_requested_catalogue_without_bam(tmp_path, raw_inputs):
    from barcodecnv.cli import main

    out = tmp_path / "count-cli"
    assert (
        main(
            [
                "run",
                "--evidence",
                "counts",
                "--matrix",
                str(tmp_path / "10x"),
                "--lineage-barcodes",
                str(tmp_path / "cells.tsv"),
                "--genes",
                str(tmp_path / "genes.tsv"),
                "--reference",
                str(tmp_path / "reference.tsv"),
                "--out",
                str(out),
                "--model",
                "total-cn-3",
                "--baseline-ploidy",
                "3",
                "--bootstraps",
                "20",
                "--extension-bootstraps",
                "16",
            ]
        )
        == 0
    )
    metadata = json.loads((out / "inference/calls/calling.json").read_text())
    assert metadata["model"]["type"] == "TotalCNModel3States"
    assert metadata["model"]["baseline_ploidy"] == 3
    assert metadata["kind"] == "counts"
    assert (
        np.load(out / "inference/calls/posterior.npz")["probabilities"].shape[-1] == 3
    )
    assert not (out / "inference/calls/discovery/shared_phase.npy").exists()


@pytest.mark.parametrize("hf_palette", ["signed", "symmetric"])
def test_hf_plot_and_loh_summary_use_stored_fit_when_refinement_disabled(
    tmp_path, raw_inputs, monkeypatch, hf_palette
):
    from matplotlib import pyplot as plt

    prepared = api.prepare(
        matrix=tmp_path / "10x",
        lineage_barcodes=tmp_path / "cells.tsv",
        genes=tmp_path / "genes.tsv",
        reference=tmp_path / "reference.tsv",
        alleles=tmp_path / "alleles.tsv",
    )
    result = whole_genome_result(
        prepared,
        options=WholeGenomeOptions(
            bootstraps=20, draws=16, skip_signal=True, hf_refinement=False
        ),
    )
    assert result.hf_features is None

    def forbidden(*a, **k):
        pytest.fail("plotting refitted the model")

    monkeypatch.setattr("barcodecnv.workflow.run_pbpc", forbidden)
    figure = result.plot_hf(hf_palette=hf_palette)
    try:
        values = np.concatenate(
            [m.get_array().filled(np.nan) for m in figure.axes[0].collections], axis=1
        )
        np.testing.assert_allclose(
            values, 0.5, atol=1e-12
        )  # Exactly balanced observed alleles.
    finally:
        plt.close(figure)
    table = result.loh_table(barcode="00")
    expected = sum(
        result.allele_copy_probabilities[0, :, i]
        for i, (a, b) in enumerate(result.allele_copy_states)
        if a + b > 0 and min(a, b) == 0
    )
    np.testing.assert_allclose(table.p_loh, expected)


def test_reuse_inherits_reference_settings_when_options_omitted():
    adata, labels, genes, panel = objects()
    counts = api.CountsEvidence(
        api.from_anndata(adata, lineage_barcodes=labels, library_size_key="total")
    )
    prepared = api.preprocess(
        counts,
        genes=genes,
        reference_panel=panel,
        options=api.PreprocessingOptions(reference_min_cpm=3),
    )
    assert api.preprocess(counts, reuse=prepared, genes=genes) is prepared


def test_observed_hf_preserves_absolute_fraction_and_missing_coverage():
    from types import SimpleNamespace

    from scipy.sparse import csr_matrix

    from barcodecnv.haplotypes import observed_hf

    bundle = SimpleNamespace(
        grid=SimpleNamespace(chrom=np.array(["chr1", "chr1"])),
        loci=pd.DataFrame({"marker": [0, 1], "position": [1_000_000, 3_000_000]}),
        h1=csr_matrix([[8, 2, 0], [4, 1, 0]]),
        h2=csr_matrix([[2, 8, 0], [1, 4, 0]]),
        het=np.ones(2),
        membership=np.arange(3),
        barcodes=("a", "b", "empty"),
    )
    fractions = observed_hf(bundle, np.ones(2))["x"]
    np.testing.assert_allclose(fractions, [[0.8, 0.2, np.nan]] * 2)
    reflected = observed_hf(bundle, np.zeros(2))["x"]
    np.testing.assert_allclose(reflected, 1 - fractions)
