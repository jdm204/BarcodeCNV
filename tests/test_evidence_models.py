"""Independent numerical checks and counts-to-dual workflow boundaries."""

import json
from itertools import product

import numpy as np
import pandas as pd
import pytest
from _helpers import example_bundle
from _helpers import expression_objects as objects
from scipy.special import logsumexp
from scipy.stats import nbinom

from barcodecnv import api
from barcodecnv.calling.depth_controls import DepthOptions
from barcodecnv.calling.model import Parameters
from barcodecnv.calling.workspaces import DepthParameters
from barcodecnv.grouping.grouping_result import CountsCloneGroupingResult
from barcodecnv.io.data import AlleleCounts, GeneCounts, Grid, Loci, PreparedCounts
from barcodecnv.prep.evidence import prepared_from_bundle


@pytest.mark.parametrize(
    "model_type", [api.TotalCNModel3States, api.TotalCNModel6States]
)
@pytest.mark.parametrize("ploidy", [2, 3, 4])
def test_total_cn_marginals_against_enumerated_nb_paths(model_type, ploidy):
    # Independent NB emissions, explicit transition probabilities and enumeration.
    counts = np.array([30, 18, 20])
    pos = np.array([1, 20_000_001, 40_000_001])
    data = PreparedCounts(
        Grid(("chr1",) * 3, pos, pos),
        ("b",),
        GeneCounts([0, 0, 0], [0, 1, 2], counts, [30.0, 30.0, 30.0], [1.0, 1.0, 1.0]),
        AlleleCounts([], [], [], [], []),
        Loci([], [], []),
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


def test_counts_pipeline_never_calls_allele_code_and_exports_only_total_cn(
    tmp_path, monkeypatch
):
    from barcodecnv.calling import workspaces
    from barcodecnv.prep import pipeline

    adata, labels, genes, panel = objects()
    counts = api.CountsEvidence(
        api.from_anndata(adata, lineage_barcodes=labels, library_size_key="total")
    )

    def forbidden(*a, **k):
        pytest.fail("counts pipeline invoked allele fitting/provisioning")

    monkeypatch.setattr(pipeline, "run_bam_preparation", forbidden)
    monkeypatch.setattr(workspaces, "fit_phase_and_dispersion", forbidden)
    monkeypatch.setattr(api.ResourceStore, "ensure", forbidden)
    result = api.run_pipeline(
        counts,
        genes=genes,
        reference_panel=panel,
        model=api.TotalCNModel6States(),
        inference=api.InferenceOptions(),
    )
    assert not list(tmp_path.iterdir())
    assert isinstance(result, CountsCloneGroupingResult)
    assert result.method == "subclonal_mixture"
    for name in ("phase", "hf_features", "haplotype_copy_numbers"):
        assert not hasattr(result.calls, name)
    result.save(tmp_path / "report")
    stage_meta = json.loads((tmp_path / "report/snapshot/calls/stage.json").read_text())
    assert stage_meta["kind"] == "counts"
    assert stage_meta["payload"]["items"]
    assert not (tmp_path / "report/segmentation").exists()
    result.calls.prepared.save(tmp_path / "prepared_out")
    restored = api.load_prepared(tmp_path / "prepared_out/prepared.h5")
    fitted = result.calls.prepared.reference_fit
    assert restored.reference_fit.audit == fitted.audit
    assert restored.reference_fit.weights == fitted.weights
    assert restored.reference_fit.profile == fitted.profile
    pd.testing.assert_frame_equal(restored.reference_fit.panel.metadata, panel.metadata)
    assert not hasattr(restored.reference_fit.panel, "expression")
    import h5py

    with h5py.File(tmp_path / "prepared_out/prepared.h5") as handle:
        assert "expression" not in handle["fitted_reference"]


def test_upgrade_reuses_counts_and_reference_after_disk_roundtrip(
    tmp_path, preprocessing_inputs, monkeypatch
):
    from barcodecnv.prep import pipeline, reference

    adata, labels, genes, panel = objects()
    expression = api.from_anndata(
        adata, lineage_barcodes=labels, library_size_key="total"
    )
    counts = api.CountsEvidence(expression)
    prepared = api.preprocess(counts, genes=genes, reference_panel=panel)
    assert prepared.provenance["software"]["source"]["files"]["api.py"]
    prepared.save(tmp_path / "counts")
    loaded = api.load_prepared(tmp_path / "counts")

    def forbidden(*a, **k):
        pytest.fail("BAM upgrade refitted counts/reference")

    monkeypatch.setattr(reference, "fit_from_expression", forbidden)
    monkeypatch.setattr(pipeline, "_load_counts", forbidden)
    result = api.preprocess(
        api.DualEvidence(counts, api.BamSource(tmp_path / "cached.bam")),
        reuse=loaded,
        resources=api.Resources.from_paths(
            genes=genes,
            genetic_map=tmp_path / "maps",
            snp_vcf=tmp_path / "panel.vcf.gz",
        ),
        options=api.PreprocessingOptions(chromosomes=("1", "2", "3")),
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


@pytest.mark.parametrize("changed", ["counts", "mapping", "libraries", "genes"])
def test_reuse_invalidated_before_native_work(tmp_path, monkeypatch, changed):
    from barcodecnv.prep import pipeline

    adata, labels, genes, panel = objects()
    counts = api.CountsEvidence(
        api.from_anndata(adata, lineage_barcodes=labels, library_size_key="total")
    )
    prepared = api.preprocess(counts, genes=genes, reference_panel=panel)

    def forbidden(*a, **k):
        pytest.fail("invalid reuse reached BAM processing")

    monkeypatch.setattr(pipeline, "run_bam_preparation", forbidden)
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
    updated = api.CountsEvidence(
        api.from_anndata(adata, lineage_barcodes=labels, library_size_key="total")
    )
    with pytest.raises(ValueError, match="reused counts differ"):
        api.preprocess(
            api.DualEvidence(updated, api.BamSource(tmp_path / "absent.bam")),
            reuse=prepared,
            genes=genes,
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
    from barcodecnv.prep import resources
    from barcodecnv.prep import tools as prep_tools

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
        resources, "ensure_panel", lambda root, chrom, *a, **k: panels.append(chrom)
    )
    monkeypatch.setattr(prep_tools, "resolve_resource", lambda path, *a, **k: path)
    store = api.ResourceStore(tmp_path)
    first = api.setup(counts, store=store, chromosomes=("1",))
    assert fetched == [resources.ASSETS["genes"][1]]
    assert not tools and not panels
    contents = first.genes.read_bytes()
    second = api.setup(
        dual, store=store, expression_panel="b-cells-v1", chromosomes=("1",)
    )
    assert second.genes == first.genes and second.genes.read_bytes() == contents
    assert fetched.count(resources.ASSETS["genes"][1]) == 1
    assert fetched.count("b-cells-v1") == 1
    assert tools == [True] and panels == ["1"]
    api.setup(counts, store=store, expression_panel="b-cells-v1", chromosomes=("1",))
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


@pytest.mark.parametrize("ploidy", [3, 4])
def test_counts_cli_selects_requested_catalogue_without_bam(
    tmp_path, raw_inputs, ploidy
):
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
                str(ploidy),
            ]
        )
        == 0
    )
    loaded = api.load_result(out / "inference").calls
    assert type(loaded.model).__name__ == "TotalCNModel3States"
    assert loaded.model.baseline_ploidy == ploidy
    assert loaded.kind == "counts"
    assert loaded.probabilities.shape[-1] == 3


@pytest.mark.parametrize("hf_palette", ["signed", "symmetric"])
@pytest.mark.parametrize("phase", [0.5, float("nan")])
def test_hf_plot_uses_stored_shared_phase(
    tmp_path, raw_inputs, monkeypatch, hf_palette, phase
):
    from matplotlib import pyplot as plt

    prepared = api.preprocess(
        api.from_10x(tmp_path / "10x", lineage_barcodes=tmp_path / "cells.tsv"),
        genes=tmp_path / "genes.tsv",
        reference=tmp_path / "reference.tsv",
        alleles=tmp_path / "alleles.tsv",
    )
    calls = api.fit_shared_boundaries(
        prepared,
        parameters=Parameters(0.1),
        shared_phase=np.full(len(prepared.bundle.loci), phase),
    )
    result = api.group_clones(calls)

    def forbidden(*a, **k):
        pytest.fail("plotting refitted the model")

    monkeypatch.setattr(api, "fit_shared_boundaries", forbidden)
    figure = result.plot_signals(hf_palette=hf_palette, hf_fade_depth=None)
    try:
        hf = next(
            ax
            for ax in figure.axes
            if ax.get_title(loc="left").startswith("Observed haplotype fraction")
        )
        values = np.concatenate(
            [m.get_array().filled(np.nan) for m in hf.collections], axis=1
        )
        if np.isnan(phase):
            assert np.isnan(values).all()
        else:
            assert np.isfinite(values).any()
            np.testing.assert_allclose(values[np.isfinite(values)], 0.5, atol=1e-12)
    finally:
        plt.close(figure)


def test_reuse_preserves_attached_reference_when_no_replacement_requested():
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


def test_with_reference_and_with_self_reference_sync_dual_top_level_provenance():
    from barcodecnv.prep.evidence import (
        is_self_referenced_prepared,
        prepared_from_bundle,
        with_reference,
        with_self_reference,
    )

    bundle = example_bundle()
    dual = prepared_from_bundle(bundle, kind="dual")

    sr = with_self_reference(dual)
    assert is_self_referenced_prepared(sr) is True
    assert sr.provenance["reference"]["kind"] == "cohort_self_reference"
    assert sr.counts.provenance["reference"]["kind"] == "cohort_self_reference"

    ext_ref = {g: 1.0 / len(bundle.gene_ids) for g in bundle.gene_ids}
    restored = with_reference(sr, ext_ref)
    assert is_self_referenced_prepared(restored) is False
    assert restored.provenance["reference"] == restored.counts.provenance["reference"]
    assert restored.provenance["reference"].get("kind") != "cohort_self_reference"

    sr2 = with_self_reference(restored)
    assert is_self_referenced_prepared(sr2) is True
    assert sr2.provenance["reference"]["kind"] == "cohort_self_reference"
    assert (
        sr2.provenance["original_external_reference"]
        == restored.provenance["reference"]
    )


def test_typed_provenance_dataclasses_and_prepared_properties():
    from barcodecnv.core.provenance import (
        ParalogProvenance,
        ReferenceProvenance,
        SexProvenance,
    )
    from barcodecnv.prep.evidence import (
        prepared_from_bundle,
        with_self_reference,
        with_sex_info,
    )

    ref = ReferenceProvenance(
        source="panel_x", kind="external", pseudocount=0.05, profile={"G1": 0.5}
    )
    assert not ref.is_self_reference
    assert ReferenceProvenance.from_dict(ref.to_dict()) == ref

    par = ParalogProvenance(
        applied=True,
        counts_collapsed=True,
        clusters_collapsed=1,
        clusters={"G1": ["G1", "G2"]},
    )
    assert par.has_clusters
    rt_par = ParalogProvenance.from_dict(par.to_dict(include_snp_fields=False))
    assert rt_par is not None
    assert rt_par.has_clusters
    assert rt_par.clusters == {"G1": ["G1", "G2"]}

    sex = SexProvenance(karyotype="X0", sex_option="male", y_present=False)
    assert SexProvenance.from_dict(sex.to_dict()) == sex
    assert SexProvenance.from_dict({}) is None

    dual = prepared_from_bundle(example_bundle(), kind="dual")
    with_sex = with_sex_info(dual, sex)
    assert with_sex.sex_provenance is not None
    assert with_sex.sex_provenance.karyotype == "X0"
    assert with_sex.counts.sex_provenance is not None
    assert with_sex.counts.sex_provenance.karyotype == "X0"

    self_ref = with_self_reference(with_sex, sex_info=sex)
    assert self_ref.is_self_referenced is True
    assert self_ref.reference_provenance is not None
    assert self_ref.reference_provenance.is_self_reference is True
