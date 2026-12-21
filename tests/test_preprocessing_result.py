"""Preprocessing audit must survive temporary cleanup and later inference export."""

import json
from pathlib import Path

import pytest
from _helpers import expression_objects as objects

from barcodecnv import api
from barcodecnv.prep.evidence import PreparedEvidence
from barcodecnv.prep.ploidy import PloidyEstimate


@pytest.mark.parametrize("persistent", [False, True])
def test_context_survives_preprocessing_inference_and_delayed_export(
    tmp_path, preprocessing_inputs, monkeypatch, persistent
):
    from barcodecnv.prep import pipeline, reference

    adata, labels, genes, panel = objects()
    expression = api.from_anndata(
        adata, lineage_barcodes=labels, library_size_key="total"
    )
    prepared = api.preprocess(
        api.DualEvidence(
            api.CountsEvidence(expression), api.BamSource(tmp_path / "cached.bam")
        ),
        reference_panel=panel,
        phased_vcf=tmp_path / "phased.vcf.gz",
        out=tmp_path / "work" if persistent else None,
        resources=api.Resources.from_paths(
            genes=genes,
            genetic_map=tmp_path / "maps",
            snp_vcf=tmp_path / "panel.vcf.gz",
        ),
        options=api.PreprocessingOptions(chromosomes="1,2,3"),
    )
    assert isinstance(prepared, PreparedEvidence)
    assert isinstance(prepared.ploidy, PloidyEstimate)
    assert prepared.ploidy.metadata["bin_width"] == 100_000_000
    assert prepared.measured_alleles is not None
    assert prepared.allele_derivation is not None
    assert prepared.measured_alleles.cell_ids == prepared.bundle.cell_ids
    original = prepared.provenance
    workspace = Path(original["workspace"]["path"])
    assert workspace.exists() == persistent
    assert original["workspace"]["retained"] == persistent
    assert prepared.output_directory == (workspace if persistent else None)
    assert prepared.reference_fit.weights == {"normal": 1.0}
    assert original["inputs"]["matrix"]["selected_cells"] == 160
    assert original["arguments"]["seed"] == 42
    assert original["status"] == "complete"
    conventions = original["allele_preparation"]
    assert conventions["counting_source"] == "bcnv-allele-counter"
    assert conventions["counting_settings"] is not None
    assert conventions["pooled_filters"] is None
    assert "default_phase_probability" not in conventions
    assert original["allele_qc"]["cells"] == 160

    def forbidden(*args, **kwargs):
        pytest.fail(
            "retaining or exporting provenance must not rerun preprocessing/reference fitting"
        )

    monkeypatch.setattr(pipeline, "run_bam_preparation", forbidden)
    monkeypatch.setattr(reference, "fit_from_expression", forbidden)
    result = api.infer(
        prepared,
        out=tmp_path / "immediate" if persistent else None,
        options=api.InferenceOptions(),
    )
    assert result.calls.prepared is prepared
    assert result.calls.prepared.bundle is prepared.bundle
    assert result.calls.prepared.reference_fit is prepared.reference_fit
    if persistent:
        assert not (tmp_path / "immediate/calls/prepared.h5").exists()
        reloaded = api.load_result(tmp_path / "immediate", prepared=prepared)
        assert reloaded.calls.prepared.provenance == original
        assert reloaded.calls.prepared.reference_fit.weights == {"normal": 1.0}
    monkeypatch.setattr(api, "fit_shared_boundaries", forbidden)
    exported = result.save(tmp_path / "exported")
    assert not (exported / "calls/prepared.h5").exists()
    saved = prepared.save(tmp_path / "prepared-export")
    assert (saved / "prepared.h5").is_file()
    restored = api.load_prepared(saved / "prepared.h5")
    assert restored.provenance == original
    assert restored.measured_alleles.records == prepared.measured_alleles.records
    assert (restored.measured_alleles.alt != prepared.measured_alleles.alt).nnz == 0
    assert (
        restored.allele_derivation.het_source == prepared.allele_derivation.het_source
    )
    assert restored.ploidy.metadata == prepared.ploidy.metadata
    assert restored.ploidy.votes == prepared.ploidy.votes
    assert restored.reference_fit.audit == prepared.reference_fit.audit
    assert restored.reference_fit.weights == {"normal": 1.0}
    assert (saved / "allele_cell_qc.tsv").is_file()
    assert json.loads((saved / "preprocessing.json").read_text()) == original
    assert prepared.provenance["workspace"]["retained"] == persistent
    assert not (
        saved / "infer.sh"
    ).exists()  # No fake claim that native processing was rerun.
    with pytest.raises(FileExistsError):
        prepared.save(saved)


@pytest.mark.parametrize("fail_inference", [False, True])
def test_run_without_out_cleans_workspace_before_inference(
    tmp_path, preprocessing_inputs, monkeypatch, fail_inference
):
    adata, labels, genes, panel = objects()
    expression = api.from_anndata(
        adata, lineage_barcodes=labels, library_size_key="total"
    )
    original_infer = api.infer
    observed = []
    before = set(tmp_path.rglob("*"))
    monkeypatch.chdir(tmp_path)

    def inspect_infer(prepared, **kwargs):
        observed.append(prepared)
        assert kwargs["out"] is None
        assert prepared.output_directory is None
        assert not Path(prepared.provenance["workspace"]["path"]).exists()
        assert prepared.provenance["workspace"]["retained"] is False
        if fail_inference:
            raise RuntimeError("controlled inference failure after cleanup")
        return original_infer(prepared, **kwargs)

    monkeypatch.setattr(api, "infer", inspect_infer)
    options = dict(
        reference_panel=panel,
        resources=api.Resources.from_paths(
            genes=genes,
            genetic_map=tmp_path / "maps",
            snp_vcf=tmp_path / "panel.vcf.gz",
        ),
        preprocessing=api.PreprocessingOptions(chromosomes=("1", "2", "3")),
        phased_vcf=tmp_path / "phased.vcf.gz",
        inference=api.InferenceOptions(),
    )
    if fail_inference:
        with pytest.raises(RuntimeError, match="controlled inference failure"):
            api.run_pipeline(
                api.DualEvidence(
                    api.CountsEvidence(expression),
                    api.BamSource(tmp_path / "cached.bam"),
                ),
                **options,
            )
    else:
        result = api.run_pipeline(
            api.DualEvidence(
                api.CountsEvidence(expression), api.BamSource(tmp_path / "cached.bam")
            ),
            **options,
        )
        assert result.calls.prepared is observed[0]
        assert result.calls.prepared.reference_fit.weights == {"normal": 1.0}
        assert result.calls.probabilities.shape[0] == 8
    assert len(observed) == 1
    assert set(tmp_path.rglob("*")) == before


def test_postprocessing_failure_does_not_publish_native_intermediate(
    tmp_path, preprocessing_inputs, monkeypatch
):
    from barcodecnv.prep import pipeline

    adata, labels, genes, _ = objects()
    expression = api.from_anndata(
        adata, lineage_barcodes=labels, library_size_key="total"
    )

    def fail(*args, **kwargs):
        assert not (tmp_path / "failed-work/prepared.h5").exists()
        raise RuntimeError("injected ploidy failure")

    monkeypatch.setattr(pipeline, "estimate_ploidy", fail)
    with pytest.raises(RuntimeError, match="injected ploidy"):
        api.preprocess(
            api.DualEvidence(
                api.CountsEvidence(expression), api.BamSource(tmp_path / "cached.bam")
            ),
            phased_vcf=tmp_path / "phased.vcf.gz",
            out=tmp_path / "failed-work",
            resources=api.Resources.from_paths(
                genes=genes,
                genetic_map=tmp_path / "maps",
                snp_vcf=tmp_path / "panel.vcf.gz",
            ),
            options=api.PreprocessingOptions(chromosomes="1,2,3"),
        )
    assert not (tmp_path / "failed-work/prepared.h5").exists()
    status = json.loads((tmp_path / "failed-work/preprocessing.json").read_text())
    assert status["status"] == "failed"
    assert "injected ploidy failure" in status["error"]
