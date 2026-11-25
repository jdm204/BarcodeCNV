"""Exercise public Python workflows without CLI argument objects."""

import json

import numpy as np
import pytest
from test_cli import preprocessing_inputs as preprocessing_inputs
from test_cli import raw_inputs as raw_inputs
from test_reference import write_panel

from barcodecnv import api
from barcodecnv.bundle import read_bundle
from barcodecnv.cli import main
from barcodecnv.evidence import PreparedEvidence


def count_inputs(root):
    return dict(
        matrix=str(root / "10x"),
        lineage_barcodes=root / "cells.tsv",
        genes=root / "genes.tsv",
        reference=root / "reference.tsv",
    )


def test_prepare_signal_infer_match_cli(tmp_path, raw_inputs):
    directory = tmp_path / "prepared"
    prepared = directory / "prepared.h5"
    bundle = api.prepare(**count_inputs(tmp_path), out=directory)
    assert isinstance(bundle, PreparedEvidence)
    np.testing.assert_array_equal(
        read_bundle(prepared).libraries, bundle.bundle.libraries
    )
    diagnostic = api.signal(bundle, out=tmp_path / "signal", permutations=19)
    result = api.infer(
        bundle,
        out=tmp_path / "python",
        options=api.InferenceOptions(
            depth_outlier_probability=0.01,
            calibration_checkpoint=str(tmp_path / "counts-calibration.json"),
        ),
    )
    assert (
        main(
            [
                "infer",
                str(prepared),
                "--out",
                str(tmp_path / "cli"),
                "--depth-outlier-probability",
                "0.01",
            ]
        )
        == 0
    )
    cli_grouping = json.loads((tmp_path / "cli/grouping.json").read_text())
    assert result.method == cli_grouping["method"] == "subclonal_mixture"
    saved = np.load(tmp_path / "cli/calls/posterior.npz")
    np.testing.assert_allclose(saved["probabilities"], result.calls.probabilities)
    assert np.isnan(saved["probabilities"][:, ~saved["assessed"]]).all()
    assert diagnostic.pvalue is not None
    metadata = json.loads((tmp_path / "python/grouping.json").read_text())["metadata"]
    assert metadata["options"]["depth_outlier_probability"] == 0.01
    restored = api.load_prepared(tmp_path / "python/calls/prepared.h5")
    np.testing.assert_array_equal(restored.bundle.libraries, bundle.bundle.libraries)
    with pytest.raises(FileExistsError):
        api.prepare(**count_inputs(tmp_path), out=directory)


def test_run_matches_python_stages_without_parser(
    tmp_path, preprocessing_inputs, monkeypatch
):
    import barcodecnv.cli as cli

    def no_parser():
        pytest.fail("Python workflows must not parse CLI arguments")

    monkeypatch.setattr(cli, "parser", no_parser)
    inputs = dict(
        reference=tmp_path / "reference.tsv",
        resources=api.Resources.from_paths(
            genes=tmp_path / "genes.tsv", genetic_map=tmp_path / "maps"
        ),
        cellsnp_dir=tmp_path / "cellsnp",
        phased_vcf=tmp_path / "phased.vcf.gz",
    )
    evidence = api.DualEvidence(
        api.CountsEvidence(
            api.from_10x(tmp_path / "10x", lineage_barcodes=tmp_path / "cells.tsv")
        ),
        api.BamSource(tmp_path / "cached.bam"),
    )
    prep_options = api.PreprocessingOptions(chromosomes=("1", "2", "3"))
    combined = api.run_pipeline(
        evidence,
        **inputs,
        out=tmp_path / "combined",
        preprocessing=prep_options,
        inference=api.InferenceOptions(),
    )
    prepared = api.preprocess(
        evidence, **inputs, out=tmp_path / "preprocessed", options=prep_options
    )
    staged = api.infer(
        prepared, out=tmp_path / "staged", options=api.InferenceOptions()
    )
    np.testing.assert_array_equal(
        combined.calls.probabilities, staged.calls.probabilities
    )
    np.testing.assert_array_equal(combined.groups, staged.groups)
    assert (
        json.loads((tmp_path / "combined/pipeline.json").read_text())["status"]
        == "complete"
    )


def test_native_dual_pipeline_matches_staged_fit(tmp_path, preprocessing_inputs):
    from barcodecnv.model import Parameters

    inputs = dict(
        reference=tmp_path / "reference.tsv",
        resources=api.Resources.from_paths(
            genes=tmp_path / "genes.tsv", genetic_map=tmp_path / "maps"
        ),
        cellsnp_dir=tmp_path / "cellsnp",
        phased_vcf=tmp_path / "phased.vcf.gz",
    )
    evidence = api.DualEvidence(
        api.CountsEvidence(
            api.from_10x(tmp_path / "10x", lineage_barcodes=tmp_path / "cells.tsv")
        ),
        api.BamSource(tmp_path / "cached.bam"),
    )
    opts = api.CohortInferenceOptions(
        parameters=Parameters(0.05),
        options=api.SharedBoundaryOptions(search_threads=1),
    )
    model = api.HaplotypeCNModel1(depth_family="nb")
    path = tmp_path / "native-pipeline"
    combined = api.run_pipeline(
        evidence,
        model=model,
        out=path,
        preprocessing=api.PreprocessingOptions(chromosomes=("1", "2", "3")),
        inference=opts,
        **inputs,
    )
    saved = api.load_result(path / "inference")
    staged = api.infer_cohort(combined.prepared, model=model, **vars(opts))
    assert staged.domains and staged.converged
    config = tmp_path / "native.json"
    config.write_text(
        json.dumps(
            dict(
                parameters={"alpha": 0.05},
                options={"search_threads": 1},
                model={"type": "HaplotypeCNModel1", "fields": {"depth_family": "nb"}},
            )
        )
    )
    cli_path = tmp_path / "native-cli"
    assert (
        main(
            [
                "run",
                "--evidence",
                "dual",
                *preprocessing_inputs,
                "--seed",
                "899",
                "--cohort-config",
                str(config),
                "--out",
                str(cli_path),
            ]
        )
        == 0
    )
    for result in (combined, saved, api.load_result(cli_path / "inference")):
        assert result.score == staged.score
        np.testing.assert_array_equal(
            result.memberships.group, staged.memberships.group
        )
        for (_, actual, _), (_, expected, _) in zip(
            result.domains, staged.domains, strict=True
        ):
            assert actual.cuts == expected.cuts
            np.testing.assert_array_equal(
                actual.phase_probabilities, expected.phase_probabilities
            )


def test_fit_reference_returns_fit_and_optional_report(tmp_path, raw_inputs):
    panel = tmp_path / "panel"
    fractions = np.r_[np.full(60, 0.002), 0.88]
    write_panel(
        panel, [*[f"g{i}" for i in range(60)], "outside"], np.c_[fractions, fractions]
    )
    inputs = count_inputs(tmp_path)
    inputs.pop("reference")
    fitted = api.fit_reference(**inputs, reference_panel=panel)
    saved = api.fit_reference(**inputs, reference_panel=panel, out=tmp_path / "fit")
    assert fitted.weights == saved.weights
    assert fitted.profile == saved.profile
    assert (tmp_path / "fit/reference.tsv").is_file()
    assert (
        main(
            [
                "fit-reference",
                "--matrix",
                str(inputs["matrix"]),
                "--lineage-barcodes",
                str(inputs["lineage_barcodes"]),
                "--genes",
                str(inputs["genes"]),
                "--reference-panel",
                str(panel),
                "--out",
                str(tmp_path / "cli-fit"),
            ]
        )
        == 0
    )
    assert (tmp_path / "fit/reference.tsv").read_bytes() == (
        tmp_path / "cli-fit/reference.tsv"
    ).read_bytes()


def test_api_failure_raises_and_preserves_snapshot(tmp_path, raw_inputs, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("controlled failure")

    monkeypatch.setattr(api, "fit_shared_boundaries", fail)
    out = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="controlled failure"):
        api.infer(
            api.prepare(**count_inputs(tmp_path)),
            out=out,
            options=api.InferenceOptions(),
        )
    assert (out / "prepared.h5").is_file()
    assert json.loads((out / "run.json").read_text())["status"] == "failed"
    with pytest.raises(TypeError, match="matrix"):
        api.infer(out / "prepared.h5", matrix="unused", out=tmp_path / "mixed")
    assert not (tmp_path / "mixed").exists()


def test_setup_plan_without_writes(tmp_path, capsys):
    from barcodecnv.resources import setup

    config = setup(resource_dir=str(tmp_path), chromosomes=("chr22",), dry_run=True)
    plan = json.loads(capsys.readouterr().out)
    assert list(plan["panels"]) == ["22"]
    assert config == tmp_path / "hg38/config.json"
    assert not config.parent.exists()
    with pytest.raises(ValueError, match="unique"):
        setup(resource_dir=tmp_path, chromosomes=("1", "chr1"), dry_run=True)
