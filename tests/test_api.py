"""Exercise public Python workflows without CLI argument objects."""

import json

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from _helpers import _synthetic_dual_bundle, write_panel
from scipy.sparse import csc_matrix

import barcodecnv as bc
from barcodecnv import (
    HaplotypeCNModelLarge,
    InferenceOptions,
    api,
    infer,
    with_reference,
)
from barcodecnv.cli import main
from barcodecnv.io.bundle import read_bundle
from barcodecnv.prep.evidence import PreparedEvidence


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
    inputs = count_inputs(tmp_path)
    expr = api.from_10x(inputs["matrix"], lineage_barcodes=inputs["lineage_barcodes"])
    bundle = api.preprocess(
        expr,
        genes=inputs["genes"],
        reference=inputs["reference"],
        out=directory,
    )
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
    cli_summary = json.loads((tmp_path / "cli/summary.json").read_text())
    assert result.method == cli_summary["method"] == "subclonal_mixture"
    assert not (tmp_path / "cli/segmentation").exists()
    cli_loaded = api.load_result(tmp_path / "cli")
    np.testing.assert_allclose(
        cli_loaded.calls.probabilities, result.calls.probabilities
    )
    assert np.isnan(cli_loaded.calls.probabilities[:, ~cli_loaded.calls.assessed]).all()
    assert diagnostic.pvalue is not None
    metadata = json.loads((tmp_path / "python/summary.json").read_text())["metadata"]
    assert metadata["options"]["depth_outlier_probability"] == 0.01
    assert not (tmp_path / "python/segmentation").exists()
    reloaded = api.load_result(tmp_path / "python", prepared=prepared)
    np.testing.assert_array_equal(
        reloaded.calls.prepared.bundle.libraries, bundle.bundle.libraries
    )
    with pytest.raises(FileExistsError):
        api.preprocess(
            expr,
            genes=inputs["genes"],
            reference=inputs["reference"],
            out=directory,
        )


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
            genes=tmp_path / "genes.tsv",
            genetic_map=tmp_path / "maps",
            snp_vcf=tmp_path / "panel.vcf.gz",
        ),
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
    inputs = count_inputs(tmp_path)
    expr = api.from_10x(inputs["matrix"], lineage_barcodes=inputs["lineage_barcodes"])
    with pytest.raises(RuntimeError, match="controlled failure"):
        api.infer(
            api.preprocess(expr, genes=inputs["genes"], reference=inputs["reference"]),
            out=out,
            options=api.InferenceOptions(),
        )
    assert (out / "prepared.h5").is_file()
    assert json.loads((out / "run.json").read_text())["status"] == "failed"
    with pytest.raises(TypeError, match="matrix"):
        api.infer(out / "prepared.h5", matrix="unused", out=tmp_path / "mixed")
    assert not (tmp_path / "mixed").exists()


def test_setup_plan_without_writes(tmp_path, capsys):
    from barcodecnv.prep.resources import setup

    config = setup(resource_dir=str(tmp_path), chromosomes=("chr22",), dry_run=True)
    plan = json.loads(capsys.readouterr().out)
    assert list(plan["panels"]) == ["22"]
    assert config == tmp_path / "hg38/config.json"
    assert not config.parent.exists()
    with pytest.raises(ValueError, match="unique"):
        setup(resource_dir=tmp_path, chromosomes=("1", "chr1"), dry_run=True)


def test_inference_options_single_owner_merging_and_conflict_rejection():
    from barcodecnv import SharedBoundaryOptions, SubclonalMixtureOptions

    # Thread-only override in grouping_options must preserve top-level reference_mode & placement_odds
    opts = InferenceOptions(
        reference_mode="self",
        placement_odds=33.0,
        grouping_options=SubclonalMixtureOptions(threads=2),
    )
    g_opts = opts.resolved_grouping_options()
    assert g_opts.reference_mode == "self"
    assert g_opts.placement_odds == pytest.approx(33.0)
    assert g_opts.threads == 2

    # Non-conflicting boundary_options override preserves top-level boundary_penalty
    b_combined = InferenceOptions(
        boundary_penalty=7.5,
        boundary_options=SharedBoundaryOptions(max_boundaries=12),
    )
    b_opts = b_combined.resolved_boundary_options()
    assert b_opts.boundary_penalty == pytest.approx(7.5)
    assert b_opts.max_boundaries == 12

    # Matching explicit settings on both levels are accepted
    matched = InferenceOptions(
        reference_mode="self",
        grouping_options=SubclonalMixtureOptions(reference_mode="self", threads=2),
    )
    assert matched.resolved_grouping_options().reference_mode == "self"

    # Conflicting settings raise ValueError immediately
    with pytest.raises(ValueError, match="Conflicting 'reference_mode'"):
        InferenceOptions(
            reference_mode="self",
            grouping_options=SubclonalMixtureOptions(reference_mode="external"),
        )
    with pytest.raises(ValueError, match="Conflicting 'placement_odds'"):
        InferenceOptions(
            placement_odds=33.0,
            grouping_options=SubclonalMixtureOptions(placement_odds=5.0),
        )
    with pytest.raises(ValueError, match="Conflicting 'boundary_penalty'"):
        InferenceOptions(
            boundary_penalty=7.5,
            boundary_options=SharedBoundaryOptions(boundary_penalty=3.0),
        )

    # End-to-end: thread-only grouping_options executes self-ref & logs requested="self"
    prep_ext = _synthetic_dual_bundle(seed=121)
    res = infer(
        prep_ext,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            reference_mode="self",
            placement_odds=33.0,
            shared_phase=False,
            likelihood_threads=2,
            grouping_options=SubclonalMixtureOptions(threads=2, restarts=1),
        ),
    )
    assert res.metadata["resolved"]["reference_mode_requested"] == "self"
    assert res.metadata["resolved"]["reference_mode_used"] == "self"
    assert res.metadata["options"]["placement_odds"] == pytest.approx(33.0)

    # Run metadata derives reference_mode_requested from grouping_options when set there
    res_nested = infer(
        prep_ext,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            shared_phase=False,
            likelihood_threads=2,
            grouping_options=SubclonalMixtureOptions(
                reference_mode="self", threads=2, restarts=1
            ),
        ),
    )
    assert res_nested.metadata["resolved"]["reference_mode_requested"] == "self"
    assert res_nested.metadata["resolved"]["reference_mode_used"] == "self"


def test_save_propagates_clone_state_errors_and_records_skip_reason(
    tmp_path, monkeypatch
):
    from dataclasses import replace

    prep = with_reference(_synthetic_dual_bundle(seed=122), "self")
    res = infer(
        prep,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            shared_phase=False, search_threads=2, likelihood_threads=2
        ),
    )

    # 1. Unexpected failure in call_clone_states must propagate instead of being swallowed
    def boom(*args, **kwargs):
        raise RuntimeError("clone state calculation failed")

    unpopulated = replace(res, subclonal_states=None, composed_clone_states=None)
    monkeypatch.setattr(unpopulated, "call_clone_states", boom)
    with pytest.raises(RuntimeError, match="clone state calculation failed"):
        unpopulated.save(tmp_path / "failing_save", plots=False)

    monkeypatch.undo()
    # 2. Assigned grouping writes subclonal_states.tsv and records status="written"
    ok_dir = tmp_path / "ok_save"
    res.save(ok_dir, plots=False)
    assert (ok_dir / "subclonal_states.tsv").exists()
    ok_meta = json.loads((ok_dir / "summary.json").read_text())
    assert ok_meta["subclonal_states"]["status"] == "written"
    assert ok_meta["subclonal_states"]["path"] == "subclonal_states.tsv"
    assert ok_meta["subclonal_states"]["n_regions"] >= 1

    # 3. Grouping with no assigned barcodes skips clone/subclonal states and records reason
    unassigned = replace(
        res,
        groups=np.zeros_like(res.groups),
        subclonal_states=None,
        composed_clone_states=None,
    )
    skip_dir = tmp_path / "unassigned_save"
    unassigned.save(skip_dir, plots=False)
    assert not (skip_dir / "subclonal_states.tsv").exists()
    assert not (skip_dir / "clone_states.tsv").exists()
    skip_meta = json.loads((skip_dir / "summary.json").read_text())
    assert skip_meta["subclonal_states"] == {
        "status": "skipped",
        "reason": "no_assigned_barcodes",
    }
    assert skip_meta["clone_states"] == {
        "status": "skipped",
        "reason": "no_assigned_barcodes",
    }


def test_python_quickstart_examples_are_executable(tmp_path):
    import pandas as pd

    import barcodecnv as bc

    prep = with_reference(_synthetic_dual_bundle(seed=123), "self")
    out = tmp_path / "quickstart_results"
    result = bc.infer(
        prep,
        model=bc.HaplotypeCNModelLarge(baseline_ploidy=2),
        options=bc.InferenceOptions(
            shared_phase=False, search_threads=2, likelihood_threads=2
        ),
        out=out,
    )
    groups = result.groups_table()
    edges = result.tree_edges_table()
    events = result.calls.events_table()
    clone_states = result.call_clone_states()

    # Build a small 1-based gene annotation matching the bundle's genes and run gene_table()
    b = prep.bundle
    genes_df = pd.DataFrame(
        {
            "chromosome": [b.grid.chrom[i] for i in b.gene_markers],
            "start": [int(b.grid.start[i]) + 1 for i in b.gene_markers],
            "end": [int(b.grid.end[i]) for i in b.gene_markers],
            "gene": list(b.gene_ids),
            "gene_name": list(b.gene_ids),
        }
    )
    clone_genes = clone_states.gene_table(genes_df)

    assert len(groups) == 6
    assert isinstance(edges, pd.DataFrame)
    assert isinstance(events, pd.DataFrame)
    assert not clone_genes.empty

    fig_sig = result.plot_signals()
    fig_cs = clone_states.plot()
    try:
        assert fig_sig is not None
        assert fig_cs is not None
        if not edges.empty:
            fig_tree = result.plot_tree()
            try:
                assert fig_tree is not None
            finally:
                plt.close(fig_tree)
    finally:
        plt.close(fig_sig)
        plt.close(fig_cs)

    reloaded = bc.load_result(out)
    assert len(reloaded.groups_table()) == 6


def test_call_boundaries_plus_group_clones_reproduces_infer_for_dual_and_counts(
    tmp_path,
):
    import pandas as pd

    import barcodecnv as bc

    prep_dual = with_reference(_synthetic_dual_bundle(seed=124), "self")
    prep_counts = prep_dual.counts

    for kind, prep, model in (
        ("dual", prep_dual, bc.HaplotypeCNModelLarge(baseline_ploidy=2)),
        ("counts", prep_counts, bc.TotalCNModel3States(baseline_ploidy=2)),
    ):
        opts = bc.InferenceOptions(
            seed=7311,
            search_threads=2,
            likelihood_threads=2,
        )
        direct = bc.infer(prep, model=model, options=opts)
        calls = bc.call_boundaries(
            prep, model=model, options=opts, out=tmp_path / f"calls_{kind}"
        )
        split = bc.group_clones(calls, options=opts.resolved_grouping_options())

        pd.testing.assert_frame_equal(
            calls.boundaries, direct.calls.boundaries, check_like=False
        )
        pd.testing.assert_frame_equal(
            calls.segments, direct.calls.segments, check_like=False
        )
        np.testing.assert_array_equal(split.groups, direct.groups)
        pd.testing.assert_frame_equal(split.groups_table(), direct.groups_table())
        pd.testing.assert_frame_equal(
            split.tree_edges_table(), direct.tree_edges_table()
        )
        pd.testing.assert_frame_equal(
            split.call_clone_states().table(), direct.call_clone_states().table()
        )
        # Dual call_boundaries matches infer()'s shared-phase and decoupled Stage 1
        if kind == "dual":
            assert calls.metadata["resolved"]["stage1_mode"] == "decoupled_self_ref"
            assert calls.metadata["resolved"]["shared_phase_used"] is False
            assert direct.metadata["resolved"]["shared_phase_used"] is True
            pd.testing.assert_frame_equal(
                split.phase_states_table(), direct.phase_states_table()
            )
            pd.testing.assert_frame_equal(
                split.phase_edges_table(), direct.phase_edges_table()
            )
        reloaded_calls = bc.load_result(tmp_path / f"calls_{kind}")
        pd.testing.assert_frame_equal(reloaded_calls.segments, calls.segments)


def test_run_pipeline_resume_counts_does_not_create_output_dir(tmp_path):
    x = csc_matrix(np.array([[10.0, 20.0], [15.0, 25.0]]))
    adata = ad.AnnData(
        X=x,
        obs=pd.DataFrame({"bc": ["B1", "B2"]}, index=["c1", "c2"]),
        var=pd.DataFrame(index=["G1", "G2"]),
    )
    expr = bc.from_anndata(adata, lineage_barcodes="bc")
    out_dir = tmp_path / "should_not_exist"
    with pytest.raises(ValueError, match="BAM dual evidence"):
        bc.run_pipeline(bc.CountsEvidence(expr), out=out_dir, resume=True)
    assert not out_dir.exists()


def test_explicit_default_conflicts_are_detected_without_leakage(tmp_path):
    import copy
    from dataclasses import asdict, fields, replace

    # Outer alias fields default to None ("inherit") so resolve helpers inherit inner configs
    default_inf = bc.InferenceOptions()
    assert default_inf.reference_mode is None
    assert default_inf.seed is None
    assert default_inf.boundary_penalty is None

    # Explicit top-level defaults conflict with explicit non-default nested overrides
    with pytest.raises(ValueError, match="Conflicting 'reference_mode'"):
        bc.InferenceOptions(
            reference_mode="auto",
            grouping_options=bc.SubclonalMixtureOptions(reference_mode="self"),
        )
    with pytest.raises(ValueError, match="Conflicting 'search_threads'"):
        bc.InferenceOptions(
            search_threads=8,
            grouping_options=bc.SubclonalMixtureOptions(threads=2),
        )
    with pytest.raises(ValueError, match="Conflicting 'boundary_penalty'"):
        bc.InferenceOptions(
            boundary_penalty=5.0,
            boundary_options=bc.SharedBoundaryOptions(boundary_penalty=8.0),
        )

    # Outer non-default overrides inner defaults consistently (including full-kwarg constructors)
    overridden = bc.InferenceOptions(
        reference_mode="self",
        grouping_options=bc.SubclonalMixtureOptions(threads=2),
    )
    assert overridden.resolved_grouping_options().reference_mode == "self"
    assert overridden.resolved_grouping_options().threads == 2

    # Matching explicit values on both levels are accepted cleanly
    matched = bc.InferenceOptions(
        reference_mode="auto",
        grouping_options=bc.SubclonalMixtureOptions(reference_mode="auto"),
    )
    assert matched.resolved_grouping_options().reference_mode == "auto"

    # PreprocessingOptions <-> ParalogOptions conflicts and collapse_coregulated cascade
    with pytest.raises(ValueError, match="Conflicting 'collapse_paralogs'"):
        bc.PreprocessingOptions(
            collapse_paralogs=True,
            paralogs=bc.ParalogOptions(collapse_tandem=False),
        )
    merged_par = bc.PreprocessingOptions(
        collapse_paralogs=False,
        paralogs=bc.ParalogOptions(snp_pad_bp=10_000),
    ).paralog_options()
    assert merged_par.collapse_tandem is False
    assert merged_par.collapse_coregulated is False
    assert merged_par.snp_pad_bp == 10_000

    # Equivalent constructors & edits behave identically (Finding 4)
    base = bc.InferenceOptions(
        reference_mode="self",
        grouping_options=bc.SubclonalMixtureOptions(threads=2),
    )
    updated = replace(base, seed=99)
    assert updated.seed == 99
    assert updated.resolved_grouping_options().reference_mode == "self"
    assert updated.resolved_grouping_options().threads == 2

    nested_only = bc.InferenceOptions(
        grouping_options=bc.SubclonalMixtureOptions(reference_mode="self")
    )
    full_kwargs = {
        f.name: getattr(nested_only, f.name)
        for f in fields(bc.InferenceOptions)
        if f.init
    }
    full_kwargs["reference_mode"] = "auto"
    for fn in (
        lambda: replace(nested_only, reference_mode="auto"),
        lambda: copy.replace(nested_only, reference_mode="auto"),
        lambda: bc.InferenceOptions(**full_kwargs),
    ):
        with pytest.raises(ValueError, match="Conflicting 'reference_mode'"):
            fn()

    serialized = asdict(updated)
    assert "_explicit_fields" not in serialized
    assert "_explicit_fields" not in serialized["grouping_options"]

    # Nested grouping_options.reference_mode="external" is checked during run_pipeline preflight
    x = csc_matrix(np.array([[10.0, 20.0], [15.0, 25.0]]))
    adata = ad.AnnData(
        X=x,
        obs=pd.DataFrame({"bc": ["B1", "B2"]}, index=["c1", "c2"]),
        var=pd.DataFrame(index=["G1", "G2"]),
    )
    expr = bc.from_anndata(adata, lineage_barcodes="bc")
    out_dir = tmp_path / "preflight_should_not_exist"
    with pytest.raises(ValueError, match="reference_mode='external'"):
        bc.run_pipeline(
            bc.CountsEvidence(expr),
            out=out_dir,
            inference=bc.InferenceOptions(
                grouping_options=bc.SubclonalMixtureOptions(reference_mode="external")
            ),
        )
    assert not out_dir.exists()


def test_fit_reference_config_validates_genome_build(tmp_path):
    """Passing a mismatched genome build via fit_reference(config=...) raises cleanly."""
    from _helpers import write_panel

    panel = tmp_path / "panel"
    genes = tuple(f"G{i}" for i in range(1, 5))
    write_panel(panel, genes, np.full((4, 2), 0.25))
    genes_tsv = tmp_path / "genes.tsv"
    pd.DataFrame(
        {
            "gene": genes,
            "chromosome": ["chr1"] * 4,
            "start": [100, 200, 300, 400],
            "end": [150, 250, 350, 450],
        }
    ).to_csv(genes_tsv, sep="\t", index=False)
    cfg = tmp_path / "config_hg19.json"
    cfg.write_text(
        json.dumps({"genome": "hg19", "resources": {"genes": str(genes_tsv)}})
    )
    adata = ad.AnnData(
        X=csc_matrix(np.full((4, 4), 25.0)),
        obs=pd.DataFrame(
            {"bc": ["B1", "B1", "B2", "B2"]}, index=["c1", "c2", "c3", "c4"]
        ),
        var=pd.DataFrame(index=list(genes)),
    )
    expr = bc.from_anndata(adata, lineage_barcodes="bc")
    with pytest.raises(ValueError, match="hg19"):
        bc.fit_reference(expr, config=cfg, reference_panel=panel)
