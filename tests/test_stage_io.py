"""Versioned round trips preserve scientific state without rerunning analysis."""

import json
import shutil
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from _helpers import source_calls

import barcodecnv as bc
from barcodecnv import api
from barcodecnv.calling.shared_boundaries import (
    SharedBoundaryOptions,
    fit_shared_boundaries,
)
from barcodecnv.grouping.grouping_result import CountsCloneGroupingResult
from barcodecnv.prep.evidence import prepared_from_bundle
from barcodecnv.stage_io import load_result, write_snapshot


def forbid_analysis(monkeypatch):
    def forbidden(*a, **k):
        pytest.fail("loading repeated an analysis operation")

    for name in (
        "fit_shared_boundaries",
        "group_clones",
        "fit_reference",
    ):
        monkeypatch.setattr(api, name, forbidden)
    monkeypatch.setattr(
        "barcodecnv.calling.shared_boundaries.fit_shared_boundaries", forbidden
    )
    monkeypatch.setattr(
        "barcodecnv.calling.shared_boundary_result.assess_region_states", forbidden
    )
    monkeypatch.setattr("barcodecnv.grouping.subclonal_mixture.group_clones", forbidden)


@pytest.mark.parametrize(
    "model",
    [
        api.TotalCNModel3States(depth_family="nb"),
        api.TotalCNModel6States(baseline_ploidy=3, depth_family="nb"),
        api.HaplotypeCNModel1(depth_family="nb"),
        api.HaplotypeCNModelLarge(baseline_ploidy=3, depth_family="nb"),
    ],
)
def test_calls_and_grouping_roundtrip(tmp_path, monkeypatch, model):
    dual = model.evidence_kind == "dual"
    calls = source_calls(dual, model=model)
    groups = api.group_clones(calls)
    groups.save(tmp_path / "grouped", plots=False)
    # Human-readable exports are not used to recover values or types.
    (tmp_path / "grouped/groups.tsv").write_text("not an input\n")
    with monkeypatch.context() as m:
        forbid_analysis(m)
        restored = api.load_result(tmp_path / "grouped")
        pd.testing.assert_frame_equal(
            restored.calls.region_status_table(),
            calls.region_status_table(),
            check_exact=True,
        )
        fig = restored.plot_summary()
        assert fig.axes
        plt.close(fig)
    assert type(restored) is type(groups)
    assert restored.calls.model == model
    assert type(restored.calls.parameters) is type(calls.parameters)
    assert restored.calls.parameters == calls.parameters
    np.testing.assert_equal(restored.calls.probabilities, calls.probabilities)
    np.testing.assert_array_equal(restored.calls.assessed, calls.assessed)
    np.testing.assert_array_equal(
        restored.calls.state_evidence.log_likelihoods,
        calls.state_evidence.log_likelihoods,
    )
    if dual:
        np.testing.assert_array_equal(
            restored.calls.phase_paths.log_marginals,
            calls.phase_paths.log_marginals,
        )
        np.testing.assert_array_equal(
            restored.calls.phase_paths.log_transitions,
            calls.phase_paths.log_transitions,
        )
    np.testing.assert_array_equal(restored.groups, groups.groups)
    np.testing.assert_array_equal(restored.support, groups.support)
    assert not restored.calls.probabilities.flags.writeable
    with pytest.raises(ValueError, match="prepared"):
        restored.calls.barcode_cn_table()
    attached = api.load_result(tmp_path / "grouped", prepared=calls.prepared)
    pd.testing.assert_frame_equal(
        attached.calls.barcode_cn_table(), calls.barcode_cn_table(), check_exact=True
    )
    pd.testing.assert_frame_equal(
        attached.call_clone_states().table(),
        groups.call_clone_states().table(),
        check_exact=True,
    )
    regrouped = api.group_clones(attached.calls)
    np.testing.assert_array_equal(regrouped.groups, groups.groups)
    attached.save(tmp_path / "again", plots=False)
    again = api.load_result(tmp_path / "again")
    np.testing.assert_equal(again.calls.probabilities, calls.probabilities)


@pytest.mark.parametrize("dual", [False, True])
def test_empty_unassessed_results_roundtrip(tmp_path, dual):
    calls = source_calls(dual, regions=())
    groups = api.group_clones(calls)
    groups.save(tmp_path / "empty", plots=False)
    result = api.load_result(tmp_path / "empty")
    assert not result.calls.assessed.any()
    assert np.isnan(result.calls.probabilities).all()
    assert not result.groups.any()
    assert np.isnan(result.support).all()
    assert result.calls.parameters is None


@pytest.mark.parametrize(
    "damage", ["version", "kind", "missing", "changed", "child", "unversioned"]
)
def test_reject_incompatible_or_incomplete_snapshots(tmp_path, damage):
    calls = source_calls()
    if damage == "child":
        groups = api.group_clones(calls)
        groups.save(tmp_path / "grouped", plots=False)
        folder = tmp_path / "grouped"
        (folder / "snapshot/calls/stage.json").write_bytes(b"truncated")
        with pytest.raises(ValueError, match="snapshot|schema|manifest"):
            api.load_result(folder)
        return
    calls.save(tmp_path / "calls")
    folder = tmp_path / "calls"
    manifest = folder / "snapshot/stage.json"
    spec = json.loads(manifest.read_text())
    if damage == "version":
        spec["version"] = 999
        manifest.write_text(json.dumps(spec))
    elif damage == "kind":
        spec["kind"] = "imaginary"
        manifest.write_text(json.dumps(spec))
    elif damage == "missing":
        (folder / "snapshot/stage_arrays.npz").unlink()
    elif damage == "changed":
        (folder / "snapshot/stage_arrays.npz").write_bytes(b"truncated")
    else:
        manifest.unlink()
    with pytest.raises(ValueError, match="snapshot|schema|manifest"):
        api.load_result(folder)


def test_typed_load_and_no_overwrite(tmp_path):
    calls = source_calls()
    calls.save(tmp_path / "calls")
    original = (tmp_path / "calls/snapshot/stage.json").read_bytes()
    with pytest.raises(ValueError, match="expected CountsCloneGroupingResult"):
        CountsCloneGroupingResult.load(tmp_path / "calls")
    with pytest.raises(FileExistsError):
        calls.save(tmp_path / "calls")
    assert (tmp_path / "calls/snapshot/stage.json").read_bytes() == original


def test_failed_save_does_not_publish_manifest(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("simulated interrupted array write")

    monkeypatch.setattr("barcodecnv.stage_io.np.savez_compressed", fail)
    with pytest.raises(OSError, match="interrupted"):
        source_calls().save(tmp_path / "failed")
    assert not (tmp_path / "failed/snapshot/stage.json").exists()
    with pytest.raises(ValueError, match="incomplete"):
        api.load_result(tmp_path / "failed")


def test_snapshot_can_move_and_load_without_original_sources(tmp_path, monkeypatch):
    original = source_calls()
    original.save(tmp_path / "original")
    shutil.move(tmp_path / "original", tmp_path / "moved")
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    forbid_analysis(monkeypatch)
    loaded = api.load_result(tmp_path / "moved")
    np.testing.assert_equal(loaded.probabilities, original.probabilities)
    assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*")) == before


@pytest.mark.parametrize("damage", ["barcodes", "model", "kind"])
def test_reject_semantically_inconsistent_manifest(tmp_path, damage):
    calls = source_calls()
    groups = api.group_clones(calls)
    groups.save(tmp_path / "grouped", plots=False)
    if damage == "barcodes":
        path = tmp_path / "grouped/snapshot/stage.json"
        spec = json.loads(path.read_text())
        payload = dict(spec["payload"]["items"])
        payload["barcodes"]["values"].reverse()
        path.write_text(json.dumps(spec))
        target = tmp_path / "grouped"
    elif damage == "model":
        path = tmp_path / "grouped/snapshot/calls/stage.json"
        spec = json.loads(path.read_text())
        payload = dict(spec["payload"]["items"])
        dict(payload["model"]["items"])["fields"]["items"].append(
            ["unsupported_parameter", 1]
        )
        path.write_text(json.dumps(spec))
        target = tmp_path / "grouped/snapshot/calls"
    else:
        path = tmp_path / "grouped/snapshot/calls/stage.json"
        spec = json.loads(path.read_text())
        spec["kind"] = "dual"
        path.write_text(json.dumps(spec))
        target = tmp_path / "grouped/snapshot/calls"
    with pytest.raises(ValueError, match="invalid stage snapshot"):
        api.load_result(target)


@pytest.mark.parametrize("files", [None, [], {"stage_arrays.npz": None}])
def test_malformed_manifest_reports_a_load_error(tmp_path, files):
    source_calls().save(tmp_path / "saved")
    path = tmp_path / "saved/snapshot/stage.json"
    spec = json.loads(path.read_text())
    spec["files"] = files
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="invalid stage snapshot"):
        api.load_result(tmp_path / "saved")


@pytest.mark.parametrize(
    "method,meta",
    [
        ("clone_profile", {"region_filter": "all", "selected_regions": [0, 1]}),
        ("constraint_placement", {"region_filter": "all"}),
    ],
)
def test_historical_groupings_load_plot_call_states_and_assign_cells(
    tmp_path, method, meta
):
    from barcodecnv.io.expression import ExpressionInput

    calls = source_calls(dual=False)
    n_bc = len(calls.barcodes)
    groups = np.array([1] * (n_bc // 2) + [2] * (n_bc - n_bc // 2), dtype=int)
    historical = CountsCloneGroupingResult(
        calls=calls,
        groups=groups,
        method=method,
        support=np.full(n_bc, np.nan),
        metadata=meta,
    )
    saved = tmp_path / method
    historical.save(saved, plots=False)

    restored = api.load_result(saved, prepared=calls.prepared)
    assert isinstance(restored, CountsCloneGroupingResult)
    assert restored.method == method
    np.testing.assert_array_equal(restored.groups, groups)

    for fig in (restored.plot_summary(), restored.plot_signals()):
        assert fig.axes
        plt.close(fig)

    clone_states = restored.call_clone_states()
    assert len(clone_states.table()) > 0

    b = calls.prepared.bundle
    unbarcoded = ExpressionInput(
        b.expression[:, :4],
        b.gene_ids,
        tuple(f"query_{i}" for i in range(4)),
        b.libraries[:4],
    )
    assigned = restored.assign_cells(
        unbarcoded,
        decision="maximum_score",
    )
    assert len(assigned.assignments) == 4
    assert set(assigned.assignments["group"]).issubset({1, 2})


def test_infer_without_out_populates_derived_states_and_stage_io_roundtrips_composed(
    tmp_path,
):
    from barcodecnv.grouping.compose import ComposedCloneStatesResult
    from barcodecnv.prep.evidence import prepared_from_bundle
    from barcodecnv.stage_io import write_snapshot

    calls = source_calls(dual=False)
    prepared = prepared_from_bundle(calls.prepared.bundle, kind="counts")
    # 1. infer() without out= must populate clonal_profile, subclonal_states, and composed_clone_states
    res = api.infer(
        prepared,
        options=api.InferenceOptions(search_threads=1, likelihood_threads=1),
    )
    assert res.clonal_profile is not None
    assert res.subclonal_states is not None
    assert res.composed_clone_states is not None
    _ = res.clonal_profile.events()
    comp_df = res.composed_clone_states.table()
    assert not comp_df.empty

    # 2. Saving and reloading preserves composed_clone_states.clone_states so .save() works
    saved = tmp_path / "infer_saved"
    res.save(saved, plots=False)
    reloaded = api.load_result(saved)
    assert reloaded.composed_clone_states is not None
    assert reloaded.composed_clone_states.clone_states is not None
    comp_dir = tmp_path / "composed_only"
    reloaded.composed_clone_states.save(comp_dir)
    reloaded_comp = api.load_result(comp_dir)
    assert isinstance(reloaded_comp, ComposedCloneStatesResult)
    pd.testing.assert_frame_equal(reloaded_comp.table(), comp_df)

    # 3. clone_states_table() populates subclonal_states too, and composed survives even if clonal_profile=None
    res2 = api.group_clones(calls, options=api.SubclonalMixtureOptions(restarts=1))
    res2.clonal_profile = None
    res2.subclonal_states = None
    res2.composed_clone_states = None
    _ = res2.clone_states_table()
    assert res2.subclonal_states is not None
    assert res2.composed_clone_states is not None
    # Even if clonal_profile is cleared on grouping, write_snapshot preserves composed_clone_states
    res2.clonal_profile = None
    snap_dir = tmp_path / "no_top_cp"
    write_snapshot(res2, snap_dir, "grouping")
    reloaded2 = api.load_result(snap_dir)
    assert reloaded2.composed_clone_states is not None
    assert reloaded2.composed_clone_states.clone_states is not None


def test_stage_io_preserves_empty_chrom_gene_islands(tmp_path):
    from _helpers import example_bundle

    cb = example_bundle()
    calls = fit_shared_boundaries(
        prepared_from_bundle(cb, kind="counts"),
        regions=(("chr1", 0, 10_000_001), ("chr2", 0, 10_000_001)),
        model=bc.TotalCNModel3States(depth_family="nb"),
        options=SharedBoundaryOptions(centromeres=()),
    )
    grp = bc.group_clones(calls, options=bc.SubclonalMixtureOptions(restarts=1))
    gi = {
        "chr1": (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)),
        "chr2": (np.array([100], dtype=np.int64), np.array([200], dtype=np.int64)),
    }
    grp_gi = replace(grp, gene_islands=gi)
    out_dir = tmp_path / "grp_snap"
    write_snapshot(grp_gi, out_dir, "grouping")
    loaded = load_result(out_dir)
    assert loaded.gene_islands is not None
    assert "chr1" in loaded.gene_islands
    assert len(loaded.gene_islands["chr1"][0]) == 0
    assert list(loaded.gene_islands["chr2"][0]) == [100]


def test_io_cli_prep_and_with_prepared_fixes(tmp_path, monkeypatch):
    """Covers Resources.__fspath__, PreprocessingOptions ValueError, table(), GTF/NaN, publish(), with_prepared()."""
    import errno
    import os
    from pathlib import Path

    import h5py

    import barcodecnv as bc
    from barcodecnv.io import prepared_io
    from barcodecnv.io.loading import normalize_gene_annotation, table

    # 1. Resources.from_paths().__fspath__ raises TypeError instead of returning "None"
    mem_res = bc.Resources.from_paths(genes=tmp_path / "g.tsv")
    with pytest.raises(TypeError, match="no config_path"):
        os.fspath(mem_res)
    with pytest.raises(TypeError):
        Path(mem_res)

    # 2. PreprocessingOptions raises ValueError (not argparse.ArgumentTypeError) on bad chromosomes
    with pytest.raises(ValueError):
        bc.PreprocessingOptions(chromosomes="chr99")

    # 3. table() on 1-column .txt file does not sniff 'l' in "cell"
    one_col = tmp_path / "cells.txt"
    one_col.write_text("cell\ncell1\ncell2\n")
    df_txt = table(one_col)
    assert list(df_txt.columns) == ["cell"]
    assert list(df_txt["cell"]) == ["cell1", "cell2"]

    # 4. normalize_gene_annotation: uppercase .GTF, ignores parent_gene_id, rejects NaN
    gtf_up = tmp_path / "GENES.GTF"
    gtf_up.write_text(
        'chr1\ttest\tgene\t100\t200\t.\t+\t.\tparent_gene_id "BAD"; gene_id "ENSG00001.1"; gene_name "G1";\n'
    )
    ann = normalize_gene_annotation(gtf_up)
    assert list(ann["gene"]) == ["ENSG00001"]
    with pytest.raises(ValueError, match="missing or empty"):
        normalize_gene_annotation(
            pd.DataFrame(
                {"gene": [np.nan], "chromosome": ["chr1"], "start": [1], "end": [10]}
            )
        )

    # 6. prepared_io.publish falls back cleanly when os.link (EOPNOTSUPP) and dir fsync (EINVAL) fail
    orig_fsync = os.fsync

    def fake_link(src, dst):
        raise OSError(errno.EOPNOTSUPP, "hardlink unsupported")

    def fake_fsync(fd):
        if os.fstat(fd).st_mode & 0o040000:  # directory fd
            raise OSError(errno.EINVAL, "dir fsync unsupported")
        return orig_fsync(fd)

    monkeypatch.setattr(os, "link", fake_link)
    monkeypatch.setattr(os, "fsync", fake_fsync)

    def _write_dummy(p):
        with h5py.File(p, "w") as fh:
            fh.attrs["evidence_kind"] = "counts"
            fh.create_dataset("preparation_provenance", data="{}")
            fh.create_dataset("x", data=np.array([1, 2, 3]))

    published = prepared_io.publish(tmp_path / "fuse_test.h5", _write_dummy)
    assert published.is_file()
    monkeypatch.undo()

    # 7. CloneGroupingResult.with_prepared reattaches nested subclonal_states & composed_clone_states

    calls = source_calls(dual=False)
    res = bc.infer(
        calls.prepared,
        options=bc.InferenceOptions(search_threads=1, likelihood_threads=1),
    )
    out = tmp_path / "detach_reattach"
    res.save(out, plots=False)
    detached = bc.load_result(out)
    assert detached.calls.prepared is None
    reattached = detached.with_prepared(calls.prepared)
    assert reattached.calls.prepared is calls.prepared
    assert reattached.subclonal_states.original.calls.prepared is calls.prepared
    assert (
        reattached.composed_clone_states.clone_states.original.calls.prepared
        is calls.prepared
    )


def test_detailed_diagnostics_survive_compact_summary_and_resave(tmp_path):
    from _helpers import _dual_calls

    calls = _dual_calls(chroms=np.repeat(["chr1", "chr2", "chr3"], 8))
    grouping = api.group_clones(calls)
    keys = ("drift_posterior", "shared_phase")
    details = {key: grouping.metadata[key] for key in keys}
    original = json.dumps(details)
    out = tmp_path / "fit"
    grouping.save(out, plots=False)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["diagnostics"] == {
        "path": "snapshot",
        "drift_posterior": {"chromosomes": 3},
        "shared_phase": {"segments": len(calls.segments)},
    }
    assert not (out / "diagnostics.json").exists()
    assert set(keys).isdisjoint(summary["metadata"])
    assert json.dumps({key: grouping.metadata[key] for key in keys}) == original
    restored = api.load_result(out)
    for key in keys:
        assert restored.metadata[key] == details[key]
    pd.testing.assert_frame_equal(
        restored.phase_states_table(), grouping.phase_states_table()
    )
    pd.testing.assert_frame_equal(
        restored.phase_edges_table(), grouping.phase_edges_table()
    )

    again = tmp_path / "tables"
    restored.save(again, plots=False, snapshot=False)
    manifest = json.loads((again / "summary.json").read_text())
    assert set(keys).isdisjoint(manifest["metadata"])
    assert not (again / "snapshot").exists()
    assert manifest["diagnostics"]["path"] == "diagnostics.json"
    assert json.loads((again / "diagnostics.json").read_text()) == details


def test_no_empty_diagnostics_file(tmp_path):
    grouping = api.group_clones(source_calls(False))
    out = tmp_path / "tables"
    grouping.save(out, plots=False, snapshot=False)
    manifest = json.loads((out / "summary.json").read_text())
    assert manifest["diagnostics"] == {"status": "unavailable"}
    assert not (out / "diagnostics.json").exists()


def test_restore_grouping_options_accepts_nested_and_flat_snapshots():
    from dataclasses import asdict

    from barcodecnv.stage_io import _restore_grouping_options

    expected = api.SubclonalMixtureOptions(
        regulatory_probability=0.0,
        reference_mode="self",
        restarts=2,
        nuisance=api.SegmentNuisanceOptions(
            rna_drift_sd=0.42, ase_nodes=7, gene_island_pad_bp=12_000
        ),
        prior=api.GroupingPriorOptions(concentration=0.35, edge_prior_alpha=0.25),
    )
    nested = _restore_grouping_options({"method_options": asdict(expected)})
    assert nested == expected

    legacy_flat = _restore_grouping_options(
        {
            "method_options": {
                "reference_mode": "self",
                "restarts": 2,
                "rna_drift_sd": 0.42,
                "ase_nodes": 7,
                "gene_island_pad_bp": 12_000,
                "concentration": 0.35,
                "edge_prior_alpha": 0.25,
            }
        }
    )
    assert legacy_flat == expected


def test_restore_grouping_options_distinguishes_inference_request_from_fit():
    from dataclasses import asdict

    from barcodecnv.stage_io import _restore_grouping_options

    requested = api.InferenceOptions(
        search_threads=3,
        grouping_options=api.SubclonalMixtureOptions(
            structure="flat", regulatory_probability=0.0
        ),
    )
    outer = asdict(requested)
    assert (
        _restore_grouping_options({"options": outer})
        == requested.resolved_grouping_options()
    )
    fitted = api.SubclonalMixtureOptions(threads=4, regulatory_probability=0.05)
    assert (
        _restore_grouping_options({"method_options": asdict(fitted), "options": outer})
        == fitted
    )
    assert _restore_grouping_options({"options": asdict(fitted)}) == fitted


@pytest.mark.parametrize("explicit", [0.0, 0.07])
def test_direct_fit_owns_settings_through_reload(tmp_path, explicit):
    from _helpers import _dual_calls

    from barcodecnv.grouping.subclonal_mixture import group_subclonal_mixture

    calls = _dual_calls()
    options = api.SubclonalMixtureOptions(
        regulatory_probability=explicit,
        threads=1,
        restarts=1,
        prior=api.GroupingPriorOptions(concentration=0.7),
    )
    out = tmp_path / "grouping"
    result = group_subclonal_mixture(calls, options=options)
    grouping = result.grouping
    assert result.options is grouping.fitted_options
    assert grouping.model_spec().options is grouping.fitted_options
    assert "options" not in grouping.metadata
    grouping.save(out, plots=False)
    meta = json.loads((out / "summary.json").read_text())["metadata"]
    assert meta["method_options"]["regulatory_probability"] == explicit
    detached = bc.load_result(out)
    assert detached.fitted_options == options
    assert detached.with_prepared(calls.prepared).model_spec().options == options
    assert "method_options" not in detached.metadata


def test_peer_drift_export_and_scoring_replay(tmp_path):
    from _helpers import _dual_calls

    from barcodecnv.grouping.segment_evidence import iter_grouping_scoring_chunks
    from barcodecnv.grouping.subclonal_mixture import build_grouping_evidence

    # Quiet background with a focal loss in two of six barcodes.
    counts = np.full((332, 6), 20)
    counts[:12, :2] = 10
    calls = _dual_calls(
        n_loci=len(counts),
        chroms=np.repeat([f"chr{i}" for i in range(1, 13)], [12] * 11 + [200]),
        gene_counts=counts,
        h1_matrix=np.zeros_like(counts),
        h2_matrix=np.zeros_like(counts),
    )
    result = bc.group_clones(
        calls, options=bc.SubclonalMixtureOptions(threads=1, restarts=1)
    )
    floors = result.metadata["drift_floors"]
    assert len(floors) == 12
    for snapshot in (True, False):
        path = tmp_path / ("fit" if snapshot else "tables")
        result.save(path, plots=False, snapshot=snapshot)
        summary = json.loads((path / "summary.json").read_text())
        assert summary["diagnostics"]["drift_floors"] == {"chromosomes": len(floors)}
        assert "drift_floors" not in summary["metadata"]
    assert (
        json.loads((tmp_path / "tables/diagnostics.json").read_text())["drift_floors"]
        == floors
    )
    restored = bc.load_result(tmp_path / "fit").with_prepared(calls.prepared)
    assert restored.metadata["drift_floors"] == floors
    spec, ev, grid, weights, _, labels = build_grouping_evidence(
        restored, restored.calls, np.arange(len(calls.segments))
    )
    np.testing.assert_array_equal(ev.channels.marker_counts, [12] * 11 + [200])
    np.testing.assert_allclose(grid, result.segment_offset_log_likelihoods, atol=1e-11)
    np.testing.assert_allclose(
        ev.segment_ll_marginal, result.segment_log_likelihoods, atol=1e-11
    )
    chunks = iter_grouping_scoring_chunks(
        restored, labels, grid, weights, spec, fitted_grid=True
    )
    ids, raw, lw, fine = next(chunks)
    assert fine
    np.testing.assert_array_equal(ids, np.arange(len(calls.segments)))
    _, _, expected, _, expected_lw = next(ev.channels.grid_for(ev.ploidy).fine_chunks())
    np.testing.assert_allclose(raw, expected, atol=1e-11)
    np.testing.assert_allclose(lw, expected_lw, atol=1e-11)


def test_boundary_posterior_is_immutable_and_shared_across_reference_updates():
    calls = source_calls(dual=True)
    owner = calls.probabilities.copy()
    view = owner.view()
    view.flags.writeable = False
    detached = replace(calls, probabilities=view)
    owner.fill(0)
    np.testing.assert_equal(detached.probabilities, calls.probabilities)
    updated = replace(detached, metadata={**detached.metadata, "diagnostic": True})
    assert np.shares_memory(updated.probabilities, detached.probabilities)
    assert updated.probabilities is not detached.probabilities
    with pytest.raises(ValueError):
        updated.probabilities.flags.writeable = True
