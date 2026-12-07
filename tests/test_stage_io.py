"""Versioned round trips preserve scientific state without rerunning analysis."""

import json
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from test_ploidy_voting import constant_bundle

from barcodecnv import api
from barcodecnv.calling.model import Parameters
from barcodecnv.calling.phase_paths import PhasePathPosterior
from barcodecnv.calling.workspaces import DepthParameters
from barcodecnv.cells.cell_evidence import PreparedCellEvidence
from barcodecnv.grouping.grouping_result import CountsCloneGroupingResult
from barcodecnv.prep.evidence import prepared_from_bundle


def source_calls(
    dual=False,
    *,
    model=None,
    regions=(("chr1", 0, 10_000_001), ("chr2", 0, 10_000_001)),
):
    prepared = prepared_from_bundle(
        constant_bundle(dual=dual), kind="dual" if dual else "counts"
    )
    if model is None:
        model = (
            api.HaplotypeCNModel1(depth_family="nb")
            if dual
            else api.TotalCNModel3States(depth_family="nb")
        )
    params = Parameters(0.2, 0.1, 0.03) if dual else DepthParameters(0.2, 0.1)
    phase_paths = None
    if dual:
        n = len(prepared.bundle.loci)
        q = np.full((n, 2), np.log(0.5))
        tr = np.full((n - 1, 2, 2), np.nan)
        tr[:19] = np.log([[0.9, 0.1], [0.1, 0.9]])
        phase_paths = PhasePathPosterior(q, tr)
    calls = api.fit_shared_boundaries(
        prepared,
        regions=regions,
        model=model,
        parameters=params if regions != () else None,
        phase_paths=phase_paths,
        options=api.SharedBoundaryOptions(centromeres=()),
    )
    calls.metadata["test_tuple"] = ("001", 2)
    return calls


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
    unbarcoded = PreparedCellEvidence(
        ExpressionInput(
            b.expression[:, :4],
            b.gene_ids,
            tuple(f"query_{i}" for i in range(4)),
            b.libraries[:4],
        )
    )
    assigned = restored.assign_cells(
        unbarcoded,
        options=api.CellAssignmentOptions(channel="expression"),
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
