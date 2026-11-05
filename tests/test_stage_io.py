"""Versioned round trips preserve scientific state without rerunning analysis."""

import json
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from test_discovery import constant_bundle
from test_event_evidence import discovery, small_options

from barcodecnv import api
from barcodecnv.model import Parameters
from barcodecnv.phase_paths import PhasePathPosterior
from barcodecnv.workspaces import DepthParameters


def source(dual=False):
    d = discovery(constant_bundle(dual=True), dual=True) if dual else discovery()
    # Exact float values, leading-zero IDs, missing values and structured cells
    # must not be inferred back from TSV strings or rounded JSON table floats.
    d.extensions = pd.DataFrame(
        {
            "barcode": pd.Series(["001", "002"], dtype="string"),
            "support": [np.nextafter(1.0, 2.0), np.nan],
            "count": pd.Series([1, pd.NA], dtype="Int64"),
            "passed": pd.Series([True, pd.NA], dtype="boolean"),
            "category": pd.Categorical(["b", "a"], categories=["a", "b"], ordered=True),
            "interval": [(1, 3), None],
            "diagnostic": [float("-inf"), float("inf")],
        }
    )
    d.extensions.index = pd.Index(["007", "008"], name="row")
    d.metadata["test_tuple"] = ("001", 2)
    if dual:
        n = len(d.prepared.bundle.loci)
        q = np.full((n, 2), np.log(0.5))
        tr = np.full((n - 1, 2, 2), np.nan)
        tr[:19] = np.log([[0.9, 0.1], [0.1, 0.9]])
        d = replace(d, shared_phase=None, phase_paths=PhasePathPosterior(q, tr))
    return d


def forbid_analysis(monkeypatch):
    def forbidden(*a, **k):
        pytest.fail("loading repeated an analysis operation")

    for name in (
        "discover_subclonal",
        "extend_regions",
        "assess_events",
        "select_events",
        "call_regions",
        "group_clones",
        "fit_reference",
    ):
        monkeypatch.setattr(api, name, forbidden)
    monkeypatch.setattr("barcodecnv.regional.call_regions", forbidden)
    monkeypatch.setattr("barcodecnv.stages.assess_region_states", forbidden)
    monkeypatch.setattr("barcodecnv.event_evidence.assess_events", forbidden)
    monkeypatch.setattr("barcodecnv.clone_grouping.group_clones", forbidden)


def assert_discovery(a, b):
    assert type(a) is type(b)
    assert a.regions == b.regions
    assert a.metadata == b.metadata
    for name in ("windows", "expression_sampling", "extensions", "extension_profiles"):
        pd.testing.assert_frame_equal(
            getattr(a, name), getattr(b, name), check_exact=True
        )
    assert a.prepared.bundle.gene_ids == b.prepared.bundle.gene_ids
    assert a.prepared.provenance == b.prepared.provenance
    np.testing.assert_array_equal(
        a.prepared.bundle.expression.toarray(), b.prepared.bundle.expression.toarray()
    )
    if a.kind == "dual":
        np.testing.assert_array_equal(
            a.phase_paths.log_marginals, b.phase_paths.log_marginals
        )
        np.testing.assert_array_equal(
            a.phase_paths.log_transitions, b.phase_paths.log_transitions
        )
        np.testing.assert_array_equal(a.shared_phase, b.shared_phase)


@pytest.mark.parametrize("dual", [False, True])
def test_discovery_roundtrip_and_continuation(tmp_path, monkeypatch, dual):
    d = source(dual)
    d.save(tmp_path / "discovery")
    with monkeypatch.context() as m:
        forbid_analysis(m)
        loaded = type(d).load(tmp_path / "discovery")
    assert_discovery(d, loaded)
    loaded.extensions.iloc[0, 0] = "changed"
    assert d.extensions.iloc[0, 0] == "001"
    # A reopened stage is an ordinary input to later operations.
    options = small_options()
    before = api.assess_events(d, options=options)
    after = api.assess_events(api.load_result(tmp_path / "discovery"), options=options)
    pd.testing.assert_frame_equal(before.metrics, after.metrics, check_exact=True)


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
    d = source(model.evidence_kind == "dual")
    params = (
        Parameters(0.2, 0.1, 0.03) if d.kind == "dual" else DepthParameters(0.2, 0.1)
    )
    calls = api.call_regions(d, model=model, parameters=params)
    groups = api.group_clones(calls, region_filter="all")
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
    assert_discovery(d, restored.calls.discovery)
    assert restored.calls.model == model
    assert type(restored.calls.parameters) is type(params)
    assert restored.calls.parameters == params
    np.testing.assert_array_equal(restored.calls.probabilities, calls.probabilities)
    np.testing.assert_array_equal(restored.calls.assessed, calls.assessed)
    np.testing.assert_array_equal(
        restored.calls.state_evidence.log_likelihoods,
        calls.state_evidence.log_likelihoods,
    )
    np.testing.assert_array_equal(restored.groups, groups.groups)
    np.testing.assert_array_equal(restored.support, groups.support)
    assert not restored.calls.probabilities.flags.writeable
    pd.testing.assert_frame_equal(
        restored.calls.barcode_cn_table(), calls.barcode_cn_table(), check_exact=True
    )
    pd.testing.assert_frame_equal(
        restored.summarize_clones().table(),
        groups.summarize_clones().table(),
        check_exact=True,
    )
    regrouped = api.group_clones(restored.calls, region_filter="all")
    np.testing.assert_array_equal(regrouped.groups, groups.groups)
    restored.save(tmp_path / "again", plots=False)
    again = api.load_result(tmp_path / "again")
    np.testing.assert_array_equal(again.calls.probabilities, calls.probabilities)


@pytest.mark.parametrize("dual", [False, True])
def test_assessment_selection_and_grouping_ownership(tmp_path, monkeypatch, dual):
    d = source(dual)
    assessment = api.assess_events(d, options=small_options())
    selection = assessment.select_events(
        [assessment.metrics.region_id.iloc[0]], metadata={"method": "manual"}
    )
    calls = api.call_regions(
        selection.discovery,
        parameters=Parameters(0.2) if dual else DepthParameters(0.2),
    )
    groups = replace(api.group_clones(calls), selection=selection)
    groups.save(tmp_path / "selected", plots=False)
    with monkeypatch.context() as m:
        forbid_analysis(m)
        loaded = api.load_result(tmp_path / "selected")
    assert loaded.selection.region_ids == selection.region_ids
    assert loaded.selection.metadata == selection.metadata
    assert len(loaded.selection.assessment.discovery.regions) == 2
    assert len(loaded.calls.discovery.regions) == 1
    pd.testing.assert_frame_equal(
        loaded.selection.metrics_table(), selection.metrics_table(), check_exact=True
    )
    np.testing.assert_array_equal(
        loaded.selection.assessment.templates, assessment.templates
    )
    assert_discovery(assessment.discovery, loaded.selection.assessment.discovery)
    alternative = loaded.selection.assessment.select_events([])
    assert not alternative.discovery.regions
    assert len(loaded.selection.assessment.discovery.regions) == 2


@pytest.mark.parametrize("dual", [False, True])
def test_empty_unassessed_results_roundtrip(tmp_path, dual):
    d = replace(source(dual), regions=())
    assessment = api.assess_events(d, options=small_options())
    selection = assessment.select_events([])
    calls = api.call_regions(selection.discovery)
    groups = replace(api.group_clones(calls), selection=selection)
    groups.save(tmp_path / "empty", plots=False)
    result = api.load_result(tmp_path / "empty")
    assert not result.calls.assessed.any()
    assert np.isnan(result.calls.probabilities).all()
    assert not result.groups.any()
    assert np.isnan(result.support).all()
    assert result.calls.parameters is None
    pd.testing.assert_frame_equal(
        result.selection.assessment.metrics, assessment.metrics, check_exact=True
    )


@pytest.mark.parametrize(
    "damage", ["version", "kind", "missing", "changed", "child", "unversioned"]
)
def test_reject_incompatible_or_incomplete_snapshots(tmp_path, damage):
    calls = api.call_regions(source(), parameters=DepthParameters(0.2))
    calls.save(tmp_path / "calls")
    folder = tmp_path / "calls"
    manifest = folder / "stage.json"
    spec = json.loads(manifest.read_text())
    if damage == "version":
        spec["version"] = 999
        manifest.write_text(json.dumps(spec))
    elif damage == "kind":
        spec["kind"] = "imaginary"
        manifest.write_text(json.dumps(spec))
    elif damage == "missing":
        (folder / "stage_arrays.npz").unlink()
    elif damage == "changed":
        (folder / "stage_arrays.npz").write_bytes(b"truncated")
    elif damage == "child":
        (folder / "discovery/prepared.h5").write_bytes(b"truncated")
    else:
        manifest.unlink()
    with pytest.raises(ValueError, match="snapshot|schema|manifest"):
        api.load_result(folder)


def test_typed_load_and_no_overwrite(tmp_path):
    d = source()
    d.save(tmp_path / "d")
    original = (tmp_path / "d/stage.json").read_bytes()
    with pytest.raises(ValueError, match="expected CountsRegionalCallResult"):
        api.CountsRegionalCallResult.load(tmp_path / "d")
    with pytest.raises(FileExistsError):
        d.save(tmp_path / "d")
    assert (tmp_path / "d/stage.json").read_bytes() == original


def test_failed_save_does_not_publish_manifest(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("simulated interrupted array write")

    monkeypatch.setattr("barcodecnv.stage_io.np.savez_compressed", fail)
    with pytest.raises(OSError, match="interrupted"):
        source().save(tmp_path / "failed")
    assert not (tmp_path / "failed/stage.json").exists()
    with pytest.raises(ValueError, match="incomplete"):
        api.load_result(tmp_path / "failed")


def test_real_discovery_extension_resumes_after_loading(tmp_path):
    d = api.discover_subclonal(
        source().prepared, options=api.DiscoveryOptions(bootstraps=8)
    )
    d.save(tmp_path / "seeds")
    options = api.ExtensionOptions(bootstraps=8)
    before = api.extend_regions(d, options=options)
    after = api.extend_regions(api.load_result(tmp_path / "seeds"), options=options)
    assert before.regions == after.regions
    pd.testing.assert_frame_equal(before.extensions, after.extensions, check_exact=True)
    after.save(tmp_path / "extended")
    loaded = api.load_result(tmp_path / "extended")
    pd.testing.assert_frame_equal(
        after.extension_profiles, loaded.extension_profiles, check_exact=True
    )


def test_snapshot_can_move_and_load_without_original_sources(tmp_path, monkeypatch):
    import shutil

    original = source()
    original.save(tmp_path / "original")
    shutil.move(tmp_path / "original", tmp_path / "moved")
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    forbid_analysis(monkeypatch)
    loaded = api.load_result(tmp_path / "moved")
    assert_discovery(original, loaded)
    assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*")) == before


@pytest.mark.parametrize("damage", ["barcodes", "model", "state_order", "kind"])
def test_reject_semantically_inconsistent_manifest(tmp_path, damage):
    calls = api.call_regions(source(), parameters=DepthParameters(0.2))
    calls.save(tmp_path / "calls")
    path = tmp_path / "calls/stage.json"
    spec = json.loads(path.read_text())
    payload = dict(spec["payload"]["items"])
    if damage == "barcodes":
        payload["barcodes"]["values"].reverse()
    elif damage == "model":
        dict(payload["model"]["items"])["fields"]["items"].append(
            ["unsupported_parameter", 1]
        )
    elif damage == "state_order":
        payload["states"]["values"].reverse()
    else:
        spec["kind"] = "dual"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="invalid stage snapshot"):
        api.load_result(tmp_path / "calls")


@pytest.mark.parametrize("files", [None, [], {"stage_arrays.npz": None}])
def test_malformed_manifest_reports_a_load_error(tmp_path, files):
    source().save(tmp_path / "saved")
    path = tmp_path / "saved/stage.json"
    spec = json.loads(path.read_text())
    spec["files"] = files
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="invalid stage snapshot"):
        api.load_result(tmp_path / "saved")
