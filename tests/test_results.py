"""Figures and exports consume stored stages and preserve caller-owned figures."""

import os
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from test_cli import example_bundle
from test_regional import discovery

from barcodecnv import api
from barcodecnv.depth_controls import DepthOptions
from barcodecnv.fitting import FitOptions
from barcodecnv.group_calls import summarize_groups
from barcodecnv.plotting import COLORS, plot_group_calls
from barcodecnv.workspaces import DepthParameters


@pytest.fixture(scope="module")
def fitted():
    calls = api.call_regions(discovery(), parameters=DepthParameters(0.1))
    return api.group_clones(calls, region_filter="all")


@pytest.fixture(scope="module")
def pooled_calls():
    bundle = example_bundle()
    model = api.TotalCNModel3States()
    fit = model.compile(bundle.prepared(), depth_options=DepthOptions()).fit(
        options=FitOptions()
    )
    return bundle, summarize_groups(bundle, model, fit.classes, np.repeat([1, 2], 4))


@pytest.mark.parametrize("resolved", [True, False])
def test_pooled_group_calls_display_in_size_order(pooled_calls, resolved):
    bundle, stored = pooled_calls
    # Deliberately disagree with consensus and store the smaller group first.
    pooled = np.empty((2, len(bundle.grid), 4))
    pooled[0] = [0, 1, 0, 0]
    pooled[1] = [0.1, 0.1, 0.7, 0.1]
    calls = replace(
        stored,
        groups=np.array([1, 2]) if resolved else np.array([], dtype=int),
        cells=np.array([20, 50]),
        barcodes=np.array([2, 3]),
        pooled=pooled,
        consensus=np.full_like(pooled, 0.25),
    )
    fig = plot_group_calls(bundle, calls)
    try:
        ax = fig.axes[2] if resolved else fig.axes[0]
        if resolved:
            assert [tick.get_text() for tick in ax.get_yticklabels()] == [
                "G2 (3 barcodes, 50 cells)",
                "G1 (2 barcodes, 20 cells)",
            ]
            observed = np.concatenate(
                [mesh.get_array() for mesh in ax.collections], axis=1
            )
            expected = np.empty_like(observed)
            expected[0] = 1 - 0.6 * (1 - np.array(to_rgb(COLORS[2])))
            expected[1] = to_rgb(COLORS[1])
            np.testing.assert_allclose(observed, expected)
            assert ax.get_xlim() == fig.axes[0].get_xlim()
        else:
            assert not ax.collections
            assert "No resolved groups" in ax.texts[0].get_text()
    finally:
        plt.close(fig)


def test_plots_and_export_reuse_results_and_leave_caller_figures_open(
    tmp_path, monkeypatch, fitted
):
    def forbidden(*args, **kwargs):
        pytest.fail("plotting/export must not run inference")

    monkeypatch.setattr(api, "infer", forbidden)
    monkeypatch.setattr(api, "call_regions", forbidden)
    monkeypatch.chdir(tmp_path)
    figures = [fitted.plot_summary(), fitted.plot_signals()]
    try:
        assert all(
            isinstance(fig, Figure) and plt.fignum_exists(fig.number) for fig in figures
        )
        assert list(tmp_path.iterdir()) == []
        figures[0].axes[0].set_title("Caller customization")
        before = set(plt.get_fignums())
        out = fitted.save(tmp_path / "saved")
        assert set(plt.get_fignums()) == before
        assert figures[0].axes[0].get_title() == "Caller customization"
        loaded = api.load_result(out)
        np.testing.assert_array_equal(
            loaded.calls.probabilities, fitted.calls.probabilities
        )
        np.testing.assert_array_equal(loaded.groups, fitted.groups)
        for name in ("calls.png", "signals.png", "informativeness.png", "stage.json"):
            assert (out / name).is_file()
        sentinel = (out / "stage.json").read_bytes()
        with pytest.raises(FileExistsError):
            fitted.save(out)
        assert (out / "stage.json").read_bytes() == sentinel
    finally:
        for fig in figures:
            plt.close(fig)


def test_failed_export_closes_only_its_figures_and_preserves_result(
    tmp_path, monkeypatch, fitted
):
    caller = fitted.plot_summary()
    original = fitted.calls.probabilities.copy()
    before = set(plt.get_fignums())
    original_savefig = Figure.savefig

    def fail_calls(self, path, *args, **kwargs):
        if str(path).endswith("calls.png"):
            raise OSError("controlled plot export failure")
        return original_savefig(self, path, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", fail_calls)
    try:
        with pytest.raises(OSError, match="controlled plot export failure"):
            fitted.save(tmp_path / "failed")
        assert set(plt.get_fignums()) == before
        assert not (tmp_path / "failed/stage.json").exists()
        with pytest.raises(ValueError):
            api.load_result(tmp_path / "failed")
        np.testing.assert_array_equal(fitted.calls.probabilities, original)
    finally:
        plt.close(caller)


def test_import_preserves_configured_matplotlib_backend():
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import matplotlib; import barcodecnv.plotting; print(matplotlib.get_backend())",
        ],
        env={**os.environ, "MPLBACKEND": "svg"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert completed.stdout.strip().lower() == "svg"
