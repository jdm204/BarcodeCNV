"""Figures and exports consume stored stages and preserve caller-owned figures."""

import os
import subprocess
import sys

import numpy as np
import pytest
from _helpers import example_bundle
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from barcodecnv import api
from barcodecnv.calling.workspaces import DepthParameters
from barcodecnv.prep.evidence import prepared_from_bundle


@pytest.fixture(scope="module")
def fitted():
    calls = api.fit_shared_boundaries(
        prepared_from_bundle(example_bundle()),
        regions=(("chr1", 0, 10_000_001), ("chr2", 0, 10_000_001)),
        parameters=DepthParameters(0.1),
        options=api.SharedBoundaryOptions(centromeres=()),
    )
    return api.group_clones(calls)


def test_plots_and_export_reuse_results_and_leave_caller_figures_open(
    tmp_path, monkeypatch, fitted
):
    def forbidden(*args, **kwargs):
        pytest.fail("plotting/export must not run inference")

    monkeypatch.setattr(api, "infer", forbidden)
    monkeypatch.setattr(api, "fit_shared_boundaries", forbidden)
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
        for name in (
            "plots/calls_genome_unpooled.png",
            "plots/signals.png",
            "summary.json",
            "snapshot/stage.json",
        ):
            assert (out / name).is_file()
        assert not (out / "plots/informativeness.png").exists()
        sentinel = (out / "snapshot/stage.json").read_bytes()
        with pytest.raises(FileExistsError):
            fitted.save(out)
        assert (out / "snapshot/stage.json").read_bytes() == sentinel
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
        if str(path).endswith("calls_genome_unpooled.png"):
            raise OSError("controlled plot export failure")
        return original_savefig(self, path, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", fail_calls)
    try:
        with pytest.raises(OSError, match="controlled plot export failure"):
            fitted.save(tmp_path / "failed")
        assert set(plt.get_fignums()) == before
        assert not (tmp_path / "failed/snapshot/stage.json").exists()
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
