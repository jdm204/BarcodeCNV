"""Interactive figures and exports must derive from an existing fitted result."""

import json
import os
import subprocess
import sys
from dataclasses import replace

import h5py
import numpy as np
import pytest
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from test_cli import example_bundle
from whole_genome_fixture import WholeGenomeOptions, whole_genome_result

from barcodecnv import api
from barcodecnv.evidence import prepared_from_bundle
from barcodecnv.plotting import COLORS
from barcodecnv.results import CountsResult


@pytest.fixture(scope="module")
def fitted():
    return whole_genome_result(
        prepared_from_bundle(example_bundle(), kind="dual"),
        options=WholeGenomeOptions(bootstraps=20, draws=16, permutations=19),
    )


def test_clone_size_order_and_boundaries_align_all_modalities(fitted, monkeypatch):
    # Unresolved cells outnumber every clone; tied clone/barcode sizes retain
    # deterministic ordering. Deliberately supply a stale saved display order.
    result = replace(
        fitted,
        groups=np.array([0, 2, 1, 2, 0, 1, 3, 3]),
        cells=np.array([500, 5, 30, 15, 100, 10, 20, 20]),
        order=np.arange(8),
        hf_features=dict(
            x=np.arange(16).reshape(2, 8) / 16,
            coverage=np.ones((2, 8)),
            regions=[("chr1", 0), ("chr2", 0)],
            stride_bp=2_000_000,
            window_bp=10_000_000,
        ),
    )
    # The summary now obtains ordinary HF from observations, rather than plotting
    # the cached grouping features. Supply controlled observed HF for this order test.
    monkeypatch.setattr(
        "barcodecnv.haplotypes.observed_hf", lambda *args: result.hf_features
    )
    expected_order = [2, 5, 6, 7, 3, 1, 0, 4]
    fig = result.plot_summary()
    try:
        probabilities = result.probabilities[expected_order]
        colors = np.array([to_rgb(c) for c in COLORS])[probabilities.argmax(-1)]
        alpha = np.clip((probabilities.max(-1) - 0.25) / 0.75, 0, 1)
        expected = [
            result.self_expression[:, expected_order].T,
            result.external_expression[:, expected_order].T,
            result.hf_features["x"][:, expected_order].T,
            1 - alpha[:, :, None] * (1 - colors),
        ]
        for ax, values in zip(fig.axes[:8:2], expected):
            observed = np.concatenate(
                [mesh.get_array().filled(np.nan) for mesh in ax.collections], axis=1
            )
            np.testing.assert_allclose(observed, values)
            assert [label.get_text() for label in ax.get_yticklabels()] == [
                f"{result.bundle.barcodes[i]}  ({result.cells[i]} cells)"
                for i in expected_order
            ]
            assert ax.get_ylim()[0] > ax.get_ylim()[1]
        for ax in fig.axes[:8]:
            boundaries = [
                line.get_ydata()[0]
                for line in ax.lines
                if np.array_equal(line.get_xdata(), [0, 1])
            ]
            assert boundaries == [1.5, 3.5, 5.5]
    finally:
        plt.close(fig)


@pytest.mark.parametrize("resolved", [True, False])
def test_summary_displays_pooled_group_calls_in_size_order(fitted, resolved):
    # Deliberately disagree with consensus and store the smaller group first.
    pooled = np.empty((2, len(fitted.bundle.grid), 4))
    pooled[0] = [0, 1, 0, 0]
    pooled[1] = [0.1, 0.1, 0.7, 0.1]
    calls = replace(
        fitted.group_calls,
        groups=np.array([1, 2]) if resolved else np.array([], dtype=int),
        cells=np.array([20, 50]),
        barcodes=np.array([2, 3]),
        pooled=pooled,
        consensus=np.full_like(pooled, 0.25),
    )
    fig = replace(fitted, group_calls=calls).plot_summary()
    try:
        ax = next(
            ax for ax in fig.axes if ax.get_title().startswith("Group pseudobulk")
        )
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
    from barcodecnv import signal, workflow

    def no_recomputation(*args, **kwargs):
        pytest.fail("plotting/export must not run inference or permutations")

    monkeypatch.setattr(workflow, "run_pbpc", no_recomputation)
    monkeypatch.setattr(api, "barcode_signal_test", no_recomputation)
    monkeypatch.setattr(signal, "barcode_signal_test", no_recomputation)
    monkeypatch.chdir(tmp_path)
    assert isinstance(fitted, CountsResult)
    figures = [fitted.plot_summary(), fitted.plot_groups(), fitted.plot_signal()]
    try:
        assert all(
            isinstance(fig, Figure) and plt.fignum_exists(fig.number) for fig in figures
        )
        assert list(tmp_path.iterdir()) == []
        # Inspect actual plotted summaries rather than merely testing figure creation.
        summary_expression = np.concatenate(
            [
                mesh.get_array().filled(np.nan)
                for mesh in figures[0].axes[0].collections
            ],
            axis=1,
        )
        np.testing.assert_array_equal(
            summary_expression, fitted.self_expression[:, fitted.order].T
        )
        observed_line = figures[2].axes[0].lines[0]
        np.testing.assert_array_equal(
            observed_line.get_xdata(), [fitted.signal.scores.joint] * 2
        )
        figures[0].axes[0].set_title("Caller customization")
        before_export = set(plt.get_fignums())
        out = fitted.save(tmp_path / "saved")
        assert set(plt.get_fignums()) == before_export
        assert figures[0].axes[0].get_title() == "Caller customization"
        assert fitted.output_directory == out
        for name in (
            "prepared.h5",
            "result.h5",
            "groups.csv",
            "summary.png",
            "group_cn.png",
            "signal.png",
            "signal.json",
        ):
            assert (out / name).is_file()
        with h5py.File(out / "result.h5") as saved:
            np.testing.assert_array_equal(
                saved["probabilities"][:], fitted.probabilities
            )
        metadata = json.loads((out / "run.json").read_text())
        assert metadata["status"] == "complete"
        assert metadata["options"]["bootstraps"] == 20
        assert metadata["clone_calling"]["method"] == "mean_profile"
        assert (out / "clone_membership.csv").is_file()
        table = fitted.clone_membership_table()
        assert table.barcode.tolist() == list(fitted.bundle.barcodes)
        np.testing.assert_array_equal(table.clone_group, fitted.clone_calls.groups)
        sentinel = (out / "run.json").read_bytes()
        with pytest.raises(FileExistsError):
            fitted.save(out)
        assert (out / "run.json").read_bytes() == sentinel
    finally:
        for fig in figures:
            plt.close(fig)


def test_failed_export_closes_only_its_figures_and_preserves_result(
    tmp_path, monkeypatch, fitted
):
    original_directory = fitted.output_directory
    before = set(plt.get_fignums())
    original_savefig = Figure.savefig

    def fail_summary(self, path, *args, **kwargs):
        if str(path).endswith("summary.png"):
            raise OSError("controlled plot export failure")
        return original_savefig(self, path, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", fail_summary)
    with pytest.raises(OSError, match="controlled plot export failure"):
        fitted.save(tmp_path / "failed")
    assert set(plt.get_fignums()) == before
    assert fitted.output_directory == original_directory
    assert json.loads((tmp_path / "failed/run.json").read_text())["status"] == "failed"
    assert fitted.probabilities.shape[0] == len(fitted.bundle.barcodes)


def test_skipped_signal_has_no_plot():
    result = whole_genome_result(
        prepared_from_bundle(example_bundle(), kind="dual"),
        options=WholeGenomeOptions(bootstraps=20, draws=16, skip_signal=True),
    )
    with pytest.raises(ValueError, match="skipped"):
        result.plot_signal()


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
