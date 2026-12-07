"""Restart reuses only evaluations belonging to the exact fitting problem."""

import json
from dataclasses import replace

import numpy as np
import pytest
from _helpers import model_example as example

from barcodecnv.calling.calibration import fit_offset_and_noise
from barcodecnv.calling.calibration_checkpoint import ObjectiveCheckpoint, fingerprint
from barcodecnv.calling.fitting import FitOptions
from barcodecnv.calling.model import Parameters


def test_interrupted_search_restarts_without_recalculating_completed_scores(tmp_path):
    path = tmp_path / "calibration.json"
    initial = Parameters(0.3)
    options = FitOptions()

    def objective(p):
        return -100 * ((p.mu - 0.2) ** 2 + (np.log1p(p.alpha) - 0.5) ** 2)

    calls = []

    def interrupted(p):
        if len(calls) == 9:
            raise RuntimeError("interrupted")
        calls.append((p.mu, p.alpha))
        return objective(p)

    with pytest.raises(RuntimeError, match="interrupted"):
        fit_offset_and_noise(
            initial,
            interrupted,
            options,
            observations=100,
            checkpoint=ObjectiveCheckpoint(path, "example"),
        )
    assert len(json.loads(path.read_text())["evaluations"]) == 9
    resumed = []

    def score(p):
        assert (p.mu, p.alpha) not in calls
        resumed.append((p.mu, p.alpha))
        return objective(p)

    got = fit_offset_and_noise(
        initial,
        score,
        options,
        observations=100,
        checkpoint=ObjectiveCheckpoint(path, "example"),
    )
    expected = fit_offset_and_noise(initial, objective, options, observations=100)
    assert got == expected
    saved = json.loads(path.read_text())
    assert saved["status"] == "complete"
    assert saved["fit"]["parameters"]["mu"] == got.parameters.mu
    assert not list(tmp_path.glob("*.tmp"))
    with pytest.raises(ValueError, match="does not match"):
        ObjectiveCheckpoint(path, "different model or data")


def test_fingerprint_tracks_reference_counts_and_alleles():
    data = example()
    initial = fingerprint(data)
    for name in ("count", "expected", "weight"):
        arr = getattr(data.genes, name).copy()
        arr[0] += 1
        assert (
            fingerprint(replace(data, genes=replace(data.genes, **{name: arr})))
            != initial
        )
    arr = data.alleles.h1.copy()
    arr[0] += 1
    assert fingerprint(replace(data, alleles=replace(data.alleles, h1=arr))) != initial
    assert fingerprint(FitOptions()) == fingerprint(
        FitOptions(calibration_checkpoint="elsewhere")
    )


def test_joint_checkpoint_reuses_scores_and_rejects_changed_data(tmp_path, monkeypatch):
    from barcodecnv.calling.depth_controls import DepthOptions
    from barcodecnv.calling.joint import JointWorkspace, fit_joint_depth
    from barcodecnv.calling.model import HaplotypeCNModel1

    data = example()
    model = HaplotypeCNModel1(depth_family="nb")
    path = str(tmp_path / "joint.json")
    options = FitOptions(calibration_checkpoint=path)
    expected = fit_joint_depth(data, model, options=options)

    def forbidden(*args, **kwargs):
        pytest.fail("completed calibration recalculated an objective")

    monkeypatch.setattr(JointWorkspace, "infer", forbidden)
    actual = fit_joint_depth(
        data, model, options=options, depth_options=DepthOptions(likelihood_threads=1)
    )
    assert actual == expected
    changed = replace(
        data, genes=replace(data.genes, expected=data.genes.expected * 1.01)
    )
    with pytest.raises(ValueError, match="does not match"):
        fit_joint_depth(changed, model, options=options)


def test_fitting_calibration_checkpoint_accepts_path(tmp_path):
    p = tmp_path / "checkpoint.json"
    opts = FitOptions(calibration_checkpoint=p)
    assert opts.calibration_checkpoint == str(p)
