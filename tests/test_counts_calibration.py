"""Counts workspaces must calibrate exposure offset, not absorb it into noise."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import nbinom

from barcodecnv.calling.depth_controls import DepthOptions, DepthWorkspace
from barcodecnv.calling.fitting import FitOptions
from barcodecnv.calling.total_cn import TotalCNModel3States
from barcodecnv.calling.workspaces import DepthParameters
from barcodecnv.io.data import AlleleCounts, GeneCounts, Grid, Loci, PreparedCounts


def offset_counts():
    rng = np.random.default_rng(49)
    n = 300
    exposure = rng.uniform(30, 150, n)
    mean = exposure * np.exp(-0.3)
    counts = rng.negative_binomial(1 / 0.12, 1 / (1 + 0.12 * mean))
    return PreparedCounts(
        Grid(("chr1",) * n, np.arange(1, n + 1), np.arange(1, n + 1)),
        ("b",),
        GeneCounts(np.zeros(n, int), np.arange(n), counts, exposure, np.ones(n)),
        AlleleCounts([], [], [], [], []),
        Loci([], [], []),
    )


def baseline_model(family="nb"):
    # Make known baseline CN effectively certain, so an independent NB MLE
    # checks workspace calibration without CN/offset aliasing in this fixture.
    return TotalCNModel3States(
        depth_family=family,
        baseline_probability=1 - 1e-10,
        correlation_length_bp=1e12,
    )


def test_counts_default_recovers_offset_and_noise_against_independent_nb_mle():
    data = offset_counts()
    workspace = baseline_model().compile(data, depth_options=DepthOptions(0))
    fitted = workspace.fit_parameters(options=FitOptions())
    g = data.genes

    def objective(x):
        alpha = np.exp(x[1])
        return -nbinom.logpmf(
            g.count, 1 / alpha, 1 / (1 + alpha * g.expected * np.exp(x[0]))
        ).sum()

    independent = minimize(
        objective,
        [0.0, -1.0],
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-9},
    )
    assert independent.success and fitted.converged
    assert isinstance(fitted.parameters, DepthParameters)
    assert fitted.parameters.mu == pytest.approx(independent.x[0], abs=1e-4)
    assert fitted.parameters.alpha == pytest.approx(np.exp(independent.x[1]), abs=1e-4)
    assert fitted.parameters.mu == pytest.approx(-0.3, abs=0.05)
    assert fitted.parameters.alpha == pytest.approx(0.12, abs=0.03)
    legacy = workspace.fit_parameters(
        options=FitOptions(joint_depth_calibration="noise_only")
    )
    assert legacy.parameters.mu == 0
    new_score = workspace.infer(fitted.parameters).log_evidence.sum()
    assert new_score > workspace.infer(legacy.parameters).log_evidence.sum() + 20
    assert fitted.log_likelihood_gain == pytest.approx(
        new_score - workspace.infer(fitted.initial_parameters).log_evidence.sum(),
        abs=1e-7,
    )


@pytest.mark.parametrize("family", ["nb", "pln"])
def test_reference_rescaling_is_absorbed_by_offset_not_noise(family):
    data = offset_counts()
    model = baseline_model(family)
    depth = DepthOptions(0, likelihood_threads=1)
    first = model.compile(data, depth_options=depth).fit_parameters(
        options=FitOptions()
    )
    shift = 0.17
    scaled = replace(
        data, genes=replace(data.genes, expected=data.genes.expected * np.exp(shift))
    )
    second = model.compile(scaled, depth_options=depth).fit_parameters(
        options=FitOptions()
    )
    assert second.parameters.mu == pytest.approx(first.parameters.mu - shift, abs=2e-4)
    assert second.parameters.alpha == pytest.approx(first.parameters.alpha, abs=2e-4)


@pytest.mark.parametrize("column", ["expected", "weight"])
def test_counts_without_usable_depth_does_not_fit_offset(column):
    data = offset_counts()
    data = replace(
        data, genes=replace(data.genes, **{column: np.zeros(len(data.genes.count))})
    )
    fitted = (
        baseline_model()
        .compile(data, depth_options=DepthOptions())
        .fit_parameters(options=FitOptions())
    )
    assert fitted.status == "no_depth_evidence"
    assert fitted.parameters == fitted.initial_parameters
    assert not fitted.optima


def test_counts_rejects_unconverged_calibration():
    workspace = baseline_model().compile(offset_counts(), depth_options=DepthOptions(0))
    with pytest.raises(RuntimeError, match="depth calibration did not converge"):
        workspace.fit_parameters(options=FitOptions(calibration_max_iterations=1))


def test_counts_checkpoint_reuses_scores_and_rejects_changed_reference(
    tmp_path, monkeypatch
):
    data, model = offset_counts(), baseline_model()
    options = FitOptions(calibration_checkpoint=str(tmp_path / "counts.json"))
    expected = model.compile(data, depth_options=DepthOptions(0)).fit_parameters(
        options=options
    )

    def forbidden(*args, **kwargs):
        pytest.fail("completed counts calibration recalculated an objective")

    monkeypatch.setattr(DepthWorkspace, "emissions", forbidden)
    actual = model.compile(
        data, depth_options=DepthOptions(0, likelihood_threads=1)
    ).fit_parameters(options=options)
    assert actual == expected
    changed = replace(
        data, genes=replace(data.genes, expected=data.genes.expected * 1.01)
    )
    with pytest.raises(ValueError, match="does not match"):
        model.compile(changed, depth_options=DepthOptions(0)).fit_parameters(
            options=options
        )
