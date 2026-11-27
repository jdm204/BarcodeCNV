"""Calibration against independent count likelihoods and integrated HMM evidence."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import nbinom
from test_model import example

from barcodecnv.calling.calibration import fit_offset_and_noise
from barcodecnv.calling.depth import poilog_logpmf
from barcodecnv.calling.depth_controls import DepthOptions, DepthWorkspace
from barcodecnv.calling.fitting import (
    FitOptions,
    fit_phase_and_dispersion,
    infer_barcodes,
)
from barcodecnv.calling.joint import fit_joint_depth, infer_joint
from barcodecnv.calling.model import Parameters


def test_calibration_recovers_offset_and_noise_against_independent_nb_fit():
    rng = np.random.default_rng(49)
    exposure = rng.uniform(30, 150, 500)
    true_mu, true_alpha = -0.3, 0.12
    mean = exposure * np.exp(true_mu)
    counts = rng.negative_binomial(1 / true_alpha, 1 / (1 + true_alpha * mean))

    def score(p):
        return nbinom.logpmf(
            counts, 1 / p.alpha, 1 / (1 + p.alpha * exposure * np.exp(p.mu))
        ).sum()

    fit = fit_offset_and_noise(
        Parameters(0.5), score, FitOptions(), observations=len(counts)
    )
    # An independent optimizer and parameterization of the known, single-state
    # NB likelihood check the generic optimizer without any CN assumptions.
    check = minimize(
        lambda x: -score(Parameters(np.exp(x[1]), x[0])),
        [0.0, -1.0],
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-9},
    )
    assert fit.converged and check.success
    assert fit.parameters.mu == pytest.approx(check.x[0], abs=1e-4)
    assert fit.parameters.alpha == pytest.approx(np.exp(check.x[1]), abs=1e-4)
    assert fit.parameters.mu == pytest.approx(true_mu, abs=0.05)
    assert fit.parameters.alpha == pytest.approx(true_alpha, abs=0.03)
    assert fit.log_likelihood_gain == pytest.approx(
        score(fit.parameters) - score(Parameters(0.5))
    )


def test_offset_does_not_move_outlier_distribution():
    d = example()
    model = fit_phase_and_dispersion(d).final_phase.posterior.model
    w = DepthWorkspace(d, model, DepthOptions(0.9))
    p = Parameters(0.3, mu=-0.7)
    got = w.emissions(p)
    raw = DepthWorkspace(d, model, DepthOptions(0)).emissions(p)
    q = poilog_logpmf(d.genes.count, d.genes.expected, 3.0)
    # Example has exactly one gene record per group/marker, of unit weight.
    expected = np.logaddexp(np.log(0.1) + raw, np.log(0.9) + q.reshape(*d.shape, 1))
    np.testing.assert_allclose(got, expected, atol=1e-12)
    old = w._outlier.copy()
    w.emissions(replace(p, mu=0.6))
    np.testing.assert_array_equal(w._outlier, old)


def test_default_joint_calibration_and_noise_only_escape_hatch():
    d = example()
    pooled = fit_phase_and_dispersion(d)
    model = pooled.final_phase.posterior.model
    fit = infer_barcodes(d, model, pooled)
    calibration = fit.dispersion
    assert calibration.method == "offset_and_noise"
    assert calibration.converged
    initial = infer_joint(d, model, calibration.initial_parameters).log_evidence.sum()
    actual = fit.posterior.log_evidence.sum()
    assert actual >= initial - 1e-7
    assert actual - initial == pytest.approx(calibration.log_likelihood_gain, abs=1e-7)
    legacy = fit_joint_depth(
        d, model, options=FitOptions(joint_depth_calibration="noise_only")
    )
    assert legacy.parameters.mu == 0.0
    stopped = fit_joint_depth(
        d, model, options=FitOptions(calibration_max_iterations=1)
    )
    assert not stopped.converged


def test_no_reference_keeps_offset_unfitted():
    d = example()
    model = fit_phase_and_dispersion(d).final_phase.posterior.model
    d = replace(d, genes=replace(d.genes, expected=np.zeros(len(d.genes.count))))
    fit = fit_joint_depth(d, model)
    assert fit.status == "no_depth_evidence"
    assert fit.parameters == fit.initial_parameters
    assert not fit.optima


@pytest.mark.parametrize(
    "settings",
    [
        {"joint_depth_calibration": "unknown"},
        {"offset_bounds": (1.0, -1.0)},
        {"offset_bounds": (-np.inf, 2.0)},
        {"calibration_max_iterations": 0},
    ],
)
def test_invalid_calibration_options(settings):
    with pytest.raises(ValueError):
        FitOptions(**settings)


def test_batched_integration_preserves_fitted_parameters_and_posteriors(monkeypatch):
    import barcodecnv.calling.depth as depth
    from barcodecnv.calling.model import HaplotypeCNModel1

    data = example()
    model = HaplotypeCNModel1(depth_family="pln")
    fast = fit_joint_depth(data, model)
    p_fast = infer_joint(data, model, fast.parameters).probabilities
    original = depth.poilog_logpmf

    def reference(*args, **kwargs):
        return original(*args, **kwargs, backend="scipy")

    monkeypatch.setattr(depth, "poilog_logpmf", reference)
    slow = fit_joint_depth(data, model)
    p_slow = infer_joint(data, model, slow.parameters).probabilities
    assert fast.converged == slow.converged
    assert fast.parameters.mu == pytest.approx(slow.parameters.mu, abs=2e-5)
    assert fast.parameters.alpha == pytest.approx(slow.parameters.alpha, abs=2e-5)
    np.testing.assert_allclose(p_fast, p_slow, atol=2e-5, rtol=0)
