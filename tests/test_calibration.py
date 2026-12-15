"""Calibration against independent count likelihoods and integrated HMM evidence."""

from dataclasses import replace

import numpy as np
import pytest
from _helpers import model_example as example
from scipy.optimize import minimize
from scipy.stats import nbinom

from barcodecnv.calling.calibration import fit_offset_and_noise
from barcodecnv.calling.depth_controls import DepthOptions, DepthWorkspace
from barcodecnv.calling.fitting import (
    FitOptions,
    fit_phase_and_dispersion,
    infer_barcodes,
)
from barcodecnv.calling.joint import fit_joint_depth, infer_joint
from barcodecnv.calling.model import Parameters
from barcodecnv.core.numerics.depth import poilog_logpmf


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
    import barcodecnv.core.numerics.depth as depth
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


def test_calibration_uses_explicit_fd_step_at_zero_and_prefers_converged_tie(
    monkeypatch,
):
    from types import SimpleNamespace

    from barcodecnv.core.numerics import calibration as cal

    # 1. Even at mu=0.0 with 1e-9 quadrature-like jitter, explicit finite-diff steps
    #    (1e-3 coarse, 1e-4 polish) are used instead of SciPy's 1.49e-8 default.
    seen_mus = []

    def noisy_score(p):
        seen_mus.append(float(p.mu))
        log_sigma = 0.5 * np.log(np.log1p(p.alpha))
        jitter = 1e-9 * np.sin(1e9 * p.mu + 1e9 * log_sigma)
        return -100.0 * ((p.mu - 0.15) ** 2 + (log_sigma + 0.5) ** 2) + jitter

    fit = fit_offset_and_noise(
        Parameters(0.3, mu=0.0), noisy_score, FitOptions(), observations=100
    )
    assert fit.converged
    assert fit.parameters.mu == pytest.approx(0.15, abs=1e-3)
    # Starting from grid point mu=0.0, coarse FD must probe mu=1e-3, not ~1.49e-8.
    assert any(abs(m - 1e-3) < 1e-12 for m in seen_mus)
    assert not any(0.0 < abs(m) < 1e-5 for m in seen_mus)

    # 2. Tied NLL between unconverged coarse optimum and converged polish picks converged,
    #    while a genuinely better unconverged optimum is still retained.
    def simple_score(p):
        return -10.0 * (p.mu**2 + (p.alpha - 0.2) ** 2)

    calls_seen = []

    def fake_minimize_tie(fun, x0, method=None, jac=None, bounds=None, options=None):
        calls_seen.append(options["maxiter"])
        is_polish = options["ftol"] < 1e-6
        return SimpleNamespace(
            x=np.array([0.0, -0.5]),
            fun=1.0,
            success=bool(is_polish),
            nit=2,
            message="converged" if is_polish else "maxiter reached",
        )

    monkeypatch.setattr(cal, "minimize", fake_minimize_tie)
    tied = fit_offset_and_noise(
        Parameters(0.3), simple_score, FitOptions(), observations=100
    )
    assert tied.converged

    def fake_minimize_worse_converged(
        fun, x0, method=None, jac=None, bounds=None, options=None
    ):
        is_polish = options["ftol"] < 1e-6
        return SimpleNamespace(
            x=np.array([0.0, -0.5]),
            fun=2.0 if is_polish else 1.0,
            success=bool(is_polish),
            nit=2,
            message="converged" if is_polish else "maxiter reached",
        )

    monkeypatch.setattr(cal, "minimize", fake_minimize_worse_converged)
    better_unconv = fit_offset_and_noise(
        Parameters(0.3), simple_score, FitOptions(), observations=100
    )
    assert not better_unconv.converged


def test_calibration_recovers_from_lbfgsb_abnormal_line_search(monkeypatch):
    """Derivative-free bounded Nelder-Mead finishes polish when L-BFGS-B stalls with ABNORMAL."""
    from types import SimpleNamespace

    from barcodecnv.core.numerics import calibration as cal

    real_minimize = cal.minimize
    low_ls = float(np.log(0.02))

    # Steep boundary optimum at (mu=0.0, log_sigma=low_ls), like noiseless high-count NB.
    def boundary_score(p):
        log_sigma = 0.5 * np.log(np.log1p(p.alpha))
        return -100.0 * (1000.0 * (p.mu**2) + 0.5 * (log_sigma - low_ls))

    methods_seen = []

    def fake_abnormal_polish(fun, x0, method=None, jac=None, bounds=None, options=None):
        methods_seen.append(method)
        if method == "L-BFGS-B" and options.get("ftol", 1.0) < 1e-6:
            x_stall = np.array([-1.5e-8, low_ls])
            return SimpleNamespace(
                x=x_stall,
                fun=float(fun(x_stall)),
                success=False,
                nit=1,
                message="ABNORMAL: ",
            )
        return real_minimize(
            fun, x0, method=method, jac=jac, bounds=bounds, options=options
        )

    monkeypatch.setattr(cal, "minimize", fake_abnormal_polish)
    fit = fit_offset_and_noise(
        Parameters(0.05), boundary_score, FitOptions(), observations=100
    )
    assert fit.converged
    assert "Nelder-Mead" in methods_seen
    assert any(o.message.startswith("Nelder-Mead:") and o.converged for o in fit.optima)
    assert fit.parameters.mu == pytest.approx(0.0, abs=1e-5)
    assert fit.parameters.alpha == pytest.approx(np.expm1(0.02**2), rel=1e-4)

    # Tight bounds at the upper corner must also recover cleanly without exceeding bounds.
    methods_seen.clear()
    tight = fit_offset_and_noise(
        Parameters(0.05),
        boundary_score,
        FitOptions(offset_bounds=(-1e-4, 1e-4)),
        observations=100,
    )
    assert tight.converged
    assert "Nelder-Mead" in methods_seen
    assert abs(tight.parameters.mu) <= 1e-4 + 1e-12

    # A max-iteration failure must NOT trigger the ABNORMAL fallback.
    methods_seen.clear()

    def fake_maxiter_polish(fun, x0, method=None, jac=None, bounds=None, options=None):
        methods_seen.append(method)
        if method == "L-BFGS-B" and options.get("ftol", 1.0) < 1e-6:
            x_stall = np.array([0.0, low_ls])
            return SimpleNamespace(
                x=x_stall,
                fun=float(fun(x_stall)) - 1.0,
                success=False,
                nit=options["maxiter"],
                message="STOP: TOTAL NO. of ITERATIONS REACHED LIMIT",
            )
        return real_minimize(
            fun, x0, method=method, jac=jac, bounds=bounds, options=options
        )

    monkeypatch.setattr(cal, "minimize", fake_maxiter_polish)
    unconv = fit_offset_and_noise(
        Parameters(0.05), boundary_score, FitOptions(), observations=100
    )
    assert not unconv.converged
    assert "Nelder-Mead" not in methods_seen


def test_calibration_and_dispersion_accept_zero_initial_alpha(tmp_path):
    """initial.alpha == 0.0 must not emit -inf into calibration checkpoints or crash."""
    from barcodecnv.calling.calibration import fit_offset_and_noise
    from barcodecnv.calling.calibration_checkpoint import ObjectiveCheckpoint
    from barcodecnv.calling.fitting import FitOptions, _fit_dispersion_objective
    from barcodecnv.calling.model import Parameters

    def score(p):
        return -50.0 * ((p.mu - 0.1) ** 2 + (p.alpha - 0.2) ** 2)

    ckpt = ObjectiveCheckpoint(tmp_path / "ckpt.json", "test-key")
    fit = fit_offset_and_noise(
        Parameters(0.0, mu=0.0), score, FitOptions(), observations=100, checkpoint=ckpt
    )
    assert fit.converged
    assert np.isfinite(fit.parameters.alpha)

    dfit = _fit_dispersion_objective(Parameters(0.0), score, FitOptions())
    assert dfit.converged
    assert dfit.parameters.alpha == pytest.approx(0.2, abs=1e-2)
