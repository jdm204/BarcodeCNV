import numpy as np
import pytest

from barcodecnv.depth import poilog_logpmf
from barcodecnv.translated_curve import TranslatedCurve


@pytest.mark.parametrize("eps", [0, 0.08])
def test_translated_polynomial_and_adjoint_against_independent_integrator(eps):
    y = np.array([0, 3, 45, 97])
    rates = np.array([-2.43, -0.67, 1.22, 4.17])[:, None] + np.log([[0.5, 1.5]])
    sigma, tail = 0.31, 2.7
    state_fold = np.array([0, 1, 1])

    def raw(t):
        median = np.exp(np.asarray(t)[:, None, None] + rates)
        ll = poilog_logpmf(
            y[:, None], median, sigma, backend="scipy", relative_tolerance=1e-12
        )
        if eps:
            ll = np.logaddexp(
                np.log1p(-eps) + ll,
                np.log(eps)
                + poilog_logpmf(
                    y[:, None], median, tail, backend="scipy", relative_tolerance=1e-12
                ),
            )
        return ll[:, :, state_fold]

    curve = TranslatedCurve(raw, y, rates, state_fold, [0.0], sigma, tail, eps)
    rng = np.random.default_rng(18)
    weights = rng.dirichlet(np.ones(3), len(y))
    # Exercise the native-polynomial sum, a rejected tile, and raw evaluation beyond the range.
    curve.valid[-curve.start] = False
    t = np.r_[[-9.0, -0.250001, -0.25, 0.1, 0.25, 9], rng.uniform(-2, 2, 9)]
    mass = rng.dirichlet(np.ones(len(t)))
    average, integrate = curve.functions(weights)
    exact = raw(t)
    np.testing.assert_allclose(
        average(t), np.einsum("qbk,bk->q", exact, weights), atol=2e-9, rtol=1e-13
    )
    np.testing.assert_allclose(
        integrate(t, mass), np.einsum("qbk,q->bk", exact, mass), atol=1e-9, rtol=1e-13
    )


def test_continuous_moments_refine_an_underresolved_scalar_check(monkeypatch):
    from barcodecnv import joint_reference

    original = joint_reference._adaptive_integral
    targets = []

    def underresolved_first_mesh(*args, relative_tolerance):
        targets.append(relative_tolerance)
        height, mass, err, calls, mesh = original(
            *args, relative_tolerance=relative_tolerance
        )
        # The Watermelon all-zero gene exposed this failure mode. The adaptive
        # error estimate understated the error until a finer partition was used.
        if len(targets) == 1:
            mass *= 1 + 7.5e-9
        return height, mass, err, calls, mesh

    monkeypatch.setattr(joint_reference, "_adaptive_integral", underresolved_first_mesh)
    _, weights, log_z, moments = joint_reference._log_quadrature(
        lambda t: -t * t / 2 - np.log(2 * np.pi) / 2,
        [-4, 0, 4],
        lambda t: np.column_stack((t, t * t)),
    )
    assert len(targets) == 2 and targets[1] < targets[0]
    assert log_z == pytest.approx(0, abs=1e-11)
    assert weights.sum() == pytest.approx(1)
    np.testing.assert_allclose(moments, [0, 1], atol=1e-11)
