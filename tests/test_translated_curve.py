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
    curve.rows[-curve.first : -curve.first + 4] = -1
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


def test_sharp_mixture_transition_uses_checked_fine_intervals():
    def unexpected_raw(nodes):
        pytest.fail("these transition intervals passed the fine-grid check")

    y = np.array([60, 200])
    rates = np.array([[-0.07, 0.54], [0.2, 0.81]])
    states = np.array([0, 1, 1])
    sigma = np.sqrt(np.log1p(0.035))
    curve = TranslatedCurve(unexpected_raw, y, rates, states, [3, 4, 5], sigma, 3, 0.05)
    assert len(curve.layers) == 2 and len(curve.layers[1].tiles) > 0
    # Sample both sides of fine/coarse interfaces as well as tile interiors.
    unit = curve.layers[1].tiles / 16
    nodes = np.r_[unit - 1e-8, unit, unit + 0.03125, unit + 0.0625]
    mass = np.linspace(0, 1, len(nodes)) ** 2
    mass /= mass.sum()
    weights = np.array([[1, 0, 0], [0.01, 0.09, 0.90]])
    medians = np.exp(nodes[:, None, None] + rates)
    exact = np.logaddexp(
        np.log(0.95)
        + poilog_logpmf(
            y[:, None], medians, sigma, backend="scipy", relative_tolerance=1e-12
        ),
        np.log(0.05)
        + poilog_logpmf(
            y[:, None], medians, 3, backend="scipy", relative_tolerance=1e-12
        ),
    )[:, :, states]
    average, integrate = curve.functions(weights)
    np.testing.assert_allclose(
        average(nodes), np.einsum("qbk,bk->q", exact, weights), atol=2e-9, rtol=0
    )
    np.testing.assert_allclose(
        integrate(nodes, mass), np.einsum("q,qbk->bk", mass, exact), atol=2e-9, rtol=0
    )


def test_continuous_moments_refine_an_underresolved_scalar_check(monkeypatch):
    from barcodecnv import joint_reference

    original = joint_reference._adaptive_integral
    targets = []

    def underresolved_first_mesh(*args, relative_tolerance, **kwargs):
        targets.append(relative_tolerance)
        height, mass, err, calls, mesh = original(
            *args, relative_tolerance=relative_tolerance, **kwargs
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


def test_shared_mode_integral_matches_independent_count_likelihood_and_fallback(
    monkeypatch,
):
    from barcodecnv import reference_pln as pln

    rates = np.random.default_rng(44).uniform(-20, 12, (5, 19))
    for count in (0, 17, 600, 14000):
        for sigma in (0.0, 0.08, 0.75, 3.0):
            expected = poilog_logpmf(
                count, np.exp(rates), sigma, backend="scipy", relative_tolerance=1e-12
            )
            np.testing.assert_allclose(
                pln._fixed_count_pln(count, rates, sigma),
                expected,
                atol=2e-10,
                rtol=1e-13,
            )
    monkeypatch.setattr(pln, "_mode_correction", lambda *args: np.full(16, np.nan))
    np.testing.assert_allclose(
        pln._fixed_count_pln(21, rates, 2.0),
        poilog_logpmf(21, np.exp(rates), 2.0, backend="scipy"),
        atol=1e-10,
        rtol=1e-13,
    )


def test_batched_mass_resolves_disjoint_narrow_modes_and_rejects_unresolved_panels():
    from scipy.stats import norm

    from barcodecnv.joint_reference import _log_quadrature, _panel_mass

    def density(x):
        return np.logaddexp(
            np.log(0.3) + norm.logpdf(x, -2, 0.001),
            np.log(0.7) + norm.logpdf(x, 2, 0.003),
        )

    # A single wide panel cannot resolve these peaks. The mode search
    # independently locates and brackets them before testing batched panels.
    assert _panel_mass(density, 4, np.array([-4.0, 4.0]), 1e-9) is None
    nodes, weights, log_z, moments = _log_quadrature(
        density,
        [-2, 2],
        lambda t, w: np.array([w @ t, w @ (t * t)]),
        weighted_moments=True,
    )
    assert log_z == pytest.approx(0, abs=1e-9)
    assert weights[nodes < 0].sum() == pytest.approx(0.3, abs=1e-9)
    np.testing.assert_allclose(
        moments, [0.8, 4 + 0.3e-6 + 0.7 * 9e-6], rtol=0, atol=1e-9
    )


def test_panel_refinement_integrates_full_mesh_and_preserves_resolved_intervals():
    from barcodecnv.joint_reference import _panel_mass

    # Only the long interval adjacent to the sharp mode needs subdivision.
    limits = np.array([-2, -1, -0.25, 0, 0.125, 8.0])
    scale = 0.12

    def density(x):
        return -np.log1p((x / scale) ** 2)

    assert _panel_mass(density, 0, limits, 1e-9) is None
    mass, error, mesh = _panel_mass(density, 0, limits, 1e-9, refinements=5)
    exact = scale * np.diff(np.arctan(limits[[0, -1]] / scale))[0]
    assert mass == pytest.approx(exact, abs=1e-12)
    assert error <= 1e-10 * mass
    order = np.argsort(mesh["alist"])
    left, right = mesh["alist"][order], mesh["blist"][order]
    np.testing.assert_array_equal(left[1:], right[:-1])
    np.testing.assert_array_equal([left[0], right[-1]], limits[[0, -1]])
    assert (left[0], right[0]) == (-2, -1)
