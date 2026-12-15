"""Independent quadrature agreement, fallback and deterministic parallelism."""

import numpy as np
import pytest
from numba import get_num_threads

from barcodecnv.core.numerics.depth import poilog_logpmf


@pytest.mark.parametrize("sigma", [0.02, 0.25, 0.6, 1.2, 2.0, 3.0, 8.0])
def test_adaptive_batch_matches_quadpack_over_counts_and_rates(sigma):
    counts = np.array([0, 1, 2, 20, 1000, 100000])[:, None]
    rates = np.exp(np.linspace(-20, 15, 37))[None, :]
    expected = poilog_logpmf(counts, rates, sigma, backend="scipy")
    got = poilog_logpmf(counts, rates, sigma)
    np.testing.assert_allclose(got, expected, atol=1e-8, rtol=1e-13)


def test_parallel_matches_serial_and_restores_thread_mask():
    rng = np.random.default_rng(349)
    counts = rng.integers(0, 300, 4500)
    rates = np.exp(rng.uniform(-8, 6, 4500))
    before = get_num_threads()
    serial = poilog_logpmf(counts, rates, 1.2, threads=1)
    parallel = poilog_logpmf(counts, rates, 1.2, threads=8)
    np.testing.assert_array_equal(parallel, serial)
    assert get_num_threads() == before


def test_failed_batch_uses_reference_and_failed_reference_raises(monkeypatch):
    import barcodecnv.core.numerics.depth as depth
    import barcodecnv.core.numerics.quadrature as batch

    expected = poilog_logpmf([0, 7], [0.2, 10], 0.6, backend="scipy")
    monkeypatch.setattr(
        batch, "integrate_serial", lambda mode, *args: np.full(len(mode), np.nan)
    )
    np.testing.assert_array_equal(poilog_logpmf([0, 7], [0.2, 10], 0.6), expected)
    monkeypatch.setattr(depth, "quad", lambda *a, **k: (2.0, 0.1, {}, "failure"))
    with pytest.raises(ArithmeticError):
        poilog_logpmf(1, 2.0, 0.6)


def test_poilog_logpmf_wrightomega_underflow_extremes():
    """Tiny median or variance must never produce -55.76 or -1e270 underflow errors."""
    from barcodecnv.core.numerics.depth import poilog_logpmf

    # Extreme tiny median with count=0: P(Y=0 | rate -> 0) -> 1 => logpmf -> 0.0
    ll_tiny_mu = poilog_logpmf(np.array([0]), np.array([1e-320]), sigma=1.0)
    assert np.isfinite(ll_tiny_mu).all()
    assert float(ll_tiny_mu[0]) == pytest.approx(0.0, abs=1e-9)

    # Extreme tiny sigma (variance ~ 1e-150): approaches exact Poisson logpmf
    ll_tiny_sig = poilog_logpmf(np.array([0, 3]), np.array([2.0, 2.0]), sigma=1e-75)
    assert np.isfinite(ll_tiny_sig).all()
    from scipy.stats import poisson

    np.testing.assert_allclose(ll_tiny_sig, poisson.logpmf([0, 3], 2.0), atol=1e-6)


def test_nb_invert_detection_caps_extreme_dispersion_without_overflow():
    """Ubiquitous genes with tiny NB dispersion must stay finite and bounded."""
    from barcodecnv.core.numerics.distributions import nb_invert_detection

    lam, log_lam = nb_invert_detection(np.array([1.0, 0.9999]), 0.01, 1000)
    assert np.isfinite(lam).all()
    assert np.isfinite(log_lam).all()
    assert np.all(lam <= 1e6 + 1e-6)

    lam2, log_lam2 = nb_invert_detection(np.array([1.0]), 0.05, 10_000)
    assert np.isfinite(lam2).all() and float(log_lam2[0]) <= 15.0


@pytest.mark.parametrize("tol", [1e-11, 1e-12])
@pytest.mark.parametrize("sigma", [0.02, 0.6, 2.0, 8.0])
def test_fast_quadrature_matches_quadpack_at_tight_tolerances(tol, sigma):
    counts = np.array([0, 1, 20, 10_000, 1_000_000])[:, None]
    rates = np.exp(np.linspace(-20, 15, 29))[None, :]
    expected = poilog_logpmf(
        counts, rates, sigma, backend="scipy", relative_tolerance=tol
    )
    got = poilog_logpmf(counts, rates, sigma, relative_tolerance=tol)
    np.testing.assert_allclose(got, expected, atol=1e-9, rtol=1e-13)

    # Bit-exact parallel == serial even across both fast-path and fallback regimes.
    rng = np.random.default_rng(17)
    big_y = rng.choice(counts.ravel(), size=5000)
    big_r = np.exp(rng.uniform(-15, 15, size=5000))
    serial = poilog_logpmf(big_y, big_r, sigma, threads=1, relative_tolerance=tol)
    parallel = poilog_logpmf(big_y, big_r, sigma, threads=4, relative_tolerance=tol)
    np.testing.assert_array_equal(parallel, serial)


@pytest.mark.parametrize("sigma", [0.10, 0.22, 0.5, 1.5, 4.0])
def test_poilog_cubic_table_matches_scipy_and_is_bit_exact(sigma):
    from barcodecnv.core.numerics.depth import poilog_cubic_table

    coeffs, u_min, u_max, du = poilog_cubic_table(sigma, threads=4)
    assert coeffs.shape[0] == 64 and coeffs.shape[2] == 4
    assert u_min == -10.0 and u_max == 9.0

    # Large array (>= 131_072) triggers table lookup + exact fallback for k >= 64 / out-of-range u.
    rng = np.random.default_rng(404)
    n = 132_000
    y = rng.integers(0, 100, size=n)
    rates = np.exp(rng.uniform(-12.0, 11.0, size=n))
    serial = poilog_logpmf(y, rates, sigma, threads=1)
    parallel = poilog_logpmf(y, rates, sigma, threads=4)
    np.testing.assert_array_equal(parallel, serial)

    # Check a stratified sample (table hits + edge misses) against exact SciPy reference
    probe = np.r_[0:2500, n - 2500 : n]
    ref = poilog_logpmf(y[probe], rates[probe], sigma, backend="scipy")
    np.testing.assert_allclose(parallel[probe], ref, atol=1e-8, rtol=1e-9)
