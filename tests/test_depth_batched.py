"""Independent quadrature agreement, fallback and deterministic parallelism."""

import numpy as np
import pytest
from numba import get_num_threads

from barcodecnv.calling.depth import poilog_logpmf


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
    import barcodecnv.calling.depth as depth
    import barcodecnv.calling.depth_quadrature as batch

    expected = poilog_logpmf([0, 7], [0.2, 10], 0.6, backend="scipy")
    monkeypatch.setattr(
        batch, "integrate_serial", lambda mode, *args: np.full(len(mode), np.nan)
    )
    np.testing.assert_array_equal(poilog_logpmf([0, 7], [0.2, 10], 0.6), expected)
    monkeypatch.setattr(depth, "quad", lambda *a, **k: (2.0, 0.1, {}, "failure"))
    with pytest.raises(ArithmeticError):
        poilog_logpmf(1, 2.0, 0.6)
