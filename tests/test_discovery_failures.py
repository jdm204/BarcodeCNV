"""Selected-fit convergence and bounded resampling of unusable cell draws."""

import numpy as np
import pytest
from test_discovery import constant_bundle, options

from barcodecnv import api
from barcodecnv.discovery_data import DiscoveryData, InsufficientExpression
from barcodecnv.discovery_phase import fit
from barcodecnv.evidence import prepared_from_bundle


def test_losing_unfinished_start_does_not_veto_converged_winner():
    # The null start is already stable; the index-10 start needs an update.
    _, _, info = fit(np.zeros((1, 2, 51, 2)), np.empty((0, 2, 2)), max_iterations=1)
    assert info["converged"]
    assert info["iterations"] == 1


def test_selected_fit_must_stabilize_even_at_iteration_limit():
    grid = np.arange(51, dtype=float)
    e = np.repeat(
        (-np.square(grid[None, :] - np.array([10, 20])[:, None]))[None, :, :, None],
        2,
        axis=3,
    )
    tr = np.empty((0, 2, 2))
    _, one, unfinished = fit(e, tr, max_iterations=1, prior_sd=100)
    _, two, finished = fit(e, tr, max_iterations=2, prior_sd=100)
    np.testing.assert_array_equal(one, [10, 20])
    np.testing.assert_array_equal(two, one)
    assert not unfinished["converged"]
    assert finished["converged"]
    assert finished["iterations"] == 2


@pytest.mark.parametrize("failed_call", [3, 11])
def test_one_unusable_draw_is_replaced_and_audited(monkeypatch, failed_call, tmp_path):
    original = DiscoveryData.feature
    calls = 0

    def sparse_draw(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == failed_call:
            raise InsufficientExpression("sparse resample")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DiscoveryData, "feature", sparse_draw)
    result = api.discover_subclonal(
        prepared_from_bundle(constant_bundle()), options=options(min_genes=1)
    )
    records = result.metadata["expression_bootstrap"]
    assert sum(r["rejected"] for r in records) == 1
    assert all(r["accepted"] == 8 for r in records)
    assert calls == 19  # Two observed halves and 17 bootstrap attempts.
    assert np.isfinite(result.windows.loc[result.windows.genes > 0, "expr_ab"]).all()
    assert not result.expression_sampling.empty
    result.save(tmp_path / "discovery")


def test_exhausted_bootstraps_are_bounded_and_preserve_allele_discovery(monkeypatch):
    original = DiscoveryData.feature
    calls = 0

    def sparse_draw(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls > 2:
            raise InsufficientExpression("sparse resample")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DiscoveryData, "feature", sparse_draw)
    result = api.discover_subclonal(
        prepared_from_bundle(constant_bundle(dual=True)),
        options=options(max_bootstrap_attempts=9),
    )
    assert calls == 20
    assert (
        result.metadata["expression_status"]
        == "insufficient_valid_expression_bootstraps"
    )
    assert all(
        r["attempted"] == r["rejected"] == 9
        for r in result.metadata["expression_bootstrap"]
    )
    assert result.windows.expr_ab.isna().all()
    assert result.expression_sampling.empty
    assert result.regions and all(r.channels == ("allele",) for r in result.regions)


@pytest.mark.parametrize("limit", [0, 7, True, 8.5])
def test_invalid_bootstrap_attempt_limit(limit):
    with pytest.raises(ValueError, match="max_bootstrap_attempts"):
        options(max_bootstrap_attempts=limit)


def test_unexpected_expression_errors_are_not_swallowed(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("implementation failure")

    monkeypatch.setattr(DiscoveryData, "feature", broken)
    with pytest.raises(RuntimeError, match="implementation failure"):
        api.discover_subclonal(
            prepared_from_bundle(constant_bundle()), options=options()
        )
