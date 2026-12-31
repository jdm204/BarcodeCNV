"""Independent numerical checks for Stage 2 offset integration."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from scipy.special import digamma, logsumexp

from barcodecnv.core.numerics.clone_tree_kernels import (
    _scaled_pool,
    f81_vb_fit_rates,
    numba_threads,
    score_barcode_move_candidates_par,
)
from barcodecnv.core.numerics.quadrature_rules import drift_quadrature
from barcodecnv.core.numerics.segment_evidence_kernels import build_rna_spline
from barcodecnv.core.numerics.segment_grid import Dosage, SegmentGrid
from barcodecnv.core.numerics.tree_offsets import (
    TreePilot,
    _invert_cdfs,
    _tree_profile,
    adaptive_rule,
    pilot_grid,
)
from barcodecnv.core.numerics.tree_scoring import (
    postorder_arrays,
    score_tree_pool,
    score_tree_vb,
    tree_partition_prior,
)
from barcodecnv.grouping.adaptive_tree import replay_reference_tree


def _grid():
    rng = np.random.default_rng(24)
    xi = np.linspace(-5, 3, 65)
    y = -rng.uniform(1, 20, (4, 3, 1)) * (xi - rng.normal(size=(4, 3, 1))) ** 2
    d, w = drift_quadrature(0.06, 3.0, 1.0, 81)
    return SegmentGrid(
        alleles=rng.normal(size=(4, 3, 5)),
        dosage=Dosage(
            np.array([-3.0, -0.69, 0.0, 0.405]),
            np.array([0, 1, 2, 2, 3]),
            np.array([True, False, False, False]),
        ),
        haploid=Dosage(
            np.array([-3.0, -2.0, 0.0]),
            np.array([0, 1, 2, 0, 1]),
            np.array([True, True, False]),
        ),
        haploid_mask=np.array([False, True, False]),
        ploidy_ratio=1.3,
        xi=xi,
        exact=None,
        spline=build_rna_spline(xi, y),
        drift=d,
        drift_log_weights=w,
        offsets=np.zeros(11),
        ref_sd=0.18,
        ref_bound=0.37,
        ref_nodes=11,
        threads=2,
    )


@pytest.mark.parametrize("mode", ["mixed", "counts", "floors"])
def test_compact_pilot_matches_expanded_scipy(mode):
    grid = _grid()
    if mode == "counts":
        grid = replace(
            grid,
            haploid=None,
            dosage=replace(grid.dosage, zero_cn=None),
            alleles=np.zeros_like(grid.alleles),
        )
    elif mode == "floors":
        grid = replace(
            grid,
            haploid_mask=np.zeros(3, bool),
            dosage=replace(grid.dosage, zero_cn=np.ones(4, bool)),
        )
    pilot = TreePilot.build(grid, np.full(5, 0.2))
    for r in range(3):
        d = (
            grid.haploid
            if grid.haploid is not None and grid.haploid_mask[r]
            else grid.dosage
        )
        for s, j in enumerate(d.inverse):
            x = (
                np.zeros_like(pilot.x)
                if d.zero_cn is not None and d.zero_cn[j]
                else pilot.x
            )
            targets = np.clip(
                d.log_folds[j] + np.log(grid.ploidy_ratio) + x[:, None] + grid.drift,
                grid.xi[0],
                grid.xi[-1],
            )
            expected = (
                logsumexp(grid.spline(targets)[:, r] + grid.drift_log_weights, axis=-1)
                + grid.alleles[:, r, s, None]
            )
            actual = (
                pilot.values[:, r][:, pilot.lookup[r, :, s]]
                + pilot.alleles[:, r, s, None]
                + pilot.shift[:, r, None]
            )
            np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0)
    z = np.array([0, 0, 1, 1])
    pool = pilot.pool(z)
    profile = pilot.profile(pool, [(0, 1)], 2)
    rule = pilot.rule(profile, final=True)
    assert rule.nodes.shape == (51, 3)
    assert np.all(np.diff(rule.nodes, axis=0) > 0)
    assert np.all(abs(rule.nodes) <= grid.ref_bound)
    assert np.isfinite(rule.log_weights).all()
    barcodes = pilot.expand(rule)
    np.testing.assert_allclose(
        rule.project(pool),
        np.stack([barcodes[z == j].sum(0) for j in range(2)], axis=2),
        atol=1e-11,
        rtol=0,
    )


def test_inverse_cdfs_match_scipy_at_both_ends_and_interior():
    mesh = np.linspace(-2, 2, 801)
    # Each region has its own knot spacings, including a nearly atomic peak.
    mass = np.ones((len(mesh) - 1, 3))
    mass[400, 1] += 3200
    mass[:, 2] += 80 * np.exp(-100 * (mesh[:-1] - 0.25) ** 2)
    cdf = np.vstack([np.zeros(3), mass.cumsum(axis=0)])
    cdf /= cdf[-1]
    targets = np.linspace(0, 1, 53)
    nodes, jac = _invert_cdfs(cdf, mesh, targets)
    for r in range(cdf.shape[1]):
        spline = CubicSpline(cdf[:, r], mesh)
        np.testing.assert_allclose(nodes[:, r], spline(targets), atol=1e-12, rtol=0)
        np.testing.assert_allclose(jac[:, r], spline(targets, 1), atol=1e-11, rtol=0)


@pytest.mark.parametrize("k", [4, 160])
def test_pilot_pruning_matches_log_space(k):
    """Conflicting leaves on a large star exhaust the scaled product."""
    rng = np.random.default_rng(723)
    prior = np.array([0.5, 0.3, 0.2])
    pool = -rng.exponential(2, size=(2, 5, k, 3))
    pool[1] = -1000
    for j in range(k):
        pool[1, :, j, j % 3] = 0
    edges = [(k, j) for j in range(k)]
    actual = _tree_profile(pool, *postorder_arrays(edges, k + 1), k + 1, prior, None)
    marginal = logsumexp(pool + np.log(prior), axis=-1, keepdims=True)
    messages = np.logaddexp(np.log(0.98) + pool, np.log(0.02) + marginal)
    expected = logsumexp(messages.sum(axis=2) + np.log(prior), axis=-1)
    np.testing.assert_allclose(actual, expected.T, atol=1e-11, rtol=0)


@pytest.mark.parametrize("k", [2, 4])
def test_merge_proposals_match_materialised_pools(k):
    from barcodecnv.grouping import adaptive_tree as at
    from barcodecnv.grouping.clone_tree import TreeCandidate, make_star_tree

    pilot = TreePilot.build(_grid(), np.full(5, 0.2))
    tree = TreeCandidate(np.arange(4) % k, *make_star_tree(k))
    current = at._Pooled.build(tree, pilot)
    original = current.values.copy()
    rule = pilot.rule(current.profile(pilot), final=True)
    for move, args in zip(at._merges(current), tree.merge_topologies(), strict=True):
        dense = at._Pooled(*tree.merged(current.values, *args))
        np.testing.assert_array_equal(move.tree.z, dense.tree.z)
        np.testing.assert_array_equal(move.profile(pilot), dense.profile(pilot))
        np.testing.assert_array_equal(
            rule.project(move.values), rule.project(dense.values)
        )
    np.testing.assert_array_equal(current.values, original)


@pytest.mark.parametrize("regions", [3, 19])
def test_bounded_vb_matches_full_message_passing(regions):
    rng = np.random.default_rng(71)
    q = 51
    ll = -rng.exponential(0.8, (q, 6, regions, 3))
    # Separate the peaks enough to exercise omission and a second mode.
    x = np.linspace(-1, 1, q)
    ll -= 30 * (np.abs(x[:, None, None, None]) - 0.4) ** 2
    w = rng.normal(size=(q, regions))
    w -= logsumexp(w, axis=0)
    lp = np.log([0.1, 0.8, 0.1])
    z = np.repeat(np.arange(3), 2)
    edges = [(0, 1), (1, 2)]
    a, b, r = postorder_arrays(edges, 3)
    pool = (
        np.stack([ll[:, z == j].sum(1) for j in range(3)], axis=2)
        .transpose(1, 0, 2, 3)
        .copy()
    )
    params = (w.T.copy(), lp, a, b, 2, 3, r, 0.5, 50.0, 15, 1e-4)
    ref = score_tree_vb(ll, w, lp, z, edges, 3)
    with numba_threads(2):
        value, le, lk = f81_vb_fit_rates(pool, *params)
        cached = f81_vb_fit_rates(pool, *params, _scaled_pool(pool))
        for got, want in zip(cached, (value, le, lk), strict=True):
            np.testing.assert_array_equal(got, want)
        score = score_tree_pool(pool, z, edges, 3, w, lp, 0.5, 50.0, 0.2, 1.0)
        row = ll[:, 0].transpose(1, 0, 2).copy()
        moved = score_barcode_move_candidates_par(
            pool, pool[:, :, 0] - row, row, 0, np.array([1, 2]), *params
        )
    np.testing.assert_allclose(value, ref.elbo, atol=1e-11, rtol=0)
    # The full BP messages precede the final beta update. Compare posterior rates.
    expected = digamma(
        [0.5 + ref.expected_events, 50.0 + (regions - ref.expected_events)]
    ) - digamma(50.5 + regions)
    np.testing.assert_allclose([le, lk], expected, atol=1e-11, rtol=0)
    np.testing.assert_allclose(
        score - tree_partition_prior(z, 0.2, 1.0), ref.elbo, atol=1e-11, rtol=0
    )
    for j, result in enumerate(moved, 1):
        new = z.copy()
        new[0] = j
        np.testing.assert_allclose(
            result, score_tree_vb(ll, w, lp, new, edges, 3).elbo, atol=1e-11, rtol=0
        )


def test_replay_tree_grid_after_reload(tmp_path):
    from _helpers import _synthetic_subclonal_dual_calls

    import barcodecnv as bc

    calls = _synthetic_subclonal_dual_calls()
    result = bc.group_clones(
        calls,
        options=bc.SubclonalMixtureOptions(threads=2, clonal_anchor=False, restarts=1),
    )
    result.save(tmp_path / "fit")
    loaded = bc.load_result(tmp_path / "fit")
    indices = np.arange(len(calls.segments))
    _, e, grid, weights, *_ = loaded._build_evidence_channels(calls, indices)
    assert e.offset_nodes.shape == (51, len(indices))
    np.testing.assert_allclose(
        grid, loaded.segment_offset_log_likelihoods, atol=1e-11, rtol=0
    )
    np.testing.assert_allclose(
        weights, loaded.segment_offset_log_weights, atol=1e-11, rtol=0
    )
    with pytest.raises(ValueError, match="membership"):
        replay_reference_tree(e, dict(membership=[99], edges=[]), 1)


@pytest.mark.parametrize("bound", [0.45, 2.0])
def test_zero_rna_evidence_integrates_to_unit_mass(bound):
    # With no RNA information the pilot profile consists of the prior alone.
    x = pilot_grid(bound)
    profile = -0.5 * (x[:, None] / 0.2) ** 2
    rule = adaptive_rule(x, profile, 51, 0.2)
    np.testing.assert_allclose(logsumexp(rule.log_weights), 0, atol=1e-6)


@pytest.mark.parametrize("bound,peak", [(0.45, 0.144), (2.0, 0.144), (2.0, 1.35)])
def test_shared_grid_integrates_competing_offset_modes(bound, peak):
    # A narrow displaced peak, a broader competing peak and a diffuse segment.
    means = np.array([peak, -0.063, 0.0])
    scales = np.array([0.004, 0.014, 0.25])

    def profile(x):
        return -0.5 * ((x - means) / scales) ** 2

    x = pilot_grid(bound)
    p = profile(x[:, None]) - 0.5 * (x[:, None] / 0.2) ** 2
    p -= p.max(axis=0)
    shared = adaptive_rule(x, np.maximum(p, p[:, [1, 0, 2]]), 51, 0.2)
    actual = logsumexp(profile(shared.nodes) + shared.log_weights, axis=0)
    dense = np.linspace(-bound, bound, 10001)
    weights = -0.5 * (dense / 0.2) ** 2
    weights[[0, -1]] -= np.log(2)
    expected = logsumexp(
        profile(dense[:, None]) + weights[:, None], axis=0
    ) - logsumexp(weights)
    np.testing.assert_allclose(actual, expected, atol=0.01, rtol=0)


@pytest.mark.parametrize("count", [31, 51])
def test_wide_pilot_integrates_sharp_pooled_rna(count):
    """A narrow tree mode can lie between pilot knots, even far from zero."""
    from scipy.special import roots_legendre

    x = pilot_grid(2.0)
    means = np.array([0.0, 0.147, -0.715, 1.35])
    drift, lw = drift_quadrature(0.06, 3.0, 1.0, 81)

    def pooled(nodes):
        residual = nodes[:, :, None] + drift - means[:, None]
        return 516 * logsumexp(lw - 0.5 * (residual / 0.035) ** 2, axis=-1)

    values = pooled(x[:, None])
    profile = values - 0.5 * (x[:, None] / 0.2) ** 2
    rule = adaptive_rule(x, profile - profile.max(0), count, 0.2)
    interpolated = rule.project(values.T[:, :, None, None])[:, :, 0, 0].T
    actual = logsumexp(interpolated + rule.log_weights, axis=0)
    u, w = roots_legendre(2501)
    weights = np.log(w) - 0.5 * (2 * u / 0.2) ** 2
    expected = logsumexp(pooled(2 * u[:, None]) + weights[:, None], axis=0)
    np.testing.assert_allclose(actual, expected - logsumexp(weights), atol=0.01, rtol=0)


@pytest.mark.parametrize("k", [16, 96])
def test_f81_rescaling_on_conflicting_star(k):
    """Exercise delayed normalisation and the high-degree log-space fallback."""
    ll = np.full((3, k, 4, 3), -900.0)
    for i in range(k):
        ll[:, i, :, i % 3] = 0.0
    lp = np.log([0.1, 0.8, 0.1])
    w = np.full((3, 4), -np.log(3))
    edges = [(0, i) for i in range(1, k)]
    z = np.arange(k)
    a, b, root = postorder_arrays(edges, k)
    expected = score_tree_vb(ll, w, lp, z, edges, k)
    pool = ll.transpose(2, 0, 1, 3).copy()
    value, le, lk = f81_vb_fit_rates(
        pool, w.T.copy(), lp, a, b, k - 1, k, root, 0.5, 50.0, 15, 1e-4
    )
    assert value == pytest.approx(expected.elbo, abs=1e-10)
    rates = digamma(
        [0.5 + expected.expected_events, 50.0 + (4 - expected.expected_events)]
    ) - digamma(54.5)
    np.testing.assert_allclose([le, lk], rates, atol=1e-11, rtol=0)


def test_drift_excludes_entire_chromosome_and_replays_clips():
    from barcodecnv.core.numerics.rna_drift import calibrate_drift
    from barcodecnv.grouping.options import SegmentNuisanceOptions

    opts = SegmentNuisanceOptions()
    g = replace(_grid(), ref_bound=2.0)
    g = replace(g, haploid_mask=np.zeros(3, bool))
    chrom = ("1", "2", "3")
    adaptive, fit = calibrate_drift(g, chrom, 2, opts)
    dense, _ = calibrate_drift(g, chrom, 2, opts, nodes=267)
    np.testing.assert_allclose(
        adaptive.drift_log_weights, dense.drift_log_weights, atol=1e-5
    )
    np.testing.assert_allclose(
        logsumexp(adaptive.drift_log_weights, axis=-1), 0, atol=1e-12
    )
    y = g.spline(g.xi)
    y[:, 0] = 0
    flat = replace(g, spline=build_rna_spline(g.xi, y))
    changed, _ = calibrate_drift(flat, chrom, 2, opts)
    np.testing.assert_array_equal(
        changed.drift_log_weights[:, 0], adaptive.drift_log_weights[:, 0]
    )
    np.testing.assert_allclose(
        changed.drift_log_weights[:, 2], np.tile(g.drift_log_weights, (4, 1))
    )
    assert not np.allclose(adaptive.drift_log_weights[:, 2], g.drift_log_weights)
    assert calibrate_drift(g, ("1",) * 3, 2, opts)[0] is g
    hap, _ = calibrate_drift(_grid(), chrom, 2, opts)
    np.testing.assert_allclose(
        hap.drift_log_weights[:, 0], np.tile(g.drift_log_weights, (4, 1))
    )
    assert calibrate_drift(g, chrom, 2, replace(opts, adaptive_rna_drift=False))[0] is g
    replay, _ = calibrate_drift(flat, ("3",), 2, opts, fitted=fit)
    np.testing.assert_allclose(
        replay.drift_log_weights[:, 0], adaptive.drift_log_weights[:, 2]
    )
    # Both compact and expanded scoring must slice the barcode-specific
    # weights correctly, including noncontiguous and haploid regions.
    adaptive = replace(adaptive, haploid_mask=_grid().haploid_mask)
    pilot = TreePilot.build(adaptive, np.full(5, 0.2))
    raw = adaptive.evaluate(pilot.x)
    for r in range(3):
        np.testing.assert_allclose(
            raw[:, :, r], adaptive.evaluate(pilot.x, r, r + 1)[:, :, 0]
        )
        for s in range(5):
            values = (
                pilot.values[:, r][:, pilot.lookup[r, :, s]]
                + pilot.alleles[:, r, s, None]
                + pilot.shift[:, r, None]
            )
            np.testing.assert_allclose(raw[:, :, r, s].T, values, atol=1e-11)


def test_drift_compiled_scale_integrals_match_scipy():
    from barcodecnv.core.numerics.rna_drift import _marginals, _scale_weights

    grid = _grid()
    weights = _scale_weights(grid, np.array([0.06, 0.1, 0.45]), 3.0)
    targets = np.linspace(-2.0, 2.0, 135)[:, None] + grid.drift
    ix = grid.xi.searchsorted(targets, side="right") - 1
    coeff = np.ascontiguousarray(grid.spline.c.transpose(2, 3, 1, 0))
    actual = _marginals(coeff, ix, targets - grid.xi[ix], weights)
    ll = grid.spline(targets)
    for i, w in enumerate(weights):
        expected = logsumexp(ll + np.log(w), axis=-1)
        np.testing.assert_allclose(actual[..., i], expected, atol=1e-11, rtol=0)


def test_rejected_split_can_win_after_parent_sweep(monkeypatch):
    from barcodecnv import SubclonalMixtureOptions
    from barcodecnv.grouping import adaptive_tree as at
    from barcodecnv.grouping.clone_tree import TreeCandidate

    # Three barcodes support a distinct dosage. A fourth, wrongly included
    # in the proposal, initially makes the entire split unfavourable.
    n = 12
    x = pilot_grid(0.37)
    af = np.zeros((n, 1, 2))
    af[:, 0, 1] = -5.0
    af[1:4, 0, 1] = 5.0
    pilot = TreePilot(
        np.zeros((n, 1, 1)),
        np.zeros((1, len(x), 2), dtype=int),
        af,
        np.zeros((n, 1)),
        np.array([0.8, 0.2]),
        x,
        0.18,
        np.zeros((len(x), 1)),
        11,
    )
    options = SubclonalMixtureOptions(threads=1)
    current = at._Pooled.build(TreeCandidate(np.zeros(n, dtype=int), [], 1), pilot)
    monkeypatch.setattr(at, "ranked_segment_splits", lambda *_: [np.arange(n) < 4])
    with numba_threads(1):
        profile = current.profile(pilot)
        moves = list(at._splits(pilot, current, 0, np.arange(n), pilot.rule(profile)))
        assert at._best_move(pilot, options.prior, current, profile, moves) is current
        # Excluding barcode 0 must leave it on the wrong side, even though
        # moving it is beneficial when the whole parent is eligible.
        restricted, _ = at._barcode_sweep(
            pilot, options, moves[0].tree, members=np.arange(1, 4)
        )
        assert restricted.z[0] == restricted.z[1] != restricted.z[4]
        winner = at._polish_splits(pilot, options, current)
    np.testing.assert_array_equal(np.flatnonzero(winner.tree.z), [1, 2, 3])
    np.testing.assert_array_equal(current.tree.z, np.zeros(n))


def test_polished_daughter_can_attach_to_another_clone():
    from barcodecnv import SubclonalMixtureOptions
    from barcodecnv.grouping import adaptive_tree as at
    from barcodecnv.grouping.clone_tree import TreeCandidate

    # Clone 1 is intermediate between 0 and the proposed daughter 2.
    # The proposal attaches 2 to its original parent 0 instead.
    z = np.repeat(np.arange(3), 4)
    signals = np.array([[-5, -5], [5, -5], [5, 5]])[z]
    af = np.zeros((len(z), 12, 2))
    af[:, :, 1] = np.tile(signals, 6)
    x = pilot_grid(0.37)
    pilot = TreePilot(
        np.zeros((len(z), 12, 1)),
        np.zeros((12, len(x), 2), dtype=int),
        af,
        np.zeros((len(z), 12)),
        np.array([0.8, 0.2]),
        x,
        0.18,
        np.zeros((len(x), 12)),
        11,
    )
    current = at._Pooled.build(TreeCandidate(z % 2, [(0, 1)], 2), pilot)
    options = SubclonalMixtureOptions(threads=1)
    with numba_threads(1):
        winner = at._polish_splits(pilot, options, current)
    np.testing.assert_array_equal(winner.tree.z, z)
    assert set(winner.tree.edges) == {(0, 1), (1, 2)}


@pytest.mark.parametrize("strength,accept", [(1.0, False), (2.5, True)])
def test_local_fork_can_rescue_a_losing_daughter(strength, accept):
    from barcodecnv import SubclonalMixtureOptions
    from barcodecnv.grouping import adaptive_tree as at
    from barcodecnv.grouping.clone_tree import TreeCandidate

    # The two large signals favour different events. The last two barcodes
    # favour neither event, with varying evidence against the first one.
    z = np.repeat(np.arange(3), [4, 2, 2])
    signals = np.array([[5, -5], [-5, 5], [-strength, -5]])[z]
    af = np.zeros((len(z), 4, 2))
    af[:, :, 1] = np.tile(signals, 2)
    x = pilot_grid(0.37)
    pilot = TreePilot(
        np.zeros((len(z), 4, 1)),
        np.zeros((4, len(x), 2), dtype=int),
        af,
        np.zeros((len(z), 4)),
        np.array([0.8, 0.2]),
        x,
        0.18,
        np.zeros((len(x), 4)),
        11,
    )
    options = SubclonalMixtureOptions(threads=1)
    current = at._Pooled.build(TreeCandidate(z % 2, [(0, 1)], 2), pilot)
    with numba_threads(1):
        profile = current.profile(pilot)
        [(parent, _, moves)] = at._regional_trials(pilot, current, profile)
        direct = list(moves)
        assert parent == 0 and direct
        assert at._best_move(pilot, options.prior, current, profile, direct) is current
        winner = at._local_split_pass(pilot, options, current)
    if accept:
        np.testing.assert_array_equal(winner.tree.z, z)
        assert winner.tree.n_nodes == 4
        assert all(3 in edge for edge in winner.tree.edges)
        np.testing.assert_allclose(winner.values, pilot.pool(z))
    else:
        assert winner is current
    np.testing.assert_array_equal(current.tree.z, z % 2)


def test_peer_floor_holds_out_whole_chromosome_and_skips_sparse_parents():
    from barcodecnv.core.numerics.rna_drift import peer_drift_floors

    chrom = ("1", "1", "2", "3", "4")
    z = np.repeat([0, 1, 2], [4, 4, 3])
    totals = np.full((2, len(z), len(chrom)), 500.0)
    totals[:, z == 1] = 10
    totals[0, 0, 2] += 30
    original, eligible = peer_drift_floors(totals, chrom, z, 0.06, 4)
    assert eligible == [0]
    np.testing.assert_array_equal(original["1"], [0.02] * 4 + [0.06] * 7)
    totals[0, :4, :2] *= np.array([0.1, 0.5, 1.5, 5])[:, None]
    changed, _ = peer_drift_floors(totals, chrom, z, 0.06, 4)
    assert changed["1"] == original["1"]
    assert changed.get("3") != original["3"]


def test_peer_drift_preserves_excess_variance_and_replays_subsets():
    from barcodecnv.core.numerics.rna_drift import calibrate_drift
    from barcodecnv.grouping.options import SegmentNuisanceOptions

    opts = SegmentNuisanceOptions()
    g = replace(_grid(), ref_bound=2.0)
    chrom = ("1", "2", "3")
    fitted = {k: np.eye(6)[:4].tolist() for k in chrom}
    floors = {"1": [0.02, 0.03, 0.06, 0.06]}
    previous, _ = calibrate_drift(g, chrom, 2, opts, fitted=fitted)
    revised, _ = calibrate_drift(g, chrom, 2, opts, fitted=fitted, floors=floors)
    np.testing.assert_array_equal(
        previous.drift_log_weights[:, 1:], revised.drift_log_weights[:, 1:]
    )
    np.testing.assert_array_equal(
        previous.drift_log_weights[2:], revised.drift_log_weights[2:]
    )
    for b, scale in enumerate([0.02, np.sqrt(0.10**2 - 0.06**2 + 0.03**2)]):

        def density(sd):
            return -2 * np.log1p((g.drift / sd) ** 2 / 3)

        expected = g.drift_log_weights + density(scale) - density(0.06)
        np.testing.assert_allclose(
            revised.drift_log_weights[b, 0], expected - logsumexp(expected), atol=1e-12
        )
    clip, _ = calibrate_drift(g, ("1",), 2, opts, fitted=fitted, floors=floors)
    np.testing.assert_array_equal(
        clip.drift_log_weights[:, 0], revised.drift_log_weights[:, 0]
    )


@pytest.mark.parametrize("contrast,ploidy", [(False, 2.0), (True, 2.0), (True, 1.0)])
def test_peer_refinement_one_parent_and_replay(contrast, ploidy):
    from barcodecnv import SubclonalMixtureOptions, TotalCNModel3States
    from barcodecnv.core.numerics.rna_drift import calibrate_drift
    from barcodecnv.grouping import adaptive_tree as at
    from barcodecnv.grouping.segment_evidence import AssembledEvidence, EvidenceChannels

    options = SubclonalMixtureOptions(threads=1)
    chrom = ("1", "2", "3")
    grid = _grid()
    shifts = np.zeros((4, 3, 1))
    if contrast:
        shifts[:2, 0] = -0.69
    # A custom haploid candidate still uses the diploid model's calibrated drift.
    ratio = 2.0 / ploidy
    shifts += np.log(ratio)
    raw = replace(
        grid,
        haploid=None,
        haploid_mask=None,
        spline=build_rna_spline(grid.xi, -500 * (grid.xi - shifts) ** 2),
        alleles=np.zeros_like(grid.alleles),
        ploidy_ratio=ratio,
    )
    fitted = {k: np.eye(6)[[0] * 4].tolist() for k in chrom}
    grid, _ = calibrate_drift(raw, chrom, 2, options.nuisance, fitted=fitted)
    prior = np.full(5, 0.2)
    channels = EvidenceChannels(
        grid,
        np.zeros(11),
        np.ones(5),
        (),
        (),
        prior,
        np.zeros(4),
        TotalCNModel3States(),
        False,
        chromosomes=chrom,
        drift_posterior=fitted,
        rna_totals=np.full((2, 4, 3), 500.0),
    )
    ll, w, nodes, marginal = grid.refine(prior)
    ll, shift = grid.normalize(ll)
    ev = AssembledEvidence(channels, ploidy, ll, shift, prior, w, nodes, marginal)
    tree = at.ct.TreeCandidate(np.zeros(4, dtype=int), [], 1)
    fit = at.ct.summarize_tree(at.ct.make_search(ll, w, prior, options), tree)
    missing = replace(ev, channels=replace(channels, drift_posterior=None))
    assert at.refine_peer_drift(missing, fit, None, options)[0] is missing
    result, winner, pilot = at.refine_peer_drift(ev, fit, None, options)
    if not contrast:
        assert result is ev and winner is fit and pilot is None
        return
    assert winner.n_groups == 2
    replay, _ = calibrate_drift(
        raw,
        chrom,
        2,
        options.nuisance,
        fitted=fitted,
        floors=result.channels.drift_floors,
    )
    np.testing.assert_allclose(result.segment_ll_marginal, replay.refine(prior)[3])
    assert not np.allclose(marginal, result.segment_ll_marginal)


def test_marker_span_drift_limit_and_continuity():
    from barcodecnv.core.numerics.rna_drift import segment_drift_scales

    n = np.array([0, 149, 150, 151, 300, 10**9])
    s = segment_drift_scales(n, 0.06)
    np.testing.assert_array_equal(s[:3], 0.06)
    assert 0.059 < s[3] < 0.06
    assert s[4] ** 2 == pytest.approx((0.06**2 + 0.035**2) / 2)
    assert s[-1] == pytest.approx(0.035)
    np.testing.assert_allclose(segment_drift_scales(n, 0.12), 2 * s)


def test_marker_span_and_peer_drift_use_tighter_scale_once():
    from barcodecnv.core.numerics.rna_drift import calibrate_drift
    from barcodecnv.grouping.options import SegmentNuisanceOptions

    opts = SegmentNuisanceOptions()
    g = replace(_grid(), ref_bound=2.0)
    chrom = ("1", "1", "X")
    fitted = {"1": np.eye(6)[:4].tolist()}
    peer = {"1": [0.02, 0.06, 0.055, 0.06]}
    old, _ = calibrate_drift(g, chrom, 2, opts, fitted=fitted, floors=peer)
    new, _ = calibrate_drift(
        g, chrom, 2, opts, fitted=fitted, floors=peer, marker_counts=[300, 12, 300]
    )
    np.testing.assert_array_equal(
        new.drift_log_weights[:, 1:], old.drift_log_weights[:, 1:]
    )
    a = np.sqrt((0.06**2 + 0.035**2) / 2)
    expected, _ = calibrate_drift(
        g, ("1",), 2, opts, fitted=fitted, floors={"1": [0.02, a, a, a]}
    )
    np.testing.assert_allclose(
        new.drift_log_weights[:, 0], expected.drift_log_weights[:, 0], atol=1e-12
    )
    assert (
        np.max(np.abs(new.drift_log_weights[:, 0] - old.drift_log_weights[:, 0])) > 1e-4
    )
