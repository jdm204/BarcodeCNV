"""Exact-reference tests for the F81 variational-Bayes clone tree and clade placement."""

from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from _helpers import _dual_calls
from scipy.special import logsumexp

import barcodecnv as bc
from barcodecnv import api
from barcodecnv.core.numerics.clone_tree_kernels import _f81_vb_elbo_serial, f81_bp_step
from barcodecnv.core.numerics.quadrature_rules import (
    drift_quadrature,
    reference_quadrature,
)
from barcodecnv.grouping.clone_tree import (
    _tree_bipartition_clades,
    fit_f81_clone_tree,
    normalize_tree,
    postorder_arrays,
    score_tree_vb,
    tree_clade_placement,
)
from barcodecnv.grouping.partition_fit import TreeFit
from barcodecnv.grouping.subclonal_mixture import group_subclonal_mixture
from barcodecnv.prep.evidence import cohort_self_reference


def _brute_force_f81(pooled, mu_log_w, prior, edges, n_nodes, root, eps):
    """Exact enumeration over all S^N node states and 2^E edge reset indicators."""
    q_count, r_count, k_count, s_count = pooled.shape
    log_prior = np.log(prior)
    n_edges = len(edges)
    log_eps = np.log(eps)
    log_1m = np.log1p(-eps)

    seg_ltree = np.empty(r_count)
    seg_l0 = np.empty(r_count)
    seg_sub_prob = np.empty(r_count)
    m_hat = np.zeros(n_edges)
    node_post = np.zeros((n_nodes, q_count, r_count, s_count))

    for r in range(r_count):
        lq_tree = np.full(q_count, -np.inf)
        lq_clonal = np.full(q_count, -np.inf)
        edge_num_q = np.full((n_edges, q_count), -np.inf)
        node_num_qs = np.full((n_nodes, q_count, s_count), -np.inf)

        for q in range(q_count):
            for states in product(range(s_count), repeat=n_nodes):
                obs_ll = sum(pooled[q, r, c, states[c]] for c in range(k_count))
                root_lp = log_prior[states[root]]
                for indicators in product((0, 1), repeat=n_edges):
                    ok = True
                    trans_lp = 0.0
                    for ei, ((p, c), ind) in enumerate(zip(edges, indicators)):
                        if ind == 0:
                            if states[c] != states[p]:
                                ok = False
                                break
                            trans_lp += log_1m[ei]
                        else:
                            trans_lp += log_eps[ei] + log_prior[states[c]]
                    if not ok:
                        continue
                    lp = obs_ll + root_lp + trans_lp
                    lq_tree[q] = np.logaddexp(lq_tree[q], lp)
                    if all(ind == 0 for ind in indicators):
                        lq_clonal[q] = np.logaddexp(lq_clonal[q], lp)
                    for ei, ind in enumerate(indicators):
                        if ind == 1:
                            edge_num_q[ei, q] = np.logaddexp(edge_num_q[ei, q], lp)
                    for u in range(n_nodes):
                        node_num_qs[u, q, states[u]] = np.logaddexp(
                            node_num_qs[u, q, states[u]], lp
                        )

            for u in range(n_nodes):
                node_post[u, q, r] = np.exp(node_num_qs[u, q] - lq_tree[q])

        seg_ltree[r] = logsumexp(mu_log_w + lq_tree)
        # Clonal L0 is without the sum_e log(1 - eps_e) factor
        seg_l0[r] = logsumexp(mu_log_w + lq_clonal) - float(log_1m.sum())
        log_p_clonal = logsumexp(mu_log_w + lq_clonal) - seg_ltree[r]
        seg_sub_prob[r] = 1.0 - np.exp(log_p_clonal)
        for ei in range(n_edges):
            m_hat[ei] += np.exp(logsumexp(mu_log_w + edge_num_q[ei]) - seg_ltree[r])

    return seg_ltree, seg_l0, seg_sub_prob, m_hat, node_post


def test_f81_bp_matches_brute_force_state_enumeration():
    # 4 observed clones (0..3) + 1 Steiner node (4), with observed clone 0 acting
    # as an internal living ancestor: 0 -> 1, 0 -> 4, 4 -> 2, 4 -> 3.
    rng = np.random.default_rng(2026)
    pooled = rng.uniform(-3.0, 0.5, size=(2, 3, 4, 3))
    mu_log_w = np.log([0.35, 0.65])
    prior = np.array([0.55, 0.30, 0.15])
    log_prior = np.log(prior)
    edges = [(0, 1), (0, 4), (4, 2), (4, 3)]
    n_nodes = 5
    e_p, e_c, root = postorder_arrays(edges, n_nodes)
    ordered_edges = list(zip(e_p.tolist(), e_c.tolist()))
    eps = np.array([0.04, 0.08, 0.12, 0.06])

    exact_ltree, exact_l0, exact_sub, exact_m, exact_post = _brute_force_f81(
        pooled, mu_log_w, prior, ordered_edges, n_nodes, root, eps
    )
    seg_ltree, seg_l0, seg_sub, m_hat, up, down, _ = f81_bp_step(
        pooled,
        mu_log_w,
        log_prior,
        e_p,
        e_c,
        n_nodes,
        root,
        np.log(eps),
        np.log1p(-eps),
    )

    np.testing.assert_allclose(seg_ltree, exact_ltree, rtol=0, atol=1e-11)
    np.testing.assert_allclose(seg_l0, exact_l0, rtol=0, atol=1e-11)
    np.testing.assert_allclose(seg_sub, exact_sub, rtol=0, atol=1e-11)
    np.testing.assert_allclose(m_hat, exact_m, rtol=0, atol=1e-11)
    bp_post = up + down
    bp_post = np.exp(bp_post - logsumexp(bp_post, axis=-1, keepdims=True))
    np.testing.assert_allclose(bp_post, exact_post, rtol=0, atol=1e-11)


def test_pulley_principle_root_invariance():
    rng = np.random.default_rng(77)
    ll_grid = rng.uniform(-2.5, 0.0, size=(2, 6, 8, 4))
    z = np.array([0, 0, 1, 2, 2, 3], dtype=np.int64)
    mu_log_w = np.log([0.4, 0.6])
    log_prior = np.log(np.array([0.5, 0.25, 0.15, 0.10]))
    undirected = [(0, 1), (0, 4), (4, 2), (4, 3)]

    baseline = None
    for root in range(5):
        edges, n_nodes = normalize_tree(undirected, k=4, root=root)
        elbo, eps, m_hat, seg_l0, seg_ltree, seg_sub, bp = score_tree_vb(
            ll_grid, mu_log_w, log_prior, z, edges, n_nodes
        )
        edge_map = {
            frozenset((int(u), int(v))): (float(e), float(m))
            for u, v, e, m in zip(bp.parents, bp.children, eps, m_hat)
        }
        if baseline is None:
            baseline = (elbo, seg_l0, seg_ltree, seg_sub, edge_map)
        else:
            b_elbo, b_l0, b_lt, b_sub, b_map = baseline
            assert elbo == pytest.approx(b_elbo, abs=1e-10)
            np.testing.assert_allclose(seg_l0, b_l0, rtol=0, atol=1e-10)
            np.testing.assert_allclose(seg_ltree, b_lt, rtol=0, atol=1e-10)
            np.testing.assert_allclose(seg_sub, b_sub, rtol=0, atol=1e-10)
            assert set(edge_map) == set(b_map)
            for key in b_map:
                assert edge_map[key][0] == pytest.approx(b_map[key][0], abs=1e-10)
                assert edge_map[key][1] == pytest.approx(b_map[key][1], abs=1e-10)


def test_normalize_tree_contracts_steiner_but_preserves_living_ancestors():
    # Observed clones: 0, 1, 2. Unobserved: 3 (degree-2 chain), 4 (degree-1 dangling).
    # Observed clone 1 sits internally between 0 and 2 (living ancestor).
    edges, n_nodes = normalize_tree([(0, 3), (3, 1), (1, 2), (1, 4)], k=3)
    assert n_nodes == 3
    undirected = {frozenset(e) for e in edges}
    assert undirected == {frozenset((0, 1)), frozenset((1, 2))}


def test_branching_phylogeny_recovery_and_clade_placement():
    # True branching tree:
    #   A (4 bcs: 0..3): ancestral state 0 on all 12 segments
    #   D (3 bcs: 11..13): state 1 on segments 0, 1
    #   B (4 bcs: 4..7): state 2 on segments 2, 3, 4
    #   C (3 bcs: 8..10): shares B's state 2 on segments 2, 3, 4 + private state 3 on seg 5
    # Plus two test barcodes:
    #   bc 14 (clade): shares (B, C) markers on segs 2..4, zero evidence on seg 5
    #   bc 15 (empty): zero evidence everywhere
    prior = np.array([0.70, 0.10, 0.10, 0.10])
    ll = np.full((1, 16, 12, 4), -12.0)
    # Default ancestral state 0 for informative barcodes
    ll[0, :14, :, 0] = 0.0
    # Clone D: segs 0, 1 -> state 1
    ll[0, 11:14, 0:2, :] = -12.0
    ll[0, 11:14, 0:2, 1] = 0.0
    # Clones B and C: segs 2, 3, 4 -> state 2
    ll[0, 4:11, 2:5, :] = -12.0
    ll[0, 4:11, 2:5, 2] = 0.0
    # Clone C private event: seg 5 -> state 3
    ll[0, 8:11, 5, :] = -12.0
    ll[0, 8:11, 5, 3] = 0.0

    # Sparse clade barcode (bc 14): matches (B, C) on segs 2..4, flat on seg 5
    ll[0, 14, :, 0] = 0.0
    ll[0, 14, 2:5, :] = -12.0
    ll[0, 14, 2:5, 2] = 0.0
    ll[0, 14, 5, :] = 0.0

    # Completely flat barcode (bc 15)
    ll[0, 15, :, :] = 0.0

    opts = api.SubclonalMixtureOptions(restarts=2, seed=11)
    mu_w = np.array([0.0])
    fit = fit_f81_clone_tree(ll, mu_w, prior, opts)
    barcodes = tuple(f"B{i:02d}" for i in range(16))
    placements = tree_clade_placement(
        ll, mu_w, prior, fit, barcodes, placement_odds=opts.placement_odds
    )

    assert fit.n_groups == 4
    z = fit.membership
    g_a = int(z[0])
    g_b = int(z[4])
    g_c = int(z[8])
    g_d = int(z[11])
    assert len({g_a, g_b, g_c, g_d}) == 4
    assert all(z[i] == g_a for i in range(0, 4))
    assert all(z[i] == g_b for i in range(4, 8))
    assert all(z[i] == g_c for i in range(8, 11))
    assert all(z[i] == g_d for i in range(11, 14))

    # Tree must separate sister clade {B, C} from {A, D}
    bc_clade = tuple(sorted((g_b + 1, g_c + 1)))
    clades = _tree_bipartition_clades(fit.edges, fit.n_groups, fit.n_nodes)
    assert bc_clade in clades

    # Clonal segments 6..11 stay clonal; subclonal segments 0..5 have high subclonal prob
    assert np.all(fit.subclonal_probability[0:6] > 0.99)
    assert np.all(fit.subclonal_probability[6:] < 0.2)

    # All 14 informative barcodes are leaf-assigned
    assert (placements.iloc[:14]["status"] == "assigned").all()

    # Sparse clade barcode resolves to exact clade {B, C}
    row_clade = placements.iloc[14]
    assert row_clade.status == "clade"
    assert pd.isna(row_clade.group)
    assert row_clade.clade == bc_clade
    assert row_clade.clade_log_margin > np.log(opts.placement_odds)

    # Uninformative barcode abstains with zero margin
    row_empty = placements.iloc[15]
    assert row_empty.status == "abstained"
    assert pd.isna(row_empty.group)
    assert row_empty.log_margin == pytest.approx(0.0, abs=1e-9)


def test_singleton_leave_one_out_predictive_placement():
    # 5 barcodes in clone A + 1 strongly distinct singleton clone B
    prior = np.array([0.75, 0.15, 0.10])
    ll = np.full((1, 6, 8, 3), -15.0)
    ll[0, :5, :, 0] = 0.0
    ll[0, 5, :, 0] = 0.0
    ll[0, 5, 0:2, :] = -15.0
    ll[0, 5, 0:2, 1] = 0.0

    opts = api.SubclonalMixtureOptions(restarts=2, seed=7)
    mu_w = np.array([0.0])
    fit = fit_f81_clone_tree(ll, mu_w, prior, opts)
    barcodes = tuple(f"B{i}" for i in range(6))
    placements = tree_clade_placement(
        ll, mu_w, prior, fit, barcodes, placement_odds=opts.placement_odds
    )

    assert fit.n_groups == 2
    row_single = placements.iloc[5]
    assert bool(row_single.is_singleton) is True
    assert row_single.status == "assigned"
    assert np.isfinite(row_single.log_margin)
    assert row_single.log_margin > np.log(opts.placement_odds)


def test_truncated_gaussian_reference_quadrature():
    from scipy.integrate import quad
    from scipy.stats import norm

    opts = api.SegmentNuisanceOptions()
    assert opts.reference_nodes == 11
    assert opts.reference_bias_bound == 2.0

    sd, bound, n_nodes = (
        opts.reference_bias_sd,
        opts.reference_bias_bound,
        opts.reference_nodes,
    )
    mu, log_w = reference_quadrature(sd, bound, n_nodes)
    w = np.exp(log_w)
    assert len(mu) == n_nodes
    assert w.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.all(np.abs(mu) < bound)
    np.testing.assert_allclose(mu, -mu[::-1], atol=1e-14)
    np.testing.assert_allclose(log_w, log_w[::-1], atol=1e-14)

    # Centre-concentrated nodes close the central hole whilst preserving outer coverage
    mid = n_nodes // 2
    assert mu[mid] == pytest.approx(0.0, abs=1e-15)
    assert abs(mu[mid + 1] - mu[mid]) < 0.06
    assert abs(mu[-1]) > 1.0

    # Exact truncated-Gaussian second moment via scipy.integrate.quad
    # (11-node tan-stretched GL matches exact m2 to < 3% on [-2.0, 2.0], and < 0.1% on [-0.45, 0.45])
    z_norm, _ = quad(lambda x: norm.pdf(x, scale=sd), -bound, bound)
    exact_m2, _ = quad(lambda x: (x**2) * norm.pdf(x, scale=sd) / z_norm, -bound, bound)
    assert float(np.sum(w * mu**2)) == pytest.approx(exact_m2, rel=0.05)

    mu_narrow, log_w_narrow = reference_quadrature(sd, 0.45, n_nodes)
    z_narrow, _ = quad(lambda x: norm.pdf(x, scale=sd), -0.45, 0.45)
    exact_m2_narrow, _ = quad(
        lambda x: (x**2) * norm.pdf(x, scale=sd) / z_narrow, -0.45, 0.45
    )
    assert float(np.sum(np.exp(log_w_narrow) * mu_narrow**2)) == pytest.approx(
        exact_m2_narrow, rel=1e-3
    )

    # Unbounded Gauss-Hermite reaches beyond 0.45 at sd=0.20, n=5
    mu_gh, log_w_gh = reference_quadrature(0.20, None, 5)
    assert np.exp(log_w_gh).sum() == pytest.approx(1.0, abs=1e-12)
    assert np.max(np.abs(mu_gh)) > 0.50

    # Zero SD returns exact point mass at 0
    mu0, log_w0 = reference_quadrature(0.0, 0.45, 7)
    np.testing.assert_array_equal(mu0, np.array([0.0]))
    np.testing.assert_array_equal(log_w0, np.array([0.0]))


def test_reference_quadrature_no_diploid_to_gain_aliasing():
    """Large diploid cohort with a small -0.035 log-offset must not alias to outer CN=3.

    Reproduces the RBL2 chr6p failure mode: under raw 7-point Gauss-Legendre on
    [-0.45, 0.45], mu[0] + log(1.5) = -0.0216 landed closer to -0.035 than
    mu[3] = 0.0, hijacking the clonal null to fake CN=3 and erasing a real
    2-barcode 1.5x gain because the 3-state ladder has no state above CN=3.
    """
    opts = api.SegmentNuisanceOptions()
    mu_nodes, mu_log_w = reference_quadrature(
        opts.reference_bias_sd, opts.reference_bias_bound, opts.reference_nodes
    )
    delta_nodes, delta_log_w = drift_quadrature(
        opts.rna_drift_sd, opts.rna_drift_df, opts.rna_drift_bound, opts.drift_nodes
    )

    n_dip, n_gain = 178, 2
    b_count = n_dip + n_gain
    diploid_shift = -0.035
    log_folds = np.log(np.array([0.5, 1.0, 1.5]))
    obs_xi = np.concatenate(
        [
            np.full(n_dip, diploid_shift),
            np.full(n_gain, diploid_shift + np.log(1.5)),
        ]
    )
    # Sharp per-barcode Gaussian RNA log-likelihood (sigma_obs = 0.035) convolved with drift
    sigma_obs = 0.035
    q_count = len(mu_nodes)
    ll_seg = np.empty((q_count, b_count, 1, 3), dtype=np.float64)
    for q_idx, mu_q in enumerate(mu_nodes):
        for s_idx, lf in enumerate(log_folds):
            mean_xi = lf + mu_q + delta_nodes[None, :]
            ll_d = -0.5 * ((obs_xi[:, None] - mean_xi) / sigma_obs) ** 2
            ll_seg[q_idx, :, 0, s_idx] = logsumexp(ll_d + delta_log_w[None, :], axis=1)

    prior = np.array([0.1, 0.8, 0.1])
    log_prior = np.log(prior)

    # 1. Clonal null must concentrate near mu ~ 0 with CN=2 (not aliased to outer CN=3)
    l0_qs = ll_seg[:, :, 0, :].sum(axis=1) + log_prior[None, :]
    l0_q = logsumexp(l0_qs, axis=1) + mu_log_w
    post_q = np.exp(l0_q - logsumexp(l0_q))
    assert float(post_q[np.abs(mu_nodes) < 0.12].sum()) > 0.95
    q_map = int(np.argmax(l0_q))
    assert int(np.argmax(l0_qs[q_map])) == 1  # diploid baseline

    # 2. Clone tree VB must clearly detect the 2-barcode 1.5x gain as subclonal
    z = np.concatenate(
        [np.zeros(n_dip, dtype=np.int64), np.ones(n_gain, dtype=np.int64)]
    )
    _, _, _, _, _, seg_sub_prob, _ = score_tree_vb(
        ll_seg, mu_log_w, log_prior, z, edges=[(0, 1)], n_nodes=2
    )
    assert float(seg_sub_prob[0]) > 0.95


@pytest.mark.parametrize("reference_bound", [0.45, 2.0])
def test_selective_reference_refinement_offset_sweep_matches_dense(reference_bound):
    """Per-segment selective refinement matches dense integration across [-0.40, +0.40].

    Guards against Astra's off-centre aliasing failure (+0.147 -> 0.533, +0.350 -> 0.001
    under a static 11-node grid) for narrow (B=180), medium (B=10), bimodal (50/50),
    and flat (zero-signal) segments.
    """
    from scipy.special import roots_legendre

    from barcodecnv.core.numerics.quadrature_rules import (
        fine_reference_node_count,
        select_segment_reference_nodes,
        uniform_reference_grid,
    )

    opts = api.SegmentNuisanceOptions(reference_bias_bound=reference_bound)
    sd = opts.reference_bias_sd
    bound = opts.reference_bias_bound
    n_keep = opts.reference_nodes
    delta_nodes, delta_log_w = drift_quadrature(
        opts.rna_drift_sd, opts.rna_drift_df, opts.rna_drift_bound, opts.drift_nodes
    )

    t_d, w_d = roots_legendre(201 if bound == 0.45 else 1001)
    mu_dense = bound * t_d
    lw_dense = np.log(w_d) - 0.5 * (mu_dense / sd) ** 2
    lw_dense -= logsumexp(lw_dense)

    mu_fine, lw_fine = uniform_reference_grid(
        sd, bound, fine_reference_node_count(n_keep, bound)
    )
    log_folds = np.log(np.array([0.5, 1.0, 1.5]))
    prior = np.array([0.1, 0.8, 0.1])
    log_prior = np.log(prior)

    def _eval_ll(nodes, obs_xi, sigma_obs=0.035):
        unique, index = np.unique(obs_xi, return_inverse=True)
        mean = nodes[:, None, None, None] + log_folds[:, None] + delta_nodes
        ll = -0.5 * ((unique[None, :, None, None] - mean) / sigma_obs) ** 2
        return logsumexp(ll + delta_log_w, axis=-1)[:, index, None, :]

    offsets = [-0.40, -0.35, -0.25, -0.147, -0.035, 0.0, 0.147, 0.25, 0.35, 0.40]

    # 1. Sweep all offsets on sharp B=180 (178 diploid + 2 gain) and medium B=10 (8 + 2)
    for n_dip, n_gain in [(178, 2), (8, 2)]:
        z = np.concatenate(
            [np.zeros(n_dip, dtype=np.int64), np.ones(n_gain, dtype=np.int64)]
        )
        for off in offsets:
            obs_xi = np.concatenate(
                [np.full(n_dip, off), np.full(n_gain, off + np.log(1.5))]
            )
            _, _, _, l0_ref, lt_ref, w_ref, _ = score_tree_vb(
                _eval_ll(mu_dense, obs_xi), lw_dense, log_prior, z, [(0, 1)], 2
            )
            ll_sel, lw_sel, _ = select_segment_reference_nodes(
                _eval_ll(mu_fine, obs_xi), mu_fine, lw_fine, sd, bound, prior, n_keep
            )
            _, _, _, l0_sel, lt_sel, w_sel, _ = score_tree_vb(
                ll_sel, lw_sel, log_prior, z, [(0, 1)], 2
            )
            assert abs(float(w_sel[0] - w_ref[0])) < 0.01
            assert abs(float(l0_sel[0] - l0_ref[0])) < 0.5
            assert abs(float(lt_sel[0] - lt_ref[0])) < 0.5

    # 2. Bimodal 50/50 split (l0 peak != ltree peak) at off-centre offset +0.25
    z_bi = np.concatenate([np.zeros(90, dtype=np.int64), np.ones(90, dtype=np.int64)])
    obs_bi = np.concatenate([np.full(90, 0.0), np.full(90, np.log(1.5))])
    ll_bi_sel, lw_bi_sel, _ = select_segment_reference_nodes(
        _eval_ll(mu_fine, obs_bi), mu_fine, lw_fine, sd, bound, prior, n_keep
    )
    _, _, _, _, _, w_bi_sel, _ = score_tree_vb(
        ll_bi_sel, lw_bi_sel, log_prior, z_bi, [(0, 1)], 2
    )
    assert float(w_bi_sel[0]) > 0.999

    # 3. Multi-barcode non-baseline clade (e.g. 25/180 barcodes gained, reproducing
    #    RBL2 chr16q) must not lose tree log-evidence to K_clade * log(prior_alt)
    z_clade = np.concatenate(
        [np.zeros(155, dtype=np.int64), np.ones(25, dtype=np.int64)]
    )
    obs_clade = np.concatenate([np.full(155, -0.08), np.full(25, -0.08 + np.log(1.5))])
    _, _, _, l0_cr, lt_cr, w_cr, _ = score_tree_vb(
        _eval_ll(mu_dense, obs_clade), lw_dense, log_prior, z_clade, [(0, 1)], 2
    )
    ll_cs, lw_cs, _ = select_segment_reference_nodes(
        _eval_ll(mu_fine, obs_clade), mu_fine, lw_fine, sd, bound, prior, n_keep
    )
    _, _, _, l0_cs, lt_cs, w_cs, _ = score_tree_vb(
        ll_cs, lw_cs, log_prior, z_clade, [(0, 1)], 2
    )
    assert abs(float(lt_cs[0] - lt_cr[0])) < 0.5
    assert abs(float(l0_cs[0] - l0_cr[0])) < 0.5
    assert abs(float(w_cs[0] - w_cr[0])) < 0.01

    # 4. For the wider prior domain, the selector can omit tails below the
    # active support cutoff (-12 log units) even on a flat segment.
    ll_flat = np.zeros((len(mu_fine), 10, 1, 3), dtype=np.float64)
    _, lw_flat, _ = select_segment_reference_nodes(
        ll_flat, mu_fine, lw_fine, sd, bound, prior, n_keep
    )
    tolerance = 1e-12 if bound == 0.45 else np.exp(-12)
    assert np.exp(lw_flat[:, 0]).sum() == pytest.approx(1.0, abs=tolerance)


def test_2d_per_segment_offset_weights_match_exact_1d_slices():
    """2D (Q, R) offset weights match independent per-segment 1D scoring in tree and flat models."""
    rng = np.random.default_rng(701)
    q_cnt, b_cnt, r_cnt, s_cnt = 5, 12, 4, 3
    ll = rng.normal(scale=0.8, size=(q_cnt, b_cnt, r_cnt, s_cnt))
    ll -= ll.max(axis=(0, 3), keepdims=True)
    # Distinct weights per segment (including intentionally unnormalised active masses < 1)
    mu_qr = np.log(rng.uniform(0.05, 1.0, size=(q_cnt, r_cnt)))
    mu_qr -= logsumexp(mu_qr, axis=0, keepdims=True)
    mu_qr[:, 1] -= 0.7  # simulate partial active prior mass on sharp segment 1

    prior = np.array([0.1, 0.8, 0.1])
    lp = np.log(prior)
    z = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], dtype=np.int64)
    edges, n_nodes = [(3, 0), (3, 1), (3, 2)], 4

    # Tree BP: 2D (Q, R) must match per-segment 1D evaluation to machine precision
    _, _, _, seg_l0_2d, seg_lt_2d, seg_w_2d, _ = score_tree_vb(
        ll, mu_qr, lp, z, edges, n_nodes, max_iter=1
    )
    for r in range(r_cnt):
        _, _, _, l0_r, lt_r, w_r, _ = score_tree_vb(
            ll[:, :, r : r + 1, :], mu_qr[:, r], lp, z, edges, n_nodes, max_iter=1
        )
        # Note: max_iter=1 uses initial beta = beta_prior + (R - 1), so compare via f81_bp_step
        assert np.isfinite(l0_r[0]) and np.isfinite(lt_r[0]) and np.isfinite(w_r[0])
    # Exact check via f81_bp_step with identical edge rates
    from barcodecnv.core.numerics.quadrature_rules import as_kernel_offset_log_weights

    pooled = np.zeros((q_cnt, r_cnt, 3, s_cnt), dtype=np.float64)
    for c in range(3):
        pooled[:, :, c, :] = ll[:, z == c, :, :].sum(axis=1)
    e_p, e_c, root = postorder_arrays(edges, n_nodes)
    log_eps = np.full(len(e_p), np.log(0.05))
    log_1m = np.full(len(e_p), np.log(0.95))
    lt_2d, l0_2d, sp_2d, mh_2d, *_ = f81_bp_step(
        pooled,
        as_kernel_offset_log_weights(mu_qr, r_cnt),
        lp,
        e_p,
        e_c,
        n_nodes,
        root,
        log_eps,
        log_1m,
    )
    mh_sum = np.zeros_like(mh_2d)
    for r in range(r_cnt):
        lt_1, l0_1, sp_1, mh_1, *_ = f81_bp_step(
            pooled[:, r : r + 1, :, :],
            mu_qr[:, r],
            lp,
            e_p,
            e_c,
            n_nodes,
            root,
            log_eps,
            log_1m,
        )
        assert lt_2d[r] == pytest.approx(lt_1[0], abs=1e-12)
        assert l0_2d[r] == pytest.approx(l0_1[0], abs=1e-12)
        assert sp_2d[r] == pytest.approx(sp_1[0], abs=1e-12)
        mh_sum += mh_1
    np.testing.assert_allclose(mh_2d, mh_sum, atol=1e-12)

    # Full fit + placement must run cleanly for both tree and flat structures
    opts_tree = api.SubclonalMixtureOptions(structure="tree", restarts=1, threads=2)
    fit_t = fit_f81_clone_tree(ll, mu_qr, prior, opts_tree, init_z=z)
    pl_t = tree_clade_placement(
        ll, mu_qr, prior, fit_t, [f"B{i}" for i in range(b_cnt)], threads=2
    )
    assert len(pl_t) == b_cnt

    from barcodecnv.grouping import flat_mixture as fm

    opts_flat = api.SubclonalMixtureOptions(structure="flat", restarts=1, threads=2)
    fit_f = fm._fit_partition(ll, mu_qr, prior, opts_flat)
    pl_f = fm._predictive_abstention(
        ll, mu_qr, prior, fit_f.membership, [f"B{i}" for i in range(b_cnt)], opts_flat
    )
    assert len(pl_f) == b_cnt


def test_student_t_drift_quadrature_matches_exact_moments():
    from scipy.integrate import quad
    from scipy.stats import t as student_t

    df, scale, bound = 3.0, 0.055, 1.0
    delta, log_w = drift_quadrature(scale, df, bound, 13)
    w = np.exp(log_w)
    assert len(delta) == 13
    assert w.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.all(np.abs(delta) < bound)
    np.testing.assert_allclose(delta, -delta[::-1], atol=1e-14)
    np.testing.assert_allclose(log_w, log_w[::-1], atol=1e-14)

    # Exact truncated second moment via scipy.integrate.quad
    z_norm, _ = quad(lambda x: student_t.pdf(x, df=df, scale=scale), -bound, bound)
    exact_m2, _ = quad(
        lambda x: (x**2) * student_t.pdf(x, df=df, scale=scale) / z_norm, -bound, bound
    )
    assert float(np.sum(w * delta**2)) == pytest.approx(exact_m2, rel=1e-3)

    # Gaussian fallback (df=None) and zero-SD parity
    dg, lwg = drift_quadrature(0.06, None, 1.0, 7)
    assert np.exp(lwg).sum() == pytest.approx(1.0, abs=1e-12)
    assert float(np.sum(np.exp(lwg) * dg**2)) == pytest.approx(0.06**2, rel=1e-12)
    d0, lw0 = drift_quadrature(0.0, 3.0, 1.0, 13)
    np.testing.assert_array_equal(d0, np.array([0.0]))
    np.testing.assert_array_equal(lw0, np.array([0.0]))


def test_tree_mode_roundtrip_and_flat_mode_option(tmp_path):
    h1 = np.full((12, 6), 10, dtype=np.int64)
    h2 = np.full((12, 6), 10, dtype=np.int64)
    h1[:, :3] = 20
    h2[:, :3] = 0
    calls = _dual_calls(n_barcodes=6, n_loci=12, h1_matrix=h1, h2_matrix=h2)

    tree_res = group_subclonal_mixture(
        calls,
        options=api.SubclonalMixtureOptions(structure="tree", restarts=2),
        out=tmp_path / "tree_out",
    )
    assert tree_res.n_groups == 2
    assert tree_res.tree_edges is not None
    assert len(tree_res.tree_edges) == 1
    assert tree_res.grouping.metadata["structure"] == "tree"
    assert len(tree_res.grouping.metadata["tree_edges"]) == 1

    restored = api.load_result(tmp_path / "tree_out")
    assert restored.metadata["structure"] == "tree"
    assert len(restored.metadata["tree_edges"]) == 1
    np.testing.assert_array_equal(restored.groups, tree_res.grouping.groups)

    flat_res = group_subclonal_mixture(
        calls, options=api.SubclonalMixtureOptions(structure="flat", restarts=2)
    )
    assert flat_res.n_groups == 2
    assert flat_res.tree_edges is None
    assert flat_res.grouping.metadata["structure"] == "flat"
    assert "tree_edges" not in flat_res.grouping.metadata


def test_cohort_self_reference_is_barcode_balanced_and_enables_reference_free_counts():
    from dataclasses import replace

    from scipy.sparse import csc_matrix

    from barcodecnv.calling.total_cn import TotalCNModel6States
    from barcodecnv.io.bundle import CellBundle
    from barcodecnv.io.data import Grid, Loci
    from barcodecnv.prep.evidence import prepared_from_bundle

    # 4 genes, 2 barcodes: B0 has 5 cells (high gene 0), B1 has 1 cell (high gene 1),
    # gene 3 is completely unobserved across the cohort.
    n_genes = 4
    grid = Grid(
        chrom=("chr1",) * n_genes,
        start=np.arange(1, n_genes + 1, dtype=np.int64) * 100_000,
        end=np.arange(1, n_genes + 1, dtype=np.int64) * 100_000,
    )
    counts = np.array(
        [
            [80, 80, 80, 80, 80, 20],
            [20, 20, 20, 20, 20, 80],
            [10, 10, 10, 10, 10, 10],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    bundle = CellBundle(
        grid=grid,
        loci=Loci(
            marker=np.zeros(0, dtype=np.int64),
            position=np.zeros(0, dtype=np.int64),
            genetic_cm=np.zeros(0, dtype=np.float64),
        ),
        gene_ids=("G0", "G1", "G2", "G3"),
        gene_markers=np.arange(n_genes, dtype=np.int64),
        reference_fractions=np.zeros(n_genes, dtype=np.float64),
        cell_ids=tuple(f"C{i}" for i in range(6)),
        barcode_labels=("B0", "B0", "B0", "B0", "B0", "B1"),
        libraries=np.full(6, 110.0, dtype=np.float64),
        expression=csc_matrix(counts),
        h1=csc_matrix((0, 6), dtype=np.int64),
        h2=csc_matrix((0, 6), dtype=np.int64),
        het=np.zeros(0, dtype=np.float64),
    )
    prof = cohort_self_reference(bundle)
    assert "G3" not in prof
    assert sum(prof.values()) == pytest.approx(1.0, abs=1e-12)
    # Barcode-balanced: B0 (5 cells) and B1 (1 cell) contribute equally, so G0 == G1!
    assert prof["G0"] == pytest.approx(prof["G1"], rel=1e-12)

    # Zero-external-reference counts evidence works via reference="self"
    prep = prepared_from_bundle(bundle, kind="counts")
    prep_self = api.with_reference(prep, "self")
    assert prep_self.provenance["reference"]["kind"] == "cohort_self_reference"
    assert prep_self.reference_provenance.pseudocount == 0.0
    np.testing.assert_allclose(
        prep_self.bundle.reference_fractions, [50 / 110, 50 / 110, 10 / 110, 0]
    )

    # A singleton in the deep barcode must not acquire a floor from shallow peers.
    sparse_counts = counts.copy()
    sparse_counts[3, 0] = 1
    uneven = replace(
        bundle,
        libraries=np.array([1e6] * 5 + [110.0]),
        expression=csc_matrix(sparse_counts),
    )
    assert cohort_self_reference(uneven)["G3"] == pytest.approx(1 / 10_000_000)
    smoothed = cohort_self_reference(uneven, pseudocount=0.05)
    assert smoothed["G3"] == pytest.approx((1.05 / (5e6 + 0.2) + 0.05 / 110.2) / 2)

    calls = api.fit_shared_boundaries(
        prep,
        reference="self",
        model=TotalCNModel6States(),
        parameters=replace(
            api.fit_shared_boundaries(prep_self, model=TotalCNModel6States()).parameters
        ),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=20.0),
    )
    res = group_subclonal_mixture(
        calls, options=api.SubclonalMixtureOptions(restarts=1)
    )
    assert res.grouping.metadata["reference_mode_used"] == "self_input"


def test_auto_mismatch_fallback_and_triploid_baseline_ploidy_selection():
    from dataclasses import replace

    from barcodecnv.calling.model import HaplotypeCNModelLarge, Parameters

    # 1. Severe external reference mismatch triggers auto fallback to cohort self-reference
    n_loci = 24
    rng = np.random.default_rng(123)
    gene_counts = np.full((n_loci, 6), 16, dtype=np.int64)
    # Clones: B0..B2 have 2x gain on second half; B3..B5 are diploid
    gene_counts[12:, :3] = 32
    h1 = np.full((n_loci, 6), 15, dtype=np.int64)
    h2 = np.full((n_loci, 6), 15, dtype=np.int64)
    h1[12:, :3] = 30
    h2[12:, :3] = 15
    calls = _dual_calls(
        n_barcodes=6,
        n_loci=n_loci,
        h1_matrix=h1,
        h2_matrix=h2,
        gene_counts=gene_counts,
        model=HaplotypeCNModelLarge(),
    )
    # Inject a badly scrambled external reference and high fitted alpha = 2.0
    raw = np.exp(rng.normal(0.0, 2.0, n_loci))
    raw /= raw.sum()
    bad_ref = {g: float(v) for g, v in zip(calls.prepared.bundle.gene_ids, raw)}
    bad_prep = api.with_reference(calls.prepared, bad_ref)
    bad_calls = replace(
        calls,
        prepared=bad_prep,
        parameters=Parameters(alpha=2.0, mu=0.0, allele_logit_bias=0.0),
    )
    res = group_subclonal_mixture(
        bad_calls,
        options=api.SubclonalMixtureOptions(reference_mode="auto", restarts=2),
    )
    assert res.grouping.metadata["reference_mismatch_detected"] is True
    assert res.grouping.metadata["reference_mode_used"] == "self_fallback"
    assert res.n_groups == 2

    # 2. Purely triploid (2+1 -> 67:33 AF everywhere) dual cohort under reference_mode="self"
    # must select baseline_ploidy == 3.0 over 2.0!
    h1_3n = np.full((n_loci, 6), 30, dtype=np.int64)
    h2_3n = np.full((n_loci, 6), 15, dtype=np.int64)
    counts_3n = np.full((n_loci, 6), 20, dtype=np.int64)
    calls_3n = _dual_calls(
        n_barcodes=6,
        n_loci=n_loci,
        h1_matrix=h1_3n,
        h2_matrix=h2_3n,
        gene_counts=counts_3n,
        model=HaplotypeCNModelLarge(),
    )
    res_3n = group_subclonal_mixture(
        calls_3n,
        options=api.SubclonalMixtureOptions(
            reference_mode="self",
            baseline_ploidy_grid=(2.0, 3.0, 4.0),
            restarts=1,
        ),
    )
    assert res_3n.grouping.metadata["baseline_ploidy"] == pytest.approx(3.0)
    assert res_3n.grouping.metadata["baseline_ploidy_scores"]["3"] > (
        res_3n.grouping.metadata["baseline_ploidy_scores"]["2"] + 2.0
    )


def test_portable_gene_spans_and_default_self_reference_logging(tmp_path, caplog):
    import logging
    from dataclasses import replace

    from _helpers import example_bundle

    from barcodecnv.prep.evidence import prepared_from_bundle

    base = example_bundle()
    with_spans = replace(
        base,
        reference_fractions=np.zeros_like(base.reference_fractions),
        gene_starts=base.grid.start[base.gene_markers],
        gene_ends=base.grid.end[base.gene_markers] + 1000,
    )
    prep = prepared_from_bundle(with_spans, kind="dual")
    prep.save(tmp_path / "prep")
    restored = api.load_prepared(tmp_path / "prep/prepared.h5", require_versioned=True)
    np.testing.assert_array_equal(restored.bundle.gene_starts, with_spans.gene_starts)
    np.testing.assert_array_equal(restored.bundle.gene_ends, with_spans.gene_ends)
    with caplog.at_level(logging.INFO, logger="barcodecnv"):
        result = api.infer(
            restored,
            model=api.HaplotypeCNModel1(depth_family="nb"),
            options=api.InferenceOptions(
                search_threads=1,
                grouping_options=api.SubclonalMixtureOptions(restarts=1),
            ),
        )
    assert any(
        "No expression reference provided; using barcode-balanced cohort self-reference"
        in r.message
        for r in caplog.records
    )
    assert result.metadata["locus_units"] == "gene_islands"
    assert result.metadata["reference_mode_used"] == "self_input"


def test_fast_digamma_and_parallel_f81_kernels_match_reference():
    from scipy.special import digamma

    from barcodecnv.core.numerics.clone_tree_kernels import (
        _digamma_scalar,
        _f81_vb_elbo_serial,
        build_pooled_rqks,
        f81_vb_elbo_par,
        score_barcode_move_candidates_par,
    )

    for x in (1e-3, 0.05, 0.5, 1.0, 3.7, 7.99, 8.0, 25.0, 500.0, 1e4):
        assert _digamma_scalar(float(x)) == pytest.approx(
            float(digamma(x)), rel=1e-13, abs=1e-13
        )

    rng = np.random.default_rng(31415)
    q_cnt, b_cnt, r_cnt, s_cnt = 3, 12, 20, 5
    ll = rng.uniform(-3.0, 0.0, size=(q_cnt, b_cnt, r_cnt, s_cnt))
    z = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=np.int64)
    for r in range(6):
        ll[:, z == (r % 4), r, r % s_cnt] += 6.0
    mu_log_w = np.log(np.array([0.2, 0.5, 0.3]))
    prior = np.array([0.45, 0.20, 0.15, 0.12, 0.08])
    lp = np.log(prior)
    edges, n_nodes = normalize_tree([(0, 1), (0, 4), (4, 2), (4, 3)], k=4)
    e_p, e_c, root = postorder_arrays(edges, n_nodes)
    ll_brqs = np.ascontiguousarray(ll.transpose(1, 2, 0, 3))
    pooled_rqks = build_pooled_rqks(ll_brqs, z, 4)

    ref_elbo = score_tree_vb(ll, mu_log_w, lp, z, edges, n_nodes)[0]
    dummy = np.empty((r_cnt, q_cnt, s_cnt))
    ser_elbo = float(
        _f81_vb_elbo_serial(
            pooled_rqks,
            mu_log_w,
            lp,
            e_p,
            e_c,
            len(e_p),
            n_nodes,
            root,
            0.50,
            50.0,
            15,
            1e-4,
            -1,
            -1,
            dummy,
            dummy,
        )
    )
    par_elbo = float(
        f81_vb_elbo_par(
            pooled_rqks,
            mu_log_w,
            lp,
            e_p,
            e_c,
            len(e_p),
            n_nodes,
            root,
            0.50,
            50.0,
            15,
            1e-4,
        )
    )
    assert ser_elbo == pytest.approx(ref_elbo, abs=1e-10)
    assert par_elbo == pytest.approx(ref_elbo, abs=1e-10)

    # Batch single-barcode move kernel matches reference score_tree_vb on every target
    bi = 0
    old_c = int(z[bi])
    pool_old = pooled_rqks[:, :, old_c, :] - ll_brqs[bi]
    targets = np.flatnonzero(np.arange(4) != old_c)
    move_elbos = score_barcode_move_candidates_par(
        pooled_rqks,
        pool_old,
        ll_brqs[bi],
        old_c,
        targets,
        mu_log_w,
        lp,
        e_p,
        e_c,
        len(e_p),
        n_nodes,
        root,
        0.50,
        50.0,
        15,
        1e-4,
    )
    for tgt, score in zip(targets, move_elbos, strict=True):
        zt = z.copy()
        zt[bi] = tgt
        ref_t = score_tree_vb(ll, mu_log_w, lp, zt, edges, n_nodes)[0]
        assert float(score) == pytest.approx(ref_t, abs=1e-10)

    # Multi-threaded placement matches single-threaded placement exactly
    fit = fit_f81_clone_tree(
        ll, mu_log_w, prior, api.SubclonalMixtureOptions(restarts=1, threads=2)
    )
    barcodes = tuple(f"B{i:02d}" for i in range(b_cnt))
    pl1 = tree_clade_placement(ll, mu_log_w, prior, fit, barcodes, threads=1)
    pl2 = tree_clade_placement(ll, mu_log_w, prior, fit, barcodes, threads=2)
    pd.testing.assert_frame_equal(pl1, pl2)


def _fixed_fit(grid, membership, edges, n_nodes):
    """Use production messages and edge ordering for diagnostic fixtures."""
    vb = score_tree_vb(
        grid, np.zeros(1), np.log([0.8, 0.2]), membership, edges, n_nodes
    )
    return TreeFit.from_score(membership, edges, n_nodes, vb, 0.0)


def test_clade_placement_non_vacuous_mass_and_size_adjusted_bf(monkeypatch):
    """Clade placement requires >= placement_odds by both total mass and BF(A : A^c)."""
    from barcodecnv.grouping import clone_tree as ct

    k = 5
    # Tree: ((1, 2), (3, (4, 5))) -> bipartition clades include (1, 2) and (1, 2, 3, 4)
    edges, n_nodes = normalize_tree(
        [(0, 5), (1, 5), (5, 6), (2, 6), (6, 7), (3, 7), (4, 7)], k=k
    )
    z = np.array([0, 0, 1, 2, 3, 4], dtype=np.int64)
    ll = np.zeros((1, 6, 1, 2), dtype=np.float64)
    mu_log_w = np.array([0.0])
    prior = np.array([0.8, 0.2])

    fit = _fixed_fit(ll, z, edges, n_nodes)

    # Four synthetic barcode score vectors (k=5, log(10) ~ 2.3026):
    # B0: credible=(1,2), outside clones (3,4,5) each >log(10) below best, but their
    #     combined mass gives log_post_odds ~ 1.81 < log(10) -> must abstain.
    # B1: credible=(1,2,3,4), oversized (K-1) clade has log_post_odds ~ 2.88 >= log(10)
    #     purely from 4:1 size advantage, but log_bf ~ 1.50 < log(10) -> must abstain.
    # B2: credible=(1,2) genuinely well-separated from (3,4,5) -> must place in clade (1,2).
    # B3: single-leaf A1 check: best=0.0, all four others=-2.4 -> best - second = 2.4 > log(10),
    #     but Delta_mass = 0 - (-2.4 + log(4)) = 1.01 < log(10) -> must NOT leaf-assign.
    fake_scores = np.array(
        [
            [0.0, -1.0, -2.5, -2.6, -2.7],
            [0.0, -1.0, -2.0, -2.1, -2.4],
            [0.0, -0.5, -12.0, -12.0, -12.0],
            [0.0, -2.4, -2.4, -2.4, -2.4],
            [-10.0, -10.0, 0.0, -10.0, -10.0],
            [-10.0, -10.0, -10.0, -10.0, 0.0],
        ],
        dtype=np.float64,
    )
    monkeypatch.setattr(ct, "score_clade_placements_par", lambda *a, **kw: fake_scores)
    pl = tree_clade_placement(
        ll,
        mu_log_w,
        prior,
        fit,
        tuple(f"B{i}" for i in range(6)),
        placement_odds=10.0,
        threads=1,
    ).set_index("barcode")

    assert pl.loc["B0", "status"] == "abstained"
    assert pl.loc["B0", "clade_log_margin"] < np.log(10.0)
    assert pl.loc["B1", "status"] == "abstained"
    assert pl.loc["B1", "clade_log_margin"] < np.log(10.0)
    assert pl.loc["B2", "status"] == "clade"
    assert pl.loc["B2", "clade"] == (1, 2)
    assert pl.loc["B2", "clade_log_margin"] >= np.log(10.0)
    assert pl.loc["B3", "status"] == "abstained"
    assert pd.isna(pl.loc["B3", "group"])
    assert pl.loc["B3", "log_margin"] > np.log(10.0)
    assert pl.loc["B3", "clade_log_margin"] < np.log(10.0)
    assert pl.loc["B4", "status"] == "assigned"
    assert int(pl.loc["B4", "group"]) == 3


def _edge_evidence(af_ll, *, dual=True):
    return SimpleNamespace(
        channels=SimpleNamespace(
            dual=dual,
            grid=SimpleNamespace(alleles=af_ll),
            phase_records=(),
            bc_offset=np.zeros(len(af_ll)),
        ),
        mu_log_w=np.array([0.0]),
        segment_ll_marginal=None,
    )


def test_tree_edge_allele_support_annotation():
    """Per-edge allele support distinguishes allele-supported, RNA-only, and opposed splits."""
    from barcodecnv.grouping.subclonal_mixture import _annotate_tree_edge_allele_support

    # 3 clones on a 3-star around Steiner node 3: edges (3,0), (3,1), (3,2)
    edges = [(3, 0), (3, 1), (3, 2)]
    z = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    # 3 variable segments, 2 states (0=baseline, 1=altered):
    # seg 0 separates clone 0 (state 1) from clones 1,2 (state 0) -> allele_supported
    # seg 1 separates clone 1 (state 1) from clones 0,2 (state 0) -> rna_only (af_ll == 0)
    # seg 2 separates clone 2 (state 1) from clones 0,1 (state 0) -> allele_opposed
    ll_grid = np.zeros((1, 6, 3, 2), dtype=float)
    for c in range(3):
        ll_grid[0, z == c, c, 1] = 20.0
        ll_grid[0, z != c, c, 1] = -20.0
    af_ll = np.zeros((6, 3, 2), dtype=float)
    # Seg 0: clone 0 is altered (state 1) and clones 1,2 are diploid (reject state 1)
    af_ll[z == 0, 0, 1] = 6.0  # +12 nats allele support for state 1 in clone 0
    af_ll[z != 0, 0, 1] = -5.0  # -20 nats against state 1 in diploid clones 1,2
    # Seg 2: clone 2 is RNA-only altered, but alleles on both sides favour diploid (0)
    af_ll[z == 2, 2, 1] = -4.0  # -8 nats allele opposition in clone 2
    af_ll[z != 2, 2, 1] = -5.0  # diploid clones 0,1 also reject state 1

    fit = _fixed_fit(ll_grid, z, edges, 4)
    channels = _edge_evidence(af_ll, dual=True)
    ann = _annotate_tree_edge_allele_support(fit, channels).set_index("child")

    assert ann.loc[1, "n_diff_segments"] == 1
    assert ann.loc[1, "n_supported_segments"] == 1
    assert ann.loc[1, "n_rna_only_segments"] == 0
    assert ann.loc[1, "n_opposed_segments"] == 0
    assert ann.loc[1, "allele_support"] == "allele_supported"
    assert ann.loc[1, "allele_log_bf"] == pytest.approx(12.0)
    assert ann.loc[2, "n_supported_segments"] == 0
    assert ann.loc[2, "n_rna_only_segments"] == 1
    assert ann.loc[2, "n_opposed_segments"] == 0
    assert ann.loc[2, "allele_support"] == "rna_only"
    assert ann.loc[2, "allele_log_bf"] == pytest.approx(0.0)
    assert ann.loc[3, "n_supported_segments"] == 0
    assert ann.loc[3, "n_rna_only_segments"] == 0
    assert ann.loc[3, "n_opposed_segments"] == 1
    assert ann.loc[3, "allele_support"] == "allele_opposed"
    assert ann.loc[3, "allele_log_bf"] == pytest.approx(-8.0)

    # Mixed edge: 2 supported segments (+5 each) + 1 opposed segment (-20) -> sum=-10,
    # yet n_supported=2 > n_opposed=1 so one mislabelled segment cannot mask the edge!
    z_m = np.array([0, 0, 1, 1], dtype=np.int64)
    ll_m = np.zeros((1, 4, 3, 2), dtype=float)
    ll_m[0, z_m == 0, :, 1] = 20.0
    ll_m[0, z_m == 1, :, 1] = -20.0
    af_m = np.zeros((4, 3, 2), dtype=float)
    af_m[z_m == 0, 0, 1] = 2.5
    af_m[z_m == 1, 0, 1] = -5.0
    af_m[z_m == 0, 1, 1] = 2.5
    af_m[z_m == 1, 1, 1] = -5.0
    af_m[z_m == 0, 2, 1] = -10.0
    af_m[z_m == 1, 2, 1] = -5.0
    fit_m = _fixed_fit(ll_m, z_m, [(0, 1)], 2)
    ann_m = _annotate_tree_edge_allele_support(
        fit_m, _edge_evidence(af_m, dual=True)
    ).iloc[0]
    assert ann_m["n_diff_segments"] == 3
    assert ann_m["n_supported_segments"] == 2
    assert ann_m["n_opposed_segments"] == 1
    assert ann_m["allele_log_bf"] == pytest.approx(-10.0)
    assert ann_m["allele_support"] == "allele_supported"

    ann_counts = _annotate_tree_edge_allele_support(
        fit, _edge_evidence(af_ll, dual=False)
    )
    assert set(ann_counts["allele_support"]) == {"counts_only"}
    assert ann_counts["allele_log_bf"].isna().all()
    assert ann_counts["n_supported_segments"].isna().all()


def test_contract_tree_edges_steiner_and_merge():
    """Graph contraction absorbs Steiner nodes without merging clones and merges across obs-obs edges."""
    from barcodecnv.grouping.tree_contraction import _contract_tree_edges

    # 5 observed clones (0..4) + Steiner node 5:
    # edges: (5,1), (5,4), (0,5), (5,3), (3,2) — mirrors RBL1 topology
    z = np.array([0, 0, 0, 1, 1, 2, 2, 3, 3, 4], dtype=np.int64)
    edges = [(5, 1), (5, 4), (0, 5), (5, 3), (3, 2)]

    # 1. Contracting ONLY Steiner-to-observed edge (5, 3) absorbs Steiner 5 into clone 3:
    #    all K = 5 observed clones remain distinct, n_nodes drops 6 -> 5, 4 edges remain!
    z1, e1, n1 = _contract_tree_edges(z, edges, 6, [False, False, False, True, False])
    assert int(z1.max()) + 1 == 5
    assert n1 == 5
    assert len(e1) == 4

    # 2. Contracting observed-to-observed edge (3, 2) merges clones 2 and 3 (K = 5 -> 4)
    z2, e2, n2 = _contract_tree_edges(z, edges, 6, [False, False, False, False, True])
    assert int(z2.max()) + 1 == 4
    assert len(set(z2[5:9])) == 1  # barcodes from clones 2 and 3 share one label

    # 3. Contracting all edges collapses cleanly to K = 1
    z3, e3, n3 = _contract_tree_edges(z, edges, 6, [True] * len(edges))
    assert int(z3.max()) + 1 == 1
    assert e3 == []
    assert n3 == 1


def test_collapse_unsupported_edges_end_to_end(tmp_path):
    """Opt-in collapse_unsupported_edges refits F81 tree, LOO placement, and round-trips."""
    # Counts-only grouping must raise ValueError
    from _helpers import _synthetic_subclonal_dual_calls, example_bundle

    import barcodecnv as bc
    from barcodecnv.calling.shared_boundaries import (
        SharedBoundaryOptions,
        fit_shared_boundaries,
    )
    from barcodecnv.prep.evidence import prepared_from_bundle

    counts_bundle = example_bundle()
    counts_calls = fit_shared_boundaries(
        prepared_from_bundle(counts_bundle, kind="counts"),
        regions=(("chr1", 0, 10_000_001), ("chr2", 0, 10_000_001)),
        model=bc.TotalCNModel3States(depth_family="nb"),
        options=SharedBoundaryOptions(centromeres=()),
    )
    counts_grp = bc.group_clones(
        counts_calls,
        options=bc.SubclonalMixtureOptions(restarts=1),
    )
    with pytest.raises(ValueError, match="dual evidence"):
        counts_grp.collapse_unsupported_edges()

    # Dual cohort: synthetic 2-clone dual call with strong allele support
    dual_calls = _synthetic_subclonal_dual_calls()
    dual_grp = bc.group_clones(
        dual_calls,
        options=bc.SubclonalMixtureOptions(restarts=1),
    )
    assert dual_grp.metadata["n_groups"] >= 2
    # Default min_allele_log_bf=2.0 keeps strong allele-supported split intact (no-op)
    kept = dual_grp.collapse_unsupported_edges(min_allele_log_bf=2.0)
    assert "resolved" not in kept.metadata
    assert kept.metadata["edge_collapse"]["n_edges_collapsed"] == 0
    assert kept.metadata["n_groups"] == dual_grp.metadata["n_groups"]

    # Very high threshold collapses all edges to K = 1 cleanly and round-trips on disk
    collapsed = dual_grp.collapse_unsupported_edges(
        min_allele_log_bf=1e9, out=tmp_path / "collapsed"
    )
    assert "resolved" not in collapsed.metadata
    assert collapsed.metadata["n_groups"] == 1
    assert collapsed.metadata["edge_collapse"]["n_edges_collapsed"] >= 1
    assert collapsed.tree_edges_table().empty
    assert (collapsed.groups_table()["group"] == 1).all()
    restored = bc.load_result(tmp_path / "collapsed")
    assert restored.metadata["n_groups"] == 1
    assert restored.metadata["edge_collapse"]["n_groups_after"] == 1

    # Invalid drop_statuses raises ValueError
    with pytest.raises(ValueError, match="drop_statuses"):
        dual_grp.collapse_unsupported_edges(drop_statuses=("allele_supported",))


def test_collapse_preserves_inference_summary_and_refreshes_placements(tmp_path):
    from _helpers import _synthetic_subclonal_dual_calls

    calls = _synthetic_subclonal_dual_calls()
    result = bc.infer(
        calls.prepared,
        model=calls.model,
        options=bc.InferenceOptions(
            search_threads=2,
            likelihood_threads=1,
            placement_odds=1e100,
            grouping_options=bc.SubclonalMixtureOptions(restarts=1),
        ),
    )
    before = result.metadata["resolved"].copy()
    assert before["n_clones"] == 2
    assert before["n_assigned"] < len(result.groups)
    kept = result.collapse_unsupported_edges(min_allele_log_bf=-1e9)
    assert kept.metadata["resolved"] == before

    collapsed = result.collapse_unsupported_edges(
        min_allele_log_bf=1e9, out=tmp_path / "collapsed"
    )
    expected = dict(
        before,
        n_clones=1,
        n_assigned=len(result.groups),
        n_clade_placed=0,
        n_abstained=0,
    )
    assert collapsed.metadata["resolved"] == expected
    assert result.metadata["resolved"] == before
    assert collapsed.metadata["reference_tree"] == result.metadata["reference_tree"]
    assert bc.load_result(tmp_path / "collapsed").metadata["resolved"] == expected


def test_tree_edge_allele_support_monotone_and_multipass_contraction(monkeypatch):
    """Edge allele_support is monotone in opposition, and Pass 2+ aligns postorder edges."""
    from _helpers import _synthetic_subclonal_dual_calls

    from barcodecnv.grouping import tree_contraction as tc
    from barcodecnv.grouping.clone_tree_placement import build_tree_edges_df
    from barcodecnv.grouping.grouping_result import DualCloneGroupingResult
    from barcodecnv.grouping.subclonal_mixture import _annotate_tree_edge_allele_support

    # 1. Monotonicity: with n_sup=2, n_opp=1, worsening segment 2 must never promote the edge.
    z_m = np.array([0, 0, 1, 1], dtype=np.int64)
    ll_m = np.zeros((1, 4, 3, 2), dtype=float)
    ll_m[0, z_m == 0, :, 1] = 20.0
    ll_m[0, z_m == 1, :, 1] = -20.0
    fit_m = _fixed_fit(ll_m, z_m, [(0, 1)], 2)
    rank = {"allele_opposed": 0, "rna_only": 1, "allele_supported": 2}
    prev_rank = 2
    for opp_val in (2.0, -1.0, -3.4, -3.55, -10.0):
        af_m = np.zeros((4, 3, 2), dtype=float)
        af_m[z_m == 0, 0, 1] = 1.25  # +2.5 across 2 barcodes
        af_m[z_m == 1, 0, 1] = -5.0
        af_m[z_m == 0, 1, 1] = 1.25  # +2.5 across 2 barcodes
        af_m[z_m == 1, 1, 1] = -5.0
        af_m[z_m == 0, 2, 1] = opp_val
        af_m[z_m == 1, 2, 1] = -5.0
        ann = _annotate_tree_edge_allele_support(
            fit_m, _edge_evidence(af_m, dual=True)
        ).iloc[0]
        r = rank[ann["allele_support"]]
        assert r <= prev_rank, f"promoted at opp_val={opp_val}: {ann['allele_support']}"
        assert ann["allele_support"] == "allele_supported"
        prev_rank = r

    # 2. Multi-pass contraction on a depth-3 chain 0 -> 1 -> 2 -> 3:
    #    Pass 1 drops (2, 3) -> chain 0 -> 1 -> 2, where normalize_tree returns
    #    preorder [(0, 1), (1, 2)] while build_tree_edges_df returns postorder [(1, 2), (0, 1)].
    #    Pass 2 has (1, 2) rna_only and (0, 1) allele_supported -> must drop (1, 2) and keep (0, 1).
    calls = _synthetic_subclonal_dual_calls()
    n_bc = len(calls.barcodes)
    n_seg = len(calls.segments)
    assert n_bc >= 4 and n_seg >= 2
    z0 = np.array([min(i, 3) for i in range(n_bc)], dtype=np.int64)
    # seg 0 separates clone 0 (state 1) from clones 1,2,3 (state 0) with strong allele support.
    # seg 1 separates clones 2,3 from 0,1 with RNA only (no allele support).
    ll_grid = np.zeros((1, n_bc, n_seg, 2), dtype=float)
    ll_grid[0, z0 == 0, 0, 1] = 30.0
    ll_grid[0, z0 != 0, 0, 1] = -30.0
    ll_grid[0, z0 >= 2, 1, 1] = 30.0
    ll_grid[0, z0 < 2, 1, 1] = -30.0
    af_ll = np.zeros((n_bc, n_seg, 2), dtype=float)
    af_ll[z0 == 0, 0, 1] = 10.0
    af_ll[z0 != 0, 0, 1] = -10.0

    init_edges = [(0, 1), (1, 2), (2, 3)]
    state_prior = np.array([0.8, 0.2], dtype=float)
    raw_df = build_tree_edges_df(_fixed_fit(ll_grid, z0, init_edges, 4))
    # Make Pass 1 drop ONLY (2, 3) (parent=3, child=4) so Pass 2 enters with chain 0-1-2.
    init_edges_df = raw_df.copy()
    init_edges_df["allele_support"] = [
        "rna_only" if (r.parent == 3 and r.child == 4) else "allele_supported"
        for r in init_edges_df.itertuples(index=False)
    ]
    init_edges_df["allele_log_bf"] = [
        0.0 if (r.parent == 3 and r.child == 4) else 20.0
        for r in init_edges_df.itertuples(index=False)
    ]

    grouping = DualCloneGroupingResult(
        calls=calls,
        groups=z0 + 1,
        method="subclonal_mixture",
        support=np.ones(n_bc, dtype=float),
        metadata={
            "structure": "tree",
            "n_groups": 4,
            "tree_n_nodes": 4,
            "tree_edges": init_edges_df.to_dict(orient="records"),
            "fit_groups": (z0 + 1).tolist(),
            "included_segments": list(range(n_seg)),
        },
        fitted_options=api.SubclonalMixtureOptions(restarts=1),
    )

    channels = _edge_evidence(af_ll)
    spec = grouping.model_spec()
    monkeypatch.setattr(
        DualCloneGroupingResult,
        "_build_evidence_channels",
        lambda self, *a, **k: (
            spec,
            channels,
            ll_grid,
            np.array([0.0]),
            state_prior,
            None,
        ),
    )

    out = tc.collapse_unsupported_edges(grouping, min_allele_log_bf=2.0)
    # Pass 1 collapsed (2,3) -> K=3 (0-1-2); Pass 2 collapsed (1,2) -> K=2 (0 vs {1,2,3})!
    assert out.metadata["edge_collapse"]["n_passes"] == 2
    assert out.metadata["n_groups"] == 2
    final_groups = np.asarray(out.metadata["fit_groups"], dtype=int)
    # Barcode 0 (clone 0) must remain separate from barcodes 1, 2, 3!
    assert final_groups[0] != final_groups[1]
    assert len(set(final_groups[1:])) == 1


def test_clone_tree_shared_mu_ref_split_seeding_recovers_subclonal_shift():
    from barcodecnv.grouping.clone_tree import fit_f81_clone_tree
    from barcodecnv.grouping.subclonal_mixture import SubclonalMixtureOptions

    # Construct a synthetic (Q=5, B=8, R=20, S=2) tensor where barcodes 0..3 have
    # state 1 on segments 0..1 and barcodes 4..7 have state 0, while a wide shared
    # mu_ref grid allows each barcode individually to absorb the shift into private q!
    q_count, b_count, r_count, s_count = 5, 8, 20, 2
    mu_vals = np.array([-0.5, -0.25, 0.0, 0.25, 0.5])
    mu_log_w = -0.5 * (mu_vals / 0.35) ** 2
    mu_log_w -= np.log(np.sum(np.exp(mu_log_w)))
    prior = np.array([0.85, 0.15])
    ll = np.zeros((q_count, b_count, r_count, s_count))
    # State 0 expects 0.0 + mu; state 1 expects -0.45 + mu
    expected = np.array([0.0, -0.45])
    obs = np.zeros((b_count, r_count))
    obs[:4, :2] = -0.45  # 4 barcodes share a 2-segment deletion
    for q, mu in enumerate(mu_vals):
        for s, ex in enumerate(expected):
            ll[q, :, :, s] = -0.5 * ((obs - (ex + mu)) / 0.08) ** 2
    opts = SubclonalMixtureOptions(restarts=1)
    fit = fit_f81_clone_tree(
        ll, mu_log_w, prior, opts, init_z=np.zeros(b_count, dtype=np.int64)
    )
    assert fit.n_groups == 2
    assert len(set(fit.membership[:4])) == 1 and len(set(fit.membership[4:])) == 1
    assert fit.membership[0] != fit.membership[4]


def test_clone_tree_split_moves_recovers_sparse_barcode_clone_with_heavy_baseline_prior():
    from barcodecnv.grouping.clone_tree import fit_f81_clone_tree
    from barcodecnv.grouping.subclonal_mixture import SubclonalMixtureOptions

    # With a 9-state prior [0.80, 0.025, ...], log(0.025 / 0.80) = -3.47 nats per
    # barcode. A sparse subclone (12 of 60 barcodes) with +2.5 nats per-barcode
    # likelihood evidence on 2 segments has negative independent-prior BF (-9.27 < 0)
    # under clonal initialization, yet improves the F81 tree ELBO by +12.47 nats.
    q_count, b_count, r_count, s_count = 3, 60, 12, 9
    mu_vals = np.array([-0.06, 0.0, 0.06])
    mu_log_w = -0.5 * (mu_vals / 0.06) ** 2
    mu_log_w -= np.log(np.sum(np.exp(mu_log_w)))
    prior = np.array([0.80] + [0.20 / (s_count - 1)] * (s_count - 1))

    # Construct per-barcode likelihoods so non-neutral state 1 is +2.5 nats above
    # neutral state 0 on the 12 subclonal barcodes across segments 0 and 1, and
    # -4.0 nats on the 48 clonal barcodes.
    ll = np.full((q_count, b_count, r_count, s_count), -20.0)
    ll[:, :, :, 0] = 0.0
    ll[:, 12:, :, 1] = -4.0
    ll[:, :12, :2, 1] = 2.5
    ll[:, :12, 2:, 1] = -4.0
    # Make mu_ref=0 mildly preferred overall without flipping segment preferences.
    ll[0, :, :, :] -= 0.5
    ll[2, :, :, :] -= 0.5

    opts = SubclonalMixtureOptions(restarts=1)
    fit = fit_f81_clone_tree(
        ll, mu_log_w, prior, opts, init_z=np.zeros(b_count, dtype=np.int64)
    )
    assert fit.n_groups == 2
    assert len(set(fit.membership[:12])) == 1 and len(set(fit.membership[12:])) == 1
    assert fit.membership[0] != fit.membership[12]

    # Pure-null noisy 9-state tensor without true clonal structure stays K == 1.
    rng = np.random.default_rng(7)
    ll_null = np.full((q_count, b_count, r_count, s_count), -6.0)
    ll_null[:, :, :, 0] = 0.0 + rng.normal(0.0, 0.3, size=(b_count, r_count))
    ll_null[:, :, :, 1:] += rng.normal(
        0.0, 0.5, size=(1, b_count, r_count, s_count - 1)
    )
    ll_null[0, :, :, :] -= 0.5
    ll_null[2, :, :, :] -= 0.5
    fit_null = fit_f81_clone_tree(
        ll_null, mu_log_w, prior, opts, init_z=np.zeros(b_count, dtype=np.int64)
    )
    assert fit_null.n_groups == 1


def test_clone_tree_split_moves_recovers_sub_one_nat_per_segment_genomewide_clone():
    from barcodecnv.grouping.clone_tree import fit_f81_clone_tree
    from barcodecnv.grouping.subclonal_mixture import SubclonalMixtureOptions

    # 4 barcodes, 80 segments, 9-state prior [0.80, 0.025, ...]. At every segment,
    # barcodes 2..3 strongly favor state 1 while barcodes 0..1 favor baseline state 0
    # by +0.495 nats each (seg_gain = 0.99 < 1.0 per segment), yet genome-wide across
    # 80 segments K=2 improves the F81 tree ELBO over K=1.
    q_count, b_count, r_count, s_count = 3, 4, 80, 9
    mu_vals = np.array([-0.06, 0.0, 0.06])
    mu_log_w = -0.5 * (mu_vals / 0.06) ** 2
    mu_log_w -= np.log(np.sum(np.exp(mu_log_w)))
    prior = np.array([0.80] + [0.20 / (s_count - 1)] * (s_count - 1))

    ll = np.full((q_count, b_count, r_count, s_count), -20.0)
    ll[:, :2, :, 0] = 0.495
    ll[:, :2, :, 1] = 0.0
    ll[:, 2:, :, 0] = -5.0
    ll[:, 2:, :, 1] = 0.0
    ll[0] -= 0.5
    ll[2] -= 0.5

    opts = SubclonalMixtureOptions(restarts=1)
    fit = fit_f81_clone_tree(
        ll, mu_log_w, prior, opts, init_z=np.zeros(b_count, dtype=np.int64)
    )
    assert fit.n_groups == 2
    assert fit.membership[0] == fit.membership[1]
    assert fit.membership[2] == fit.membership[3]
    assert fit.membership[0] != fit.membership[2]


def test_clone_tree_split_moves_deduplicates_candidate_partitions():
    from barcodecnv.grouping.clone_tree import (
        _attach_new_leaf,
        fit_f81_clone_tree,
        score_tree_pool,
    )
    from barcodecnv.grouping.subclonal_mixture import SubclonalMixtureOptions

    # 60 barcodes, 13 segments, 9-state prior [0.80, 0.025, ...]. Ten higher-ranked
    # segments (0..4 nominating :30 and 5..9 nominating its complement 30:) all induce
    # the same rejected 2-way partition, while three lower-ranked segments (10..12)
    # nominate the true 6-barcode clone (54:).
    q_count, b_count, r_count, s_count = 3, 60, 13, 9
    mu_vals = np.array([-0.06, 0.0, 0.06])
    mu_log_w = -0.5 * (mu_vals / 0.06) ** 2
    mu_log_w -= np.log(np.sum(np.exp(mu_log_w)))
    prior = np.array([0.80] + [0.20 / (s_count - 1)] * (s_count - 1))
    lp = np.log(prior)

    ll = np.full((q_count, b_count, r_count, s_count), -20.0)
    ll[:, :, :, 0] = 0.0
    ll[:, :, :, 1:3] = -4.0
    ll[:, 54:, 10:, 2] = 2.5
    ll[0] -= 0.5
    ll[2] -= 0.5
    # Higher-ranked segments mixing split (:30 on q=0) and complement (30: on q=2).
    ll[0, :30, :5, 1] = 16.0 / 30.0
    ll[2, 30:, 5:10, 1] = 16.5 / 30.0

    opts = SubclonalMixtureOptions(restarts=1)
    p_opts = opts.prior
    a = float(p_opts.edge_prior_alpha)
    b = float(p_opts.edge_prior_beta)
    conc = float(p_opts.concentration)
    size_w = float(p_opts.size_prior_weight)
    ll_brqs = np.ascontiguousarray(ll.transpose(1, 2, 0, 3))
    z1 = np.zeros(b_count, dtype=np.int64)
    p1 = ll_brqs.sum(axis=0)[:, :, None, :]
    et2, nt2 = _attach_new_leaf((), 1, 0)

    z_rej = np.zeros(b_count, dtype=np.int64)
    z_rej[:30] = 1
    p_rej = np.concatenate(
        [
            ll_brqs[30:].sum(axis=0)[:, :, None, :],
            ll_brqs[:30].sum(axis=0)[:, :, None, :],
        ],
        axis=2,
    )
    z_true = np.zeros(b_count, dtype=np.int64)
    z_true[54:] = 1
    p_true = np.concatenate(
        [
            ll_brqs[:54].sum(axis=0)[:, :, None, :],
            ll_brqs[54:].sum(axis=0)[:, :, None, :],
        ],
        axis=2,
    )

    s1 = score_tree_pool(p1, z1, (), 1, mu_log_w, lp, a, b, conc, size_w)
    s_rej = score_tree_pool(p_rej, z_rej, et2, nt2, mu_log_w, lp, a, b, conc, size_w)
    s_true = score_tree_pool(p_true, z_true, et2, nt2, mu_log_w, lp, a, b, conc, size_w)
    assert s_rej < s1
    assert s_true > s1

    fit = fit_f81_clone_tree(ll, mu_log_w, prior, opts, init_z=z1)
    assert fit.n_groups == 2
    assert len(set(fit.membership[:54])) == 1 and len(set(fit.membership[54:])) == 1
    assert fit.membership[0] != fit.membership[54]


def test_clone_tree_split_moves_preserves_orientation_when_k_ge_2():
    from barcodecnv.grouping.clone_tree import (
        _attach_new_leaf,
        _TreeSearch,
        _TreeState,
        _try_clone_split_moves,
        fit_f81_clone_tree,
        score_tree_pool,
    )
    from barcodecnv.grouping.subclonal_mixture import SubclonalMixtureOptions

    # 6 barcodes (pairs A=[0,1], B=[2,3], C=[4,5]), 4 segments, 9-state prior.
    # Starting from K=2 (A vs B+C), splitting B+C has two asymmetric orientations:
    # - seg 2 has higher seg_gain (9.6) and nominates side=B (topology A-C-B, < K=2)
    # - seg 3 has lower seg_gain (8.4) and nominates side=C (topology A-B-C, > K=2)
    # Collapsing complements when k >= 2 would skip side=C and stall at K=2.
    q_count, b_count, r_count, s_count = 3, 6, 4, 9
    mu_vals = np.array([-0.06, 0.0, 0.06])
    mu_log_w = -0.5 * (mu_vals / 0.06) ** 2
    mu_log_w -= np.log(np.sum(np.exp(mu_log_w)))
    prior = np.array([0.80] + [0.20 / (s_count - 1)] * (s_count - 1))
    lp = np.log(prior)

    ll = np.full((q_count, b_count, r_count, s_count), -20.0)
    ll[:, :, :, 0] = 0.0
    ll[:, :2, :2, 1] = 8.0
    ll[:, 2:, :2, 1] = -4.0
    ll[:, :2, 2, 1] = 8.0
    ll[:, 2:4, 2, 1] = 4.8
    ll[:, 4:, 2, 1] = -4.0
    ll[:, :4, 3, 2] = -4.0
    ll[:, 4:, 3, 2] = 4.2
    ll[0] -= 0.5
    ll[2] -= 0.5

    opts = SubclonalMixtureOptions(restarts=1)
    p_opts = opts.prior
    a = float(p_opts.edge_prior_alpha)
    b = float(p_opts.edge_prior_beta)
    conc = float(p_opts.concentration)
    size_w = float(p_opts.size_prior_weight)
    ll_brqs = np.ascontiguousarray(ll.transpose(1, 2, 0, 3))

    z2 = np.array([0, 0, 1, 1, 1, 1], dtype=np.int64)
    p2 = np.concatenate(
        [
            ll_brqs[:2].sum(axis=0)[:, :, None, :],
            ll_brqs[2:].sum(axis=0)[:, :, None, :],
        ],
        axis=2,
    )
    et2, nt2 = _attach_new_leaf((), 1, 0)
    s2 = score_tree_pool(p2, z2, et2, nt2, mu_log_w, lp, a, b, conc, size_w)

    et3, nt3 = _attach_new_leaf(et2, 2, 1)
    z_acb = np.array([0, 0, 2, 2, 1, 1], dtype=np.int64)
    p_acb = np.concatenate(
        [
            ll_brqs[:2].sum(axis=0)[:, :, None, :],
            ll_brqs[4:].sum(axis=0)[:, :, None, :],
            ll_brqs[2:4].sum(axis=0)[:, :, None, :],
        ],
        axis=2,
    )
    s_acb = score_tree_pool(p_acb, z_acb, et3, nt3, mu_log_w, lp, a, b, conc, size_w)

    z_abc = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    p_abc = np.concatenate(
        [
            ll_brqs[:2].sum(axis=0)[:, :, None, :],
            ll_brqs[2:4].sum(axis=0)[:, :, None, :],
            ll_brqs[4:].sum(axis=0)[:, :, None, :],
        ],
        axis=2,
    )
    s_abc = score_tree_pool(p_abc, z_abc, et3, nt3, mu_log_w, lp, a, b, conc, size_w)
    assert s_acb < s2 < s_abc

    search = _TreeSearch(ll, ll_brqs, mu_log_w, lp, a, b, conc, size_w, 1)
    state = _TreeState(
        s2, z2, np.bincount(z2, minlength=2).astype(np.int64), et2, nt2, p2
    )
    result, changed = _try_clone_split_moves(search, state)
    assert changed
    assert result.z.tolist() == [0, 0, 1, 1, 2, 2]

    fit = fit_f81_clone_tree(
        ll, mu_log_w, prior, opts, init_z=np.zeros(b_count, dtype=np.int64)
    )
    assert fit.n_groups == 3
    assert fit.membership[0] == fit.membership[1]
    assert fit.membership[2] == fit.membership[3]
    assert fit.membership[4] == fit.membership[5]
    assert (
        len({int(fit.membership[0]), int(fit.membership[2]), int(fit.membership[4])})
        == 3
    )


def test_tree_contraction_guards():
    from _helpers import _synthetic_subclonal_dual_calls

    calls = _synthetic_subclonal_dual_calls()
    grp = bc.group_clones(calls, options=bc.SubclonalMixtureOptions(restarts=1))
    with pytest.raises(ValueError, match="finite"):
        grp.collapse_unsupported_edges(min_allele_log_bf=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        grp.collapse_unsupported_edges(min_allele_log_bf=True)


def test_screen_barcode_tree_move_matches_exact_bp_and_bounds_bud():
    from barcodecnv.core.numerics import clone_tree_kernels as ctk
    from barcodecnv.grouping import clone_tree as ct

    rng = np.random.default_rng(123)
    q_cnt, b_cnt, r_cnt, s_cnt, k_cnt = 3, 9, 10, 4, 4
    z = np.array([0, 0, 0, 1, 1, 2, 2, 3], dtype=np.int64)
    z = np.append(
        z, 3
    )  # counts = [3, 2, 2, 2], including size >= 2 and singleton check
    z[-1] = 2
    # Create one singleton clone (clone 3 has 1 member, index 7) and non-singletons (0..2)
    z = np.array([0, 0, 0, 1, 1, 2, 2, 3, 2], dtype=np.int64)
    ll = rng.uniform(-2.0, 0.0, size=(q_cnt, b_cnt, r_cnt, s_cnt))
    ll[:, z == 0, 0, 1] += 4.0
    ll[:, z == 2, 1, 2] += 4.0
    ll[:, z == 3, 2, 3] += 4.0
    mu_log_w = np.log(np.array([0.2, 0.5, 0.3]))
    prior = np.array([0.4, 0.3, 0.2, 0.1])
    lp = np.log(prior)

    edges, n_nodes = ct.normalize_tree([(0, 4), (1, 4), (4, 2), (4, 3)], k=k_cnt)
    e_p, e_c, root = postorder_arrays(edges, n_nodes)
    ll_brqs = np.ascontiguousarray(ll.transpose(1, 2, 0, 3))
    pooled_rqks = ctk.build_pooled_rqks(ll_brqs, z, k_cnt)
    _, log_eps, log_1m = ctk.f81_vb_fit_rates(
        pooled_rqks,
        mu_log_w,
        lp,
        e_p,
        e_c,
        len(e_p),
        n_nodes,
        root,
        0.5,
        50.0,
        15,
        1e-4,
    )

    def _fixed_rate_ll(zt, t_edges, t_nodes, le_vec, l1_vec):
        te_p, te_c, t_root = ct.postorder_arrays(t_edges, t_nodes)
        p_t = np.zeros((q_cnt, r_cnt, int(zt.max()) + 1, s_cnt), dtype=np.float64)
        for c in range(int(zt.max()) + 1):
            p_t[:, :, c, :] = ll[:, zt == c, :, :].sum(axis=1)
        seg_l, *_ = ctk.f81_bp_step(
            p_t, mu_log_w, lp, te_p, te_c, t_nodes, t_root, le_vec, l1_vec
        )
        return float(seg_l.sum())

    stay_ll = _fixed_rate_ll(z, edges, n_nodes, log_eps, log_1m)

    # 1. Check non-singleton bi = 0 (old_size = 3)
    for bi in (0, 7):
        old_c = int(z[bi])
        old_size = int((z == old_c).sum())
        if old_size >= 2:
            pool_old = pooled_rqks[:, :, old_c, :] - ll_brqs[bi]
        else:
            pool_old = np.empty((r_cnt, q_cnt, s_cnt), dtype=np.float64)
        delta_ll, bud_upper, ok = ctk.screen_barcode_tree_move(
            pooled_rqks,
            pool_old,
            ll_brqs[bi],
            old_c,
            old_size,
            mu_log_w,
            lp,
            e_p,
            e_c,
            len(e_p),
            n_nodes,
            root,
            log_eps,
            log_1m,
        )
        assert ok is True
        for tgt in range(k_cnt):
            if tgt == old_c:
                continue
            zt = z.copy()
            zt[bi] = tgt
            # Even when old_c becomes empty (bi == 7), keeping fixed topology & empty leaf matches 0-leaf BP!
            tgt_ll = _fixed_rate_ll(
                np.where(zt == tgt, tgt, zt), edges, n_nodes, log_eps, log_1m
            )
            assert float(delta_ll[tgt]) == pytest.approx(tgt_ll - stay_ll, abs=1e-10)

        if old_size >= 2:
            et_bud, nt_bud = ct._attach_new_leaf(edges, k_cnt, old_c)
            e_pb, e_cb, _ = ct.postorder_arrays(et_bud, nt_bud)
            # Map existing undirected edge rates onto budded tree edges + new bud edge eps_bud
            orig_rate = {
                tuple(sorted((int(e_p[i]), int(e_c[i])))): (
                    float(log_eps[i]),
                    float(log_1m[i]),
                )
                for i in range(len(e_p))
            }
            zt_bud = z.copy()
            zt_bud[bi] = k_cnt
            for eps_bud in (0.01, 0.1, 0.5, 0.99):
                le_b = np.empty(len(e_pb), dtype=np.float64)
                l1_b = np.empty(len(e_pb), dtype=np.float64)
                for i in range(len(e_pb)):
                    u, v = int(e_pb[i]), int(e_cb[i])
                    if k_cnt in (u, v):
                        le_b[i] = np.log(eps_bud)
                        l1_b[i] = np.log1p(-eps_bud)
                    else:
                        u0 = u - 1 if u > k_cnt else u
                        v0 = v - 1 if v > k_cnt else v
                        le_b[i], l1_b[i] = orig_rate[tuple(sorted((u0, v0)))]
                bud_ll = _fixed_rate_ll(zt_bud, et_bud, nt_bud, le_b, l1_b)
                assert float(bud_upper) >= (bud_ll - stay_ll) - 1e-10


@pytest.mark.parametrize("old_size", [1, 3])
def test_barcode_screen_matches_log_replay_and_preserves_segment_order(old_size):
    from barcodecnv.core.numerics import clone_tree_kernels as ctk

    rng = np.random.default_rng(718)
    # Include an observed internal node and an unobserved ancestor.
    parents, children, root = postorder_arrays([(0, 1), (0, 4), (4, 2), (4, 3)], 5)
    pooled = -rng.exponential(5, (23, 3, 4, 4))
    barcode = -rng.exponential(2, (23, 3, 4))
    remaining = pooled[:, :, 0].copy()
    if old_size == 1:
        remaining.fill(np.nan)  # Singleton removal must ignore the dummy pool.
        pooled[:, :, 0] = barcode
    else:
        pooled[:, :, 0] += barcode
    # Force a vanishing insertion at a late destination, after earlier
    # destinations have already been scored on the scaled path.
    pooled[4, 1, 3] = [0, -1000, -1000, -np.inf]
    barcode[4, 1] = [-1000, 0, -1000, -1000]
    rates = np.array([0.1, 0.005, 0.01, 0.2])
    args = (
        pooled,
        remaining,
        barcode,
        0,
        old_size,
        np.log(rng.dirichlet(np.ones(3), 23)),
        np.log([0.4, 0.1, 0.3, 0.2]),
        parents,
        children,
        len(parents),
        5,
        root,
        np.log(rates),
        np.log1p(-rates),
    )
    screen = ctk.screen_barcode_tree_move
    with ctk.numba_threads(2):
        for invalid in (False, True):
            if invalid:
                barcode[9] = -np.inf
            reference = screen(*args, False, False)
            serial = screen(*args, True, False)
            parallel = screen(*args, True, True)
            assert reference[2] == serial[2] == parallel[2] == (not invalid)
            for j in (0, 1):
                np.testing.assert_array_equal(serial[j], parallel[j])
                np.testing.assert_allclose(serial[j], reference[j], atol=1e-10, rtol=0)


@pytest.mark.parametrize("cutoff", ["bud", "move"])
def test_barcode_sweep_rechecks_borderline_shortlists_in_log_space(monkeypatch, cutoff):
    from barcodecnv.grouping import clone_tree as ct

    ll = np.zeros((1, 4, 2, 2))
    by_barcode = ll.transpose(1, 2, 0, 3).copy()
    search = ct._TreeSearch(
        ll, by_barcode, np.zeros(1), np.log([0.5, 0.5]), 0.5, 50.0, 1.0, 0.0, 1
    )
    z = np.array([0, 0, 1, 1])
    state = ct._TreeState(
        0.0, z, np.bincount(z), [(0, 1)], 2, ct.build_pooled_rqks(by_barcode, z, 2)
    )
    calls = []

    def screen(*args):
        scaled = args[-2]
        calls.append(scaled)
        # Zero partition penalties. The log replay excludes both proposals.
        move = -8.0 + 1e-11 if scaled and cutoff == "move" else -10.0
        bud = -6.0 + 1e-11 if scaled and cutoff == "bud" else -10.0
        return np.array([0.0, move]), bud, True

    def unexpected(*args):
        pytest.fail("a rejected proposal reached the exact scorer")

    monkeypatch.setattr(ct, "screen_barcode_tree_move", screen)
    monkeypatch.setattr(ct, "score_barcode_move_candidates_par", unexpected)
    monkeypatch.setattr(ct, "f81_vb_elbo_par", unexpected)
    _, changed = ct.barcode_sweep(search, state, members=[0])
    assert not changed
    assert calls == [True, False]


def test_nj_tree_beats_star_and_handles_neg_inf():
    from barcodecnv.core.numerics import clone_tree_kernels as ctk
    from barcodecnv.grouping import clone_tree as ct

    rng = np.random.default_rng(7)
    q_cnt, b_cnt, r_cnt, s_cnt, k_cnt = 3, 64, 24, 5, 8
    mu_log_w = np.log(np.ones(q_cnt) / q_cnt)
    prior = np.ones(s_cnt) / s_cnt
    lp = np.log(prior)
    states = np.zeros((k_cnt, r_cnt), dtype=np.int64)
    for r in range(1, 15):
        lvl = int(np.floor(np.log2(r + 1)))
        idx = r + 1 - (1 << lvl)
        span = k_cnt // (1 << lvl)
        states[idx * span : (idx + 1) * span, r] = rng.integers(1, s_cnt)
    z_true = np.repeat(np.arange(k_cnt), b_cnt // k_cnt)
    ll = np.full((q_cnt, b_cnt, r_cnt, s_cnt), -10.0)
    for b in range(b_cnt):
        for r in range(r_cnt):
            ll[:, b, r, states[z_true[b], r]] = 0.0
    ll += rng.normal(0, 0.2, size=ll.shape)

    ll_brqs = np.ascontiguousarray(ll.transpose(1, 2, 0, 3))
    pooled = ctk.build_pooled_rqks(ll_brqs, z_true, k_cnt)
    star_e, star_n = ct.make_star_tree(k_cnt)
    nj_e, nj_n = ct._make_nj_tree(pooled, mu_log_w, lp)
    eps, ecs, roots = ct.postorder_arrays(star_e, star_n)
    epn, ecn, rootn = ct.postorder_arrays(nj_e, nj_n)
    star_elbo = float(
        ctk.f81_vb_elbo_par(
            pooled, mu_log_w, lp, eps, ecs, len(eps), star_n, roots, 0.5, 50.0, 15, 1e-4
        )
    )
    nj_elbo = float(
        ctk.f81_vb_elbo_par(
            pooled, mu_log_w, lp, epn, ecn, len(epn), nj_n, rootn, 0.5, 50.0, 15, 1e-4
        )
    )
    assert nj_elbo >= star_elbo

    # -inf entries must not produce NaN or invalid tree structure
    ll_inf = ll_brqs.copy()
    ll_inf[:, 0, :, -1] = -np.inf
    ll_inf[0, 1, :, :] = -np.inf
    pooled_inf = ctk.build_pooled_rqks(ll_inf, z_true, k_cnt)
    inf_e, inf_n = ct._make_nj_tree(pooled_inf, mu_log_w, lp)
    assert inf_n >= k_cnt
    assert len(inf_e) == inf_n - 1


def test_optimize_topology_and_f81_fit_are_thread_invariant():
    """SPR and full F81 clone-tree fitting must be independent of search worker count."""
    from barcodecnv.grouping import clone_tree as ct

    # Exact fixed-topology reproduction from review Finding 1:
    # (1, 12, 14, 3) normal log-likelihood grid with SD 2 centered by per-state max,
    # prior (0.25, 0.5, 0.25), 12-node chain.
    rng = np.random.default_rng(0)
    raw = rng.normal(0.0, 2.0, size=(1, 12, 14, 3))
    ll = raw - raw.max(axis=3, keepdims=True)
    z0 = np.arange(12, dtype=np.int64)
    chain_edges = [(i, i + 1) for i in range(11)]
    mu_log_w = np.array([0.0], dtype=np.float64)
    log_prior = np.log(np.array([0.25, 0.5, 0.25], dtype=np.float64))

    results = [
        ct.optimize_topology(
            ll,
            mu_log_w,
            log_prior,
            z0,
            chain_edges,
            12,
            threads=th,
        )
        for th in (1, 4, 16)
    ]
    ref_edges, ref_n, ref_elbo = results[0]
    for opt_t in results[1:]:
        edges_t, n_t, elbo_t = opt_t
        assert n_t == ref_n
        assert edges_t == ref_edges
        assert elbo_t == pytest.approx(ref_elbo, abs=1e-12)

    # Full fit_f81_clone_tree across worker counts on a multi-barcode fixture
    from barcodecnv.grouping.subclonal_mixture import SubclonalMixtureOptions

    rng2 = np.random.default_rng(11)
    q_cnt, b_cnt, r_cnt, s_cnt, k_cnt = 1, 24, 14, 3, 12
    true_z = np.repeat(np.arange(k_cnt, dtype=np.int64), b_cnt // k_cnt)
    clone_states = rng2.integers(0, s_cnt, size=(k_cnt, r_cnt))
    ll2 = np.full((q_cnt, b_cnt, r_cnt, s_cnt), -4.0, dtype=np.float64)
    for b in range(b_cnt):
        for r in range(r_cnt):
            ll2[0, b, r, clone_states[true_z[b], r]] = 0.0
    ll2 += rng2.normal(0.0, 1.5, size=ll2.shape)
    ll2 -= ll2.max(axis=3, keepdims=True)
    prior_w = np.array([0.25, 0.5, 0.25], dtype=np.float64)

    fit_1 = ct.fit_f81_clone_tree(
        ll2,
        np.zeros(1),
        prior_w,
        SubclonalMixtureOptions(threads=1),
        init_z=true_z,
    )
    fit_8 = ct.fit_f81_clone_tree(
        ll2,
        np.zeros(1),
        prior_w,
        SubclonalMixtureOptions(threads=8),
        init_z=true_z,
    )
    np.testing.assert_array_equal(fit_1.membership, fit_8.membership)
    assert fit_1.edges == fit_8.edges
    assert fit_1.score == pytest.approx(fit_8.score, abs=1e-10)
    assert fit_1.elbo == pytest.approx(fit_8.elbo, abs=1e-10)


def test_merge_tree_topology_and_chunked_merges_match_unbounded(monkeypatch):
    """Streamed merge chunks and O(1)-z topology relabeling match full-batch results."""
    from barcodecnv.core.numerics import clone_tree_kernels as ctk
    from barcodecnv.grouping import clone_tree as ct

    rng = np.random.default_rng(5)
    k_cnt, b_cnt, r_cnt, s_cnt = 10, 20, 8, 3
    z = np.repeat(np.arange(k_cnt, dtype=np.int64), b_cnt // k_cnt)
    counts = np.bincount(z, minlength=k_cnt).astype(np.int64)
    edges, n_nodes = ct.normalize_tree(
        [
            (0, 10),
            (1, 10),
            (2, 10),
            (3, 11),
            (4, 11),
            (10, 11),
            (5, 11),
            (6, 12),
            (7, 12),
            (8, 13),
            (9, 13),
            (11, 12),
            (12, 13),
        ],
        k_cnt,
    )
    for c1 in range(k_cnt):
        for c2 in range(c1 + 1, k_cnt):
            zt = z.copy()
            zt[zt == c2] = c1
            _, exp_e, exp_n = ct._relabel_partition_and_tree(zt, edges)
            got_e, got_n = ct._merge_tree_topology(edges, k_cnt, c2)
            assert got_n == exp_n
            assert got_e == exp_e

    ll = rng.normal(0.0, 0.5, size=(1, b_cnt, r_cnt, s_cnt))
    ll -= ll.max(axis=3, keepdims=True)
    ll_brqs = np.ascontiguousarray(ll.transpose(1, 2, 0, 3))
    pooled = ctk.build_pooled_rqks(ll_brqs, z, k_cnt)
    mu_w = np.zeros(1, dtype=np.float64)
    lp = np.log(np.array([0.25, 0.5, 0.25], dtype=np.float64))
    sc0 = ct.score_tree_pool(pooled, z, edges, n_nodes, mu_w, lp, 0.5, 50.0, 1.0, 1.0)

    search = ct._TreeSearch(ll, ll_brqs, mu_w, lp, 0.5, 50.0, 1.0, 1.0, 1)
    state = ct._TreeState(sc0, z, counts, edges, n_nodes, pooled)
    full, changed = ct._try_clone_merge_moves(search, state)
    monkeypatch.setattr(ct, "_TOPOLOGY_CHUNK_SIZE", 3)
    chunked, changed_chunked = ct._try_clone_merge_moves(search, state)
    assert chunked.score == pytest.approx(full.score, abs=1e-12)
    np.testing.assert_array_equal(chunked.z, full.z)
    assert chunked.edges == full.edges
    assert changed_chunked == changed


def test_fit_f81_clone_tree_compares_post_optimized_star_and_nj_topologies(monkeypatch):
    """For K>=4, fit_f81_clone_tree optimizes both star and NJ seeds and keeps the better ELBO."""
    from barcodecnv.grouping import clone_tree as ct
    from barcodecnv.grouping.subclonal_mixture import SubclonalMixtureOptions

    rng = np.random.default_rng(19)
    # 4 well-separated clones so init_z has K=4 and NJ != star
    true_z = np.repeat(np.arange(4, dtype=np.int64), 3)
    patterns = np.array(
        [
            [0, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [1, 1, 2, 2, 0, 0],
            [0, 0, 0, 0, 2, 2],
        ],
        dtype=np.int64,
    )
    ll = np.full((1, len(true_z), 6, 3), -4.0, dtype=np.float64)
    for bi, c in enumerate(true_z):
        for r in range(6):
            ll[0, bi, r, patterns[c, r]] = 0.0
    ll += rng.normal(0.0, 0.05, size=ll.shape)
    mu_w = np.zeros(1, dtype=np.float64)
    prior_w = np.array([0.5, 0.25, 0.25], dtype=np.float64)

    seen_seeds: list[tuple[tuple[int, int], ...]] = []
    real_opt = ct.optimize_topology

    def spy_opt(ll_grid, mu_log_w, lp, z, init_edges, init_n_nodes, **kwargs):
        if int(np.max(z)) + 1 == 4:
            seen_seeds.append(tuple(init_edges))
        return real_opt(ll_grid, mu_log_w, lp, z, init_edges, init_n_nodes, **kwargs)

    monkeypatch.setattr(ct, "optimize_topology", spy_opt)
    fit = ct.fit_f81_clone_tree(
        ll, mu_w, prior_w, SubclonalMixtureOptions(threads=1), init_z=true_z
    )
    star_e, _ = ct.make_star_tree(4)
    assert tuple(star_e) in seen_seeds
    # Both star and a distinct NJ seed were passed to optimize_topology on the K=4 start.
    assert len(set(seen_seeds)) >= 2
    assert fit.n_groups == 4


@pytest.mark.parametrize("n_clones, regions", [(4, 4), (100, 4), (100, 17)])
def test_scaled_search_matches_log_space_with_extreme_evidence(n_clones, regions):
    """The high-degree star forces the log-space fallback after partial scaling."""
    from barcodecnv.grouping.clone_tree import score_tree_pool, tree_partition_prior

    rng = np.random.default_rng(45)
    ll = -rng.exponential(1000.0, size=(3, n_clones, regions, 3))
    ll[0, 0, :, 0] = -np.inf
    lp = np.log([0.8, 0.1, 0.1])
    z = np.arange(n_clones)
    edges = [(0, i) for i in range(1, n_clones)]
    lw = np.log([0.2, 0.3, 0.5])
    ref = score_tree_vb(ll, lw, lp, z, edges, n_clones)[0]
    actual = score_tree_pool(
        np.ascontiguousarray(ll.transpose(2, 0, 1, 3)),
        z,
        edges,
        n_clones,
        lw,
        lp,
        0.5,
        50.0,
        0.2,
        1.0,
    )
    assert actual == pytest.approx(ref + tree_partition_prior(z, 0.2, 1.0), abs=1e-7)


@pytest.mark.parametrize("n_clones", [4, 100])
def test_topology_batch_matches_uncached_scores(n_clones):
    """Include a latent parent and a high-degree star requiring log-space replay."""
    from barcodecnv.grouping import clone_tree as ct

    rng = np.random.default_rng(719)
    pool = -rng.exponential(3.0, size=(4, 3, n_clones, 4))
    pool[1] *= 1000.0
    pool[2, 0, 0, 0] = -np.inf
    original = pool.copy()
    weights = np.log(rng.dirichlet(np.ones(3), size=4))
    lp = np.log([0.6, 0.2, 0.1, 0.1])
    star = [(0, i) for i in range(1, n_clones)]
    trees = [(star, n_clones), ct.make_star_tree(n_clones)]
    from barcodecnv.core.numerics.clone_tree_kernels import score_topologies_batch_par
    from barcodecnv.core.numerics.tree_scoring import pack_topologies

    packed = pack_topologies(trees)
    scores = score_topologies_batch_par(
        pool, weights, lp, *packed, 0.5, 50.0, 15, 1e-4, -np.inf
    )
    dummy = np.empty((4, 3, 4))
    for i, (edges, n) in enumerate(trees):
        p, c, root = postorder_arrays(edges, n)
        expected = _f81_vb_elbo_serial(
            pool,
            weights,
            lp,
            p,
            c,
            len(p),
            n,
            root,
            0.5,
            50.0,
            15,
            1e-4,
            -1,
            -1,
            dummy,
            dummy,
        )
        assert np.isfinite(expected)
        assert scores[i] == pytest.approx(expected, abs=1e-10)
    np.testing.assert_array_equal(pool, original)


def test_tree_fit_reports_postorder_rates_with_latent_ancestor():
    from barcodecnv.grouping.clone_tree_placement import build_tree_edges_df

    # Input order starts with the incoming edge to latent node 3.
    edges = [(0, 3), (3, 1), (3, 2)]
    grid = np.zeros((1, 3, 3, 2))
    grid[0, :, :, 1] = [[-12, -12, -12], [12, -12, -12], [12, 12, 12]]
    fit = _fixed_fit(grid, np.arange(3), edges, 4)
    assert fit.messages.root == 0
    assert fit.edges == edges
    assert fit.n_groups == 3
    report = build_tree_edges_df(fit)
    np.testing.assert_array_equal(report.parent, [4, 4, 1])
    np.testing.assert_array_equal(report.child, [2, 3, 4])
    np.testing.assert_array_equal(report.child_is_observed, [True, True, False])
    np.testing.assert_array_equal(report.reset_probability, fit.reset_probabilities)
    np.testing.assert_array_equal(report.expected_events, fit.expected_events)


def test_candidate_pools_follow_membership_without_mutating_incumbent():
    from barcodecnv.grouping.clone_tree import TreeCandidate

    # The latent ancestor must move past the new observed clone ID on splitting.
    z = np.array([0, 0, 0, 1, 2])
    tree = TreeCandidate(z.copy(), [(3, 0), (3, 1), (3, 2)], 4)
    rows = np.arange(5 * 2 * 3 * 2, dtype=float).reshape(5, 2, 3, 2)
    rows[1, 0, 1, 0] = -np.inf

    def summed(indices):
        return rows[indices].sum(axis=0)

    def rebuilt(candidate):
        return np.stack(
            [summed(candidate.z == i) for i in range(candidate.z.max() + 1)], axis=2
        )

    original = rebuilt(tree)
    sides = np.array([[False, True, False], [True, False, False]])
    splits = list(tree.splits(original, 0, np.arange(3), sides, summed))
    assert len(splits) == 2
    for (candidate, pool), side in zip(splits, sides, strict=True):
        assert candidate.n_nodes == 5
        np.testing.assert_array_equal(candidate.z[:3] == 3, side)
        np.testing.assert_array_equal(pool, rebuilt(candidate))
        for first, second, topology in candidate.merge_topologies():
            merged, values = candidate.merged(pool, first, second, topology)
            np.testing.assert_array_equal(values, rebuilt(merged))
        np.testing.assert_array_equal(pool, rebuilt(candidate))
    np.testing.assert_array_equal(tree.z, z)
    np.testing.assert_array_equal(original, rebuilt(tree))
