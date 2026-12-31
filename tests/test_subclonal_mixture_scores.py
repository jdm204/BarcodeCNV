"""Small-cohort reference for scoring a fixed subclonal-mixture partition."""

from itertools import combinations

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.special import logsumexp

from barcodecnv.core.numerics import quadrature_rules
from barcodecnv.core.numerics.flat_mixture_kernels import _argsort_desc_stable
from barcodecnv.grouping import flat_mixture
from barcodecnv.grouping.options import GroupingPriorOptions, SubclonalMixtureOptions


def _catalogue_log_evidence(pooled, prior, width):
    """Sum every state subset, integrating its uniform Dirichlet mixture."""
    n_clones = pooled.shape[-2]
    # Conditional on the subset, the likelihood is a polynomial of degree K
    # in the mixture weights. The triangle transform adds one Jacobian factor.
    nodes, weights = leggauss((n_clones + 3) // 2)
    nodes = (nodes + 1) / 2
    weights = weights / 2
    if width == 2:
        fractions = np.column_stack((1 - nodes, nodes))
    else:
        fractions = np.array(
            [(1 - u, u * (1 - v), u * v) for u in nodes for v in nodes]
        )
        weights = (2 * nodes[:, None] * np.outer(weights, weights)).ravel()

    subsets = np.array(list(combinations(range(len(prior)), width)))
    subset_priors = prior[subsets].prod(axis=1)
    subset_priors /= subset_priors.sum()
    result = np.full(pooled.shape[:2], -np.inf)
    for subset, probability in zip(subsets, subset_priors):
        ll = pooled[..., subset]
        peak = ll.max(axis=-1, keepdims=True)
        peak = np.where(np.isfinite(peak), peak, 0)
        # One shared set of mixture weights per segment and one draw per clone.
        conditional = np.exp(ll - peak) @ fractions.T
        with np.errstate(divide="ignore"):
            joint = (np.log(conditional) + peak).sum(axis=-2)
        evidence = logsumexp(joint, b=weights, axis=-1)
        result = np.logaddexp(result, np.log(probability) + evidence)
    return result


def _exhaustive_scores(ll, reference_log_weights, prior, groups, options):
    # Shape after pooling: reference node, segment, clone, state.
    prior_opts = options.prior
    pooled = np.stack(
        [ll[:, groups == g].sum(axis=1) for g in np.unique(groups)], axis=2
    )
    shared = logsumexp(pooled.sum(axis=2), b=prior, axis=-1)
    divergence = prior_opts.root_divergence
    independent = logsumexp(pooled, b=prior, axis=-1, keepdims=True)
    root = np.logaddexp(
        np.log1p(-divergence) + pooled, np.log(divergence) + independent
    )
    root = logsumexp(root.sum(axis=2), b=prior, axis=-1)

    w2, w3 = prior_opts.two_state_weight, prior_opts.three_state_weight
    branches = (
        _catalogue_log_evidence(pooled, prior, 2),
        _catalogue_log_evidence(pooled, prior, 3),
        root,
    )
    varying = logsumexp(
        branches, b=np.array([w2, w3, 1 - w2 - w3])[:, None, None], axis=0
    )
    clonal, subclonal = (
        logsumexp(reference_log_weights[:, None] + score, axis=0)
        for score in (shared, varying)
    )
    rho = prior_opts.subclonal_probability
    mixture = np.logaddexp(np.log1p(-rho) + clonal, np.log(rho) + subclonal)
    return clonal, subclonal, mixture


def _fast_scores(ll, reference_log_weights, prior, groups, options):
    prior_opts = options.prior
    w2, w3 = prior_opts.two_state_weight, prior_opts.three_state_weight
    return flat_mixture.segment_scores(
        ll,
        reference_log_weights,
        np.log(prior),
        prior,
        groups,
        len(np.unique(groups)),
        prior_opts.subclonal_probability,
        w2,
        w3,
        1 - w2 - w3,
        prior_opts.root_divergence,
        quadrature_rules.P2,
        quadrature_rules.LW2,
        quadrature_rules.P3,
        quadrature_rules.LW3,
    )


@pytest.mark.parametrize("w2,w3", [(1.0, 0.0), (0.0, 1.0), (0.0, 0.0), (0.75, 0.20)])
def test_full_catalogue_matches_each_fast_branch(w2, w3):
    # Three occupied modes at both reference nodes, four catalogue states,
    # and few enough clones for the production quadrature to integrate exactly.
    groups = np.array([0, 0, 1, 2])
    prior = np.array([0.45, 0.25, 0.20, 0.10])
    reference = np.log([0.35, 0.65])
    ll = np.random.default_rng(157).uniform(-1, 0, (2, 4, 2, 4))
    for barcode, group in enumerate(groups):
        ll[:, barcode, 0, group] += 8
        ll[:, barcode, 1, 3 - group] += 7
    options = SubclonalMixtureOptions(
        prior=GroupingPriorOptions(two_state_weight=w2, three_state_weight=w3)
    )
    exact = _exhaustive_scores(ll, reference, prior, groups, options)
    fast = _fast_scores(ll, reference, prior, groups, options)
    np.testing.assert_allclose(fast, exact, rtol=0, atol=1e-11)


def test_pruned_scores_preserve_singleton_split_evidence():
    # Eight states trigger catalogue pruning. The first region has three modes,
    # the second singles out the last barcode, and the third is uninformative.
    prior = np.array([0.45, 0.20, 0.12, 0.08, 0.05, 0.04, 0.035, 0.025])
    ll = np.full((1, 6, 3, len(prior)), -12.0)
    ll[0, np.arange(6), 0, [0, 0, 1, 2, 2, 2]] = 0
    ll[0, :, 1, 0] = 0
    ll[0, -1, 1, [0, 3]] = [-18, 0]
    ll[:, :, 2, :] = 0
    options = SubclonalMixtureOptions()
    reference = np.zeros(1)
    merged = np.array([0, 0, 1, 2, 2, 2])
    split = np.array([0, 0, 1, 2, 2, 3])

    def split_gain(scorer):
        before = scorer(ll, reference, prior, merged, options)[2]
        after = scorer(ll, reference, prior, split, options)[2]
        return after - before

    exact = split_gain(_exhaustive_scores)
    fast = split_gain(_fast_scores)
    assert exact[0] < 0 and exact[1] > 1
    assert exact[2] == pytest.approx(0, abs=1e-12)
    # Require agreement within a factor of 1.25 in split odds for the singleton.
    # The completely flat region must cancel even under the weak-contrast shortcut.
    np.testing.assert_allclose(fast[0], exact[0], rtol=0, atol=0.01)
    np.testing.assert_allclose(fast[1], exact[1], rtol=0, atol=np.log(1.25))
    np.testing.assert_allclose(fast[2], exact[2], rtol=0, atol=1e-12)


@pytest.mark.parametrize("n2,n3", [(6, 9), (4, 5), (8, 12)])
def test_scaled_mixture_uses_all_supplied_quadrature_nodes(n2, n3):
    from barcodecnv.core.numerics.flat_mixture_polish import _scaled_mixture

    rng = np.random.default_rng(124)
    prior = rng.dirichlet(np.ones(7))
    order = rng.permutation(len(prior))
    rows = rng.uniform(0.0, 1.0, size=(8, len(prior)))
    p2, log_w2 = quadrature_rules.quad_2state(n2)
    w2 = np.exp(log_w2)
    p3 = rng.dirichlet(np.ones(3), n3)
    w3 = rng.dirichlet(np.ones(n3))
    expected = 0.0
    for a, b in combinations(order[:6], 2):
        terms = rows[:, a, None] * (1 - p2) + rows[:, b, None] * p2
        expected += 0.4 * prior[a] * prior[b] * (w2 @ terms.prod(axis=0))
    for subset in combinations(order[:5], 3):
        terms = rows[:, subset] @ p3.T
        expected += 0.6 * prior[list(subset)].prod() * (w3 @ terms.prod(axis=0))
    actual = _scaled_mixture(
        rows,
        len(rows),
        prior,
        0.4,
        0.6,
        0.0,
        0.1,
        1.0,
        1.0,
        p2,
        1 - p2,
        p3,
        w2,
        w3,
        order,
        3,
        np.empty(n2),
        np.empty(n3),
        np.empty_like(prior),
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0)


def test_flat_polish_grows_scaled_rows_with_clone_capacity():
    # More than 30 barcodes suppresses the all-singletons start. Each barcode
    # has a private event, forcing the one-group start past its 16 slots.
    n = 32
    ll = np.full((1, n, n, 3), -80.0)
    ll[:, :, :, 0] = 0.0
    idx = np.arange(n)
    ll[:, idx, idx, 0] = -80.0
    ll[:, idx, idx, 1] = 0.0
    prior = np.array([0.6, 0.3, 0.1])
    mu = np.zeros(1)
    opts = SubclonalMixtureOptions(threads=1, restarts=0)
    fit = flat_mixture._fit_partition(ll, mu, prior, opts)
    np.testing.assert_array_equal(fit.membership, idx)
    _, _, mixture = _fast_scores(ll, mu, prior, idx, opts)
    expected = mixture.sum() + flat_mixture._partition_prior(
        idx, opts.prior.concentration, opts.prior.size_prior_weight
    )
    np.testing.assert_allclose(fit.score, expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("separated_offsets", [False, True])
def test_compiled_polish_matches_exact_segment_scores(separated_offsets):
    import math

    rng = np.random.default_rng(202612)
    q_cnt, b_cnt, r_cnt, s_cnt = 3, 18, 12, 8
    ll = rng.uniform(-2.0, 0.0, size=(q_cnt, b_cnt, r_cnt, s_cnt))
    true_z = np.array([0] * 6 + [1] * 6 + [2] * 5 + [3], dtype=np.int64)
    for r in range(4):
        for c in range(4):
            ll[:, true_z == c, r, (c + r) % 4] += 9.0
    prior = np.array([0.40, 0.18, 0.14, 0.10, 0.06, 0.05, 0.04, 0.03])
    log_prior = np.log(prior)
    mu_log_w = np.log(np.array([0.25, 0.50, 0.25]))
    if separated_offsets:
        # The middle offset fits a shared state. The last has a poor
        # shared fit but wins after splitting. Only the first is negligible
        # even if every clone takes its best state.
        ll[0] -= 20.0
        ll[1, :, :4, :] = 3.0
        ll[2, :, :4, :] -= 2.0
    opts = SubclonalMixtureOptions(restarts=2, threads=2)

    z0 = rng.integers(0, 5, size=b_cnt, dtype=np.int64)
    z0 = flat_mixture._canonical(z0)
    _, _, lmix0 = _fast_scores(ll, mu_log_w, prior, z0, opts)
    sc0 = float(lmix0.sum()) + flat_mixture._partition_prior(
        z0, opts.prior.concentration, opts.prior.size_prior_weight
    )
    ll_brqs = np.ascontiguousarray(ll.transpose(1, 2, 0, 3))
    perms = np.array([rng.permutation(b_cnt) for _ in range(10)], dtype=np.int64)
    z2 = sum(
        float(prior[a] * prior[b]) for a in range(s_cnt) for b in range(a + 1, s_cnt)
    )
    z3 = sum(
        float(prior[a] * prior[b] * prior[c])
        for a in range(s_cnt)
        for b in range(a + 1, s_cnt)
        for c in range(b + 1, s_cnt)
    )
    w2, w3 = opts.prior.two_state_weight, opts.prior.three_state_weight
    w_root = max(0.0, 1.0 - w2 - w3)
    zp, sp = flat_mixture.polish_partition_numba(
        ll_brqs,
        z0,
        perms,
        math.log(opts.prior.concentration),
        opts.prior.size_prior_weight,
        mu_log_w,
        log_prior,
        prior,
        math.log1p(-opts.prior.subclonal_probability),
        math.log(opts.prior.subclonal_probability),
        w2,
        w3,
        w_root,
        math.log(w2),
        math.log(w3),
        math.log(w_root),
        opts.prior.root_divergence,
        math.log(z2),
        math.log(z3),
        quadrature_rules.P2,
        1.0 - quadrature_rules.P2,
        np.log(quadrature_rules.P2),
        np.log1p(-quadrature_rules.P2),
        quadrature_rules.LW2,
        quadrature_rules.P3,
        np.log(quadrature_rules.P3),
        quadrature_rules.LW3,
        sc0,
    )
    zc = flat_mixture._canonical(zp)
    _, _, lmix_ref = _fast_scores(ll, mu_log_w, prior, zc, opts)
    sc_ref = float(lmix_ref.sum()) + flat_mixture._partition_prior(
        zc, opts.prior.concentration, opts.prior.size_prior_weight
    )
    assert float(sp) == pytest.approx(sc_ref, abs=1e-9)
    assert float(sp) >= sc0 - 1e-9


@pytest.mark.parametrize("conflict", [5.0, 900.0])
def test_polish_preserves_three_state_shortlist_order(conflict):
    """Duffy quadrature must follow the post-move order of shortlisted states."""
    import math

    prior = np.array([0.30, 0.25, 0.20, 0.15, 0.10])
    log_prior = np.log(prior)
    mu_log_w = np.array([0.0])
    # Pure 3-state branch with K=8 clones (> degree 5 so Duffy quadrature is order-sensitive).
    opts = SubclonalMixtureOptions(
        restarts=0,
        threads=1,
        prior=GroupingPriorOptions(two_state_weight=0.0, three_state_weight=1.0),
    )
    rng = np.random.default_rng(147)
    ll = rng.normal(-2.0, 2.5, size=(1, 16, 4, 5))
    z0 = flat_mixture._canonical(
        np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7], dtype=np.int64)
    )
    for c in range(8):
        # Five incompatible modes force log-space replay at high contrast.
        ll[0, z0 == c, :, c % 5] += conflict
    perm = np.arange(len(z0), dtype=np.int64)

    def shortlist_orders(z_cur):
        k_c = int(z_cur.max()) + 1
        orders = []
        for r in range(ll.shape[2]):
            scores = np.full(len(prior), -np.inf)
            for c in range(k_c):
                row = ll[0, z_cur == c, r, :].sum(axis=0)
                scores = np.maximum(scores, row - row.max() + log_prior)
            out = np.empty(len(prior), dtype=np.int64)
            _argsort_desc_stable(scores, out)
            orders.append(tuple(int(v) for v in out))
        return orders

    def eval_exact(z_cur):
        zc = flat_mixture._canonical(z_cur)
        _, _, lmix = _fast_scores(ll, mu_log_w, prior, zc, opts)
        return float(lmix.sum()) + flat_mixture._partition_prior(
            zc, opts.prior.concentration, opts.prior.size_prior_weight
        )

    # Run reference exact single sweep via full segment_scores rescoring
    z_ref = z0.copy()
    sc_ref = eval_exact(z_ref)
    saw_reorder = False
    for b in perm:
        k_c = int(z_ref.max()) + 1
        ord_before = shortlist_orders(z_ref)
        best_sc = sc_ref
        best_z = z_ref
        for g in range(k_c + 1):
            if g == z_ref[b]:
                continue
            v = z_ref.copy()
            v[b] = g
            vc = flat_mixture._canonical(v)
            ord_cand = shortlist_orders(vc)
            if any(
                set(o1) == set(o0) and o1 != o0 for o0, o1 in zip(ord_before, ord_cand)
            ):
                saw_reorder = True
            s = eval_exact(vc)
            if s > best_sc + 1e-7:
                best_sc = s
                best_z = vc
        if best_sc > sc_ref + 1e-7:
            z_ref, sc_ref = best_z, best_sc
    assert saw_reorder, "test setup must exercise same-set shortlist reordering"

    s_cnt = len(prior)
    z2 = sum(
        float(prior[a] * prior[b]) for a in range(s_cnt) for b in range(a + 1, s_cnt)
    )
    z3 = sum(
        float(prior[a] * prior[b] * prior[c])
        for a in range(s_cnt)
        for b in range(a + 1, s_cnt)
        for c in range(b + 1, s_cnt)
    )
    ll_brqs = np.ascontiguousarray(ll.transpose(1, 2, 0, 3))
    sc0 = eval_exact(z0)
    zp, sp = flat_mixture.polish_partition_numba(
        ll_brqs,
        z0,
        perm[None, :],
        math.log(opts.prior.concentration),
        opts.prior.size_prior_weight,
        mu_log_w,
        log_prior,
        prior,
        math.log1p(-opts.prior.subclonal_probability),
        math.log(opts.prior.subclonal_probability),
        0.0,
        1.0,
        0.0,
        -np.inf,
        0.0,
        -np.inf,
        opts.prior.root_divergence,
        math.log(z2),
        math.log(z3),
        quadrature_rules.P2,
        1.0 - quadrature_rules.P2,
        np.log(quadrature_rules.P2),
        np.log1p(-quadrature_rules.P2),
        quadrature_rules.LW2,
        quadrature_rules.P3,
        np.log(quadrature_rules.P3),
        quadrature_rules.LW3,
        sc0,
    )
    zc = flat_mixture._canonical(zp)
    np.testing.assert_array_equal(zc, z_ref)
    assert float(sp) == pytest.approx(sc_ref, abs=1e-11)
    assert float(sp) == pytest.approx(eval_exact(zc), abs=1e-11)


def test_grouping_inf_minus_inf_produces_no_nans():
    """-inf state likelihoods in clone_tree and flat_mixture never poison scores with NaN."""
    from barcodecnv import api
    from barcodecnv.grouping.clone_tree import (
        fit_f81_clone_tree,
        tree_clade_placement,
    )
    from barcodecnv.grouping.flat_mixture import _fit_partition

    rng = np.random.default_rng(123)
    q_cnt, b_cnt, r_cnt, s_cnt = 2, 6, 4, 3
    ll = rng.uniform(-2.0, 0.0, size=(q_cnt, b_cnt, r_cnt, s_cnt))
    # Inject -inf log-likelihoods on multiple barcodes/states (e.g. impossible allele state)
    ll[:, 0, 0, 1] = -np.inf
    ll[:, 1, 0, 1] = -np.inf
    ll[:, 2, 1, 2] = -np.inf
    mu_log_w = np.log(np.array([0.4, 0.6]))
    prior = np.array([0.6, 0.2, 0.2])
    opts = api.SubclonalMixtureOptions(restarts=1, threads=1)

    tree_fit = fit_f81_clone_tree(ll, mu_log_w, prior, opts)
    assert np.isfinite(tree_fit.elbo)
    assert np.isfinite(tree_fit.score)
    assert np.all(np.isfinite(tree_fit.subclonal_probability))
    placed = tree_clade_placement(
        ll, mu_log_w, prior, tree_fit, [f"B{i}" for i in range(b_cnt)]
    )
    assert len(placed) == b_cnt
    if tree_fit.n_groups > 1:
        assert np.all(np.isfinite(placed["log_margin"]))

    flat_fit = _fit_partition(ll, mu_log_w, prior, opts)
    assert np.isfinite(flat_fit.score)
    assert len(flat_fit.membership) == b_cnt
    assert np.all(np.isfinite(flat_fit.subclonal_probability))


def test_predictive_abstention_matches_naive_oracle_and_handles_singleton():
    """O(B*K*R*Q*S) _predictive_abstention matches naive segment_scores oracle to 1e-11."""
    from barcodecnv import api
    from barcodecnv.grouping import flat_mixture as fm

    rng = np.random.default_rng(2026)
    q_cnt, b_cnt, r_cnt, s_cnt = 2, 7, 5, 4
    ll = rng.uniform(-3.0, 0.0, size=(q_cnt, b_cnt, r_cnt, s_cnt))
    # Clone 0: barcodes 0,1,2; Clone 1: barcodes 3,4,5; Clone 2: singleton barcode 6
    z = np.array([0, 0, 0, 1, 1, 1, 2], dtype=np.int64)
    ll[:, 0:3, 0, 1] += 4.0
    ll[:, 3:6, 1, 2] += 4.0
    ll[:, 6, 2, 3] += 5.0
    mu_log_w = np.log(np.array([0.3, 0.7]))
    prior = np.array([0.55, 0.15, 0.15, 0.15])
    log_prior = np.log(prior)
    opts = api.SubclonalMixtureOptions(threads=1, placement_odds=5.0)
    barcodes = [f"B{i}" for i in range(b_cnt)]

    got = fm._predictive_abstention(ll, mu_log_w, prior, z, barcodes, opts)

    # Naive oracle using segment_scores directly
    prior_opts = opts.prior
    w2, w3 = prior_opts.two_state_weight, prior_opts.three_state_weight
    w_root = max(0.0, 1.0 - w2 - w3)
    for b in range(b_cnt):
        mask = np.ones(b_cnt, dtype=bool)
        mask[b] = False
        z_m = z[mask]
        present = sorted(set(z_m.tolist()))
        remap = {g: i for i, g in enumerate(present)}
        z_mc = np.array([remap[g] for g in z_m], dtype=np.int64)
        _, _, lmix_m = fm.segment_scores(
            ll[:, mask],
            mu_log_w,
            log_prior,
            prior,
            z_mc,
            len(present),
            prior_opts.subclonal_probability,
            w2,
            w3,
            w_root,
            prior_opts.root_divergence,
            quadrature_rules.P2,
            quadrature_rules.LW2,
            quadrature_rules.P3,
            quadrature_rules.LW3,
        )
        ref_scores = {}
        for g in present:
            zt = z.copy()
            zt[b] = g
            zc = fm._canonical(zt)
            _, _, lt = fm.segment_scores(
                ll,
                mu_log_w,
                log_prior,
                prior,
                zc,
                int(zc.max()) + 1,
                prior_opts.subclonal_probability,
                w2,
                w3,
                w_root,
                prior_opts.root_divergence,
                quadrature_rules.P2,
                quadrature_rules.LW2,
                quadrature_rules.P3,
                quadrature_rules.LW3,
            )
            ref_scores[g] = float((lt - lmix_m).sum())
        if int(z[b]) not in present:
            zc = fm._canonical(z)
            _, _, lt = fm.segment_scores(
                ll,
                mu_log_w,
                log_prior,
                prior,
                zc,
                int(zc.max()) + 1,
                prior_opts.subclonal_probability,
                w2,
                w3,
                w_root,
                prior_opts.root_divergence,
                quadrature_rules.P2,
                quadrature_rules.LW2,
                quadrature_rules.P3,
                quadrature_rules.LW3,
            )
            ref_scores[int(z[b])] = float((lt - lmix_m).sum())
        ordered = sorted(ref_scores.items(), key=lambda kv: kv[1], reverse=True)
        expected_margin = ordered[0][1] - ordered[1][1]
        assert float(got.iloc[b]["log_margin"]) == pytest.approx(
            expected_margin, abs=1e-11, rel=1e-11
        )
        assert bool(got.iloc[b]["is_singleton"]) == (b == 6)


@pytest.mark.parametrize("p_out", [0.05, 0.0])
def test_build_evidence_channels_fused_rna_table_matches_exact_loop(p_out):
    import math

    from barcodecnv.core.numerics import segment_evidence_kernels as sek
    from barcodecnv.core.numerics.depth import poilog_cubic_table

    rng = np.random.default_rng(91)
    b_count, r_count, n_obs = 12, 8, 6000
    g_group = np.sort(rng.integers(0, b_count, size=n_obs, dtype=np.int64))
    g_seg = rng.integers(0, r_count, size=n_obs, dtype=np.int64)
    g_count = rng.integers(0, 80, size=n_obs).astype(np.float64)
    adj_expected = np.exp(rng.uniform(-11.0, 9.5, size=n_obs))
    g_weight = rng.uniform(0.2, 1.0, size=n_obs)
    xi_grid = np.linspace(-1.4, 1.4, 19)
    mu_shift = -0.15
    sigma = 0.22
    out_sd = 1.5

    ref_xi = np.zeros((b_count, r_count, len(xi_grid)), dtype=np.float64)
    sek._accumulate_rna_xi_exact_loop(
        g_count,
        adj_expected,
        g_weight,
        g_group,
        g_seg,
        xi_grid,
        mu_shift,
        "pln",
        sigma,
        np.expm1(sigma**2),
        p_out,
        out_sd,
        threads=1,
        rna_seg_xi=ref_xi,
    )

    bc_bounds = np.searchsorted(g_group, np.arange(b_count + 1))
    sig_coeffs, u_min, u_max, du = poilog_cubic_table(sigma, threads=2)
    out_coeffs = poilog_cubic_table(out_sd, threads=2)[0] if p_out > 0 else sig_coeffs
    use_out = p_out > 0.0
    l1m = math.log1p(-p_out) if use_out else 0.0
    lp = math.log(p_out) if use_out else -np.inf

    got_par = np.zeros_like(ref_xi)
    miss_p = sek._accumulate_rna_xi_table_par(
        g_count,
        adj_expected,
        g_weight,
        g_seg,
        bc_bounds,
        xi_grid,
        mu_shift,
        sig_coeffs,
        out_coeffs,
        u_min,
        u_max,
        du,
        1.0 / du,
        use_out,
        l1m,
        lp,
        got_par,
    )
    miss_idx = np.flatnonzero(miss_p)
    assert len(miss_idx) > 0 and len(miss_idx) < n_obs
    sek._accumulate_rna_xi_exact_loop(
        g_count[miss_idx],
        adj_expected[miss_idx],
        g_weight[miss_idx],
        g_group[miss_idx],
        g_seg[miss_idx],
        xi_grid,
        mu_shift,
        "pln",
        sigma,
        np.expm1(sigma**2),
        p_out,
        out_sd,
        threads=2,
        rna_seg_xi=got_par,
    )

    got_ser = np.zeros_like(ref_xi)
    miss_s = sek._accumulate_rna_xi_table_serial(
        g_count,
        adj_expected,
        g_weight,
        g_seg,
        bc_bounds,
        xi_grid,
        mu_shift,
        sig_coeffs,
        out_coeffs,
        u_min,
        u_max,
        du,
        1.0 / du,
        use_out,
        l1m,
        lp,
        got_ser,
    )
    assert np.array_equal(miss_p, miss_s)
    sek._accumulate_rna_xi_exact_loop(
        g_count[miss_idx],
        adj_expected[miss_idx],
        g_weight[miss_idx],
        g_group[miss_idx],
        g_seg[miss_idx],
        xi_grid,
        mu_shift,
        "pln",
        sigma,
        np.expm1(sigma**2),
        p_out,
        out_sd,
        threads=1,
        rna_seg_xi=got_ser,
    )

    np.testing.assert_array_equal(got_par, got_ser)
    np.testing.assert_allclose(got_par, ref_xi, atol=1e-7, rtol=1e-9)


def test_estimate_barcode_nuclear_offsets_robust_to_composition_skew_and_aneuploidy():
    from barcodecnv.calling.model import nb_logpmf
    from barcodecnv.core.numerics import segment_evidence_kernels as sek

    rng = np.random.default_rng(42)
    b_count, r_count, genes_per_seg = 6, 10, 50
    n_genes = r_count * genes_per_seg
    alpha_val = 0.05
    sigma_val = float(np.sqrt(np.log1p(alpha_val)))

    # Tile (b_count, n_genes)
    g_group = np.repeat(np.arange(b_count, dtype=np.int64), n_genes)
    g_seg = np.tile(
        np.repeat(np.arange(r_count, dtype=np.int64), genes_per_seg), b_count
    )
    # Mix baseline expected counts (20% sparse 1.0, 80% 50.0 so integer rounding keeps exact -0.30)
    base_exp = np.where(np.arange(genes_per_seg) % 5 == 0, 1.0, 50.0)
    g_expected = np.tile(base_exp, b_count * r_count).astype(np.float64)
    g_weight = np.ones(b_count * n_genes, dtype=np.float64)

    # Fold relative to expected per (b, r, gene_within_seg)
    fold = np.ones(b_count * n_genes, dtype=np.float64)
    b0_mask = g_group == 0
    hyper_idx = np.zeros(b_count * n_genes, dtype=bool)
    for r in range(r_count):
        hyper_idx[r * genes_per_seg + 1] = True  # expected=50.0 in barcode 0's segments
    fold[b0_mask] = np.exp(-0.30)
    fold[hyper_idx] = 11.0  # segment sum ~ 1.0 * seg_exp while 98% genes are -0.30 nats

    # Barcode 1: genuine +0.45 nat gain on 2 of 10 segments, neutral on 8 of 10
    b1_gain = (g_group == 1) & (g_seg < 2)
    fold[b1_gain] = np.exp(0.45)

    g_count = np.round(g_expected * fold).astype(np.float64)

    bc_off = sek.estimate_barcode_nuclear_offsets(
        g_count,
        g_expected,
        g_weight,
        g_group,
        g_seg,
        b_count,
        r_count,
        depth_family="pln",
        sigma=sigma_val,
        alpha=alpha_val,
        p_out=0.05,
        out_sd=1.0,
        threads=1,
        nb_logpmf_fn=nb_logpmf,
    )
    assert abs(bc_off[0] - (-0.30)) < 0.05
    assert abs(bc_off[1]) < 0.05
    assert np.all(np.abs(bc_off[2:]) < 0.05)

    # Zero expected on one segment for barcode 2 does not pull toward -1.2; p_out=0 runs cleanly.
    g_count_edge = g_count.copy()
    g_exp_edge = g_expected.copy()
    zero_seg_mask = (g_group == 2) & (g_seg == 3)
    g_count_edge[zero_seg_mask] = 0.0
    g_exp_edge[zero_seg_mask] = 0.0
    bc_edge = sek.estimate_barcode_nuclear_offsets(
        g_count_edge,
        g_exp_edge,
        g_weight,
        g_group,
        g_seg,
        b_count,
        r_count,
        depth_family="pln",
        sigma=sigma_val,
        alpha=alpha_val,
        p_out=0.0,
        out_sd=1.0,
        threads=1,
        nb_logpmf_fn=nb_logpmf,
    )
    assert abs(bc_edge[2]) < 0.05

    # Low-count neutral genes (expected = 0.2, counts Poisson) stay unbiased
    r_low, g_low = 10, 500
    n_low = r_low * g_low
    grp_l = np.repeat(np.arange(b_count, dtype=np.int64), n_low)
    seg_l = np.tile(np.repeat(np.arange(r_low, dtype=np.int64), g_low), b_count)
    cnt_l = rng.poisson(0.2, size=b_count * n_low).astype(np.float64)
    bc_low = sek.estimate_barcode_nuclear_offsets(
        cnt_l,
        np.full(b_count * n_low, 0.2),
        np.ones(b_count * n_low),
        grp_l,
        seg_l,
        b_count,
        r_low,
        depth_family="pln",
        sigma=sigma_val,
        alpha=alpha_val,
        p_out=0.05,
        out_sd=1.0,
        threads=1,
        nb_logpmf_fn=nb_logpmf,
    )
    assert np.all(np.abs(bc_low) < 0.05)

    # Fewer than 5 good segments returns all zeros
    bc_few = sek.estimate_barcode_nuclear_offsets(
        g_count[g_seg < 4],
        g_expected[g_seg < 4],
        g_weight[g_seg < 4],
        g_group[g_seg < 4],
        g_seg[g_seg < 4],
        b_count,
        4,
        depth_family="pln",
        sigma=sigma_val,
        alpha=alpha_val,
        threads=1,
        nb_logpmf_fn=nb_logpmf,
    )
    np.testing.assert_array_equal(bc_few, np.zeros(b_count))

    # P1 regression: strongly overexpressed contamination gene (1 -> 736 UMIs while
    # 49 genes drop 50 -> 35; exact total count conserved per segment) must NOT reverse centering.
    b_p1, r_p1, g_p1 = 6, 8, 50
    n_p1 = r_p1 * g_p1
    grp_p1 = np.repeat(np.arange(b_p1, dtype=np.int64), n_p1)
    seg_p1 = np.tile(np.repeat(np.arange(r_p1, dtype=np.int64), g_p1), b_p1)
    exp_seg_p1 = np.array([1.0] + [50.0] * (g_p1 - 1), dtype=np.float64)
    exp_p1 = np.tile(exp_seg_p1, b_p1 * r_p1)
    cnt_p1 = exp_p1.copy()
    for r in range(r_p1):
        base = r * g_p1
        cnt_p1[base] = 736.0
        cnt_p1[base + 1 : base + g_p1] = 35.0
    w_p1 = np.ones(b_p1 * n_p1, dtype=np.float64)
    true_shift = float(np.log(35.0 / 50.0))  # -0.3567
    for fam in ("pln", "nb"):
        off_p1 = sek.estimate_barcode_nuclear_offsets(
            cnt_p1,
            exp_p1,
            w_p1,
            grp_p1,
            seg_p1,
            b_p1,
            r_p1,
            depth_family=fam,
            sigma=sigma_val,
            alpha=alpha_val,
            p_out=0.05,
            out_sd=1.0,
            threads=1,
            nb_logpmf_fn=nb_logpmf,
        )
        assert abs(off_p1[0] - true_shift) < 0.05, f"{fam}: {off_p1[0]}"
        assert np.all(np.abs(off_p1[1:]) < 0.05)

    # P2 regression: 10 sparse segments (0.5 expected UMIs in barcode 0, 240 in controls)
    # cannot outweigh 1 deep segment (240 expected & 240 observed in barcode 0) even after 245 -> 244.
    b_p2, r_p2, g_p2 = 5, 11, 24
    n_p2 = r_p2 * g_p2
    grp_p2 = np.repeat(np.arange(b_p2, dtype=np.int64), n_p2)
    seg_p2 = np.tile(np.repeat(np.arange(r_p2, dtype=np.int64), g_p2), b_p2)
    exp_p2 = np.full(b_p2 * n_p2, 10.0, dtype=np.float64)  # 240 per segment
    sparse_b0 = (grp_p2 == 0) & (seg_p2 < 10)
    exp_p2[sparse_b0] = 0.5 / g_p2  # 0.5 total expected per sparse segment in barcode 0
    cnt_p2 = exp_p2.copy()
    # Set exact observed counts in barcode 0: 0 on 9 sparse segs, 0 on 10th sparse seg (or 1->0), 240 on seg 10
    cnt_p2[grp_p2 == 0] = 0.0
    deep_b0 = (grp_p2 == 0) & (seg_p2 == 10)
    cnt_p2[deep_b0] = 10.0
    w_p2 = np.ones(b_p2 * n_p2, dtype=np.float64)
    off_p2 = sek.estimate_barcode_nuclear_offsets(
        cnt_p2,
        exp_p2,
        w_p2,
        grp_p2,
        seg_p2,
        b_p2,
        r_p2,
        depth_family="pln",
        sigma=sigma_val,
        alpha=alpha_val,
        p_out=0.05,
        out_sd=1.0,
        threads=1,
        nb_logpmf_fn=nb_logpmf,
    )
    assert abs(off_p2[0]) < 0.05

    # Focal high-expression gain dominance: 1 high-expression gained region (2000 UMIs,
    # 1.5x gain) cannot capture >50% weight against 9 neutral regions (100 UMIs each).
    b_fg, r_fg, g_fg = 6, 10, 100
    n_fg = r_fg * g_fg
    grp_fg = np.repeat(np.arange(b_fg, dtype=np.int64), n_fg)
    seg_fg = np.tile(np.repeat(np.arange(r_fg, dtype=np.int64), g_fg), b_fg)
    exp_fg = np.where(seg_fg == 9, 20.0, 1.0).astype(np.float64)
    cnt_fg = exp_fg.copy()
    cnt_fg[(grp_fg == 0) & (seg_fg == 9)] = 30.0  # 1.5x focal gain in region 9
    w_fg = np.ones(b_fg * n_fg, dtype=np.float64)
    off_fg = sek.estimate_barcode_nuclear_offsets(
        cnt_fg,
        exp_fg,
        w_fg,
        grp_fg,
        seg_fg,
        b_fg,
        r_fg,
        depth_family="pln",
        sigma=0.05,
        alpha=0.05,
        p_out=0.05,
        out_sd=1.0,
        threads=1,
        nb_logpmf_fn=nb_logpmf,
    )
    assert abs(off_fg[0]) < 0.05
    assert 1.5 * float(np.exp(-off_fg[0])) > 1.35
    assert np.all(np.abs(off_fg[1:]) < 0.05)

    # Shallow barcode segmentation invariance (P2): same counts over 200 vs 20 segments.
    b_sh, n_sh = 5, 2000
    grp_sh = np.repeat(np.arange(b_sh, dtype=np.int64), n_sh)
    seg_200 = np.tile(np.repeat(np.arange(200, dtype=np.int64), 10), b_sh)
    seg_20 = np.tile(np.repeat(np.arange(20, dtype=np.int64), 100), b_sh)
    exp_sh = np.where(grp_sh == 0, 0.05, 10.0).astype(np.float64)
    w_sh = np.ones(b_sh * n_sh, dtype=np.float64)
    sh_rng = np.random.default_rng(7)
    off_200_draws = []
    diffs = []
    for _ in range(10):
        cnt_sh = exp_sh.copy()
        cnt_sh[:n_sh] = sh_rng.multinomial(100, np.full(n_sh, 1.0 / n_sh)).astype(
            np.float64
        )
        o200 = sek.estimate_barcode_nuclear_offsets(
            cnt_sh,
            exp_sh,
            w_sh,
            grp_sh,
            seg_200,
            b_sh,
            200,
            depth_family="pln",
            sigma=0.05,
            alpha=0.05,
            nb_logpmf_fn=nb_logpmf,
            threads=1,
        )
        o20 = sek.estimate_barcode_nuclear_offsets(
            cnt_sh,
            exp_sh,
            w_sh,
            grp_sh,
            seg_20,
            b_sh,
            20,
            depth_family="pln",
            sigma=0.05,
            alpha=0.05,
            nb_logpmf_fn=nb_logpmf,
            threads=1,
        )
        off_200_draws.append(float(o200[0]))
        diffs.append(abs(float(o200[0]) - float(o20[0])))
    assert abs(float(np.median(off_200_draws))) < 0.15
    assert max(diffs) < 0.05

    # Shallow barcode with 1 strong local CNA gain (40 expected, 60 observed) + 199 weak neutral segs
    b_lc, r_lc = 5, 200
    g_per_lc = np.array([40] + [10] * (r_lc - 1), dtype=np.int64)
    n_lc = int(g_per_lc.sum())
    seg_1d_lc = np.repeat(np.arange(r_lc, dtype=np.int64), g_per_lc)
    grp_lc = np.repeat(np.arange(b_lc, dtype=np.int64), n_lc)
    seg_lc = np.tile(seg_1d_lc, b_lc)
    exp_lc = np.where(
        (grp_lc == 0) & (seg_lc > 0),
        0.05,
        np.where(grp_lc == 0, 1.0, 10.0),
    ).astype(np.float64)
    cnt_lc = exp_lc.copy()
    gain_idx_lc = np.flatnonzero((grp_lc == 0) & (seg_lc == 0))
    cnt_lc[gain_idx_lc] = np.where(np.arange(len(gain_idx_lc)) % 2 == 0, 2.0, 1.0)
    weak_idx_lc = np.flatnonzero((grp_lc == 0) & (seg_lc > 0))
    cnt_lc[weak_idx_lc] = np.where(np.arange(len(weak_idx_lc)) % 20 == 0, 1.0, 0.0)
    off_lc = sek.estimate_barcode_nuclear_offsets(
        cnt_lc,
        exp_lc,
        np.ones(b_lc * n_lc, dtype=np.float64),
        grp_lc,
        seg_lc,
        b_lc,
        r_lc,
        depth_family="pln",
        sigma=0.05,
        alpha=0.05,
        nb_logpmf_fn=nb_logpmf,
        threads=1,
    )
    assert abs(off_lc[0]) < 0.10

    # P3 regression: omitting nb_logpmf_fn with NB depth family fails fast with ValueError.
    with pytest.raises(ValueError, match="nb_logpmf_fn"):
        sek.estimate_barcode_nuclear_offsets(
            g_count,
            g_expected,
            g_weight,
            g_group,
            g_seg,
            b_count,
            r_count,
            depth_family="nb",
            sigma=sigma_val,
            alpha=alpha_val,
            nb_logpmf_fn=None,
            threads=1,
        )


def test_eval_spline_rna_on_nodes_keeps_cn0_ambient_floor_independent_of_mu_q():
    import math

    from barcodecnv.core.numerics.segment_evidence_kernels import (
        build_rna_spline,
        eval_spline_rna_on_nodes,
    )

    xi_grid = np.linspace(-3.5, 1.5, 41)
    # Linear-in-xi curve per (b=2, r=1) so mu_q changes values everywhere unless fixed.
    rna_seg_xi = np.broadcast_to(
        (xi_grid * 2.0)[None, None, :], (2, 1, len(xi_grid))
    ).copy()
    spline = build_rna_spline(xi_grid, rna_seg_xi)
    nodes = np.array([-0.45, 0.0, 0.45])
    log_folds = np.array([math.log(0.05), 0.0])
    delta_nodes = np.array([-0.1, 0.0, 0.1])
    delta_log_w = np.log(np.array([0.25, 0.5, 0.25]))
    out = eval_spline_rna_on_nodes(
        spline,
        nodes,
        log_folds,
        0.0,
        delta_nodes,
        delta_log_w,
        float(xi_grid[0]),
        float(xi_grid[-1]),
        2,
        1,
        zero_cn_mask=np.array([True, False]),
    )
    # CN=0 ambient floor (f_idx=0) is identical across mu_q nodes when masked
    np.testing.assert_allclose(out[0, :, :, 0], out[1, :, :, 0], atol=1e-12)
    np.testing.assert_allclose(out[1, :, :, 0], out[2, :, :, 0], atol=1e-12)
    # Expressed CN=1 / CN=2 state (f_idx=1) varies strongly across mu_q nodes
    assert np.all(out[0, :, :, 1] < out[1, :, :, 1] - 0.5)
    assert np.all(out[1, :, :, 1] < out[2, :, :, 1] - 0.5)

    # Without an explicit zero_cn_mask, even low fold states shift with mu_q
    out_unmasked = eval_spline_rna_on_nodes(
        spline,
        nodes,
        log_folds,
        0.0,
        delta_nodes,
        delta_log_w,
        float(xi_grid[0]),
        float(xi_grid[-1]),
        2,
        1,
    )
    assert np.all(out_unmasked[0, :, :, 0] < out_unmasked[1, :, :, 0] - 0.5)
    assert np.all(out_unmasked[1, :, :, 0] < out_unmasked[2, :, :, 0] - 0.5)


@pytest.mark.parametrize("states", [2, 3])
def test_flat_scaled_products_match_log_space_across_blocks(states):
    # The same quadrature in log space, spanning multiple 64-clone blocks.
    n = 513
    z = np.arange(n)
    prior = np.arange(states, 0, -1, dtype=float)
    prior /= prior.sum()
    ll = np.full((1, n, 1, states), -1000.0)
    ll[0, z, 0, z % states] = 0.0
    options = SubclonalMixtureOptions(
        prior=GroupingPriorOptions(
            two_state_weight=float(states == 2), three_state_weight=float(states == 3)
        )
    )
    if states == 2:
        p = quadrature_rules.P2
        fractions = np.column_stack((1 - p, p))
        weights = quadrature_rules.LW2
    else:
        fractions = quadrature_rules.P3
        weights = quadrature_rules.LW3
    expected = logsumexp(weights + np.log(fractions[:, z % states]).sum(axis=1))
    _, actual, _ = _fast_scores(ll, np.zeros(1), prior, z, options)
    assert actual[0] == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("exact", [False, True])
def test_segment_grid_keeps_haploid_indices_aligned_across_chunks(exact):
    from barcodecnv.core.numerics.segment_evidence_kernels import build_rna_spline
    from barcodecnv.core.numerics.segment_grid import Dosage, SegmentGrid

    # Linear RNA curves with a different intercept per barcode and segment.
    xi = np.arange(-2.0, 3.0)
    intercept = np.arange(10).reshape(2, 5, 1)
    rna = intercept + xi
    alleles = np.arange(20).reshape(2, 5, 2) / 10
    haploid = np.array([True, False, False, True, True])
    offsets = np.array([0.0]) if exact else np.array([-0.25, 0.25])
    grid = SegmentGrid(
        alleles=alleles,
        dosage=Dosage(np.array([-1.0, 0.0]), np.array([0, 1]), None),
        haploid=Dosage(np.array([0.0, 1.0]), np.array([0, 1]), None),
        haploid_mask=haploid,
        ploidy_ratio=1.0,
        xi=xi,
        exact=rna if exact else None,
        spline=None if exact else build_rna_spline(xi, rna),
        drift=np.zeros(1),
        drift_log_weights=np.zeros(1),
        offsets=offsets,
        ref_sd=0.0,
        ref_bound=None,
        ref_nodes=len(offsets),
    )
    expected = (
        intercept
        + alleles
        + np.array([-1.0, 0.0])
        + haploid[:, None]
        + offsets[:, None, None, None]
    )
    chunks = [grid.evaluate(offsets, i, min(i + 2, 5)) for i in range(0, 5, 2)]
    np.testing.assert_allclose(grid.evaluate(offsets), expected, atol=1e-12)
    np.testing.assert_array_equal(
        np.concatenate(chunks, axis=2), grid.evaluate(offsets)
    )
    if exact:
        for invalid in (np.array([0.1]), np.array([0.0, 0.1])):
            with pytest.raises(ValueError, match="single zero"):
                grid.evaluate(invalid)


@pytest.mark.parametrize("concentration,weight", [(0.2, 1.0), (1.7, 0.4), (0.5, 0.0)])
def test_incremental_tree_priors_match_full_partition(concentration, weight):
    from math import factorial, log

    from barcodecnv.core.numerics.tree_scoring import PartitionPrior

    prior = PartitionPrior(concentration, weight)

    def exact(*sizes):
        return len(sizes) * log(concentration) + weight * sum(
            log(factorial(size - 1)) for size in sizes
        )

    for parent in (2, 3, 8, 27):
        sizes = np.array([parent, 4, 1])
        base = exact(*sizes.tolist())
        # Membership labels may contain gaps after eliminating a singleton.
        labels = np.repeat([0, 3, 5], sizes)
        assert prior.for_membership(labels) == pytest.approx(base, abs=1e-12)
        assert prior.for_counts(sizes) == pytest.approx(base, abs=1e-12)
        assert base + prior.move_delta(parent, 4) == pytest.approx(
            exact(parent - 1, 5, 1), abs=1e-12
        )
        assert base + prior.move_delta(parent, 0) == pytest.approx(
            exact(parent - 1, 4, 1, 1), abs=1e-12
        )
        assert prior.apply_merge(base, 1, parent) == pytest.approx(
            exact(parent + 1, 4), abs=1e-12
        )
        assert prior.apply_merge(base, parent, 4) == pytest.approx(
            exact(parent + 4, 1), abs=1e-12
        )
        np.testing.assert_allclose(
            base + prior.split_deltas(parent),
            [exact(parent - n, 4, 1, n) for n in range(1, parent)],
            atol=1e-12,
            rtol=0,
        )
