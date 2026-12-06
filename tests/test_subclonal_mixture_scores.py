"""Small-cohort reference for scoring a fixed subclonal-mixture partition."""

from itertools import combinations

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.special import logsumexp

from barcodecnv.grouping import flat_mixture, segment_evidence
from barcodecnv.grouping import subclonal_mixture as subclonal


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
    pooled = np.stack(
        [ll[:, groups == g].sum(axis=1) for g in np.unique(groups)], axis=2
    )
    shared = logsumexp(pooled.sum(axis=2), b=prior, axis=-1)
    divergence = options.root_divergence
    independent = logsumexp(pooled, b=prior, axis=-1, keepdims=True)
    root = np.logaddexp(
        np.log1p(-divergence) + pooled, np.log(divergence) + independent
    )
    root = logsumexp(root.sum(axis=2), b=prior, axis=-1)

    w2, w3 = options.two_state_weight, options.three_state_weight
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
    rho = options.subclonal_probability
    mixture = np.logaddexp(np.log1p(-rho) + clonal, np.log(rho) + subclonal)
    return clonal, subclonal, mixture


def _fast_scores(ll, reference_log_weights, prior, groups, options):
    w2, w3 = options.two_state_weight, options.three_state_weight
    return flat_mixture._segment_scores(
        ll,
        reference_log_weights,
        np.log(prior),
        prior,
        groups,
        len(np.unique(groups)),
        options.subclonal_probability,
        w2,
        w3,
        1 - w2 - w3,
        options.root_divergence,
        segment_evidence._P2,
        segment_evidence._LW2,
        segment_evidence._P3,
        segment_evidence._LW3,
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
    options = subclonal.SubclonalMixtureOptions(
        two_state_weight=w2, three_state_weight=w3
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
    options = subclonal.SubclonalMixtureOptions()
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


def test_compiled_polish_matches_exact_segment_scores():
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
    opts = subclonal.SubclonalMixtureOptions(restarts=2, threads=2)

    z0 = rng.integers(0, 5, size=b_cnt, dtype=np.int64)
    z0 = flat_mixture._canonical(z0)
    _, _, lmix0 = _fast_scores(ll, mu_log_w, prior, z0, opts)
    sc0 = float(lmix0.sum()) + flat_mixture._partition_prior(
        z0, opts.concentration, opts.size_prior_weight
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
    w2, w3 = opts.two_state_weight, opts.three_state_weight
    w_root = max(0.0, 1.0 - w2 - w3)
    zp, sp = flat_mixture._polish_partition_numba(
        ll_brqs,
        z0,
        perms,
        math.log(opts.concentration),
        opts.size_prior_weight,
        mu_log_w,
        log_prior,
        prior,
        math.log1p(-opts.subclonal_probability),
        math.log(opts.subclonal_probability),
        w2,
        w3,
        w_root,
        math.log(w2),
        math.log(w3),
        math.log(w_root),
        opts.root_divergence,
        math.log(z2),
        math.log(z3),
        segment_evidence._P2,
        1.0 - segment_evidence._P2,
        np.log(segment_evidence._P2),
        np.log1p(-segment_evidence._P2),
        segment_evidence._LW2,
        segment_evidence._P3,
        np.log(segment_evidence._P3),
        segment_evidence._LW3,
        sc0,
    )
    zc = flat_mixture._canonical(zp)
    _, _, lmix_ref = _fast_scores(ll, mu_log_w, prior, zc, opts)
    sc_ref = float(lmix_ref.sum()) + flat_mixture._partition_prior(
        zc, opts.concentration, opts.size_prior_weight
    )
    assert float(sp) == pytest.approx(sc_ref, abs=1e-9)
    assert float(sp) >= sc0 - 1e-9


def test_polish_three_state_cache_invalidates_when_shortlist_reorders():
    """Reordering the same shortlisted states must invalidate cached 3-state terms."""
    import math

    prior = np.array([0.30, 0.25, 0.20, 0.15, 0.10])
    log_prior = np.log(prior)
    mu_log_w = np.array([0.0])
    # Pure 3-state branch with K=8 clones (> degree 5 so Duffy quadrature is order-sensitive).
    opts = subclonal.SubclonalMixtureOptions(
        two_state_weight=0.0, three_state_weight=1.0, restarts=0, threads=1
    )
    rng = np.random.default_rng(147)
    ll = rng.normal(-2.0, 2.5, size=(1, 16, 4, 5))
    z0 = flat_mixture._canonical(
        np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7], dtype=np.int64)
    )
    for c in range(8):
        ll[0, z0 == c, :, c % 5] += 5.0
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
            flat_mixture._argsort_desc_stable(scores, out)
            orders.append(tuple(int(v) for v in out))
        return orders

    def eval_exact(z_cur):
        zc = flat_mixture._canonical(z_cur)
        _, _, lmix = _fast_scores(ll, mu_log_w, prior, zc, opts)
        return float(lmix.sum()) + flat_mixture._partition_prior(
            zc, opts.concentration, opts.size_prior_weight
        )

    # Run reference exact single sweep via full _segment_scores rescoring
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
    zp, sp = flat_mixture._polish_partition_numba(
        ll_brqs,
        z0,
        perm[None, :],
        math.log(opts.concentration),
        opts.size_prior_weight,
        mu_log_w,
        log_prior,
        prior,
        math.log1p(-opts.subclonal_probability),
        math.log(opts.subclonal_probability),
        0.0,
        1.0,
        0.0,
        -np.inf,
        0.0,
        -np.inf,
        opts.root_divergence,
        math.log(z2),
        math.log(z3),
        segment_evidence._P2,
        1.0 - segment_evidence._P2,
        np.log(segment_evidence._P2),
        np.log1p(-segment_evidence._P2),
        segment_evidence._LW2,
        segment_evidence._P3,
        np.log(segment_evidence._P3),
        segment_evidence._LW3,
        sc0,
    )
    zc = flat_mixture._canonical(zp)
    np.testing.assert_array_equal(zc, z_ref)
    assert float(sp) == pytest.approx(sc_ref, abs=1e-11)
    assert float(sp) == pytest.approx(eval_exact(zc), abs=1e-11)
