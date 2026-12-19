"""Independent brute force over orientations, unobserved ancestors, offsets and flags."""

from itertools import product

import numpy as np
import pytest
from scipy.special import logsumexp

from barcodecnv.core.numerics.shared_phase import PhaseEvidence, PhaseTree, evaluate


def example(loci, eps=0.1):
    rng = np.random.default_rng(331)
    # Two observed leaves and an unobserved root, deliberately not node 0.
    model = PhaseTree.build(
        np.array([0.6, 0.4]), [[0], [1, 2]], [(2, 0), (2, 1)], [0.14, 0.32], 2
    )
    z = np.array([0, 0, 1])
    brna = rng.normal(size=(2, 3, 2))
    lw = np.log([0.25, 0.75])
    bc, j = np.indices((3, loci)).reshape(2, -1)
    x = rng.normal(size=(len(bc), 2))
    em = np.stack((np.zeros_like(x), x, x[:, ::-1]), axis=1)
    P = np.repeat(np.log([[[0.8, 0.2], [0.2, 0.8]]]), loci, axis=0)
    if loci:
        P[0] = np.array([[0, -np.inf], [-np.inf, 0]])
    starts = np.arange(0, loci, 3)
    data = PhaseEvidence(
        P,
        starts,
        np.minimum(starts + 3, loci),
        rng.normal(size=len(starts)),
        eps,
        bc,
        j,
        em,
    )
    return model, data, z, brna, lw


def brute(model, data, z, brna, lw):
    n_offsets = len(lw)
    rna_o = np.zeros((n_offsets, 3))
    dual_o = np.zeros((n_offsets, 3))
    prior = np.exp(model.log_prior)
    scores = []
    for x in product(range(3), repeat=2):
        observed = model.mapping[list(x)]
        depth_o = np.exp(lw + brna[:, np.arange(len(z)), observed[z]].sum(1))
        allele = 0.0
        n = len(data.transitions)
        for path in product([0, 1], repeat=n):
            p = 0.5 if n else 1.0
            for i in range(1, n):
                p *= np.exp(data.transitions[i, path[i - 1], path[i]])
            for j, (a, b) in enumerate(zip(data.starts, data.ends)):
                signal = sum(
                    e[x[z[c]], path[i]]
                    for c, i, e in zip(data.barcode, data.locus, data.emissions)
                    if a <= i < b
                )
                p *= data.epsilon * np.exp(data.outliers[j]) + (
                    1 - data.epsilon
                ) * np.exp(signal)
            allele += p
        weights_o = np.zeros((n_offsets, 3))
        for collapse in (-1, 0, 1):
            val = 0.0
            for root in range(3):
                t = prior[root]
                for i, state in enumerate(x):
                    r = 0.0 if i == collapse else model.rates[i]
                    t *= r * prior[state] + (1 - r) * (root == state)
                val += t
            weights_o[:, collapse + 1] = val * depth_o
        rna_o += weights_o
        dual_o += weights_o * allele
        scores.append((observed, weights_o.sum(axis=0), allele))
    states, rna, af = map(np.array, zip(*scores))
    dual = rna * af[:, None]
    marginal = np.stack([np.bincount(col, dual[:, 0], minlength=2) for col in states.T])

    def contrast(w):
        mass = np.log(w.sum(0))
        return mass[0] - mass[1:]

    p_offset = dual_o[:, 0] / dual_o[:, 0].sum()
    rna_bf_o = np.log(rna_o[:, :1]) - np.log(rna_o[:, 1:])
    conditional = contrast(dual) - (p_offset @ rna_bf_o)

    return (
        marginal / dual[:, 0].sum(),
        contrast(dual),
        conditional,
        np.log(dual[:, 0].sum()),
    )


@pytest.mark.parametrize("loci,eps", [(0, 0.1), (3, 0.1), (4, 0.0), (5, 0.1), (5, 0.0)])
def test_shared_phase_matches_full_joint_enumeration(loci, eps):
    args = example(loci, eps)
    model, data, z, brna, lw = args
    actual = evaluate(*args, np.zeros((2, 2)))
    post, joint, conditional, mass = brute(*args)
    assert actual.exact == (loci <= 4)
    np.testing.assert_allclose(actual.probabilities, post, atol=1e-11)
    np.testing.assert_allclose(actual.joint, joint, atol=1e-11)
    np.testing.assert_allclose(actual.conditional_alleles, conditional, atol=1e-11)
    for b in range(len(z)):
        moved = z.copy()
        moved[b] = 1 - z[b]
        other = brute(model, data, moved, brna, lw)[-1]
        assert actual.placement[b, z[b]] == pytest.approx(0, abs=1e-11)
        assert actual.placement[b, moved[b]] == pytest.approx(other - mass, abs=1e-11)


def test_shared_phase_single_clone_and_deep_rna():
    model, data, z, brna, lw = example(3)
    single = PhaseTree.build(np.array([0.6, 0.4]), [[0], [1, 2]], [], [], 0)
    result = evaluate(single, data, z * 0, brna, lw, np.zeros((1, 2)))
    assert result.exact
    np.testing.assert_allclose(result.probabilities.sum(), 1.0)
    assert not result.joint.size
    brna[:, 0, 1] = -1600
    result = evaluate(model, data, z, brna, lw, np.zeros((2, 2)))
    assert np.isfinite(result.placement).all()


def test_sampled_tree_tracks_exact_sparse_evidence_with_unobserved_ancestor():
    """An extra silent marker leaves the model invariant but exercises sampling."""
    from dataclasses import replace

    _, data, _, _, lw = example(4)
    model = PhaseTree.build(
        np.array([0.65, 0.35]),
        [[0], [1, 2]],
        [(4, 0), (4, 1), (2, 4), (2, 3)],
        [0.05, 0.12, 0.09, 0.23],
        2,
    )
    z = np.array([0, 1, 2, 3, 2])
    brna = np.random.default_rng(22).normal(size=(2, 5, 2))
    af = np.zeros((4, 2))
    exact = evaluate(model, data, z, brna, lw, af)
    extended = replace(
        data,
        transitions=np.concatenate((data.transitions, data.transitions[-1:])),
        ends=np.array([3, 5]),
    )
    sampled = evaluate(model, extended, z, brna, lw, af)
    assert exact.exact and not sampled.exact
    for name in ("probabilities", "joint", "conditional_alleles", "placement"):
        np.testing.assert_allclose(
            getattr(sampled, name), getattr(exact, name), atol=0.01, rtol=0
        )


@pytest.mark.parametrize(
    "guides, draws", [(129, 256), (193, 256), (300, 512), (40, 257)]
)
def test_defensive_draws_cover_guides_even_when_floor_is_zero(guides, draws):
    from barcodecnv.core.numerics.shared_phase import _draw_counts

    score = np.full(guides, -1e6)
    score[0] = 0
    counts = _draw_counts(score, draws, np.random.default_rng(42))
    assert counts.sum() == draws
    counts[0] -= draws - draws // 2
    assert counts.min() >= 0
    assert counts.max() - counts.min() <= 1
    assert np.count_nonzero(counts) == min(guides, draws // 2)


def test_guides_keep_modal_unordered_state_with_split_prior_mass():
    from barcodecnv.core.numerics.shared_phase import _guides

    # Neither orientation separately outweighs state zero. The uniform
    # configuration also loses on RNA, so it needs explicit retention.
    model = PhaseTree.build(
        np.array([0.4, 0.6]), [[0], [1, 2]], [(0, i) for i in range(1, 6)], [0.2] * 5, 0
    )
    data = PhaseEvidence.empty(3, 0.1)
    inputs = (
        data.pooled(np.arange(6)),
        data.transitions,
        data.starts,
        data.ends,
        data.epsilon,
        data.outliers,
    )
    rna = np.zeros((6, 1, 3))
    rna[:, :, 1:] = -100
    states = np.array(list(product(range(3), repeat=6)))
    guides = _guides(states, model, rna, np.zeros(1), inputs, np.random.default_rng(7))
    assert np.any((guides.states == 1).all(axis=1))


@pytest.mark.parametrize("loci", [3, 6])
def test_post_placement_states_preserve_empty_tree_node(loci):
    model, data, z, brna, lw = example(loci)
    z[:] = 0  # The last observed leaf lost all its assignments.
    guide = np.zeros((2, 2))
    full = evaluate(model, data, z, brna, lw, guide)
    final = evaluate(model, data, z, brna, lw, guide, placements=False)
    assert final.placement.shape == (0, 2)
    np.testing.assert_allclose(final.probabilities, full.probabilities, atol=1e-11)
    np.testing.assert_allclose(
        final.probabilities, brute(model, data, z, brna, lw)[0], atol=1e-11
    )


def test_placement_keeps_offsets_rare_at_home_but_dominant_after_move():
    """An offset 120 nats down for the fit can explain the reassigned barcode."""
    model, data, z, _, _ = example(0)
    brna = np.zeros((3, 3, 2))
    brna[0, :2, 1] = -350.0
    brna[0, 2, 0] = -350.0
    lw = np.array([0.0, -120.0, -250.0])
    got = evaluate(model, data, z, brna, lw, np.zeros((2, 2)))
    mass = brute(model, data, z, brna, lw)[-1]
    moved = np.array([1, 0, 1])
    expected = brute(model, data, moved, brna, lw)[-1] - mass
    assert -120 < expected < -110
    assert got.placement[0, 1] == pytest.approx(expected, abs=1e-11)


@pytest.mark.parametrize("loci,eps", [(0, 0.0), (3, 0.0), (4, 0.13)])
def test_local_split_matches_exhaustive_paths_and_states(loci, eps):
    from dataclasses import replace

    from barcodecnv.core.numerics import phase_splits as split

    model, data, z, brna, lw = example(loci, eps)
    # Shift both hypotheses, including ASE, by a per-observation constant.
    # Triploid catalogues need not center emissions on balanced alleles.
    shift = np.linspace(-1, 1, len(data.locus))
    offsets = np.array(
        [
            shift[(data.locus >= lo) & (data.locus < hi)].sum()
            for lo, hi in zip(data.starts, data.ends)
        ]
    )
    shifted = replace(
        data,
        emissions=data.emissions + shift[:, None, None],
        outliers=data.outliers + offsets,
    )
    em, odds = split.balanced_background(shifted, 0)
    rna = np.stack([brna[:, z == g].sum(1) for g in range(2)])
    actual = split.local_reset(
        z[None, :],
        rna[None, :],
        lw,
        model.log_prior,
        model.mapping,
        split.oriented_pairs(model),
        data.transitions,
        data.starts,
        data.ends,
        odds,
        data.barcode,
        data.locus,
        em,
    )

    def mass(rate):
        return brute(replace(model, rates=np.full(2, rate)), data, z, brna, lw)[-1]

    np.testing.assert_allclose(actual, mass(1.0) - mass(0.0), atol=1e-12, rtol=0)


def test_one_reset_rate_is_shared_over_all_segments():
    from scipy.special import betaln

    from barcodecnv.core.numerics.phase_splits import integrated_reset
    from barcodecnv.grouping.subclonal_mixture import GroupingPriorOptions

    prior = GroupingPriorOptions(edge_prior_alpha=0.75, edge_prior_beta=7.0)
    a, b = prior.edge_prior_alpha, prior.edge_prior_beta
    x = np.array([-20.0, 1.0, -5.0, 850.0, 3.0])
    for v in (x, x[:-1]):
        exact = logsumexp(
            [
                np.dot(mask, v)
                + betaln(a + sum(mask), b + len(mask) - sum(mask))
                - betaln(a, b)
                for mask in product([0, 1], repeat=len(v))
            ]
        )
        assert integrated_reset(v, prior) == pytest.approx(exact, abs=1e-10)


def test_shared_split_recovers_compatible_carriers_and_prefers_existing_clone():
    from dataclasses import replace
    from types import SimpleNamespace

    from barcodecnv.grouping.phase_splits import refine_partition
    from barcodecnv.grouping.subclonal_mixture import SubclonalMixtureOptions

    # Four LOH and two balanced barcodes. Repeat independent blocks, each
    # with a shared unknown orientation. RNA is uninformative throughout.
    _, data, _, _, _ = example(1, eps=0.0)
    n = 6
    em = np.array([[0.0, 0.0], [4.0, -20.0], [-20.0, 4.0]])
    neutral = np.array([[0.0, 0.0], [-12.0, -12.0], [-12.0, -12.0]])

    record = replace(
        data,
        barcode=np.arange(n),
        locus=np.zeros(n, int),
        emissions=np.stack([neutral, neutral, em, em, em, em]),
    )
    options = SubclonalMixtureOptions(threads=2, shared_phase_splits=True)
    segments = 5
    af = np.zeros((n, segments, 2))
    channels = SimpleNamespace(
        phase_records=(record,) * segments,
        state_labels=("1+1", "2+0"),
        state_groups=[[0], [1, 2]],
        grid=SimpleNamespace(alleles=af),
    )
    e = SimpleNamespace(
        channels=channels,
        state_prior=np.array([0.85, 0.15]),
        ll_grid=np.zeros((1, n, segments, 2)),
        mu_log_w=np.zeros(1),
    )
    fit = dict(k=1, z=np.zeros(n, int), edges=[])
    result = refine_partition(e, fit, options)
    assert result["k"] == 2
    np.testing.assert_array_equal(result["z"], [1, 1, 0, 0, 0, 0])
    # An existing clone already explains the displaced LOH barcode.
    fit = dict(
        k=2,
        z=np.array([0, 0, 0, 1, 1, 1]),
        edges=[(0, 1)],
        bp=([0], [1], 0),
        eps=np.array([0.2]),
    )
    assert refine_partition(e, fit, options) is fit


def test_conditional_alleles_condition_on_joint_offset_posterior():
    """Allele-driven offset shifts must not credit RNA separation to alleles."""
    lw = np.log([0.5, 0.5])
    # 3-node star where clones 1 and 2 anchor the root in state 0.
    # Offset 0 (favored by RNA alone): all clones strongly prefer state 0 (RNA BF ~ 0).
    # Offset 1: clone 0 prefers state 1 by +24 nats over state 0.
    model = PhaseTree.build(
        np.array([0.5, 0.5]),
        [[0], [1, 2]],
        [(3, 0), (3, 1), (3, 2)],
        [1e-4, 1e-4, 1e-4],
        3,
    )
    z = np.array([0, 1, 2])
    brna = np.array(
        [
            [[0.0, -25.0], [0.0, -25.0], [0.0, -25.0]],
            [[-25.0, -1.0], [0.0, -25.0], [0.0, -25.0]],
        ]
    )
    # Alleles on clone 0 alone shift the offset posterior to offset 1 (favoring state 1
    # over state 0 by 35 nats), while clones 1 and 2 have no allele counts.
    em = np.array(
        [
            [[0.0, 0.0], [35.0, -35.0], [-35.0, 35.0]],
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        ]
    )
    data = PhaseEvidence(
        np.array([[[0.0, -np.inf], [-np.inf, 0.0]]]),
        np.array([0]),
        np.array([1]),
        np.array([0.0]),
        0.0,
        np.array([0, 1, 2]),
        np.array([0, 0, 0]),
        em,
    )
    got = evaluate(model, data, z, brna, lw, np.zeros((3, 2)))
    got_o1 = evaluate(model, data, z, brna[1:2], np.zeros(1), np.zeros((3, 2)))
    assert got.joint[0] > 9.0
    assert got.conditional_alleles[0] == pytest.approx(
        got_o1.conditional_alleles[0], abs=1e-5
    )
    assert abs(got.conditional_alleles[0]) < 1.0
