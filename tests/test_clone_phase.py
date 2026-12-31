"""Independent brute force over orientations, unobserved ancestors, offsets and flags."""

from itertools import product

import numpy as np
import pytest
from scipy.special import betaln, gammaln, logsumexp

from barcodecnv.api import InferenceOptions
from barcodecnv.core.numerics.phase_comparison import ContractionBatch
from barcodecnv.core.numerics.regulatory import (
    _mixture_log_mass,
    _symmetric_log_mass,
    mixture_rule,
    regulatory_record,
)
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
    prior = np.exp(model.log_prior)
    scores = []
    for x in product(range(3), repeat=2):
        observed = model.mapping[list(x)]
        depth = np.exp(logsumexp(lw + brna[:, np.arange(3), observed[z]].sum(1)))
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
        weights = []
        for collapse in (-1, 0, 1):
            val = 0.0
            for root in range(3):
                t = prior[root]
                for i, state in enumerate(x):
                    r = 0.0 if i == collapse else model.rates[i]
                    t *= r * prior[state] + (1 - r) * (root == state)
                val += t
            weights.append(val * depth)
        scores.append((observed, weights, allele))
    states, rna, af = map(np.array, zip(*scores))
    dual = rna * af[:, None]
    marginal = np.stack([np.bincount(col, dual[:, 0], minlength=2) for col in states.T])

    def contrast(w):
        mass = np.log(w.sum(0))
        return mass[0] - mass[1:]

    return (
        marginal / dual[:, 0].sum(),
        contrast(dual),
        contrast(dual) - contrast(rna),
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


@pytest.mark.parametrize("reverse", [False, True])
def test_placement_combines_scaled_and_log_contributions(reverse):
    """Changing the largest offset weight must rescale earlier contributions."""
    model, data, z, brna, _ = example(3)
    brna = brna[[0, 1, 0, 1, 0]].copy()
    brna[2, 0, 1] -= 1200
    brna[3, 1, 0] -= 590
    lw = np.array([-1000.0, -3.0, -1.0, 0.0, -2.0])
    if reverse:
        brna, lw = brna[::-1].copy(), lw[::-1].copy()
    actual = evaluate(model, data, z, brna, lw, np.zeros((2, 2)))
    mass = brute(model, data, z, brna, lw)[-1]
    for i, home in enumerate(z):
        moved = z.copy()
        moved[i] = 1 - home
        expected = brute(model, data, moved, brna, lw)[-1] - mass
        assert actual.placement[i, 1 - home] == pytest.approx(expected, abs=1e-11)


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
    from barcodecnv.core.numerics.shared_phase import _guides, _select_guides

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
    batch = _guides(states, model, rna, np.zeros(1), inputs)
    guides, _ = _select_guides(batch, model, np.random.default_rng(7))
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


def test_no_alleles_give_zero_conditional_evidence_even_if_offsets_move():
    _, data, _, _, lw = example(0)
    model = PhaseTree.build(np.array([0.6, 0.4]), [[0], [1, 2]], [(0, 1)], [0.1], 0)
    # The split and copied-state hypotheses favour different RNA offsets.
    rna = np.array([[[0.0, -20.0], [-20.0, 0.0]], [[-5.0, -20.0], [0.0, -20.0]]])
    result = evaluate(model, data, np.array([0, 1]), rna, lw, np.zeros((2, 2)))
    assert result.joint[0] > 1
    assert result.conditional_alleles[0] == pytest.approx(0, abs=1e-12)


def test_regulatory_settings():
    assert InferenceOptions().resolved_grouping_options().regulatory_probability is None
    for kwargs in (dict(shared_phase=False), dict(grouping_structure="flat")):
        InferenceOptions(**kwargs)
        with pytest.raises(ValueError, match="shared-phase tree"):
            InferenceOptions(**kwargs, regulatory_probability=0.05)
    assert (
        InferenceOptions(regulatory_probability=0.05)
        .resolved_grouping_options()
        .regulatory_probability
        == 0.05
    )
    for p in (-1, 1, np.nan):
        with pytest.raises(ValueError):
            InferenceOptions(regulatory_probability=p).resolved_grouping_options()


def _three_profile_oracle(data, paths):
    """Sum all assignments under Dirichlet(1,1,1) on the three-state fixture."""
    paths = np.asarray(paths)
    logp = data.transitions[
        np.arange(1, paths.shape[1]), paths[:, :-1], paths[:, 1:]
    ].sum(1) - np.log(2)
    terms = []
    for assignment in product(range(3), repeat=3):
        counts = np.bincount(assignment, minlength=3)
        weight = gammaln(3) + gammaln(counts + 1).sum() - gammaln(6)
        states = np.array(assignment)[data.barcode]
        ll = data.emissions[np.arange(len(states)), states, paths[:, data.locus]].sum(1)
        terms.append(weight + logp + ll)
    return logsumexp(terms)


@pytest.mark.parametrize("epsilon", [0.0, 0.05])
def test_regulatory_mass(epsilon):
    model, data, z, _, _ = example(3, epsilon)
    assert regulatory_record(data, model, None, 0, 0) is data
    new = regulatory_record(data, model, np.array([0, 1, 2]), 0.05, 123)
    terms = []
    for path in product(range(2), repeat=3):
        logp = -np.log(2) + sum(
            data.transitions[j, path[j - 1], path[j]] for j in range(1, 3)
        )
        for a, b in product(range(3), repeat=2):
            for assignment in product(range(2), repeat=3):
                mass = betaln(sum(assignment) + 1, 4 - sum(assignment))
                ll = sum(
                    e[(a, b)[assignment[c]], path[j]]
                    for e, c, j in zip(data.emissions, data.barcode, data.locus)
                )
                terms.append(logp + ll + mass + model.log_prior[a] + model.log_prior[b])
    assert new.epsilon == pytest.approx(epsilon + (1 - epsilon) * 0.05)
    symmetric = _three_profile_oracle(data, list(product(range(2), repeat=3)))
    expected = (
        epsilon * np.exp(data.outliers[0])
        + (1 - epsilon) * 0.05 * (np.exp(logsumexp(terms)) + np.exp(symmetric)) / 2
    )
    assert new.epsilon * np.exp(new.outliers[0]) == pytest.approx(expected, abs=1e-11)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_regulatory_sampler_recovers_opposing_imbalances(seed):
    """Equal and opposite barcode signals cancel in every pooled guide.

    The alternating phase has negligible prior probability. Enumerate all
    paths and local state assignments independently of the sampler.
    """
    n = 9
    model, data, *_ = example(n)
    # One unit, two opposing barcodes and one balanced barcode.
    from dataclasses import replace

    sign = (-1.0) ** data.locus * np.array([1, -1, 0])[data.barcode]
    signal = 12.0 * sign
    emission = np.stack([signal, -signal], axis=1) - 3.0
    em = np.stack([np.zeros_like(emission), emission, emission[:, ::-1]], axis=1)
    data = replace(
        data,
        starts=np.array([0]),
        ends=np.array([n]),
        epsilon=0.0,
        outliers=np.zeros(1),
        emissions=em,
    )
    paths = np.array(list(product(range(2), repeat=n)))
    logp = data.transitions[np.arange(1, n), paths[:, :-1], paths[:, 1:]].sum(1)
    logp -= np.log(2)
    terms = []
    for a, b in product(range(3), repeat=2):
        for assignment in product(range(2), repeat=3):
            states = np.array([a, b])[np.array(assignment)[data.barcode]]
            ll = em[np.arange(len(states)), states, paths[:, data.locus]].sum(1)
            mass = betaln(sum(assignment) + 1, 4 - sum(assignment))
            terms.append(logp + ll + mass + model.log_prior[a] + model.log_prior[b])
    actual = regulatory_record(data, model, np.array([0, 1, 2]), 0.05, seed)
    symmetric = _three_profile_oracle(data, paths)
    expected = np.logaddexp(logsumexp(terms), symmetric) - np.log(2)
    assert actual.outliers[0] == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("loci", [3, 5])
def test_paired_merge_integral(loci):
    model, data, z, brna, lw = example(loci)
    data = regulatory_record(data, model, np.array([0, 1, 2]), 0.05, 123)
    one = PhaseTree.build(np.array([0.6, 0.4]), [[0], [1, 2]], [], [], 0)

    def segment(m, x):
        rna = np.stack([brna[:, x == c].sum(1) for c in range(x.max() + 1)])[
            :, :, m.mapping
        ]
        inputs = (
            data.pooled(x, len(rna)),
            data.transitions,
            data.starts,
            data.ends,
            data.epsilon,
            data.outliers,
        )
        return rna, inputs

    # F81 with both edges forced to copy represents one common state.
    from dataclasses import replace

    merged = brute(replace(model, rates=np.zeros(2)), data, z, brna, lw)[-1]
    expected = brute(model, data, z, brna, lw)[-1] - merged
    rna, inputs = segment(model, z)
    batch = ContractionBatch.build([model, one], [(0, 1)], 2)
    af = np.zeros((2, 2))
    score = batch.correction(data, rna, lw, af, inputs, 42)
    score += batch.integrate(rna, lw, np.zeros((1, 2, 3)), np.zeros(1))
    actual = score[0] - score[1]
    assert actual == pytest.approx(expected, abs=1e-10)


def test_phase_offset_tracks_shifted_peak():
    from barcodecnv.core.numerics.phase_comparison import PhaseOffsets
    from barcodecnv.core.numerics.tree_offsets import adaptive_rule

    knots = np.linspace(-2, 2, 401)
    sigma = 0.012
    mu = -0.13
    sd = 0.2
    ordinary = -0.5 * ((knots + 0.52) / sigma) ** 2
    curve = -0.5 * ((knots - mu) / sigma) ** 2
    offsets = PhaseOffsets(knots, sd, curve[:, None, None], ordinary)
    grid, lw = offsets.refine(
        np.array([0]), np.array([[0]]), np.zeros((1, 1)), np.zeros(1), 51
    )
    exact = np.log(sigma / np.hypot(sd, sigma)) - 0.5 * mu**2 / (sd**2 + sigma**2)
    assert logsumexp(grid[0, :, 0] + lw) == pytest.approx(exact, abs=0.005)
    # The additive-only pilot concentrates its fine nodes on the other peak.
    old = adaptive_rule(knots, ordinary[:, None], 51, sd)
    assert (
        abs(logsumexp(old.log_weights - 0.5 * ((old.nodes - mu) / sigma) ** 2) - exact)
        > 0.05
    )


@pytest.mark.parametrize("tail", [0, 80])
def test_batched_integrals_match_enumeration_with_distinct_rates(tail):
    # Include incompatible, very sharp emissions to force the log-space fallback.
    models = [
        PhaseTree.build(np.array([0.3, 0.7]), [[0], [1]], edges, rates, 0)
        for edges, rates in [
            ([(1, 2), (0, 1)], [0.4, 0.08]),
            ([(0, 1)], [0.11]),
            ([(0, 1)], [0.58]),
        ]
    ]
    batch = ContractionBatch.build(models, [(0, 1), (1, 2)], 3)
    rng = np.random.default_rng(331)
    x = rng.normal(size=(3, 5, 2))
    lw = rng.normal(size=5)
    v = rng.normal(size=(3, 3, 2))
    wt = rng.normal(size=3)
    # Late paths can be negligible on just one topology. The others
    # still need them when the dominant path conflicts across a merge.
    wt[1:] -= tail
    if tail:
        v[0, 0, 0] -= 500
        v[0, 1, 1] -= 500
    for shift in (0, 1000):
        v[:, 0, 0] -= shift
        v[:, 1, 1] -= shift
        actual = batch.integrate(x, lw, v, wt)
        for j, model in enumerate(models):
            terms = []
            for states in product(range(2), repeat=len(model.edges) + 1):
                lp = model.log_prior[states[0]]
                for (u, w), rate in zip(model.edges, model.rates):
                    lp += np.log(
                        (1 - rate) * (states[u] == states[w])
                        + rate * np.exp(model.log_prior[states[w]])
                    )
                cols = np.array(states)[batch.joins[j]]
                terms.append(
                    lp
                    + logsumexp(lw + x[np.arange(3), :, cols].sum(0))
                    + logsumexp(wt + v[:, np.arange(3), cols].sum(1))
                )
            assert actual[j] == pytest.approx(logsumexp(terms), abs=1e-10)


def test_local_contractions_preserve_incident_branches_and_ignore_root():
    from barcodecnv.grouping.clone_tree import TreeCandidate
    from barcodecnv.grouping.regulatory import _contractions

    edges = [(0, 1), (1, 2), (1, 5), (5, 3), (5, 4)]
    for tree in (
        edges,
        [(v, u) for u, v in edges[::-1] if v in (1, 5, 4)] + [(1, 2), (5, 3)],
    ):
        moves = dict(_contractions(TreeCandidate(np.arange(5), tree, 6)))
        assert set(moves) == {(0, 1), (1, 2), (3, 4)}
        contracted = moves[0, 1]
        assert contracted.z.tolist() == [0, 0, 1, 2, 3]
        assert set(contracted.edges) == {(0, 1), (0, 4), (4, 2), (4, 3)}
        assert set(moves[3, 4].edges) == {(0, 1), (1, 2), (1, 3)}


def test_paired_guides_keep_early_mass_and_final_defensive_states(monkeypatch):
    from barcodecnv.core.numerics import shared_phase as phase

    k = 8
    model = PhaseTree.build(
        np.array([0.6, 0.4]),
        [[0], [1, 2]],
        [(0, i) for i in range(1, k)],
        [0.2] * (k - 1),
        0,
    )
    data = PhaseEvidence.empty(3, 0.1)
    inputs = (
        data.pooled(np.arange(k)),
        data.transitions,
        data.starts,
        data.ends,
        data.epsilon,
        data.outliers,
    )
    rng = np.random.default_rng(314)
    rna = rng.normal(size=(k, 5, 3))
    lw = np.full(5, -np.log(5))
    af = rng.normal(size=(k, 2))
    batches = []
    select = phase._select_guides

    def record(batch, model, rng):
        batches.append(batch)
        return select(batch, model, rng)

    plain = phase._initialize(model, rna, lw, af, inputs, np.random.default_rng(7))
    monkeypatch.setattr(phase, "_select_guides", record)
    actual = phase._initialize(
        model, rna, lw, af, inputs, np.random.default_rng(7), retain=64
    )
    # Recompute from scratch on the union, including configurations dropped
    # before the last round. Exact replacement must count each orbit once.
    full = phase._guides(np.vstack([b.states for b in batches]), model, rna, lw, inputs)
    top = full.states[np.argsort(-full.scores)[:64]]
    expected = phase._guides(np.vstack([plain.states, top]), model, rna, lw, inputs)
    assert set(map(tuple, top)) - set(map(tuple, batches[-1].states))
    assert set(map(tuple, plain.states)) - set(map(tuple, top))
    np.testing.assert_array_equal(actual.states, expected.states)
    np.testing.assert_allclose(actual.normalizers, expected.normalizers)
    np.testing.assert_allclose(actual.rna, expected.rna)
    np.testing.assert_allclose(actual.copy, expected.copy)


def test_paired_correction_exact_when_pilots_cover_catalogue(monkeypatch):
    from dataclasses import replace

    from barcodecnv.core.numerics import shared_phase as phase

    _, data, _, _, lw = example(5)
    k = 5
    data = replace(data, barcode=np.arange(len(data.barcode)) % k)
    rng = np.random.default_rng(21)

    def star(n):
        return PhaseTree.build(
            np.array([0.6, 0.4]),
            [[0], [1, 2]],
            [(0, i) for i in range(1, n)],
            [0.35] * (n - 1),
            0,
        )

    model = star(k)
    batch = ContractionBatch.build([model, star(k - 1)], [(0, 1)], k)
    rna = rng.normal(size=(k, len(lw), 2))[:, :, model.mapping]
    af = np.zeros((k, 2))
    em = data.pooled(np.arange(k))
    inputs = (em, data.transitions, data.starts, data.ends, data.epsilon, data.outliers)
    paths, weights = phase._exact_paths(data)
    loci = np.arange(len(data.transitions))
    alleles = np.stack([phase.hmm.alleles(paths, loci, x) for x in em], axis=1)
    expected = batch.integrate(rna, lw, alleles, weights) - batch.integrate(
        rna, lw, af[:, model.mapping][None], np.zeros(1)
    )

    # All 122 orbits appear in the first pilot only. The last proposal
    # contains many duplicates and cannot carry all of them by itself.
    pilots = iter([np.array(list(product(range(3), repeat=k))), np.zeros((10, k), int)])
    monkeypatch.setattr(phase, "_pilot", lambda *args: next(pilots))
    actual = batch.correction(data, rna, lw, af, inputs, 7, draws=256)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("n", [1, 34, 169, 516, 1024])
def test_regulatory_quadrature_moments(n):
    # The integrands expand into nonnegative sums of these beta monomials.
    # Check all exponents, including concentration at the simplex boundary.
    x, w = mixture_rule(n)
    k = np.arange(n + 2)[:, None]
    got = logsumexp(np.log(w) + k * np.log(x) + (n + 1 - k) * np.log1p(-x), axis=1)
    expected = betaln(k[:, 0] + 1, n + 2 - k[:, 0])
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-7)


def test_symmetric_regulatory_mass_large_opposing_groups():
    # At effectively deterministic assignments only one monomial contributes.
    # The balanced column is deliberately in the middle of the catalogue.
    counts = np.array([180, 114, 222])
    y = np.full((counts.sum(), 3), -1000.0)
    y[np.arange(len(y)), np.repeat(np.arange(3), counts)] = 0.0
    lp = np.log([0.1, 0.8, 0.1])
    actual = _symmetric_log_mass(y, lp, np.array([2, 1, 0]), *mixture_rule(len(y)))
    expected = gammaln(3) + gammaln(counts + 1).sum() - gammaln(len(y) + 3)
    assert actual == pytest.approx(expected, abs=1e-7)


def test_regulatory_catalogue_weights_and_order():
    # With one barcode the three profiles each receive one third of the mass,
    # with skew magnitudes weighted by their conditional catalogue prior.
    probs = np.array([0.05, 0.25, 0.3, 0.25, 0.05, 0.1])
    y = np.array([[7.0, 3.0, 1.0, 9.0, 11.0, 1.0]])
    flip = np.array([4, 3, 2, 1, 0, 5])
    symmetric = (1 + (7 + 11) / 6 + 5 * (3 + 9) / 6) / 3
    expected = (symmetric + y[0] @ probs) / 2
    mass = _mixture_log_mass(np.log(y), np.log(probs), flip, *mixture_rule(1))
    assert np.exp(mass) == pytest.approx(expected)


@pytest.mark.parametrize("flip", [[0], [1, 0]])
def test_regulatory_incomplete_catalogue_uses_pair(flip):
    # No skew, or no balance, so the symmetric component is unavailable.
    y = np.log(np.arange(1, len(flip) + 1, dtype=float))[None, :]
    lp = np.full(len(flip), -np.log(len(flip)))
    mass = _mixture_log_mass(y, lp, np.array(flip), *mixture_rule(1))
    assert np.exp(mass) == pytest.approx(np.exp(y).mean())


def test_guide_envelope_matches_log_replay_across_batches():
    from barcodecnv.core.numerics.phase_comparison import _guide_envelope

    rng = np.random.default_rng(345)
    priors = rng.normal(size=(263, 9))
    priors[:128] = -np.inf  # whole batch of incompatible trees
    priors[128:, :3] = -np.inf
    curves = rng.normal(size=(9, 31))
    curves[0, 1] = 2000  # only an incompatible guide has mass after scaling
    curves[:, 2] = -np.inf
    initial = np.full(31, -12.0)
    initial[0] = 0.0
    expected = initial.copy()
    for row in priors[128:]:
        p = logsumexp(curves + row[:, None], axis=0)
        np.maximum(expected, p - p.max(), out=expected)
    actual = _guide_envelope(initial, priors, curves)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def test_guide_scores_equal_full_messages_with_latent_ancestor():
    from barcodecnv.core.numerics.phase_tree import constrained

    states = np.array(list(product(range(3), repeat=3)))
    args = (
        states,
        np.log([0.6, 0.1, 0.3]),
        np.array([[3, 1], [3, 2], [0, 3]]),
        np.array([0.2, 0.02, 0.04]),
        0,
    )
    expected, _ = constrained(*args)
    scores, _ = constrained(*args, copy_masses=False)
    np.testing.assert_array_equal(scores, expected)
