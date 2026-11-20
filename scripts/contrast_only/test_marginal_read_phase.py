from collections import Counter, defaultdict
from itertools import product

import numpy as np
from marginal_read_phase import allele_operators, phase_scores, transfer, transition


def test_three_site_read_likelihood_matches_direct_homolog_and_phase_sum():
    cm = np.array([0.0, 0.09, 0.3])
    pats = {(0, ((0, 1), (2, 0))): 2, (1, ((1, 0),)): 1}
    frac = np.array([[0.5, 0.5, 0.5], [2 / 3, 0.5, 0.5]])
    actual = np.exp(transfer(0, 3, cm, pats, frac, True))
    expected = np.zeros_like(actual)
    for path in product([0, 1], repeat=3):
        prior = np.prod(
            [
                np.exp(transition(d)[a, b])
                for d, a, b in zip(np.diff(cm), path, path[1:])
            ]
        )
        for h, f in enumerate(frac):
            prob = prior
            for (g, pattern), count in pats.items():
                q = 0.0
                for flipped, p in enumerate([f[g], 1 - f[g]]):
                    q += p * np.prod(
                        [0.99 if (path[i] ^ flipped) == a else 0.01 for i, a in pattern]
                    )
                prob *= q**count
            expected[h, path[0], path[-1]] += prob
    np.testing.assert_allclose(actual, expected, atol=1e-13)


def test_omitting_run_keeps_prior_transition_across_gap():
    cm = np.array([0.05, 0.15, 0.35])
    runs = np.arange(3)
    pats = defaultdict(Counter, {r: Counter({(0, ((r, 1),)): 9}) for r in runs})
    result = phase_scores(
        allele_operators(cm, runs, pats, True, 0.05), cm, runs, runs, runs
    )
    del pats[1]
    recomputed = phase_scores(
        allele_operators(cm, runs, pats, True, 0.05), cm, runs, runs, runs
    )
    np.testing.assert_allclose(result[2], recomputed[0], atol=1e-12)
