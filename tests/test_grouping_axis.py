import itertools

import numpy as np
from scipy.special import logsumexp

from barcodecnv.grouping_axis import AxisScore, interval_mask


def setup():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(2, 3, 2, 2))
    positions = np.array([0.0, 2.0, 5.0])
    phase = np.log(np.array([[[0.9, 0.1], [0.2, 0.8]], [[0.7, 0.3], [0.1, 0.9]]]))
    pi = np.empty((3, 2))
    pi[0] = np.log([0.6, 0.4])
    for j in range(2):
        pi[j + 1] = logsumexp(pi[j, :, None] + phase[j], axis=0)
    return x, positions, phase, pi, np.array([0.8, 0.2])


def test_full_path_enumeration():
    x, pos, phase, pi, prior = setup()
    score = AxisScore(x, ["1"] * 3, pos, phase, pi, prior, 4).score_members([0, 1])
    terms = []
    for path in itertools.product(range(4), repeat=3):
        states = [divmod(v, 2) for v in path]
        s, h = states[0]
        value = np.log(prior[s]) + pi[0, h] + x[:, 0, s, h].sum()
        for j in [1, 2]:
            old, oldh = states[j - 1]
            s, h = states[j]
            stay = np.exp(-(pos[j] - pos[j - 1]) / 4)
            value += (
                np.log(stay * (old == s) + (1 - stay) * prior[s])
                + phase[j - 1, oldh, h]
                + x[:, j, s, h].sum()
            )
        terms.append(value)
    # AxisScore removes per-barcode constants.
    assert np.isclose(score, logsumexp(terms) - x.max(axis=(2, 3)).sum())


def test_arbitrary_segmentation_overlap_and_order_same_union():
    x, pos, phase, pi, prior = setup()
    scores = []
    for intervals in [[(0, 3)], [(0, 1), (1, 2), (2, 3)], [(1, 3), (0, 2), (0, 3)]]:
        scores.append(
            AxisScore(
                x, ["1"] * 3, pos, phase, pi, prior, 4, interval_mask(3, intervals)
            ).score_members([0, 1])
        )
    assert np.allclose(scores, scores[0])


def test_neutral_marker_insertion():
    x, pos, phase, pi, prior = setup()
    original = AxisScore(x, ["1"] * 3, pos, phase, pi, prior, 4).score_members([0, 1])
    # Insert a neutral site at position 1; identity phase step then original kernel.
    xx = np.concatenate([x[:, :1], np.zeros((2, 1, 2, 2)), x[:, 1:]], axis=1)
    identity = np.array([[0.0, -np.inf], [-np.inf, 0.0]])
    pp = np.concatenate([identity[None], phase])
    initial = np.vstack([pi[0], pi])
    assert np.isclose(
        AxisScore(xx, ["1"] * 4, [0, 1, 2, 5], pp, initial, prior, 4).score_members(
            [0, 1]
        ),
        original,
    )


def test_masked_sites_keep_phase_propagation():
    x, pos, phase, pi, prior = setup()
    mask = np.array([True, False, True])
    zero = x.copy()
    zero[:, 1] = 0
    assert np.isclose(
        AxisScore(x, ["1"] * 3, pos, phase, pi, prior, 4, mask).score_members([0]),
        AxisScore(zero, ["1"] * 3, pos, phase, pi, prior, 4).score_members([0]),
    )


def test_chromosome_restart():
    x, pos, phase, pi, prior = setup()
    phase[1] = np.log(0.5)
    pi[2] = np.log(0.5)
    full = AxisScore(x, ["1", "1", "2"], [0, 2, 0], phase, pi, prior, 4).score_members(
        [0, 1]
    )
    left = AxisScore(
        x[:, :2], ["1"] * 2, [0, 2], phase[:1], pi[:2], prior, 4
    ).score_members([0, 1])
    right = AxisScore(
        x[:, 2:], ["2"], [0], np.empty((0, 2, 2)), pi[2:], prior, 4
    ).score_members([0, 1])
    assert np.isclose(full, left + right)


def test_short_supported_event_survives_long_continuity():
    x = np.zeros((1, 3, 2, 2))
    x[0, 0, 1] = -100
    x[0, 1, 0] = -100
    x[0, 2, 1] = -100
    phase = np.tile(np.log([[0.99, 0.01], [0.01, 0.99]]), (2, 1, 1))
    pi = np.full((3, 2), -np.log(2))
    prior = np.array([0.9, 0.1])
    score = AxisScore(x, ["1"] * 3, [0, 1, 2], phase, pi, prior, 1e6).score_members([0])
    assert (
        score > -50
    )  # A brief state change beats every constant-state explanation (<-100).
