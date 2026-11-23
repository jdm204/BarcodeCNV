"""Small exact checks for the regional model and chromosome-excluded clone borrowing."""

import itertools

import numpy as np
from regional_states import fit_region, log_partition_weights
from scipy.special import gammaln, logsumexp


def exact(x, with_peer):
    n, s = x.shape
    ns = n + int(with_peer)
    table = log_partition_weights(s, ns)
    vectors = []
    logs = []
    for z in itertools.product(range(s), repeat=n):
        ll = sum(x[i, state] for i, state in enumerate(z))
        if with_peer:
            terms = []
            for root in range(s):
                for inherits in itertools.product([False, True], repeat=2):
                    if any(h and root != z[i] for i, h in enumerate(inherits)):
                        continue
                    items = [
                        root,
                        *[z[i] for i, h in enumerate(inherits) if not h],
                        *z[2:],
                    ]
                    sizes = np.bincount(items, minlength=s)
                    terms.append(
                        table[len(items), np.count_nonzero(sizes)]
                        + gammaln(sizes + 1).sum()
                        + sum(np.log(0.9 if h else 0.1) for h in inherits)
                    )
            lp = logsumexp(terms)
        else:
            sizes = np.bincount(z, minlength=s)
            lp = table[n, np.count_nonzero(sizes)] + gammaln(sizes + 1).sum()
        vectors.append(z)
        logs.append(ll + lp)
    q = np.exp(logs - logsumexp(logs))
    z = np.array(vectors)
    return np.array([(q[:, None] * (z == j)).sum(0) for j in range(s)]).T, np.array(
        [q[[len(set(v)) == k for v in z]].sum() for k in range(s + 1)]
    )


def test_matches_enumeration_and_flat_barcodes_abstain():
    x = np.array([[-1.0, 0.0, -4.0], [0.0, -2.0, -0.5], [-3.0, -2.0, 0.0]])
    for peers in (False, True):
        exact_m, exact_k = exact(x, peers)
        p, m, _, _, _ = fit_region(x, groups=[1, 1, 0] if peers else None, draws=8000)
        np.testing.assert_allclose(m, exact_m, atol=0.025)
        np.testing.assert_allclose(p, exact_k, atol=0.025)
    p, m, _, e, _ = fit_region(np.vstack((x, [10, 10, 10])))
    assert not e[-1].any() and not m[-1].any()
    assert fit_region(np.zeros((3, 3)))[0][0] == 1


def test_three_states_and_singleton_escape():
    truth = np.array([0, 0, 1, 1, 2])
    x = np.full((len(truth), 4), -60.0)
    x[np.arange(len(truth)), truth] = 0.0
    for groups in (None, [1, 1, 1, 1, 1]):
        p, m, _, edge, _ = fit_region(x, groups, draws=200)
        assert p[3] == 1 and np.array_equal(m.argmax(1), truth)
        assert np.array_equal(edge, truth[:, None] != truth)


def test_gene_kernel_equals_joint_enumeration_over_ratios_and_phase():
    from ase_state_sensitivity import integrated

    from barcodecnv.region_states import _phase_scores

    rng = np.random.default_rng(344)
    prior = 0.13
    hosts = np.array([0, 0, -1, 1, 1])
    terms = np.log(rng.uniform(0.01, 1, (5, 3, 2)))
    alt = np.log(rng.uniform(0.01, 1, (5, 4, 2)))
    transition = rng.uniform(0.05, 0.95, (5, 2, 2))
    transition = np.log(transition / transition.sum(-1, keepdims=True))
    initial = np.log([0.6, 0.4])
    base, mixed = integrated(terms, alt, hosts, transition, initial, prior)
    start = logsumexp(initial[:, None] + transition[0], axis=0)
    exact = []
    for a, b in itertools.product(range(5), repeat=2):
        s = terms.copy()
        lp = 0.0
        for host, label in enumerate((a, b)):
            if label == 0:
                lp += np.log1p(-prior)
            else:
                sel = hosts == host
                s[sel] = alt[sel, label - 1, None, :]
                lp += np.log(prior / 4)
        exact.append(lp + _phase_scores(s, transition[1:], start))
    np.testing.assert_allclose(
        base, _phase_scores(terms, transition[1:], start), atol=1e-12
    )
    np.testing.assert_allclose(mixed, logsumexp(exact, axis=0), atol=1e-12)
