from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from scipy.special import logsumexp

from barcodecnv import api
from barcodecnv.boundary_evidence import BoundaryChain
from barcodecnv.cohort_reference import SharedReferencePosterior
from barcodecnv.data import Grid
from barcodecnv.hmm import HMMEngine


def test_native_agreement_sums_joint_paths_before_mixing_shared_components():
    model = api.TotalCNModel3States()
    grid = Grid(("chr1",) * 3, [1, 20, 32], [5, 22, 32])
    transitions = np.array([[[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.2, 0.7]]])
    prior = np.array([0.2, 0.5, 0.3])
    engine = HMMEngine(np.log(transitions), np.log(prior))
    rng = np.random.default_rng(414)
    emissions = rng.normal(size=(2, 2, 2, 3)) * 3

    def make(values):
        return tuple(
            tuple(BoundaryChain(engine, e, np.arange(3), 3) for e in sector)
            for sector in values
        )

    weights = np.array([0.35, 0.65])
    fitted = SharedReferencePosterior(
        (0, 1, 3), weights, make(emissions), (), 0, barcode_to_clone=(0, 1, 1)
    )
    field = [
        "p_common_baseline_or_unchanged",
        "p_common_alteration_or_change",
        "p_different",
    ]
    table = fitted.cohort_evidence(model, grid, np.arange(3))
    assert list(zip(table.kind, table.start, table.end)) == [
        ("segment", 0, 5),
        ("segment", 19, 32),
        ("cut", 5, 19),
    ]
    assert (table.assessed_chains == 2).all() and (table.assessed_barcodes == 3).all()

    def enumerate_cases(values):
        paths = list(product(range(3), repeat=4))
        answer = np.zeros((3, 3))
        for w, sector in zip(weights, values):
            logs = []
            for a, b, c, d in paths:
                logs.append(
                    np.log(
                        prior[a]
                        * prior[c]
                        * transitions[0, a, b]
                        * transitions[0, c, d]
                    )
                    + sector[0, 0, a]
                    + sector[0, 1, b]
                    + sector[1, 0, c]
                    + sector[1, 1, d]
                )
            for (a, b, c, d), mass in zip(paths, w * np.exp(logs - logsumexp(logs))):
                for i, (v1, v2, neutral) in enumerate(
                    ((a, c, 1), (b, d, 1), (b - a, d - c, 0))
                ):
                    case = 2 if v1 != v2 else int(v1 != neutral)
                    answer[i, case] += mass
        return answer

    expect = enumerate_cases(emissions)
    np.testing.assert_allclose(table[field], expect, atol=1e-12)
    base = enumerate_cases(np.zeros_like(emissions))
    np.testing.assert_allclose(
        table.conditional_log_odds_update_different_vs_agreement,
        np.log(expect[:, 2] / expect[:, :2].sum(1))
        - np.log(base[:, 2] / base[:, :2].sum(1)),
    )
    one = fitted.cohort_evidence(
        model, grid, np.arange(3), barcode_mask=[False, True, True]
    )
    assert (one.p_different == 0).all()
    assert one.conditional_log_odds_update_different_vs_agreement.isna().all()
    none = fitted.cohort_evidence(model, grid, np.arange(3), barcode_mask=[False] * 3)
    assert none[field].isna().all().all()
    with pytest.raises(ValueError, match="mask"):
        fitted.cohort_evidence(model, grid, np.arange(3), barcode_mask=[True, False])
    flat = replace(fitted, cn_chains=make(np.zeros_like(emissions))).cohort_evidence(
        model, grid, np.arange(3)
    )
    np.testing.assert_allclose(flat.filter(like="odds_update"), 0, atol=1e-12)


def test_mirrored_haplotype_changes_and_absent_internal_cuts():
    model = api.HaplotypeCNModel1()
    states = [(s.h1, s.h2) for s in model.states]
    grid = Grid(("chr2", "chr2"), [1, 10], [1, 10])
    prior = model.initial
    engine = HMMEngine(
        np.log(np.broadcast_to(prior, (1, len(prior), len(prior)))), np.log(prior)
    )

    def chain(pair):
        e = np.full((2, len(states)), -np.inf)
        e[0, states.index((1, 1))] = e[1, states.index(pair)] = 0
        return BoundaryChain(engine, e, np.arange(len(states)), len(states))

    fitted = SharedReferencePosterior(
        (0, 1, 2), np.array([1.0]), ((chain((2, 1)), chain((1, 2))),), (), 0
    )
    rows = (
        fitted.cohort_evidence(model, grid, [0, 1])
        .query("kind == 'cut'")
        .set_index("measure")
    )
    assert rows.loc["total_cn", "p_common_alteration_or_change"] == pytest.approx(1)
    assert rows.loc["haplotype_cn", "p_different"] == pytest.approx(1)
    # Long domains can accumulate a common roundoff offset in phase log masses.
    rounded = replace(fitted, component_weights=np.array([1.0 + 2e-12]))
    probabilities = rounded.cohort_evidence(model, grid, [0, 1]).filter(like="p_common")
    assert (probabilities.to_numpy() <= 1).all()
    only = HMMEngine(np.empty((0, len(prior), len(prior))), np.log(prior))
    c = BoundaryChain(
        only, np.zeros((1, len(prior))), np.arange(len(prior)), len(prior)
    )
    flat = replace(fitted, cuts=(0, 2), cn_chains=((c,),)).cohort_evidence(
        model, grid, [0, 1]
    )
    assert list(flat.kind) == ["segment", "segment"]
