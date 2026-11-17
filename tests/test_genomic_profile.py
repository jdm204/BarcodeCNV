from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_cli import example_bundle

from barcodecnv import api
from barcodecnv.evidence import prepared_from_bundle
from barcodecnv.grouping_genomic import merge_comparisons
from barcodecnv.grouping_profile import canonical, fit
from barcodecnv.local_clone_evidence import SharedGeneEvidence, qualify


def test_constraints_and_unchanged_original_objective():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(4, 3, 2))
    prior = np.array([0.8, 0.2])
    options = api.CloneProfileOptions(restarts=0, random_splits=0)
    original = fit(x, prior, options)
    from barcodecnv.grouping_profile import cluster_score

    generic = fit(
        x,
        prior,
        options,
        cluster_evidence=lambda ids: cluster_score(x[list(ids)], prior),
    )
    assert original["score"] == generic["score"]
    assert np.array_equal(original["z"], generic["z"])
    constrained = fit(x, prior, options, incompatible=[(0, 1)])
    assert constrained["z"][0] != constrained["z"][1]


def test_reciprocal_qualification_and_new_merge_detection():
    row = dict(
        comparison="a",
        candidate=1,
        left=(0,),
        right=(1, 2),
        train_score=20.0,
        test_score=12.0,
        after2=11.0,
        after3=10.0,
        direction=1,
        test_direction=1,
        start=85.0,
        end=115.0,
    )
    t = pd.DataFrame([dict(row, train_half=0), dict(row, train_half=1, start=90.0)])
    assert qualify(t, 5, 0.5) == [0, 1]
    for column, value in [
        ("after3", 4),
        ("after2", -1),
        ("test_direction", -1),
        ("start", 112),
    ]:
        bad = t.copy()
        bad.loc[1, column] = value
        assert qualify(bad, 5, 0.5) == []
    assert qualify(t.iloc[:1], 5, 0.5) == []
    previous = np.array([0, 0, 1, 1, 1])
    current = np.array([0, 0, 0, 0, 1])
    assert list(merge_comparisons(previous, current, set(range(5))).values()) == [
        [((0, 1), (2, 3))]
    ]


def test_counts_public_api_roundtrip_and_shared_effect_identity(tmp_path):
    b = example_bundle()
    p = prepared_from_bundle(b)
    d = api.discover_subclonal(
        p, options=api.DiscoveryOptions(bootstraps=3, centromeres=())
    )
    d = replace(d, regions=(api.SubclonalRegion("chr1", 0, 10_000_000),))
    from barcodecnv.model import Parameters

    c = api.call_regions(d, parameters=Parameters(alpha=0.1))
    o = api.GenomicProfileOptions(local_contrasts=False, restarts=0, random_splits=0)
    g = api.group_clones(c, method="genomic_profile", options=o, region_filter="all")
    g = replace(
        g,
        metadata={
            **g.metadata,
            "local_proposals": [
                dict(left=(0,), right=(1,), accepted=True, after3=12.0)
            ],
            "diagnostic_barcode_order": list(c.barcodes),
        },
    )
    g.save(tmp_path / "group", plots=False)
    restored = api.load_result(tmp_path / "group")
    np.testing.assert_array_equal(restored.groups, g.groups)
    assert (tmp_path / "group/local_contrasts.tsv").exists()
    assert restored.local_contrasts_table().iloc[0].left == (c.barcodes[0],)
    assert restored.local_contrasts_table().iloc[0].right == (c.barcodes[1],)
    local = SharedGeneEvidence(c, o)
    assert not set(local.halves[0]) & set(local.halves[1])
    terms = local.terms(np.arange(4), 0)
    m, s = local.assemble(terms, (0,), (1,))
    np.testing.assert_allclose(
        m, s.reshape(4, local.k, local.k)[:, np.arange(local.k), np.arange(local.k)]
    )
    # Swapping split sides cannot change its integrated evidence.
    _, reverse = local.assemble(terms, (1,), (0,))
    pos = local.position[:4]
    assert np.isclose(local.score(s, pos, True)[0], local.score(reverse, pos, True)[0])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"continuity_bp": 0},
        {"integration_step": -1},
        {"local_overlap": 2},
        {"local_threshold": np.nan},
        {"threads": 0},
        {"local_outlier_probability": 1},
    ],
)
def test_options_validate(kwargs):
    with pytest.raises(ValueError):
        api.GenomicProfileOptions(**kwargs)


def test_collective_tree_proposals_are_complete_splits_and_permutation_stable():
    from barcodecnv.grouping_proposals import tree_bipartitions

    rng = np.random.default_rng(45)
    signal = np.tile([0.0, 0.0, 1.0, 1.0], 30)
    x = np.vstack(
        [signal + rng.normal(0, 0.01, len(signal)) for _ in range(5)]
        + [-signal + rng.normal(0, 0.01, len(signal)) for _ in range(9)]
    )
    names = [f"B{i:02}" for i in range(len(x))]
    pairs = tree_bipartitions(x, tuple(range(14)), names)
    assert (tuple(range(5)), tuple(range(5, 14))) in pairs
    assert len(pairs) <= 12
    for left, right in pairs:
        assert min(len(left), len(right)) >= 2
        assert not set(left) & set(right)
        assert set(left) | set(right) == set(range(14))
    perm = rng.permutation(14)
    shuffled = tree_bipartitions(x[perm], tuple(range(14)), np.array(names)[perm])
    mapped = {
        tuple(sorted(tuple(sorted(perm[list(side)])) for side in pair))
        for pair in shuffled
    }
    assert mapped == set(pairs)
    assert tree_bipartitions(np.ones((14, 8)), range(14), names) == []
    subset = tree_bipartitions(x, range(10), names)
    assert all(set(a) | set(b) == set(range(10)) for a, b in subset)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"local_expression_tree": 1},
        {"local_tree_window_genes": 0},
        {"local_tree_window_genes": 100},
    ],
)
def test_expression_tree_options_validate(kwargs):
    with pytest.raises(ValueError):
        api.GenomicProfileOptions(**kwargs)


def test_local_all_can_protect_contrast_without_global_regions(monkeypatch):
    from barcodecnv import grouping_genomic
    from barcodecnv.model import Parameters

    p = prepared_from_bundle(example_bundle())
    d = api.discover_subclonal(
        p, options=api.DiscoveryOptions(bootstraps=3, centromeres=())
    )
    d = replace(d, regions=(api.SubclonalRegion("chr1", 0, 10_000_000),))
    c = api.call_regions(d, parameters=Parameters(alpha=0.1))
    selected = np.zeros_like(c.assessed)
    options = api.GenomicProfileOptions(
        local_region_filter="all", restarts=0, random_splits=0
    )
    seen = []

    def screen(self, intervals, comparisons):
        seen.extend(intervals)
        assert all(c.assessed[a:z].all() for a, z in intervals)
        assert not selected.any()
        row = dict(
            candidate=0,
            comparison="test",
            left=(0,),
            right=(1,),
            start=10.0,
            end=100.0,
            train_score=20.0,
            test_score=20.0,
            after2=18.0,
            after3=17.0,
            direction=1,
            test_direction=1,
        )
        return pd.DataFrame([dict(row, train_half=0), dict(row, train_half=1)])

    def no_global(*args):
        pytest.fail("Excluded global evidence must not be rebuilt for local validation")

    monkeypatch.setattr(grouping_genomic, "genomic_inputs", no_global)
    monkeypatch.setattr(SharedGeneEvidence, "screen", screen)
    groups, metadata = grouping_genomic.group_genomic(c, selected, options)
    assert seen
    assert groups[0] != groups[1]
    assert metadata["axis_evaluations"] == 0
    assert all(not row["used_for_global"] for row in metadata["local_proposals"])
    assert all(not row["used_for_global"] for row in metadata["local_intervals"])
    original, _ = grouping_genomic.group_genomic(
        c, selected, replace(options, local_region_filter="grouping")
    )
    assert not original.any()


def test_local_region_filter_rejects_unknown_value():
    with pytest.raises(ValueError):
        api.GenomicProfileOptions(local_region_filter="unsupported")


def test_shared_gene_assembly_can_be_sliced_without_changing_scores():
    local = SharedGeneEvidence.__new__(SharedGeneEvidence)
    rng = np.random.default_rng(811)
    local.lw = np.log(np.full(13, 1 / 13))
    terms = rng.normal(size=(23, 7, 4, 13))
    left, right = (0, 2, 4), (1, 3, 5, 6)
    merged, split = local.assemble(terms, left, right)
    # Tiles and overlapping joined spans must retain identical per-gene values.
    for a, z in [(0, 3), (3, 12), (12, 23), (3, 23), (0, 23)]:
        expected = local.assemble(terms[a:z], left, right)
        np.testing.assert_array_equal(merged[a:z], expected[0])
        np.testing.assert_array_equal(split[a:z], expected[1])


def local_span_example(terms):
    """Two CN states with synthetic gene likelihoods and the real CN chain."""
    local = SharedGeneEvidence.__new__(SharedGeneEvidence)
    local.options = api.GenomicProfileOptions(proposal_window_bp=100, continuity_bp=1e6)
    local.prior = np.array([0.8, 0.2])
    local.cn = np.array([2, 4])
    local.k = 2
    local.pairprior = np.log(np.outer(local.prior, local.prior)).ravel()
    local.lw = np.array([0.0])
    genes = terms.shape[1]
    local.position = np.arange(genes) * 10 + 5
    local.bundle = SimpleNamespace(
        gene_markers=np.arange(genes),
        reference_fractions=np.ones(genes),
        gene_ids=np.array([f"g{i}" for i in range(genes)]),
        grid=SimpleNamespace(chrom=["chr1"] * genes),
    )
    local.terms = lambda ix, half: terms[half, ix]
    return local


def nested_span_terms():
    terms = np.zeros((2, 50, 2, 2, 1))
    terms[:, :, 0, 1, 0] = -4
    terms[:, :10, 1, 0, 0] = -4
    # Both halves support the first tile. Outside it, one half weakly
    # favours a shared state while the other supports a longer contrast.
    terms[0, 10:, 1, 1, 0] = -0.4
    terms[1, 10:, 1, 0, 0] = -2
    return terms


def test_common_span_rescues_nested_robust_reciprocal_contrast():
    local = local_span_example(nested_span_terms())
    table = local.screen([(0, 50)], {"pair": [((0,), (1,))]})
    original = table[table.span_source == "proposal"]
    common = table[table.span_source == "intersection"]
    assert list(original.genes) == [10, 50]
    assert qualify(original, 5, 0.5) == []
    assert (original.after3 > 5).all()
    assert list(common.genes) == [10, 10]
    assert list(common.proposed_end) == list(original.end)
    assert qualify(table, 5, 0.5) == list(common.index)
    # Both rows describe the identical data in reversed training roles.
    np.testing.assert_allclose(common.train_score, common.test_score.iloc[::-1])
    np.testing.assert_allclose(common.after3, [26.167359, 26.167359], atol=1e-5)
    # An intersection must validate reciprocally on its own; a row from
    # the short original proposal cannot substitute for a failed partner.
    table.loc[common.index[1], "after3"] = 0
    assert qualify(table, 5, 0.5) == []


def test_common_span_preserves_already_matching_proposals():
    terms = nested_span_terms()
    terms[1] = terms[0]
    local = local_span_example(terms)
    table = local.screen([(0, 50)], {"pair": [((0,), (1,))]})
    assert list(table.span_source) == ["proposal", "proposal"]
    assert qualify(table, 5, 0.5) == [0, 1]


def test_common_span_does_not_join_disjoint_robust_contrasts():
    terms = np.zeros((2, 50, 2, 2, 1))
    terms[:, :, 0, 1, 0] = -8
    terms[:, :, 1, 1, 0] = -8
    terms[:, :10, 1, 1, 0] = terms[:, 40:, 1, 1, 0] = 0
    terms[0, :10, 1, 0, 0] = terms[1, 40:, 1, 0, 0] = -4
    terms[1, :10, 1, 0, 0] = terms[0, 40:, 1, 0, 0] = -2
    local = local_span_example(terms)
    table = local.screen([(0, 50)], {"pair": [((0,), (1,))]})
    assert len(table) == 2
    assert (table.after3 > 5).all()
    assert table.iloc[0].end < table.iloc[1].start
    assert qualify(table, 5, 0.5) == []


@pytest.mark.parametrize("failure", ["weak", "direction", "few_genes"])
def test_common_span_cannot_rescue_failed_evidence(failure):
    terms = nested_span_terms()
    if failure == "weak":
        terms[1] *= 0.01
    elif failure == "direction":
        terms[1] = terms[1, :, ::-1].copy()
    else:
        # A strong but three-gene-only contrast fails the robustness check.
        terms[:, 3:10] = 0
    local = local_span_example(terms)
    table = local.screen([(0, 50)], {"pair": [((0,), (1,))]})
    assert not (table.span_source == "intersection").any()
    assert qualify(table, 5, 0.5) == []


def test_shared_span_removal_ranks_genes_in_training_half_only():
    terms = nested_span_terms()[:, :6]
    terms[0, :3, 1, 0, 0] = -8
    terms[0, :3, 0, 1, 0] = -8
    terms[1, 3:, 1, 0, 0] = -8
    terms[1, 3:, 0, 1, 0] = -8
    local = local_span_example(terms)
    emissions = [local.assemble(half, (0,), (1,)) for half in terms]
    names = local.bundle.gene_ids
    rows = [local._validate_span(emissions, local.position, names, h) for h in (0, 1)]
    assert rows[0]["top_genes"] == ["g0", "g1", "g2"]
    assert set(rows[1]["top_genes"]) == {"g3", "g4", "g5"}
    for h, row in enumerate(rows):
        mt, st = (v.copy() for v in emissions[1 - h])
        remove = np.isin(names, row["top_genes"])
        mt[remove] = st[remove] = 0
        assert row["after3"] == pytest.approx(
            local.score(st, local.position, True)[0]
            - local.score(mt, local.position)[0]
        )


def test_canonical_preserves_first_seen_order_and_partition():
    labels = np.array([9, -2, 9, 100, -2, 0])
    result = canonical(labels)
    np.testing.assert_array_equal(result, [0, 1, 0, 2, 1, 3])
    np.testing.assert_array_equal(result[:, None] == result, labels[:, None] == labels)
    np.testing.assert_array_equal(canonical(result), result)
    np.testing.assert_array_equal(labels, [9, -2, 9, 100, -2, 0])
    assert canonical(np.array([], dtype=int)).size == 0
