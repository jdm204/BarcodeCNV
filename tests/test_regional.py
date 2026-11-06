"""Scientific boundaries of the staged API, independent of pilot fixtures."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from scipy.sparse import csc_matrix
from scipy.special import logsumexp
from scipy.stats import nbinom
from test_cli import example_bundle

from barcodecnv import api
from barcodecnv.data import Loci
from barcodecnv.depth_controls import DepthOptions
from barcodecnv.evidence import prepared_from_bundle
from barcodecnv.model import Parameters
from barcodecnv.workspaces import DepthParameters


def discovery(bundle=None, regions=None, dual=False):
    b = example_bundle() if bundle is None else bundle
    cls = (
        api.DualSubclonalDiscoveryResult if dual else api.CountsSubclonalDiscoveryResult
    )
    return cls(
        prepared=prepared_from_bundle(b, kind="dual" if dual else "counts"),
        regions=regions
        if regions is not None
        else (
            api.SubclonalRegion("chr1", 1_000_000, 3_000_000),
            api.SubclonalRegion("chr1", 9_000_000, 11_000_000),
        ),
    )


def test_counts_single_segment_matches_direct_constant_state_likelihood():
    d = discovery()
    model = api.TotalCNModel3States(depth_family="nb")
    p = DepthParameters(0.1)
    result = api.call_regions(
        d, model=model, parameters=p, depth_options=DepthOptions(0)
    )
    b = d.prepared.bundle
    counts = b.expression[:, b.membership == 0].sum(1).A.ravel()
    exposure = b.libraries[b.membership == 0].sum() * b.reference_fractions
    means = exposure[:2, None] * np.array(model.depth_folds)
    logp = nbinom.logpmf(counts[:2, None], 10, 10 / (10 + means)).sum(0) + np.log(
        model.initial
    )
    expected = np.exp(logp - logsumexp(logp))
    np.testing.assert_allclose(
        result.probabilities[0, :2], np.tile(expected, (2, 1)), atol=1e-12
    )
    # Region classification uses count likelihoods, not prior-weighted marginals.
    likelihood = logp - np.log(model.initial)
    np.testing.assert_allclose(
        result.assess_regions().log_likelihoods[0, 0],
        likelihood - likelihood.max(),
        atol=1e-12,
    )
    assert np.isnan(result.probabilities[:, ~result.assessed]).all()
    assert not hasattr(result, "haplotype_copy_numbers")


@pytest.mark.parametrize("dual", [False, True])
def test_unassessed_emissions_cannot_change_region_posteriors(dual):
    b = example_bundle()
    if dual:
        b = replace(
            b,
            loci=Loci(
                [0, 5, 9], [1_000_000, 6_000_000, 10_000_000], [0.5] * 3, [0, 0.1, 0.2]
            ),
            het=np.ones(3),
            h1=csc_matrix(np.full((3, len(b.cell_ids)), 4)),
            h2=csc_matrix(np.ones((3, len(b.cell_ids)))),
        )
    model = (
        api.HaplotypeCNModel1(depth_family="nb")
        if dual
        else api.TotalCNModel3States(depth_family="nb")
    )
    params = Parameters(0.1) if dual else DepthParameters(0.1)
    kw = dict(model=model, parameters=params, depth_options=DepthOptions(0))
    original = api.call_regions(discovery(b, dual=dual), **kw)
    counts = b.expression.toarray()
    counts[5] *= 100
    changed = replace(b, expression=csc_matrix(counts))
    if dual:
        h1 = changed.h1.toarray()
        h1[1] *= 10000
        changed = replace(changed, h1=csc_matrix(h1))
    other = api.call_regions(discovery(changed, dual=dual), **kw)
    np.testing.assert_allclose(original.probabilities, other.probabilities, atol=1e-12)
    assert original.metadata["calibration_scope"] == "supplied"


def test_overlapping_candidates_retain_internal_boundaries_and_prior():
    d = discovery(
        regions=(
            api.SubclonalRegion("chr1", 1_000_000, 3_000_000),
            api.SubclonalRegion("chr1", 2_000_000, 4_000_000),
        )
    )
    model = api.TotalCNModel3States(depth_family="nb")
    result = api.call_regions(
        d, model=model, parameters=DepthParameters(0.1), depth_options=DepthOptions(0)
    )
    b = d.prepared.bundle
    counts = b.expression[:, b.membership == 0].sum(1).A.ravel()[:3]
    means = (
        b.libraries[b.membership == 0].sum()
        * b.reference_fractions[:3, None]
        * model.depth_folds
    )
    emission = nbinom.logpmf(counts[:, None], 10, 10 / (10 + means))
    stay = np.exp(-1e6 / model.correlation_length_bp)
    tr = (1 - stay) * np.broadcast_to(model.initial, (3, 3)) + stay * np.eye(3)
    paths = np.array(list(product(range(3), repeat=3)))
    logs = np.array(
        [
            np.log(model.initial[a])
            + np.log(tr[a, bb])
            + np.log(tr[bb, c])
            + emission[0, a]
            + emission[1, bb]
            + emission[2, c]
            for a, bb, c in paths
        ]
    )
    weights = np.exp(logs - logsumexp(logs))
    expected = np.array(
        [[weights[paths[:, i] == s].sum() for s in range(3)] for i in range(3)]
    )
    np.testing.assert_allclose(result.probabilities[0, :3], expected, atol=1e-12)


def test_empty_discovery_never_calibrates_and_stays_unresolved(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("empty discovery attempted a model fit")

    monkeypatch.setattr(api.TotalCNModel3States, "compile", forbidden)
    result = api.call_regions(discovery(regions=()))
    grouped = api.group_clones(result)
    assert not result.assessed.any()
    assert np.isnan(result.probabilities).all()
    assert np.all(grouped.groups == 0)
    grouped.save(tmp_path / "empty")
    assert (tmp_path / "empty/calls/discovery/prepared.h5").is_file()


def test_typed_results_reject_incompatible_evidence_and_save_owned_data(tmp_path):
    d = discovery()
    with pytest.raises(TypeError, match="incompatible"):
        api.call_regions(d, model=api.HaplotypeCNModel1())
    with pytest.raises(ValueError, match="allele support"):
        discovery(
            regions=(api.SubclonalRegion("chr1", 0, 5_000_000, channels=("allele",)),)
        )
    result = api.call_regions(
        d,
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0.1),
        depth_options=DepthOptions(0),
    )
    grouped = api.group_clones(result, method="hierarchical")
    grouped.save(tmp_path / "groups")
    saved = np.load(tmp_path / "groups/calls/posterior.npz")
    np.testing.assert_allclose(saved["probabilities"], result.probabilities)
    assert np.isnan(
        result.barcode_cn_table().loc[lambda x: ~x.assessed, "expected_total_cn"]
    ).all()
    fig = grouped.plot_summary()
    assert len(fig.axes) == 1
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_grouping_does_not_interpolate_calls_across_unassessed_gap(monkeypatch):
    from types import SimpleNamespace

    from barcodecnv import spectral_clones

    d = discovery(
        regions=(
            api.SubclonalRegion("chr1", 0, 2_000_000),
            api.SubclonalRegion("chr1", 18_000_000, 20_000_000),
        )
    )
    result = api.call_regions(
        d,
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0.1),
        depth_options=DepthOptions(0),
    )

    def inspect(probabilities, cells, grid):
        bins = spectral_clones._bin_probabilities(probabilities, grid)
        # Only bins containing the two observed islands. No invented 5–15 Mb bins.
        assert bins.shape[1] == 2
        return SimpleNamespace(groups=np.zeros(len(cells), int), feature_info={})

    monkeypatch.setattr(spectral_clones, "call_depth_spectral", inspect)
    api.group_clones(result, method="depth_spectral", region_filter="all")


def test_hierarchical_grouping_retains_a_distinct_single_barcode_clone():
    calls = api.call_regions(
        discovery(),
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0.1),
    )
    # This test supplies artificial posteriors, not raw evidence of a difference.
    # Exercise grouping itself with the explicit all-regions override.
    p = np.full_like(calls.probabilities, np.nan)
    p[:, calls.assessed] = 0
    baseline = np.flatnonzero(calls.model.state_classes == 0)[0]
    gain = np.flatnonzero(calls.model.state_classes == 1)[0]
    p[:, calls.assessed, baseline] = 1
    p[0, calls.assessed, baseline] = 0
    p[0, calls.assessed, gain] = 1
    result = api.group_clones(replace(calls, probabilities=p), region_filter="all")
    assert result.method == "hierarchical"
    assert [r["groups"] for r in result.metadata["candidates"]] == list(range(2, 8))
    capped = api.group_clones(
        replace(calls, probabilities=p), max_groups=3, region_filter="all"
    )
    assert [r["groups"] for r in capped.metadata["candidates"]] == [2, 3]
    assert np.all(result.groups[1:] == result.groups[1])
    assert result.groups[0] != result.groups[1]
    assert np.all(result.groups > 0)
    # Seven identical profiles score one; the singleton contributes zero.
    candidate = next(r for r in result.metadata["candidates"] if r["groups"] == 2)
    assert candidate["silhouette"] == pytest.approx(7 / 8)
    p[0] = p[1]
    identical = api.group_clones(
        replace(calls, probabilities=p), method="hierarchical", region_filter="all"
    )
    assert not identical.groups.any()


@pytest.mark.parametrize("dual", [False, True])
def test_signal_panels_keep_identical_order_and_group_boundaries(dual):
    """Protect against different row ordering/boundaries in stacked evidence views."""
    import pandas as pd
    from matplotlib import pyplot as plt
    from test_discovery import constant_bundle

    seeds = discovery(bundle=constant_bundle(dual=dual), dual=dual)
    if dual:
        seeds = replace(
            seeds,
            shared_phase=np.ones(len(seeds.prepared.bundle.loci)),
            windows=pd.DataFrame(
                [
                    dict(chrom=r.chromosome, start=r.start, end=r.end)
                    for r in seeds.regions
                ]
            ),
        )
    calls = api.call_regions(
        seeds,
        parameters=Parameters(0.1) if dual else DepthParameters(0.1),
    )
    cls = api.DualCloneGroupingResult if dual else api.CountsCloneGroupingResult
    grouped = cls(
        calls=calls,
        groups=np.array([2, 0, 1, 1, 2, 1, 0, 1]),
        method="hierarchical",
        support=np.full(8, np.nan),
    )
    before = set(plt.get_fignums())
    figure = grouped.plot_signals(region_filter="all")
    try:
        panels = [ax for ax in figure.axes if ax.get_title(loc="left")]
        assert len(panels) == (4 if dual else 3)
        labels = [[tick.get_text() for tick in ax.get_yticklabels()] for ax in panels]
        assert all(label == labels[0] for label in labels)
        assert [x.split(" | ")[0] for x in labels[0]] == ["G1"] * 4 + ["G2"] * 2 + [
            "U"
        ] * 2
        for ax in panels:
            cuts = [
                line.get_ydata()[0]
                for line in ax.lines
                if len(line.get_ydata()) == 2
                and line.get_ydata()[0] == line.get_ydata()[1]
            ]
            assert cuts == [3.5, 5.5]
    finally:
        plt.close(figure)
    assert set(plt.get_fignums()) == before


@pytest.mark.parametrize("restrict", [False, True])
def test_factorized_dual_regions_match_dense_engine(monkeypatch, restrict):
    from test_discovery import constant_bundle

    from barcodecnv.joint import JointWorkspace

    d = discovery(
        constant_bundle(dual=True),
        dual=True,
        regions=(
            api.SubclonalRegion("chr1", 1_000_000, 4_000_000),
            api.SubclonalRegion("chr1", 3_000_000, 8_000_000),
        ),
    )
    settings = dict(
        model=api.HaplotypeCNModelLarge(depth_family="nb"),
        parameters=Parameters(0.1),
        restrict_boundaries=restrict,
    )
    fast = api.call_regions(d, **settings)
    original = JointWorkspace.__init__

    def dense(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.factorized = False

    monkeypatch.setattr(JointWorkspace, "__init__", dense)
    expected = api.call_regions(d, **settings)
    np.testing.assert_allclose(fast.probabilities, expected.probabilities, atol=1e-12)
