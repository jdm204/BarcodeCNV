"""Event diagnostics: predictive math, sparse evidence, and object integration."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import multivariate_normal
from test_cli import example_bundle
from test_discovery import constant_bundle

from barcodecnv import api
from barcodecnv.event_metrics import (
    covariance,
    gaussian_predictive,
    spatial_shuffle_metrics,
)
from barcodecnv.evidence import prepared_from_bundle


def discovery(bundle=None, dual=False):
    bundle = example_bundle() if bundle is None else bundle
    windows = pd.DataFrame(
        [
            (c, a, a + 10_000_000)
            for c in ("chr1", "chr2", "chr3")
            for a in (1_000_000, 11_000_000)
        ],
        columns=["chrom", "start", "end"],
    )
    cls = (
        api.DualSubclonalDiscoveryResult if dual else api.CountsSubclonalDiscoveryResult
    )
    kwargs = {"shared_phase": np.ones(len(bundle.loci))} if dual else {}
    return cls(
        prepared=prepared_from_bundle(bundle),
        windows=windows,
        regions=(
            api.SubclonalRegion("chr1", 1_000_000, 21_000_000),
            api.SubclonalRegion("chr2", 1_000_000, 11_000_000),
        ),
        **kwargs,
    )


def small_options(**kw):
    return api.EventAssessmentOptions(bootstraps=8, shuffles=4, **kw)


def test_predictive_matches_direct_density_and_covariance_floor():
    rng = np.random.default_rng(4)
    a = rng.normal(size=(7, 3))
    ys = rng.normal(size=(2, 7))
    cs = []
    for _ in range(2):
        c = rng.normal(size=(7, 7))
        cs.append(c @ c.T + np.eye(7))
    sd = np.array([0.2, 0.5, 1.0])
    score, m = gaussian_predictive(ys[0], cs[0], ys[1], cs[1], a, sd)
    v = np.linalg.inv(np.diag(1 / sd**2) + a.T @ np.linalg.solve(cs[0], a))
    expected = multivariate_normal.logpdf(
        ys[1], mean=a @ m, cov=cs[1] + a @ v @ a.T
    ) - multivariate_normal.logpdf(ys[1], cov=cs[1])
    assert score == pytest.approx(expected, abs=1e-10)
    draws = rng.normal(size=(30, 7))
    floor = cs[0] / 10
    c = covariance(draws, floor)
    assert np.linalg.eigvalsh(c - floor).min() > -1e-10
    assert np.linalg.eigvalsh(c - np.cov(draws, rowvar=False)).min() > -1e-10
    assert covariance(draws[:, :1], floor[:1, :1]).shape == (1, 1)


def test_counts_reference_independence_missing_channels_and_disk_opt_in(tmp_path):
    d = discovery()
    r = d.assess_events(options=small_options())
    assert isinstance(r, api.CountsEventEvidenceResult)
    assert not list(tmp_path.iterdir())
    assert r.metrics.expression_score.iloc[0] > 0
    assert np.isfinite(r.metrics.expression_leave_gene_retention.iloc[0])
    assert (
        r.metrics.expression_leave_gene_worst_gene.iloc[0] in d.prepared.bundle.gene_ids
    )
    assert r.metrics.hf_score.isna().all()
    assert r.metrics.shuffle_drop.iloc[0] > 0
    assert np.isnan(r.metrics.shuffle_drop.iloc[1])
    other = discovery(replace(d.prepared.bundle, reference_fractions=np.zeros(60)))
    pd.testing.assert_frame_equal(
        r.metrics_table(),
        api.assess_events(other, options=small_options()).metrics_table(),
    )
    copied = r.metrics_table()
    copied["expression_score"] = 0
    assert r.metrics.expression_score.iloc[0] > 0
    assert r.patterns_table("hf").isna().all().all()
    r.save(tmp_path / "assessment")
    assert (tmp_path / "assessment/event_metrics.tsv").exists()
    assert (tmp_path / "assessment/discovery/prepared.h5").exists()
    fig = r.plot_ranked()
    assert fig.axes
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_dual_allele_only_and_no_expression():
    d = discovery(constant_bundle(dual=True), dual=True)
    r = d.assess_events(options=small_options(min_genes=100))
    assert isinstance(r, api.DualEventEvidenceResult)
    assert r.metrics.expression_score.isna().all()
    assert r.metrics.expression_leave_gene_retention.isna().all()
    assert r.metrics.hf_score.iloc[0] > 0
    assert r.metrics.hf_spatial_cosine.iloc[0] > 0
    assert r.metrics.hf_shuffle_repeats.iloc[0] == 4
    assert np.isnan(r.metrics.hf_shuffle_drop.iloc[1])
    assert r.patterns_table("expression").isna().all().all()


def test_unassessable_and_empty_keep_schema():
    d = discovery()
    r = replace(d, regions=()).assess_events(options=small_options())
    assert r.metrics.empty and "shuffle_drop" in r.metrics
    b = replace(d.prepared.bundle, barcode_labels=("only",) * 160)
    r = discovery(b).assess_events(options=small_options())
    assert len(r.metrics) == 2 and r.metrics.expression_score.isna().all()
    assert (r.metrics.status == "insufficient_evidence").all()
    r = discovery().assess_events(options=small_options(min_genes=100))
    assert len(r.metrics) == 2 and r.metrics.expression_score.isna().all()


def test_two_barcodes_and_invalid_windows():
    b = example_bundle()
    b = replace(b, barcode_labels=tuple("a" if i < 80 else "b" for i in range(160)))
    assert (
        discovery(b)
        .assess_events(options=small_options())
        .metrics.expression_score.notna()
        .all()
    )
    d = discovery()
    d.windows = pd.concat([d.windows, d.windows.iloc[:1]])
    with pytest.raises(ValueError, match="non-overlapping"):
        d.assess_events(options=small_options())
    with pytest.raises(ValueError, match="shuffles"):
        api.EventAssessmentOptions(shuffles=1)


def test_single_bin_shuffle_is_unavailable():
    out = spatial_shuffle_metrics(
        [np.ones(2)] * 2, [np.eye(2)] * 2, np.eye(2), np.zeros(2)
    )
    assert np.isnan(out["shuffle_drop"]) and out["shuffle_repeats"] == 0


def test_candidate_outside_window_catalogue_is_preserved():
    d = discovery()
    d.windows = d.windows[d.windows.chrom == "chr3"]
    r = d.assess_events(options=small_options())
    assert len(r.metrics) == 2
    assert (r.metrics.status == "insufficient_evidence").all()


def test_hf_spatial_shuffle_reorients_and_preserves_phase_reflection():
    from scipy.linalg import helmert

    from barcodecnv.event_metrics import hf_spatial_metrics

    rng = np.random.default_rng(998)
    h = helmert(8)
    design = np.tile(h, (4, 1))
    ids = np.repeat(np.arange(4), 7)
    theta = np.array([-1.5] * 4 + [1.5] * 4)
    signs = np.repeat([1, -1, 1, -1], 7)
    y = [signs * (design @ theta + rng.normal(0, 0.08, 28)) for _ in range(2)]
    cov = [np.eye(28) * 0.08**2] * 2
    kwargs = dict(window_ids=ids, lengths=dict.fromkeys(range(4), 1), seed=5, repeats=8)
    result = hf_spatial_metrics(y, cov, design, **kwargs)
    assert result["hf_spatial_cosine"] > 0.9
    assert result["hf_shuffle_drop_q05"] > 0
    reflected = hf_spatial_metrics([-v for v in y], cov, design, **kwargs)
    for name in result:
        assert result[name] == pytest.approx(reflected[name], abs=1e-8)
    single = hf_spatial_metrics(
        [v[:7] for v in y],
        [c[:7, :7] for c in cov],
        h,
        window_ids=ids[:7],
        lengths={0: 1},
        seed=5,
        repeats=8,
    )
    assert np.isnan(single["hf_shuffle_drop"])
    assert single["hf_shuffle_repeats"] == 0


def test_barcode_effect_support_distinguishes_concentrated_patterns():
    from barcodecnv.event_metrics import barcode_effect_support

    single, concentration = barcode_effect_support([1, 0, 0, 0, 0, 0, 0, 0])
    multiple, _ = barcode_effect_support([1, 1, 1, 1, -1, -1, -1, -1])
    assert single < 2 and concentration > 0.8
    assert multiple == pytest.approx(8)
    assert np.isnan(barcode_effect_support([0, 0, 0])[0])


def test_gene_removal_distinguishes_single_driver_from_distributed_multilevel_signal():
    from barcodecnv.event_metrics import gene_removal_metrics

    def evaluate(genes, patterns=None):
        counts = genes.sum(axis=0)
        values = np.log2((counts + 0.5) / (counts.mean() + 0.5))
        return gene_removal_metrics(
            [[values], [values]],
            [[counts], [counts]],
            [[genes], [genes]],
            [np.array([f"gene{i}" for i in range(len(genes))])],
            [np.ones(4)] * 2,
            [values, values] if patterns is None else patterns,
            [1],
        )

    # Four expression levels, not a two-group pattern. Equal total counts in
    # both examples, but one has one variable gene and the other ten.
    concentrated = np.full((10, 4), 10.0)
    concentrated[0] += np.array([0, 30, 60, 90])
    distributed = np.tile(concentrated.sum(axis=0) / 10, (10, 1))
    fragile = evaluate(concentrated)
    robust = evaluate(distributed)
    assert fragile["expression_leave_gene_retention"] == pytest.approx(0, abs=1e-12)
    assert fragile["expression_leave_gene_worst_gene"] == "gene0"
    assert robust["expression_leave_gene_retention"] > 0.95
    # No replicating signal or opposite-direction evidence cannot have a
    # meaningful 'fraction retained'; don't silently average away that failure.
    assert np.isnan(evaluate(np.full((10, 4), 10.0))["expression_leave_gene_retention"])
    reversed_pattern = [np.array([3, 1, -1, -3]), np.array([-3, -1, 1, 3])]
    assert np.isnan(
        evaluate(distributed, reversed_pattern)["expression_leave_gene_retention"]
    )


def test_explicit_selection_preserves_source_and_plots_actual_decisions(tmp_path):
    import matplotlib.pyplot as plt

    assessment = discovery().assess_events(options=small_options())
    rid = assessment.metrics.region_id.iloc[1]
    selected = assessment.select_events([rid], metadata={"method": "explicit-test"})
    assert isinstance(selected, api.CountsEventSelectionResult)
    assert selected.metrics_table().selected.tolist() == [False, True]
    assert selected.discovery.regions == (assessment.discovery.regions[1],)
    assert len(assessment.discovery.regions) == 2
    fig = selected.plot_ranked()
    assert [t.get_text() for t in fig.axes[0].texts] == [rid]
    plt.close(fig)
    fig = selected.plot_metrics(y="expression_spatial_cosine")
    assert [t.get_text() for t in fig.axes[0].texts] == [rid]
    plt.close(fig)
    assert not list(tmp_path.iterdir())
    selected.save(tmp_path / "selection")
    saved = pd.read_csv(tmp_path / "selection/selection.tsv", sep="\t")
    assert saved.selected.tolist() == [False, True]
    assert assessment.select_events([]).discovery.regions == ()
    with pytest.raises(ValueError, match="unknown"):
        assessment.select_events(["nonexistent"])
    with pytest.raises(ValueError, match="unique"):
        assessment.select_events([rid, rid])


@pytest.mark.parametrize("dual", [False, True])
def test_regional_plot_includes_flanks_and_consistent_barcode_order(dual):
    import matplotlib.pyplot as plt

    assessment = discovery(
        constant_bundle(dual=True) if dual else None, dual=dual
    ).assess_events(options=small_options())
    rid = assessment.metrics.region_id.iloc[1]
    selection = assessment.select_events([rid])
    fig = selection.plot_region(rid, flank_bp=5_000_000)
    panels = [a for a in fig.axes if a.get_xlabel().startswith("chr2")]
    assert len(panels) == (3 if dual else 2)
    for ax in panels:
        assert ax.get_xlim() == pytest.approx((0, 16))
        assert [float(line.get_xdata()[0]) for line in ax.lines] == [1, 11]
    labels = [[t.get_text() for t in ax.get_yticklabels()] for ax in panels]
    assert all(v == labels[0] for v in labels)
    assert len(labels[0]) == len(assessment.discovery.prepared.bundle.barcodes)
    assert "selected" in fig._suptitle.get_text()
    plt.close(fig)
    with pytest.raises(ValueError, match="flank_bp"):
        selection.plot_region(rid, flank_bp=-1)
    with pytest.raises(ValueError, match="region_id"):
        selection.plot_region("missing")


def test_named_controls_preserve_paired_scores_and_missing_shuffle_evidence():
    import matplotlib.pyplot as plt

    a = discovery().assess_events(options=small_options())
    selected = a.select_events(a.metrics.region_id.tolist())
    fig = selected.plot_pattern_controls(representatives=False)
    ranked = a.metrics.sort_values("expression_score", ascending=False)
    ax = fig.axes[1]
    observed = next(
        v for v in ax.lines if v.get_label() == "Barcode identities preserved"
    )
    shuffled = next(
        v for v in ax.lines if v.get_label() == "Shuffled within each bin (median)"
    )
    np.testing.assert_allclose(observed.get_ydata(), ranked.expression_score)
    np.testing.assert_allclose(
        shuffled.get_ydata(), ranked.shuffle_median, equal_nan=True
    )
    assert np.isnan(shuffled.get_ydata()).sum() == 1  # Single bin: not zero support.
    plt.close(fig)
    fig = selected.plot_shuffle_loss(representatives=False)
    assert len(fig.axes[0].lines[0].get_ydata()) == 1
    assert "1 unavailable" in fig.axes[0].get_title()
    plt.close(fig)
    with pytest.raises(ValueError, match="dual"):
        selected.plot_pattern_controls("hf")
    with pytest.raises(ValueError, match="candidate IDs"):
        selected.plot_predictive_scores(region_ids=["missing"])


def test_named_dual_score_plots_highlight_selection_and_handle_missing_hf():
    import matplotlib.pyplot as plt

    a = discovery(constant_bundle(dual=True), dual=True).assess_events(
        options=small_options()
    )
    rid = a.metrics.region_id.iloc[0]
    selected = a.select_events([rid])
    fig = selected.plot_predictive_scores(representatives=False)
    assert len(fig.axes) == 3
    for ax in fig.axes:
        assert [t.get_text() for t in ax.texts] == [rid]
    plt.close(fig)
    fig = selected.plot_pattern_controls("hf", representatives=False)
    assert len(fig.axes) == 2
    plt.close(fig)
    # A dual object can have no usable HF; blank panels must remain honest.
    a.metrics.loc[
        :,
        [
            "hf_score",
            "hf_spatial_cosine",
            "hf_shuffle_drop",
            "hf_shuffle_drop_q05",
            "hf_shuffle_q05",
        ],
    ] = np.nan
    fig = selected.plot_shuffle_loss()
    assert "unavailable" in fig.axes[1].get_title()
    plt.close(fig)


@pytest.mark.parametrize("dual", [False, True])
def test_assessment_ignores_appended_zero_gene_rows(dual):
    from test_discovery import append_zero_genes

    b = constant_bundle(dual=True) if dual else example_bundle()
    a = api.assess_events(discovery(b, dual=dual), options=small_options())
    z = api.assess_events(
        discovery(append_zero_genes(b), dual=dual), options=small_options()
    )
    pd.testing.assert_frame_equal(
        a.metrics_table(), z.metrics_table(), check_exact=True
    )
    pd.testing.assert_frame_equal(
        a.patterns_table("expression"), z.patterns_table("expression"), check_exact=True
    )


def test_cumulative_gene_removal_ranks_training_and_deletes_jointly():
    from barcodecnv.event_metrics import cumulative_gene_removal_metrics

    # Independent halves have different dominant genes. Selection must follow
    # training, even when deleting that gene in held-out cells strengthens signal.
    a = np.array([[10.0, 40.0], [20.0, 10.0], [10.0, 10.0], [10.0, 10.0]])
    b = a[[1, 0, 2, 3]]
    counts = [a.sum(0), b.sum(0)]
    values = [np.log2((c + 0.5) / (c.mean() + 0.5)) for c in counts]
    r = cumulative_gene_removal_metrics(
        [[v] for v in values],
        [[c] for c in counts],
        [[a], [b]],
        [np.array(["g0", "g1", "g2", "g3"])],
        [np.ones(2)] * 2,
        [np.array([-1.0, 1.0])] * 2,
        [1],
    )
    assert r["expression_remove_top1_genes_ab"] == "g0"
    assert r["expression_remove_top1_genes_ba"] == "g1"
    assert r["expression_remove_top1_retention"] > 1
    for k in (1, 2, 3):
        for direction, held in [("ab", b), ("ba", a)]:
            chosen = r[f"expression_remove_top{k}_genes_{direction}"].split(";")
            removed = held[[int(g[1:]) for g in chosen]].sum(0)
            left = held.sum(0) - removed
            expected = np.log2((left[1] + 0.5) / (left[0] + 0.5)) / np.log2(
                (held.sum(0)[1] + 0.5) / (held.sum(0)[0] + 0.5)
            )
            assert r[
                f"expression_remove_top{k}_retention_{direction}"
            ] == pytest.approx(expected)


def test_cumulative_gene_removal_two_gene_driver_and_sparse_cases():
    from barcodecnv.event_metrics import cumulative_gene_removal_metrics

    def assess(genes):
        count = genes.sum(0)
        value = np.log2((count + 0.5) / (count.mean() + 0.5))
        return cumulative_gene_removal_metrics(
            [[value]] * 2,
            [[count]] * 2,
            [[genes]] * 2,
            [np.array([f"g{i}" for i in range(len(genes))])],
            [np.ones(2)] * 2,
            [value] * 2,
            [1],
        )

    genes = np.array([[10.0, 40.0], [10.0, 40.0], [10.0, 10.0], [10.0, 10.0]])
    r = assess(genes)
    assert 0 < r["expression_remove_top1_retention"] < 1
    assert r["expression_remove_top2_retention"] == pytest.approx(0, abs=1e-12)
    robust = assess(np.tile(genes.sum(0) / 20, (20, 1)))
    assert robust["expression_remove_top3_retention"] > 0.95
    assert np.isnan(assess(genes[:1])["expression_remove_top2_retention"])
    assert np.isnan(assess(np.ones((4, 2)))["expression_remove_top1_retention"])
    zero_added = assess(np.vstack([genes, np.zeros((10, 2))]))
    for k in (1, 2, 3):
        assert zero_added[f"expression_remove_top{k}_retention"] == pytest.approx(
            r[f"expression_remove_top{k}_retention"]
        )


@pytest.mark.parametrize("dual", [False, True])
def test_shuffle_diagnostics_ignore_candidate_order_and_added_candidates(dual):
    d = discovery(constant_bundle(dual=True) if dual else None, dual=dual)
    # Insert a shared later bin before a multi-bin event: global bin IDs must
    # not determine the order in which random permutations are drawn.
    extra = api.SubclonalRegion("chr1", 11_000_000, 21_000_000)
    variants = [
        d,
        replace(d, regions=d.regions[::-1]),
        replace(d, regions=(extra,) + d.regions[::-1]),
        replace(d, regions=(d.regions[0],)),
    ]
    frames = [
        v.assess_events(options=small_options())
        .metrics_table()
        .set_index(["chrom", "start", "end"])
        for v in variants
    ]
    columns = [c for c in frames[0] if "shuffle" in c]
    assert np.isfinite(frames[0].shuffle_drop.iloc[0])
    if dual:
        assert np.isfinite(frames[0].hf_shuffle_drop.iloc[0])
    for frame in frames[1:]:
        common = frames[0].index.intersection(frame.index)
        pd.testing.assert_frame_equal(
            frames[0].loc[common, columns], frame.loc[common, columns]
        )


def test_event_shuffle_seed_uses_coordinates_channel_and_configured_seed():
    from barcodecnv.event_assessment import _shuffle_seed

    a = api.SubclonalRegion("chr1", 1, 10)
    b = api.SubclonalRegion("chr1", 1, 11)
    values = [
        _shuffle_seed(42, a, "expression"),
        _shuffle_seed(43, a, "expression"),
        _shuffle_seed(42, a, "hf"),
        _shuffle_seed(42, b, "expression"),
    ]
    assert len(set(values)) == len(values)
    assert values[0] == _shuffle_seed(42, a, "expression")
