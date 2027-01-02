"""Allele-aware display must preserve orientation symmetry and missing regions."""

from dataclasses import replace

import numpy as np
import pytest
from _helpers import constant_bundle
from matplotlib import pyplot as plt

from barcodecnv import api
from barcodecnv.calling.model import Parameters
from barcodecnv.grouping.grouping_result import DualCloneGroupingResult
from barcodecnv.plotting.cn_plotting import CN_PALETTES, _encode, _palette
from barcodecnv.prep.evidence import prepared_from_bundle


@pytest.fixture(scope="module")
def calls():
    return api.fit_shared_boundaries(
        prepared_from_bundle(constant_bundle(dual=True), kind="dual"),
        regions=(("chr1", 0, 10_000_001), ("chr2", 0, 10_000_001)),
        model=api.HaplotypeCNModelLarge(depth_family="nb"),
        parameters=Parameters(0.1),
        options=api.SharedBoundaryOptions(centromeres=()),
    )


def test_swapped_states_combine_before_map_and_support(calls):
    p = np.zeros_like(calls.probabilities)
    p[:, ~calls.assessed] = np.nan
    states = [(s.h1, s.h2) for s in calls.model.states]
    p[:, calls.assessed, states.index((2, 0))] = 0.35
    p[:, calls.assessed, states.index((0, 2))] = 0.35
    p[:, calls.assessed, states.index((1, 1))] = 0.30
    changed = replace(calls, probabilities=p)
    pairs, state, support = _encode(changed, np.arange(len(calls.barcodes)))
    selected = calls.assessed[calls.prepared.bundle.gene_markers]
    assert np.all(state[:, selected] == pairs.index((2, 0)))
    np.testing.assert_allclose(support[:, selected], 0.7)
    perm = [states.index((b, a)) for a, b in states]
    flipped = _encode(
        replace(changed, probabilities=p[..., perm]), np.arange(len(calls.barcodes))
    )
    np.testing.assert_array_equal(state, flipped[1])
    np.testing.assert_allclose(support, flipped[2])


@pytest.mark.parametrize("palette", CN_PALETTES)
def test_palettes_keep_rows_masks_and_render_both_public_views(calls, palette):
    result = DualCloneGroupingResult(
        calls=calls,
        groups=np.ones(len(calls.barcodes), int),
        support=np.full(len(calls.barcodes), np.nan),
        method="test",
    )
    for plot in (calls.plot_summary, result.plot_summary):
        fig_default = plot(cn_palette=palette, region_filter="all", regions_only=False)
        try:
            fig_default.canvas.draw()
            assert not any("+" in text.get_text() for text in fig_default.axes[0].texts)
        finally:
            plt.close(fig_default)
        fig = plot(
            cn_palette=palette,
            region_filter="all",
            regions_only=False,
            show_labels=True,
        )
        try:
            fig.canvas.draw()
            assert any("+" in text.get_text() for text in fig.axes[0].texts)
            assert len(fig.axes[0].get_yticklabels()) == len(calls.barcodes)
            # First heatmap retains the grey explicitly unassessed positions.
            colours = np.concatenate(
                [
                    v.get_facecolors()
                    for v in fig.axes[0].collections
                    if v.__class__.__name__ == "QuadMesh"
                ]
            )
            assert np.any(np.all(np.isclose(colours[:, :3], 0.87), axis=1))
        finally:
            plt.close(fig)
    sig_fig = result.plot_signals(region_filter="all", regions_only=False)
    try:
        sig_fig.canvas.draw()
        assert len(sig_fig.axes[0].get_yticklabels()) == len(calls.barcodes)
    finally:
        plt.close(sig_fig)


def test_symbols_colour_only_total_cn_and_reject_counts(calls):
    pairs = ((0, 0), (2, 0), (1, 1), (2, 1))
    colors = _palette(pairs, "cn_allele_symbols")
    np.testing.assert_array_equal(colors[1], colors[2])
    before = plt.get_fignums()
    with pytest.raises(ValueError, match="cn_palette"):
        calls.plot_summary(cn_palette="missing")
    from types import SimpleNamespace

    from barcodecnv.plotting.cn_plotting import validate_cn_palette

    with pytest.raises(ValueError, match="dual"):
        validate_cn_palette(SimpleNamespace(kind="counts"), "cn_allele_symbols")
    assert plt.get_fignums() == before


def test_ascn_overlay_labels_all_states_and_respects_mask(calls):
    from barcodecnv.plotting.cn_plotting import _symbols
    from barcodecnv.plotting.genomic_plot import genome_layout

    b = calls.prepared.bundle
    keep = calls.assessed[b.gene_markers]
    pairs = ((0, 0), (2, 2), (2, 1), (2, 0))
    state = np.repeat(np.arange(4)[:, None], len(keep), axis=1)
    fig, ax = plt.subplots()
    try:
        _symbols(ax, b, genome_layout(b.grid), keep, pairs, state, np.ones_like(state))
        assert {text.get_text() for text in ax.texts} == {"0+0", "2+2", "2+1", "2+0"}
        for text in ax.texts:
            row = text.get_position()[1]
            assert text.get_text() == "+".join(map(str, pairs[row]))
        ax.clear()
        _symbols(ax, b, genome_layout(b.grid), keep, pairs, state, np.zeros_like(state))
        assert not ax.texts
        ax.clear()
        _symbols(
            ax,
            b,
            genome_layout(b.grid),
            np.zeros_like(keep),
            pairs,
            state,
            np.ones_like(state),
        )
        assert not ax.texts
    finally:
        plt.close(fig)


def test_posterior_roundoff_does_not_break_palette_rendering(calls):
    p = np.zeros_like(calls.probabilities)
    p[:, ~calls.assessed] = np.nan
    state = next(i for i, s in enumerate(calls.model.states) if (s.h1, s.h2) == (2, 1))
    p[:, calls.assessed, state] = 1 + 1e-14
    result = replace(calls, probabilities=p)
    fig = result.plot_summary(cn_palette="cn_allele_symbols", region_filter="all")
    try:
        fig.canvas.draw()
    finally:
        plt.close(fig)


def test_cn_state_parsers_and_unified_discrete_palettes():
    from types import SimpleNamespace

    from barcodecnv.core.cn_states import (
        baseline_state_label,
        format_haplotype_label,
        is_loh_label,
        minor_allele_fraction,
        parse_cn_state,
        parse_haplotype_pair,
        parse_total_cn,
        state_label,
    )
    from barcodecnv.plotting.style import (
        DISCRETE_CN_COLORS,
        UNASSESSED_CN_COLOR,
        discrete_cn_color,
        discrete_cn_colors_list,
    )

    assert format_haplotype_label(1, 2) == "2+1"
    assert state_label(SimpleNamespace(h1=0, h2=2, total_cn=2), dual=True) == "2+0"
    assert state_label(SimpleNamespace(h1=0, h2=2, total_cn=2), dual=False) == "2"
    assert baseline_state_label(2, dual=True) == "1+1"
    assert baseline_state_label(3, dual=True) == "2+1"
    assert baseline_state_label(3, dual=False) == "3"

    assert parse_haplotype_pair("1+3") == (3, 1)
    assert parse_haplotype_pair(np.nan) is None
    assert minor_allele_fraction("2+1") == pytest.approx(1 / 3)
    assert minor_allele_fraction("0+0") == 0.5
    assert minor_allele_fraction("2") is None

    assert is_loh_label("1+0") is True
    assert is_loh_label("2+0") is True
    assert is_loh_label("0+0") is False
    assert is_loh_label("1+1") is False

    # Default loh_min_cn=2 hatches CN>=2 LOH without hatching hemizygous 1+0 losses.
    assert parse_cn_state("2+0") == (2, True)
    assert parse_cn_state("1+0") == (1, False)
    assert parse_cn_state("1+0", loh_min_cn=1) == (1, True)
    assert parse_cn_state("0+0", loh_min_cn=1) == (0, False)
    assert parse_cn_state("cn-loh", baseline_ploidy=3) == (3, True)
    assert parse_cn_state("loss", baseline_ploidy=3) == (2, False)
    assert parse_cn_state("gain", baseline_ploidy=3) == (4, False)
    assert parse_cn_state(None) == (None, False)
    assert parse_cn_state(float("nan")) == (None, False)
    assert parse_total_cn("2+1") == 3
    with pytest.raises(ValueError, match="cannot parse total copy number"):
        parse_total_cn("unparseable")

    assert discrete_cn_color(None) == UNASSESSED_CN_COLOR
    assert discrete_cn_color(2) == DISCRETE_CN_COLORS[2]
    assert discrete_cn_color(9) == DISCRETE_CN_COLORS[6]
    cols = discrete_cn_colors_list(8)
    assert len(cols) == 9
    assert cols[:7] == [DISCRETE_CN_COLORS[i] for i in range(7)]
    # CN=7 and CN=8 get monotonically darker reds.
    assert sum(cols[8]) < sum(cols[7])


def test_large_cohort_plot_heights_capped_and_block_labeled():
    """Regression: large cohorts cap figure heights and use clone-block y-labels."""
    from barcodecnv.plotting.genomic_plot import (
        barcode_panel_height,
        label_barcode_axis,
    )

    assert (
        barcode_panel_height(516, per_row=0.22, min_height=2.4, max_height=7.0) == 7.0
    )
    assert barcode_panel_height(
        17, per_row=0.22, min_height=2.4, max_height=7.0
    ) == pytest.approx(3.74)

    fig, ax = plt.subplots()
    groups = np.array([1] * 100 + [2] * 80 + [0] * 20)
    order = np.arange(200)
    bids = [f"B{i + 1}" for i in range(200)]
    cells = np.full(200, 5)
    label_barcode_axis(ax, order, groups, bids, cells)
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert len(labels) == 3
    assert "G1 (100 bc, 500 cells)" in labels[0]
    assert "G2 (80 bc, 400 cells)" in labels[1]
    assert "U (20 bc, 100 cells)" in labels[2]
    plt.close(fig)


@pytest.mark.parametrize("dual", [False, True])
def test_compact_plot_posteriors_match_marker_expansion(dual):
    from _helpers import source_calls

    from barcodecnv.core.cn_states import state_label
    from barcodecnv.plotting.genomic_plot import call_row_order

    calls = source_calls(dual=dual, regions=(("chr1", 0, 10_000_001),))
    result = api.group_clones(calls)
    compact = result._summary_posteriors()
    labels, post = result.barcode_segment_posteriors()
    expected = np.full_like(calls.probabilities, np.nan)
    keys = [state_label(s, dual=dual) for s in calls.model.states]
    for i, seg in enumerate(calls.segments.itertuples()):
        for s, label in enumerate(keys):
            expected[:, seg.marker_indices, s] = post[
                :, i, labels.index(label), None
            ] / keys.count(label)
    dense = replace(calls, probabilities=expected)
    np.testing.assert_equal(compact.probabilities[:, compact.index], expected)
    np.testing.assert_equal(compact.classes[:, compact.index], dense.classes)
    np.testing.assert_array_equal(
        call_row_order(calls, posteriors=compact), call_row_order(dense)
    )
    if dual:
        order = np.arange(len(calls.barcodes))[::-1]
        for a, b in zip(_encode(calls, order, compact), _encode(dense, order)):
            np.testing.assert_equal(a, b)
