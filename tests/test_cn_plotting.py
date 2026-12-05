"""Allele-aware display must preserve orientation symmetry and missing regions."""

from dataclasses import replace

import numpy as np
import pytest
from matplotlib import pyplot as plt
from test_ploidy_voting import constant_bundle

from barcodecnv import api
from barcodecnv.calling.model import Parameters
from barcodecnv.io.evidence import prepared_from_bundle
from barcodecnv.io.stages import DualCloneGroupingResult
from barcodecnv.plotting.cn_plotting import CN_PALETTES, _encode, _palette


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
    sig_fig = result.plot_signals(
        cn_palette=palette, region_filter="all", regions_only=False
    )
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
