"""Tests for unrooted F81 clone-tree visualization."""

from types import SimpleNamespace

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from barcodecnv.plotting.tree_plotting import plot_clone_tree

matplotlib.use("Agg")


def _sample_5clone():
    edges = pd.DataFrame(
        [
            dict(
                parent=6,
                child=1,
                parent_is_observed=False,
                child_is_observed=True,
                expected_events=2.1,
                reset_probability=0.025,
            ),
            dict(
                parent=6,
                child=2,
                parent_is_observed=False,
                child_is_observed=True,
                expected_events=1.4,
                reset_probability=0.017,
            ),
            dict(
                parent=6,
                child=5,
                parent_is_observed=False,
                child_is_observed=True,
                expected_events=4.8,
                reset_probability=0.055,
            ),
            dict(
                parent=2,
                child=3,
                parent_is_observed=True,
                child_is_observed=True,
                expected_events=1.1,
                reset_probability=0.013,
            ),
            dict(
                parent=2,
                child=4,
                parent_is_observed=True,
                child_is_observed=True,
                expected_events=2.7,
                reset_probability=0.032,
            ),
        ]
    )
    groups = pd.DataFrame(
        [
            dict(barcode="B01", group=1, cells=120, status="assigned", clade="1"),
            dict(barcode="B02", group=2, cells=110, status="assigned", clade="2"),
            dict(barcode="B03", group=3, cells=90, status="assigned", clade="3"),
            dict(barcode="B04", group=4, cells=75, status="assigned", clade="4"),
            dict(barcode="B05", group=5, cells=55, status="assigned", clade="5"),
            dict(barcode="B06", group=0, cells=4, status="clade", clade="2,3,4"),
            dict(barcode="B07", group=0, cells=2, status="abstained", clade=""),
        ]
    )
    rows = []
    for rid, chrom, span_mb, alt_clones, state in (
        ("R1", "chr1", 140, {5}, "2+1"),
        ("R2", "chr7", 110, {5}, "2+0"),
        ("R3", "chr10", 45, {5}, "1+0"),
        ("R4", "chr17", 30, {5}, "2+1"),
        ("R5", "chr4", 90, {2, 3, 4}, "2+1"),
    ):
        for g in (1, 2, 3, 4, 5):
            rows.append(
                dict(
                    group=g,
                    region_id=rid,
                    chromosome=chrom,
                    start=1_000_000,
                    end=1_000_000 + int(span_mb * 1e6),
                    state=state if g in alt_clones else "1+1",
                )
            )
    cs = SimpleNamespace(table=lambda: pd.DataFrame(rows))
    result = SimpleNamespace(
        kind="dual",
        tree_edges_table=lambda: edges,
        groups_table=lambda: groups,
        call_clone_states=lambda: cs,
    )
    return result, cs


def test_plot_clone_tree_shows_span_sorted_events_clades_and_abstained():
    result, _ = _sample_5clone()
    fig = plot_clone_tree(result, max_branch_events=2)
    try:
        texts = [t.get_text() for t in fig.axes[0].texts] + [
            t.get_text() for t in fig.texts
        ]
        joined = "\n".join(texts)
        # Largest two events on G5 branch shown with (+2) overflow
        assert "chr1 2+1/1+1" in joined
        assert "chr7 2+0/1+1 (+2)" in joined
        assert "chr17" not in joined
        # Clade-placed barcode and abstained footer present
        assert "clade {G2, G3, G4}" in joined
        assert "Abstained: 1 barcode (2 cells)" in joined
    finally:
        plt.close(fig)


def test_plot_clone_tree_show_events_false_and_2clone_hides_steiner():
    edges = pd.DataFrame(
        [
            dict(
                parent=1,
                child=2,
                parent_is_observed=True,
                child_is_observed=True,
                expected_events=2.6,
                reset_probability=0.04,
            )
        ]
    )
    groups = pd.DataFrame(
        [
            dict(barcode="BC1", group=1, cells=80, status="assigned", clade="1"),
            dict(barcode="BC2", group=2, cells=50, status="assigned", clade="2"),
        ]
    )
    result = SimpleNamespace(
        kind="counts",
        tree_edges_table=lambda: edges,
        groups_table=lambda: groups,
    )
    fig = plot_clone_tree(result, show_events=False)
    try:
        legend_labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        assert legend_labels == ["Observed clone"]
        texts = [t.get_text() for t in fig.axes[0].texts]
        assert "2.6 ev" in texts
    finally:
        plt.close(fig)


def test_plot_clone_tree_rejects_empty_tree_and_negative_event_cap():
    empty = SimpleNamespace(
        kind="counts",
        tree_edges_table=lambda: pd.DataFrame(
            columns=[
                "parent",
                "child",
                "parent_is_observed",
                "child_is_observed",
                "expected_events",
                "reset_probability",
            ]
        ),
        groups_table=lambda: pd.DataFrame(
            [dict(barcode="BC1", group=1, cells=50, status="assigned", clade="1")]
        ),
    )
    with pytest.raises(ValueError, match="at least two clones"):
        plot_clone_tree(empty)

    result, _ = _sample_5clone()
    with pytest.raises(ValueError, match="nonnegative"):
        plot_clone_tree(result, max_branch_events=-1)
