"""Check plotted coordinates, not just whether a Figure is constructed."""

from types import SimpleNamespace

import numpy as np
import pytest
from _helpers import _synthetic_dual_bundle
from matplotlib import pyplot as plt

from barcodecnv import HaplotypeCNModelLarge, InferenceOptions, infer, with_reference
from barcodecnv.io.data import Grid
from barcodecnv.plotting.genomic_plot import (
    RegionLayout,
    genome_layout,
    interval_heatmap,
    label_genome_axis,
    marker_heatmap,
)
from barcodecnv.plotting.informativeness_plotting import plot_informativeness
from barcodecnv.plotting.style import styled


def test_gene_rich_chr19_does_not_expand_and_marker_spacing_is_physical():
    positions = [1_000_000, 101_000_000, 1_000_000, 2_000_000, 3_000_000]
    grid = Grid(("chr1", "chr1", "chr19", "chr19", "chr19"), positions, positions)
    layout = genome_layout(grid)
    fig, ax = plt.subplots()
    try:
        values = np.array([[1, 2, 3, 4, 5]])
        marker_heatmap(ax, values, grid, np.arange(5), layout)
        label_genome_axis(ax, layout)
        assert ax.get_xlim() == (0, (248956422 + 58617616) / 1e6)
        np.testing.assert_allclose(
            ax.get_xticks(), [248956422 / 2e6, (248956422 + 58617616 / 2) / 1e6]
        )
        # chr1's two sparse observations span 100 Mb, chr19's three span 2 Mb.
        first, second = [mesh.get_coordinates()[0, :, 0] for mesh in ax.collections]
        np.testing.assert_allclose(first, [0.999999, 50.9999995, 101])
        np.testing.assert_allclose(
            second, 248.956422 + np.array([0.999999, 1.4999995, 2.4999995, 3])
        )
        assert [t.get_text() for t in ax.get_xticklabels()] == ["1", "19"]
        np.testing.assert_array_equal(
            np.concatenate([m.get_array() for m in ax.collections], axis=1), values
        )
    finally:
        plt.close(fig)


def test_coincident_genes_share_one_interval_with_mean_value():
    grid = Grid(("chr1", "chr1"), [1, 101], [1, 101])
    fig, ax = plt.subplots()
    try:
        marker_heatmap(ax, [[2, 4, 8]], grid, [0, 0, 1], genome_layout(grid))
        np.testing.assert_array_equal(ax.collections[0].get_array(), [[3, 8]])
        np.testing.assert_allclose(
            ax.collections[0].get_coordinates()[0, :, 0], np.array([0, 50.5, 101]) / 1e6
        )
    finally:
        plt.close(fig)


def test_haplotype_bins_keep_physical_width_and_uncovered_gaps():
    fig, ax = plt.subplots()
    try:
        mesh = interval_heatmap(
            ax,
            [[0.5, -0.5]],
            ["chr1", "chr1"],
            [0, 20_000_000],
            [2_000_000, 22_000_000],
            {"chr1": (0, 100_000_000)},
        )
        np.testing.assert_array_equal(mesh.get_coordinates()[0, :, 0], [0, 2, 20, 22])
        np.testing.assert_array_equal(mesh.get_array().mask, [[False, True, False]])
        np.testing.assert_array_equal(mesh.get_array().compressed(), [0.5, -0.5])
        assert ax.get_xlim() == (0, 100)
    finally:
        plt.close(fig)


def test_custom_assembly_requires_explicit_valid_lengths():
    grid = Grid(("chr1",), [200], [200])
    with pytest.raises(ValueError, match="provide chromosome_sizes"):
        genome_layout(grid, genome="custom")
    with pytest.raises(ValueError, match="exceed chromosome size"):
        genome_layout(grid, chromosome_sizes={"1": 100})
    assert genome_layout(grid, genome="custom", chromosome_sizes={"1": 1000}) == {
        "chr1": (0, 1000)
    }


def test_compact_regions_remove_gaps_and_clip_hf_to_the_same_coordinates():
    from barcodecnv.plotting.genomic_plot import RegionLayout

    grid = Grid(("chr1",) * 5, [1, 101, 201, 901, 1001], [1, 101, 201, 901, 1001])
    selected = np.array([True, True, False, True, True])
    layout = RegionLayout(grid, selected)
    fig, axs = plt.subplots(2)
    try:
        marker_heatmap(axs[0], [[1, 2, 99, 3, 4]], grid, np.arange(5), layout)
        interval_heatmap(axs[1], [[0.4]], ["chr1"], [0], [1001], layout)
        for ax in axs:
            assert ax.get_xlim() == (0, 202 / 1e6)
        values = np.concatenate([a.get_array().ravel() for a in axs[0].collections])
        assert 99 not in values
        np.testing.assert_equal(values, [1, 2, 3, 4])
        assert len(axs[1].collections) == 2
        label_genome_axis(axs[0], layout)
        assert "omitted gaps" in axs[0].get_xlabel()
    finally:
        plt.close(fig)


def test_genome_layout_with_fallback_synthetic_mitochondrial_and_single_chrom():
    from barcodecnv.plotting.genomic_plot import genome_layout_with_fallback

    # Known GRCh38 contigs plus chrM: exclude_mitochondrial strips chrM cleanly.
    hg38_grid = Grid(("chr1", "chrM", "chr2"), [100, 50, 200], [1000, 500, 2000])
    filtered = genome_layout_with_fallback(hg38_grid, exclude_mitochondrial=True)
    assert list(filtered) == ["chr1", "chr2"]
    assert filtered["chr2"][0] == filtered["chr1"][1]

    single = genome_layout_with_fallback(hg38_grid, chromosome="chr2")
    assert single == {"chr2": (0, filtered["chr2"][1])}
    with pytest.raises(ValueError, match="no assessed intervals"):
        genome_layout_with_fallback(hg38_grid, chromosome="chr9")

    # Synthetic contigs fall back to observed grid + segment extents.
    synth = Grid(("contigA", "contigB"), [10, 20], [500, 800])
    fallback = genome_layout_with_fallback(
        synth,
        segment_chroms=["contigA", "contigB"],
        segment_ends=[1200, 600],
    )
    assert fallback == {"contigA": (0, 1200), "contigB": (1200, 800)}


def test_region_layout_merges_narrow_holes_and_all_filter_uses_genome_axis():
    grid = Grid(
        ("chr1",) * 6,
        [1_000_000, 1_500_000, 2_000_000, 2_500_000, 15_000_000, 15_500_000],
        [1_100_000, 1_600_000, 2_100_000, 2_600_000, 15_100_000, 15_600_000],
    )
    # Index 2 is a 1 Mb unexpressed-gene hole; index 3->4 is a 12.4 Mb real gap
    selected = np.array([True, True, False, True, True, True])
    strict = RegionLayout(grid, selected)
    assert (
        len(strict.segments) == 2
    )  # splits at index 2 only (3 and 4 are adjacent in used)
    merged = RegionLayout(grid, selected, min_gap_bp=5_000_000)
    assert len(merged.segments) == 1
    # Narrow hole at index 2 is merged; 12.4 Mb gap between 3 and 4 is kept as a single span
    # only if unselected — check splitting on an unselected 12 Mb gap explicitly:
    grid2 = Grid(
        ("chr1",) * 5,
        [1_000_000, 1_500_000, 2_000_000, 10_000_000, 20_000_000],
        [1_100_000, 1_600_000, 2_100_000, 10_100_000, 20_100_000],
    )
    sel2 = np.array([True, False, True, False, True])
    merged2 = RegionLayout(grid2, sel2, min_gap_bp=5_000_000)
    # 1.1M->2.0M gap (0.9M < 5M) merged; 2.1M->20.0M gap (17.9M >= 5M) split!
    assert len(merged2.segments) == 2

    # Whole-genome plot_signals(region_filter="all") uses chromosome labels, not RegionLayout
    prep = with_reference(_synthetic_dual_bundle(seed=106), "self")
    res = infer(
        prep,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            shared_phase=False, search_threads=2, likelihood_threads=2
        ),
    )
    fig = res.plot_signals(region_filter="all", regions_only=True)
    try:
        assert "Chromosome" in fig.axes[0].get_xlabel()
    finally:
        plt.close(fig)


def test_symmetric_limits_robust_quantile_excludes_chrmt_outlier():
    from barcodecnv.plotting.plotting import _symmetric_limits

    rng = np.random.default_rng(0)
    nuclear = rng.normal(0.0, 0.12, size=(10, 500))
    chrmt = np.full((10, 5), 1.5)
    vals = np.hstack([nuclear, chrmt])
    mask = np.array([True] * 500 + [False] * 5)
    full = _symmetric_limits(vals)
    robust = _symmetric_limits(vals, mask=mask, quantile=0.995)
    assert full["vmax"] == pytest.approx(1.5)
    assert 0.25 < robust["vmax"] < 0.45


def test_signals_default_symmetric_hf_and_rdbu_expression():
    from dataclasses import replace

    import matplotlib.pyplot as plt

    from barcodecnv.prep.evidence import prepared_from_bundle

    bundle = _synthetic_dual_bundle(seed=107).bundle
    empty = replace(
        bundle, reference_fractions=np.zeros_like(bundle.reference_fractions)
    )
    prep = with_reference(prepared_from_bundle(empty), "self")
    res = infer(
        prep,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            shared_phase=False, search_threads=2, likelihood_threads=2
        ),
    )
    fig = res.plot_signals()
    try:
        titles = [ax.get_title(loc="left") for ax in fig.axes]
        fig.canvas.draw()
        assert len(fig.axes) == 9
        assert titles[-1].startswith("Clonal gene-detection")
        assert titles[3].startswith("Phase-adjusted HF")
        assert (
            fig.axes[3].collections[0].get_array().shape
            == fig.axes[2].collections[0].get_array().shape
        )
        assert titles[0].startswith("Self-centred expression")
        assert titles[1].startswith("Model-adjusted expression")
        for ax in fig.axes[:2]:
            assert ax.collections[0].get_clim() == (-1, 1)
            assert ax.collections[0].get_cmap().name == "RdBu_r"
        assert fig.axes[2].collections[0].get_array().ndim == 3
        assert "faded to grey" in titles[2]
    finally:
        plt.close(fig)
    fig_raw = res.plot_signals(hf_fade_depth=None)
    try:
        for ax in fig_raw.axes[2:4]:
            assert ax.collections[0].get_cmap().name == "hf_symmetric"
        for a, b in zip(
            fig_raw.axes[2].collections, fig_raw.axes[3].collections, strict=True
        ):
            np.testing.assert_array_equal(a.get_coordinates(), b.get_coordinates())
            np.testing.assert_array_equal(
                np.ma.getmaskarray(a.get_array()), np.ma.getmaskarray(b.get_array())
            )
    finally:
        plt.close(fig_raw)


def test_signals_external_ref_keeps_both_panels_and_xx_hides_chry_with_sex_title():
    from barcodecnv.core.provenance import ReferenceProvenance, SexProvenance
    from barcodecnv.io.bundle import CellBundle
    from barcodecnv.io.data import Loci
    from barcodecnv.prep.evidence import prepared_from_bundle, with_sex_info

    # The external comparison supplements the self-centred and adjusted views.
    prep_ext = _synthetic_dual_bundle(seed=108)
    res_ext = infer(
        prep_ext,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            reference_mode="external",
            shared_phase=False,
            search_threads=2,
            likelihood_threads=2,
        ),
    )
    fig_ext = res_ext.plot_signals()
    try:
        titles = [ax.get_title(loc="left") for ax in fig_ext.axes]
        assert "external reference" in titles[0]
        assert "Self-centred" in titles[1]
        assert any("Model-adjusted expression" in t for t in titles)
        assert any("Observed haplotype fraction" in t for t in titles)
    finally:
        plt.close(fig_ext)

    # XX donor omits chrY from plot_signals (both layout and xticks) and shows sex in suptitle.
    from scipy.sparse import csc_matrix

    starts = np.array([1_000_000, 5_000_000, 10_000_000, 1_500_000], dtype=np.int64)
    grid = Grid(("chr1", "chr1", "chr1", "chrY"), starts, starts + 50_000)
    cell_ids = tuple(f"C{i:02d}" for i in range(12))
    barcode_labels = tuple(f"BC{b}" for b in np.repeat(np.arange(4), 3))
    rng = np.random.default_rng(109)
    expr = csc_matrix(rng.poisson(40, size=(4, 12)), dtype=np.float64)
    expr[3, :] = 20.0  # Stray chrY count that XX plot_signals must still exclude
    libs = np.full(12, 10_000.0)
    bundle = CellBundle(
        grid=grid,
        gene_ids=("G1", "G2", "G3", "GY"),
        gene_markers=np.arange(4, dtype=np.int64),
        cell_ids=cell_ids,
        barcode_labels=barcode_labels,
        expression=expr,
        libraries=libs,
        loci=Loci(
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=float),
        ),
        h1=csc_matrix((0, 12), dtype=np.float64),
        h2=csc_matrix((0, 12), dtype=np.float64),
        het=np.empty(0, dtype=np.float64),
        reference_fractions=np.array([0.004, 0.004, 0.004, 0.0]),
    )
    prep_xx = prepared_from_bundle(bundle, kind="counts", genome="hg38")
    prep_xx = prep_xx._update_provenance(
        shared={
            "reference": ReferenceProvenance(
                source="cohort_self_reference",
                kind="cohort_self_reference",
                pseudocount=0.05,
                profile={"G1": 0.004, "G2": 0.004, "G3": 0.004, "GY": 0.0},
            ).to_dict()
        }
    )
    prep_xx = with_sex_info(prep_xx, SexProvenance(karyotype="XX", sex_option="auto"))
    res_xx = infer(
        prep_xx,
        options=InferenceOptions(
            reference_mode="self", search_threads=1, likelihood_threads=1, sex="female"
        ),
    )
    # Attach inferred sex option for suptitle check via with_sex_info (options.sex="female" sets sex_option="female").
    res_xx_inferred = res_xx.with_prepared(
        with_sex_info(prep_xx, SexProvenance(karyotype="XX", sex_option="auto"))
    )
    from dataclasses import replace as dc_replace

    res_xx_inferred = dc_replace(
        res_xx_inferred,
        calls=dc_replace(
            res_xx_inferred.calls,
            metadata={
                **res_xx_inferred.calls.metadata,
                "sex": SexProvenance(karyotype="XX", sex_option="auto").to_dict(),
            },
        ),
    )
    fig_xx = res_xx_inferred.plot_signals(regions_only=False)
    try:
        xticklabels = [t.get_text() for t in fig_xx.axes[0].get_xticklabels()]
        assert "1" in xticklabels
        assert "Y" not in xticklabels
        assert "chrY" not in xticklabels
        assert "sex XX (inferred)" in fig_xx._suptitle.get_text()
    finally:
        plt.close(fig_xx)


def test_signals_self_ref_minority_expressed_genes_render_finite():
    from scipy.sparse import csc_matrix

    from barcodecnv.core.provenance import ReferenceProvenance
    from barcodecnv.io.bundle import CellBundle
    from barcodecnv.io.data import Loci
    from barcodecnv.prep.evidence import prepared_from_bundle, with_self_reference

    # 8 barcodes, 60 genes expressed in only 2-3 of 8 barcodes (<50%, so unregularized median == 0).
    b_cnt, g_cnt, cells_per_bc = 8, 60, 4
    c_cnt = b_cnt * cells_per_bc
    starts = np.linspace(1_000_000, 60_000_000, g_cnt, dtype=np.int64)
    grid = Grid(("chr1",) * g_cnt, starts, starts + 50_000)
    barcode_labels = tuple(f"BC{b}" for b in np.repeat(np.arange(b_cnt), cells_per_bc))
    cell_ids = tuple(f"C{i:03d}" for i in range(c_cnt))
    mat = np.zeros((g_cnt, c_cnt), dtype=np.float64)
    for gi in range(g_cnt):
        active_bcs = [(gi + k) % b_cnt for k in range(3)]
        for bc in active_bcs:
            mat[gi, bc * cells_per_bc : (bc + 1) * cells_per_bc] = 10.0
    bundle = CellBundle(
        grid=grid,
        gene_ids=tuple(f"G{i:03d}" for i in range(g_cnt)),
        gene_markers=np.arange(g_cnt, dtype=np.int64),
        cell_ids=cell_ids,
        barcode_labels=barcode_labels,
        expression=csc_matrix(mat),
        libraries=np.full(c_cnt, 10_000.0),
        loci=Loci(
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=float),
        ),
        h1=csc_matrix((0, c_cnt), dtype=np.float64),
        h2=csc_matrix((0, c_cnt), dtype=np.float64),
        het=np.empty(0, dtype=np.float64),
        reference_fractions=np.full(g_cnt, 0.01),
    )
    prep = with_self_reference(
        prepared_from_bundle(bundle, kind="counts", genome="hg38")
    )
    assert isinstance(prep.counts_evidence.reference_provenance, ReferenceProvenance)
    res = infer(
        prep,
        options=InferenceOptions(
            reference_mode="self", search_threads=1, likelihood_threads=1
        ),
    )
    fig = res.plot_signals(regions_only=False)
    try:
        assert (
            len(fig.axes) == 7
        )  # Preserved external, self, adjusted, colour bars and detection
        assert "comparison only" in fig.axes[0].get_title(loc="left")
        for ax in fig.axes[:3]:
            arr = ax.collections[0].get_array()
            assert np.isfinite(np.asarray(arr)).all()
            assert ax.collections[0].get_clim() == (-1, 1)
    finally:
        plt.close(fig)


def test_plotting_styled_closes_figures_on_error_and_informativeness_alignment():
    @styled(grid=False)
    def _failing_plot():
        plt.subplots()
        raise RuntimeError("boom")

    before = set(plt.get_fignums())
    with pytest.raises(RuntimeError, match="boom"):
        _failing_plot()
    assert set(plt.get_fignums()) == before

    ev = SimpleNamespace(
        barcodes=("B1", "B2"),
        chromosomes=("chr1",),
        starts=np.array([0]),
        ends=np.array([100]),
        informativeness=np.ones((2, 1)),
    )
    bad_calls = SimpleNamespace(
        barcodes=("B2", "B1"),
        barcode_ids=("B2", "B1"),
        barcode_cell_counts=np.array([5, 5]),
        assessed=np.array([True]),
    )
    with pytest.raises(ValueError, match="barcodes disagree"):
        plot_informativeness(ev, calls=bad_calls)


def test_plotting_edge_cases_nested_genes_cn_colors_symbolic_states_and_snapshot_order(
    tmp_path, monkeypatch
):
    """Nested genes, >5/1-class _cn_colors, NaN null scores, symbolic states, and snapshot-before-plots."""
    from types import SimpleNamespace

    import matplotlib.pyplot as plt

    from barcodecnv.plotting.clone_state_plotting import _state_total_and_loh
    from barcodecnv.plotting.genomic_plot import genome_layout, marker_heatmap
    from barcodecnv.plotting.plotting import _cn_colors, plot_signal

    # 1. marker_heatmap handles nested GENCODE spans ([100, 500] followed by [200, 220])
    nested_grid = SimpleNamespace(
        chrom=("chr1", "chr1", "chr1"),
        start=np.array([100, 200, 600], dtype=np.int64),
        end=np.array([500, 220, 700], dtype=np.int64),
    )
    layout = genome_layout(nested_grid)
    fig, ax = plt.subplots()
    try:
        marker_heatmap(
            ax, np.array([[1.0, 2.0, 3.0]]), nested_grid, np.array([0, 1, 2]), layout
        )
    finally:
        plt.close(fig)

    # 2. _cn_colors handles >5 classes and 1 class without IndexError or NaN
    p7 = np.zeros((2, 3, 7), dtype=float)
    p7[:, :, 6] = 1.0
    rgb7 = _cn_colors(p7)
    assert rgb7.shape == (2, 3, 3) and np.isfinite(rgb7).all()

    p1 = np.ones((2, 3, 1), dtype=float)
    rgb1 = _cn_colors(p1)
    assert rgb1.shape == (2, 3, 3) and np.isfinite(rgb1).all()

    # 3. plot_signal handles NaN/Inf in null_scores without crashing ax.hist
    sig_stub = SimpleNamespace(
        null_scores=np.array([[np.nan], [np.inf], [1.0], [2.0]]),
        scores=SimpleNamespace(joint=1.5),
        pvalue=0.25,
    )
    fig_s = plot_signal(sig_stub)
    plt.close(fig_s)

    # 4. _state_total_and_loh handles symbolic and NaN states cleanly
    st = np.array([["loss", "neutral", "gain", None, np.nan, "2+0"]], dtype=object)
    tot, loh = _state_total_and_loh(st, is_dual=True, baseline_ploidy=2)
    assert list(tot[0]) == [1, 2, 3, -1, -1, 2]
    assert list(loh[0]) == [False, False, False, False, False, True]

    # 5. CloneGroupingResult.save() never writes a false summary.json claiming snapshot="written" if plots fail
    from _helpers import source_calls

    import barcodecnv as bc

    calls = source_calls(dual=False)
    grp = bc.group_clones(calls, options=bc.SubclonalMixtureOptions(restarts=1))
    monkeypatch.setattr(
        grp,
        "plot_summary",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("plot boom")),
    )
    out = tmp_path / "plot_fail_save"
    with pytest.raises(RuntimeError, match="plot boom"):
        grp.save(out, plots=True, snapshot=True)
    # Neither snapshot nor false summary.json is published when plotting fails!
    assert not (out / "snapshot" / "stage.json").exists()
    assert not (out / "summary.json").exists()


def test_region_detail_plot_interactive_vs_bulk_export_and_cli_backend(tmp_path):
    """Public plot_subclonal_region registers with pyplot; bulk export stays manager-free; CLI respects MPLBACKEND."""
    import os
    import subprocess
    import sys

    from _helpers import source_calls

    import barcodecnv as bc
    from barcodecnv.plotting.region_detail_plotting import save_subclonal_region_plots

    calls = source_calls(dual=False)
    grp = bc.group_clones(calls, options=bc.SubclonalMixtureOptions(restarts=1))

    # Public interactive call registers a pyplot figure (manager present)
    before = set(plt.get_fignums())
    fig = grp.plot_subclonal_region("R001")
    try:
        assert set(plt.get_fignums()) - before
        assert fig.canvas.manager is not None
    finally:
        plt.close(fig)

    # Bulk export renders manager-free on FigureCanvasAgg without registering pyplot figures
    before_bulk = set(plt.get_fignums())
    written = save_subclonal_region_plots(grp, tmp_path / "regions", ["R001"])
    assert len(written) == 1 and written[0].exists()
    assert set(plt.get_fignums()) == before_bulk

    # Fresh subprocess checks for CLI backend selection (default Agg, honour explicit MPLBACKEND)
    base_env = {k: v for k, v in os.environ.items() if k != "MPLBACKEND"}
    probe = (
        "import matplotlib; "
        "from barcodecnv.cli import _ensure_headless_matplotlib; "
        "_ensure_headless_matplotlib(); "
        "print(matplotlib.get_backend().lower())"
    )
    default_out = subprocess.check_output(
        [sys.executable, "-c", probe], env=base_env, text=True
    ).strip()
    assert default_out == "agg"

    svg_env = {**base_env, "MPLBACKEND": "svg"}
    svg_out = subprocess.check_output(
        [sys.executable, "-c", probe], env=svg_env, text=True
    ).strip()
    assert svg_out == "svg"


def test_rna_adjustment_is_independent_of_clone_calls(monkeypatch):
    result = infer(
        with_reference(_synthetic_dual_bundle(seed=107), "self"),
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            shared_phase=False, search_threads=2, likelihood_threads=2
        ),
    )
    from barcodecnv.core.numerics import rna_drift
    from barcodecnv.grouping.nuisance import estimate_nuisance

    expected = estimate_nuisance(result)
    monkeypatch.setattr(result, "groups", np.array([1, 1, 2, 2, 0, 0]))
    monkeypatch.setitem(result.metadata, "drift_floors", {"chr1": [0.02] * 6})
    calibrate = rna_drift.calibrate_drift

    def check_drift(*args, **kwargs):
        assert kwargs.get("floors") is None
        return calibrate(*args, **kwargs)

    monkeypatch.setattr(rna_drift, "calibrate_drift", check_drift)

    def forbidden(*args, **kwargs):
        pytest.fail("RNA adjustment must not use clone calls or allele evidence")

    monkeypatch.setattr(result, "_resolve_derived_states", forbidden)
    monkeypatch.setattr(
        "barcodecnv.grouping.segment_evidence.compute_allele_channel", forbidden
    )
    np.testing.assert_allclose(estimate_nuisance(result), expected)
    fig = result.plot_signals(region_filter="all")
    try:
        for ax in fig.axes[:2]:
            assert ax.collections[0].get_array().count() > 0
    finally:
        plt.close(fig)


def test_signals_show_rejected_external_reference_after_fallback():
    from barcodecnv.grouping.nuisance import external_fractions

    prep = _synthetic_dual_bundle(seed=111, bad_external_ref=True)
    result = infer(
        prep,
        options=InferenceOptions(
            shared_phase=False, search_threads=1, likelihood_threads=1
        ),
    )
    assert result.metadata["reference_mode_used"] == "self_fallback"
    np.testing.assert_allclose(
        external_fractions(result.calls.prepared), prep.bundle.reference_fractions
    )
    fig = result.plot_signals(region_filter="all")
    try:
        assert "comparison only" in fig.axes[0].get_title(loc="left")
        assert "Self-centred" in fig.axes[1].get_title(loc="left")
        assert not np.allclose(
            fig.axes[0].collections[0].get_array(),
            fig.axes[1].collections[0].get_array(),
        )
    finally:
        plt.close(fig)


def test_detection_curve_recovers_shared_gain_and_loss_without_reference():
    from dataclasses import replace

    from _helpers import _synthetic_clonal_hmm_bundle

    from barcodecnv.calling.clonal_hmm import detection_dosage

    bundle = _synthetic_clonal_hmm_bundle(dual=False).bundle
    values = detection_dosage(bundle)
    chrom = np.asarray(bundle.grid.chrom)[bundle.gene_markers]
    assert np.nanmedian(values[chrom == "chr3"][-30:]) > 1.2
    assert np.nanmedian(values[chrom == "chr17"][:30]) < 0.8
    altered = replace(
        bundle, reference_fractions=np.zeros_like(bundle.reference_fractions)
    )
    np.testing.assert_allclose(detection_dosage(altered), values)
