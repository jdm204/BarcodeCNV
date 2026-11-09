from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_matrix
from test_cli import example_bundle
from test_discovery import constant_bundle
from test_event_evidence import discovery, small_options
from test_regional import discovery as call_discovery

from barcodecnv import api
from barcodecnv.workspaces import DepthParameters


def _append_zero_genes(bundle):
    """Add rows inside windows, beyond chromosome ends, and on a new chromosome."""
    from scipy.sparse import vstack

    from barcodecnv import Grid

    additions = [("chr1", p) for p in range(500_000, 20_000_000, 1_000_000)]
    additions += [("chr1", 80_000_000), ("chr4", 100_000_000)]
    coordinates = list(zip(bundle.grid.chrom, bundle.grid.start, bundle.grid.end))
    coordinates += [(chrom, pos, pos) for chrom, pos in additions]
    order = sorted(range(len(coordinates)), key=coordinates.__getitem__)
    remap = np.argsort(order)
    grid = Grid(*zip(*(coordinates[i] for i in order)))
    markers = np.r_[bundle.gene_markers, np.arange(len(bundle.grid), len(grid))]
    genes = np.argsort(remap[markers])
    ids = bundle.gene_ids + tuple(f"zero-{i}" for i in range(len(additions)))
    expression = vstack(
        [bundle.expression, csc_matrix((len(additions), len(bundle.cell_ids)))],
        format="csc",
    )
    return replace(
        bundle,
        grid=grid,
        loci=replace(bundle.loci, marker=remap[bundle.loci.marker]),
        gene_ids=tuple(ids[i] for i in genes),
        gene_markers=remap[markers][genes],
        reference_fractions=np.r_[bundle.reference_fractions, np.zeros(len(additions))][
            genes
        ],
        expression=expression[genes],
    )


def test_gene_contributions_and_deletions_identify_single_driver():
    b = example_bundle()
    counts = np.full(b.expression.shape, 20)
    counts[0, b.membership < 4] = 200
    prepared = api.prepared_from_bundle(replace(b, expression=csc_matrix(counts)))
    r = api.region_report(prepared, ("chr1", 0, 21_000_000), flank_bp=0)
    genes = r.tables["genes"].set_index("gene")
    assert genes.loc["g0", "contrast_contribution"] == pytest.approx(1)
    assert genes.contrast_contribution.sum() == pytest.approx(1)
    assert genes.loc["g0", "leave_one_gene_retention"] == pytest.approx(0, abs=1e-12)
    removed = r.tables["gene_removal"].query("removed_genes == 1")
    np.testing.assert_allclose(removed.log2_relative, 0, atol=1e-12)
    assert "calls" not in r.tables


def test_report_gene_math_invariant_to_zero_rows_and_input_unchanged():
    b = example_bundle()
    a = api.prepared_from_bundle(b)
    z = api.prepared_from_bundle(_append_zero_genes(b))
    original = a.bundle
    x = api.region_report(a, ("chr1", 0, 21_000_000), flank_bp=0)
    y = api.region_report(z, ("chr1", 0, 21_000_000), flank_bp=0)
    cols = [
        "gene",
        "contrast_contribution",
        "leave_one_gene_retention",
        "leave_one_gene_delta_rms",
    ]
    pd.testing.assert_frame_equal(
        x.tables["genes"][cols],
        y.tables["genes"].query("total_counts > 0")[cols].reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        x.tables["expression_bins"], y.tables["expression_bins"]
    )
    pd.testing.assert_frame_equal(
        x.tables["smoothed_expression"], y.tables["smoothed_expression"]
    )
    assert a.bundle is original


def test_smoothed_expression_matches_existing_transform_before_cropping():
    from barcodecnv.smoothing import infercnv_smoothing

    b = example_bundle()
    prepared = api.prepared_from_bundle(b)
    counts = np.column_stack(
        [
            np.asarray(b.expression[:, b.membership == j].sum(axis=1)).ravel()
            for j in range(len(b.barcodes))
        ]
    )
    libraries = np.array(
        [b.libraries[b.membership == j].sum() for j in range(len(b.barcodes))]
    )
    reference = np.median(counts / libraries, axis=1)
    reference *= np.median(counts.sum(axis=0)) / reference.sum()
    expected = infercnv_smoothing(
        counts, np.asarray(b.grid.chrom)[b.gene_markers], reference=reference
    )
    full = api.region_report(prepared, ("chr1", 0, 21_000_000), flank_bp=0)
    narrow = api.region_report(prepared, ("chr1", 0, 5_000_000), flank_bp=0)
    for report in [full, narrow]:
        table = report.tables["smoothed_expression"]
        assert not table.empty
        for row in table.itertuples():
            assert row.smoothed_log2 == pytest.approx(
                expected[b.gene_ids.index(row.gene), b.barcodes.index(row.barcode)]
            )


def test_gene_annotation_queries_and_coordinates():
    p = api.prepared_from_bundle(example_bundle())
    a = pd.DataFrame(
        {
            "gene": ["g0"],
            "gene_name": ["IRF4"],
            "chromosome": ["chr1"],
            "start": [900_001],
            "end": [1_100_000],
        }
    )
    r = api.region_report(p, "IRF4", genes=a, flank_bp=0)
    assert (r.metadata["start"], r.metadata["end"]) == (900_000, 1_100_000)
    assert r.tables["genes"].gene.tolist() == ["g0"]
    with pytest.raises(ValueError, match="exactly one"):
        api.region_report(
            p,
            "IRF4",
            genes=pd.concat([a, a.assign(gene="g1", start=5_000_000, end=6_000_000)]),
        )
    with pytest.raises(ValueError, match="symbols require"):
        api.region_report(p, "IRF4")
    assert api.region_report(p, "chr1:900,000-1,100,000").metadata["start"] == 900_000


def test_stage_aware_assessment_selection_and_calls_do_not_fit(monkeypatch):
    a = api.assess_events(discovery(), options=small_options())
    selection = api.select_events(a, method="all")
    calls = api.call_regions(
        call_discovery(),
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0.1),
    )

    def forbidden(*args, **kwargs):
        pytest.fail("reporting triggered analysis")

    monkeypatch.setattr(api, "call_regions", forbidden)
    monkeypatch.setattr(api, "assess_events", forbidden)
    r = api.region_report(selection, ("chr1", 0, 21_000_000), flank_bp=0)
    assert r.tables["candidates"].selected.all()
    r = api.region_report(calls, ("chr1", 0, 21_000_000), flank_bp=0)
    assert len(r.tables["calls"]) == 16
    assert r.metadata["has_calls"]
    assert r.tables["calls"].state_probability.between(0, 1).all()
    empty = api.region_report(calls, ("chr3", 0, 21_000_000), flank_bp=0)
    assert empty.tables["calls"].empty


def test_prepared_only_alleles_preserve_depth_without_inventing_shared_phase():
    b = constant_bundle(dual=True)
    r = api.region_report(
        api.prepared_from_bundle(b), ("chr1", 0, 21_000_000), flank_bp=0
    )
    sites = r.tables["allele_sites"]
    bins = r.tables["allele_bins"]
    assert bins.observations.sum() == sites.h1.sum() + sites.h2.sum()
    assert bins.phased_fraction.isna().all()
    assert (bins.effective_observations == 0).all()
    assert len(sites) == 20 * 8


@pytest.mark.parametrize(
    "region", [("chr1", 0, 21_000_000), ("chr1", 30_000_000, 31_000_000)]
)
def test_pdf_and_tables_export_without_fitting(tmp_path, region):
    b = constant_bundle(dual=True)
    r = api.region_report(api.prepared_from_bundle(b), region, flank_bp=0)
    existing = plt.figure()
    path = r.save_pdf(tmp_path / "report.pdf")
    assert path.read_bytes().startswith(b"%PDF")
    assert plt.fignum_exists(existing.number)
    assert len(plt.get_fignums()) == 1
    plt.close(existing)
    r.save_tables(tmp_path / "tables")
    assert (tmp_path / "tables/report.json").is_file()
    assert (tmp_path / "tables/genes.tsv").is_file()


@pytest.mark.parametrize(
    "kwargs",
    [{"flank_bp": -1}, {"bin_bp": 0}, {"top_genes": True}, {"barcode_labels": {}}],
)
def test_invalid_report_options(kwargs):
    with pytest.raises(ValueError):
        api.region_report(
            api.prepared_from_bundle(example_bundle()), ("chr1", 0, 10), **kwargs
        )


def test_html_is_self_contained_and_escapes_gene_annotation(tmp_path):
    p = api.prepared_from_bundle(example_bundle())
    a = pd.DataFrame(
        {
            "gene": ["g0"],
            "gene_name": ["<script>alert(1)</script>"],
            "chromosome": ["chr1"],
            "start": [900_001],
            "end": [1_100_000],
        }
    )
    r = api.region_report(p, ("chr1", 0, 2_000_000), genes=a, flank_bp=0, top_genes=2)
    path = r.save_html(tmp_path / "report.html")
    content = path.read_text()
    assert "data:image/png;base64," in content
    assert "<script>" not in content
    assert "&lt;script&gt;" in content
    assert "prefers-color-scheme:dark" in content
    assert "background:var(--bg);color:var(--fg)" in content
    assert 'name="viewport"' in content
    assert not plt.get_fignums()


def test_grouping_adds_available_calls_without_manufacturing_assessment():
    calls = api.call_regions(
        call_discovery(),
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0.1),
    )
    grouping = api.group_clones(calls)
    original_groups = np.arange(len(grouping.groups)) % 2 + 1
    grouping = replace(grouping, groups=original_groups)
    r = api.region_report(
        grouping, ("chr1", 0, 21_000_000), flank_bp=0, row_order="group"
    )
    assert r.metadata["has_grouping"]
    assert not r.metadata["has_assessment"]
    original = api.region_report(
        calls, ("chr1", 0, 21_000_000), flank_bp=0, row_order="input"
    )
    order = np.argsort(original_groups, kind="stable")
    expected = original.tables["barcodes"].assign(group=original_groups).iloc[order]
    pd.testing.assert_frame_equal(r.tables["barcodes"], expected.reset_index(drop=True))
    np.testing.assert_array_equal(grouping.groups, original_groups)
    assert r.metadata["barcode_order"] == "group (stable within group)"
    assert original.metadata["barcode_order"] == "input"
    for name in original.tables:
        if name != "barcodes":
            pd.testing.assert_frame_equal(r.tables[name], original.tables[name])
    labels = [f"{row.label} · G{row.group}" for row in expected.itertuples()]
    barcode_axes = 0
    for fig in r.figures():
        fig.canvas.draw()
        barcode_axes += sum(
            [tick.get_text() for tick in ax.get_yticklabels()] == labels
            for ax in fig.axes
        )
        plt.close(fig)
    assert barcode_axes == 5  # Expression/coverage, genes, removal, and calls.
    from barcodecnv.genomic_plot import call_row_order

    default = api.region_report(grouping, ("chr1", 0, 21_000_000), flank_bp=0)
    grid = calls.discovery.prepared.bundle.grid
    mask = (
        calls.assessed
        & (np.asarray(grid.chrom) == "chr1")
        & (grid.start - 1 < 21_000_000)
    )
    expected_order = call_row_order(calls, mask=mask)
    assert default.metadata["barcode_order"] == "regional calls"
    assert (
        default.tables["barcodes"].barcode.tolist()
        == original.tables["barcodes"].iloc[expected_order].barcode.tolist()
    )
    local = api.region_report(grouping, ("chr1", 0, 21_000_000), row_order="region")
    early = api.region_report(
        calls.discovery.prepared, ("chr1", 0, 21_000_000), row_order="region"
    )
    pd.testing.assert_series_equal(
        local.tables["barcodes"].barcode,
        early.tables["barcodes"].barcode,
    )
    np.testing.assert_array_equal(
        local.tables["barcodes"]
        .set_index("barcode")
        .loc[original.tables["barcodes"].barcode, "group"],
        original_groups,
    )


def test_phase_oriented_hf_uses_saved_orientation_weights_and_window_boundaries():
    b = constant_bundle(dual=True)
    h1, h2 = b.h1.toarray(), b.h2.toarray()
    h1[1], h2[1] = h2[1].copy(), h1[1].copy()
    b = replace(b, h1=csc_matrix(h1), h2=csc_matrix(h2))
    d = discovery(b, dual=True)
    phase = np.ones(len(b.loci))
    phase[1] = 0
    d = replace(d, shared_phase=phase)
    r = api.region_report(d, ("chr1", 0, 21_000_000), flank_bp=0, bin_bp=20_000_000)
    bins = r.tables["allele_bins"]
    for j, barcode in enumerate(b.barcodes):
        values = bins.loc[bins.barcode == barcode, "phased_fraction"].dropna()
        np.testing.assert_allclose(values, 0.9 if j < 4 else 0.5)
    assert 11_000_000 in bins.start.to_numpy()  # Split at saved phase windows.
    assert r.metadata["hf_palette"] == "symmetric"
    sparse = api.region_report(
        d, ("chr1", 0, 21_000_000), min_allele_observations=100_000
    )
    assert sparse.tables["allele_bins"].phased_fraction.isna().all()
    with pytest.raises(ValueError, match="hf_palette"):
        api.region_report(d, ("chr1", 0, 21_000_000), hf_palette="unknown")


def test_regional_order_from_prepared_is_roi_only_and_preserves_evidence():
    prepared = api.prepared_from_bundle(example_bundle())
    base = api.region_report(prepared, ("chr1", 0, 21_000_000), flank_bp=0)
    local = api.region_report(
        prepared, ("chr1", 0, 21_000_000), flank_bp=0, row_order="region"
    )
    wider = api.region_report(
        prepared, ("chr1", 0, 21_000_000), flank_bp=10_000_000, row_order="region"
    )
    order = local.tables["barcodes"].barcode
    blocks = [{"00", "01", "02", "03"}, {"04", "05", "06", "07"}]
    assert set(order[:4]) in blocks
    assert set(order[4:]) in blocks
    pd.testing.assert_series_equal(order, wider.tables["barcodes"].barcode)
    assert "group" not in local.tables["barcodes"]
    assert "local_group" not in local.tables["barcodes"]
    assert local.metadata["regional_ordering"]["genes"] == 20
    for name in base.tables:
        if name != "barcodes":
            pd.testing.assert_frame_equal(base.tables[name], local.tables[name])
    for value in [0, True, "unknown"]:
        with pytest.raises(ValueError, match="row_order"):
            api.region_report(prepared, ("chr1", 0, 21_000_000), row_order=value)
    with pytest.raises(ValueError, match="measured expression"):
        api.region_report(
            prepared, ("chr1", 30_000_000, 31_000_000), row_order="region"
        )
