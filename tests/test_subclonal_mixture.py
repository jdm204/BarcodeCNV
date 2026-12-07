"""Tests for subclonal_mixture clone grouping on joint-cut calls."""

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_matrix
from test_ploidy_voting import constant_bundle
from test_region_states import sample_calls

from barcodecnv import api
from barcodecnv.calling.model import HaplotypeCNModel1, Parameters
from barcodecnv.calling.workspaces import DepthParameters
from barcodecnv.grouping.grouping_result import (
    CountsCloneGroupingResult,
    DualCloneGroupingResult,
)
from barcodecnv.grouping.segment_evidence import (
    _assemble_ll_grid,
    _build_evidence_channels,
)
from barcodecnv.grouping.subclonal_mixture import (
    _fit_partition,
    _predictive_abstention,
    group_subclonal_mixture,
)
from barcodecnv.io.bundle import CellBundle
from barcodecnv.io.data import Grid, Loci
from barcodecnv.prep.evidence import prepared_from_bundle


def _dual_calls(
    *,
    n_barcodes=6,
    n_loci=24,
    h1_matrix=None,
    h2_matrix=None,
    gene_counts=None,
    chroms=None,
    positions=None,
    model=HaplotypeCNModel1(),
):
    """Build a minimal synthetic dual SharedBoundaryResult with 1 cell per barcode."""
    if chroms is None:
        chroms = ["chr1"] * n_loci
    if positions is None:
        positions = np.arange(1, n_loci + 1, dtype=np.int64) * 100_000
    grid = Grid(
        chrom=tuple(chroms),
        start=np.asarray(positions, dtype=np.int64),
        end=np.asarray(positions, dtype=np.int64),
    )
    loci = Loci(
        marker=np.arange(n_loci, dtype=np.int64),
        position=np.asarray(positions, dtype=np.int64),
        genetic_cm=np.arange(n_loci, dtype=np.float64) * 0.01,
    )
    gene_ids = tuple(f"G{i:03d}" for i in range(n_loci))
    cell_ids = tuple(f"C{i:02d}" for i in range(n_barcodes))
    barcodes = tuple(f"B{i:02d}" for i in range(n_barcodes))
    if gene_counts is None:
        gene_counts = np.full((n_loci, n_barcodes), 20, dtype=np.int64)
    if h1_matrix is None:
        h1_matrix = np.full((n_loci, n_barcodes), 10, dtype=np.int64)
    if h2_matrix is None:
        h2_matrix = np.full((n_loci, n_barcodes), 10, dtype=np.int64)
    ref_frac = np.full(n_loci, 1.0 / (2 * n_loci), dtype=np.float64)
    libraries = np.full(n_barcodes, 20.0 / ref_frac[0], dtype=np.float64)
    bundle = CellBundle(
        grid=grid,
        loci=loci,
        gene_ids=gene_ids,
        gene_markers=np.arange(n_loci, dtype=np.int64),
        reference_fractions=ref_frac,
        cell_ids=cell_ids,
        barcode_labels=barcodes,
        libraries=libraries,
        expression=csc_matrix(gene_counts),
        h1=csc_matrix(h1_matrix),
        h2=csc_matrix(h2_matrix),
        het=np.ones(n_loci, dtype=np.float64),
    )
    prepared = prepared_from_bundle(bundle, kind="dual")
    return api.fit_shared_boundaries(
        prepared,
        model=model,
        parameters=Parameters(alpha=0.05, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=20.0),
    )


def test_options_validation():
    api.SubclonalMixtureOptions()
    with pytest.raises(ValueError, match="ase_outlier_probability"):
        api.SubclonalMixtureOptions(ase_outlier_probability=1.0)
    with pytest.raises(ValueError, match="rna_drift_sd"):
        api.SubclonalMixtureOptions(rna_drift_sd=-0.1)
    with pytest.raises(ValueError, match="subclonal_probability"):
        api.SubclonalMixtureOptions(subclonal_probability=0.0)
    with pytest.raises(ValueError, match="placement_odds"):
        api.SubclonalMixtureOptions(placement_odds=1.0)
    with pytest.raises(ValueError, match="subclonal state-sharing"):
        api.SubclonalMixtureOptions(two_state_weight=0.7, three_state_weight=0.5)
    with pytest.raises(ValueError, match="reference_bias_bound"):
        api.SubclonalMixtureOptions(reference_bias_bound=0.0)
    with pytest.raises(ValueError, match="rna_drift_df"):
        api.SubclonalMixtureOptions(rna_drift_df=0.0)
    with pytest.raises(ValueError, match="rna_drift_bound"):
        api.SubclonalMixtureOptions(rna_drift_bound=-0.5)
    with pytest.raises(ValueError, match="reference_mode"):
        api.SubclonalMixtureOptions(reference_mode="bad")
    with pytest.raises(ValueError, match="mismatch_alpha_threshold"):
        api.SubclonalMixtureOptions(mismatch_alpha_threshold=0.0)
    with pytest.raises(ValueError, match="mismatch_alpha_ratio"):
        api.SubclonalMixtureOptions(mismatch_alpha_ratio=1.0)
    with pytest.raises(ValueError, match="baseline_ploidy_grid"):
        api.SubclonalMixtureOptions(baseline_ploidy_grid=())
    with pytest.raises(ValueError, match="structure"):
        api.SubclonalMixtureOptions(structure="invalid")
    with pytest.raises(ValueError, match="edge_prior_alpha"):
        api.SubclonalMixtureOptions(edge_prior_alpha=0.0)
    with pytest.raises(ValueError, match="gene_island_pad_bp"):
        api.SubclonalMixtureOptions(gene_island_pad_bp=-1)
    with pytest.raises(TypeError, match="SharedBoundaryResult"):
        group_subclonal_mixture("not_calls")
    with pytest.raises(TypeError, match="SubclonalMixtureOptions"):
        api.InferenceOptions(grouping_options="invalid")


def test_layer1_matches_assess_regions_at_zero_nuisance():
    # Dual parity check
    h1 = np.full((12, 4), 10, dtype=np.int64)
    h2 = np.full((12, 4), 10, dtype=np.int64)
    h1[:, :2] = 18
    h2[:, :2] = 2
    calls = _dual_calls(n_barcodes=4, n_loci=12, h1_matrix=h1, h2_matrix=h2)
    orig = calls.assess_regions()
    opts = api.SubclonalMixtureOptions(
        ase_outlier_probability=0.0,
        rna_drift_sd=0.0,
        reference_bias_sd=0.0,
        center_barcodes=False,
    )

    def _layer1_ll(calls_obj):
        ploidy = float(calls_obj.model.baseline_ploidy)
        channels = _build_evidence_channels(
            calls_obj,
            np.arange(len(calls_obj.segments)),
            None,
            opts,
            ploidy_grid=(ploidy,),
        )
        ll_grid, _, _ = _assemble_ll_grid(channels, baseline_ploidy=ploidy)
        return ll_grid, channels["state_labels"]

    ll_grid, labels = _layer1_ll(calls)
    assert labels == orig.state_labels
    np.testing.assert_allclose(ll_grid[0], orig.log_likelihoods, rtol=0, atol=1e-9)

    # Counts parity check
    counts_calls = sample_calls()
    orig_c = counts_calls.assess_regions()
    ll_c, labels_c = _layer1_ll(counts_calls)
    assert labels_c == orig_c.state_labels
    np.testing.assert_allclose(ll_c[0], orig_c.log_likelihoods, rtol=0, atol=1e-9)


def test_gene_level_ase_outlier_is_absorbed_while_multilocus_cna_splits():
    # 12 SNPs in 6 genes (2 SNPs per gene).
    positions = np.array(
        [100, 200, 5000, 5100, 10000, 10100, 15000, 15100, 20000, 20100, 25000, 25100],
        dtype=np.int64,
    )
    genes_df = pd.DataFrame(
        dict(
            chromosome=["chr1"] * 6,
            start=[50, 4950, 9950, 14950, 19950, 24950],
            end=[300, 5200, 10200, 15200, 20200, 25200],
        )
    )

    # Case 1: ONE rogue gene (first 2 SNPs) with extreme 40:0 monoallelic ASE in B0..B2.
    h1 = np.full((12, 6), 10, dtype=np.int64)
    h2 = np.full((12, 6), 10, dtype=np.int64)
    h1[:2, :3] = 40
    h2[:2, :3] = 0
    calls_ase = _dual_calls(
        n_barcodes=6, n_loci=12, h1_matrix=h1, h2_matrix=h2, positions=positions
    )
    res_ase = group_subclonal_mixture(
        calls_ase,
        genes=genes_df,
        options=api.SubclonalMixtureOptions(
            ase_outlier_probability=0.05, rna_drift_sd=0.08, reference_bias_sd=0.15
        ),
    )
    # Single-gene ASE must NOT split the cohort!
    assert res_ase.n_groups == 1

    # Case 2: All 6 genes carry true 2+0 CN-LOH in B0..B2 vs 1+1 in B3..B5.
    h1_cna = np.full((12, 6), 10, dtype=np.int64)
    h2_cna = np.full((12, 6), 10, dtype=np.int64)
    h1_cna[:, :3] = 20
    h2_cna[:, :3] = 0
    calls_cna = _dual_calls(
        n_barcodes=6, n_loci=12, h1_matrix=h1_cna, h2_matrix=h2_cna, positions=positions
    )
    res_cna = group_subclonal_mixture(
        calls_cna,
        genes=genes_df,
        options=api.SubclonalMixtureOptions(
            ase_outlier_probability=0.05, rna_drift_sd=0.08, reference_bias_sd=0.15
        ),
    )
    assert res_cna.n_groups == 2
    g = res_cna.grouping.groups
    assert len(set(g[:3])) == 1 and len(set(g[3:])) == 1 and g[0] != g[3]
    assert (res_cna.placements.status == "assigned").all()

    # Verify group_clones default method matches group_subclonal_mixture
    via_default = api.group_clones(
        calls_cna,
        genes=genes_df,
        options=api.SubclonalMixtureOptions(
            ase_outlier_probability=0.05, rna_drift_sd=0.08, reference_bias_sd=0.15
        ),
    )
    assert via_default.method == "subclonal_mixture"
    np.testing.assert_array_equal(via_default.groups, res_cna.grouping.groups)


def test_four_genotypes_in_one_region_and_prior_free_abstention():
    # Direct Layer 2 test: 1 segment with 4 distinct genotypes across 4 clones (3 bcs each)
    # PLUS 1 zero-evidence barcode -> must find K=4 AND abstain the zero-evidence barcode!
    # Also add 5 clonal altered segments (all clones share state 2) to verify zero shared-CNA penalty.
    # Unbalanced clone sizes (6, 2, 2, 2) + 1 zero-evidence barcode to verify no large-clone gravity!
    # Shape: (Q=1, B=13, R=6, S=5)
    prior = np.array([0.80, 0.05, 0.05, 0.05, 0.05])
    ll = np.full((1, 13, 6, 5), -30.0)
    # Segment 0: 4 distinct genotypes!
    ll[0, 0:6, 0, 0] = 0.0  # Clone A (size 6): state 0
    ll[0, 6:8, 0, 1] = 0.0  # Clone B (size 2): state 1
    ll[0, 8:10, 0, 2] = 0.0  # Clone C (size 2): state 2
    ll[0, 10:12, 0, 3] = 0.0  # Clone D (size 2): state 3
    # Segments 1..5: clonal altered state 4 shared by all 12 informative barcodes
    ll[0, 0:12, 1:, 4] = 0.0
    # Barcode 12: completely flat (zero evidence everywhere!)
    ll[0, 12, :, :] = 0.0

    opts = api.SubclonalMixtureOptions(restarts=4, seed=42)
    mu_w = np.array([0.0])
    fit = _fit_partition(ll, mu_w, prior, opts)
    barcodes = tuple(f"B{i:02d}" for i in range(13))
    placements = _predictive_abstention(ll, mu_w, prior, fit["z"], barcodes, opts)

    # All 4 distinct genotypes must be separated cleanly despite only 1 varying segment
    assert fit["k"] == 4
    z = fit["z"]
    assert len(set(z[0:6])) == 1
    assert len(set(z[6:8])) == 1
    assert len(set(z[8:10])) == 1
    assert len(set(z[10:12])) == 1
    assert len({z[0], z[6], z[8], z[10]}) == 4
    # Segment 0 subclonal, clonal altered segments 1..5 stay clonal!
    assert fit["w"][0] > 0.99
    assert np.all(fit["w"][1:] < 0.05)
    # Zero-evidence barcode MUST abstain with margin == 0.0 and all 4 clones credible!
    row12 = placements.iloc[12]
    assert row12.status == "abstained"
    assert pd.isna(row12.group)
    assert row12.log_margin == pytest.approx(0.0, abs=1e-9)
    assert row12.credible_groups == (1, 2, 3, 4)


def test_excludes_chrmt_and_roundtrips_save_load(tmp_path):
    # Include chr1 (subclonal) and chrMT (excluded by default)
    h1 = np.full((12, 4), 10, dtype=np.int64)
    h2 = np.full((12, 4), 10, dtype=np.int64)
    h1[:6, :2] = 20
    h2[:6, :2] = 0
    # Put wild difference on chrMT that must be ignored
    h1[6:, 0] = 30
    h2[6:, 0] = 0
    chroms = ["chr1"] * 6 + ["chrMT"] * 6
    positions = np.r_[np.arange(1, 7) * 100_000, np.arange(1, 7) * 1000].astype(
        np.int64
    )
    calls = _dual_calls(
        n_barcodes=4,
        n_loci=12,
        h1_matrix=h1,
        h2_matrix=h2,
        chroms=chroms,
        positions=positions,
    )
    res = group_subclonal_mixture(
        calls,
        options=api.SubclonalMixtureOptions(restarts=2),
        out=tmp_path / "subclonal_out",
    )
    assert not res.segments.loc[res.segments.chromosome == "chrMT", "included"].any()
    assert res.n_groups == 2
    assert isinstance(res.grouping, DualCloneGroupingResult)
    assert res.grouping.method == "subclonal_mixture"

    restored = api.load_result(tmp_path / "subclonal_out")
    np.testing.assert_array_equal(restored.groups, res.grouping.groups)
    assert restored.method == "subclonal_mixture"

    # Downstream clone state calling works directly on result.grouping
    clone_states = res.grouping.call_clone_states()
    assert len(clone_states.table()) > 0


def test_counts_workflow_and_empty_segments():
    calls = sample_calls()
    res = group_subclonal_mixture(
        calls, options=api.SubclonalMixtureOptions(restarts=1)
    )
    assert isinstance(res.grouping, CountsCloneGroupingResult)
    assert len(res.placements) == len(calls.barcodes)

    # Excluding all chromosomes yields clean empty/abstained result
    chroms = tuple(set(calls.segments.chromosome))
    empty = group_subclonal_mixture(
        calls, options=api.SubclonalMixtureOptions(exclude_chromosomes=chroms)
    )
    assert empty.n_groups == 0
    assert not empty.grouping.groups.any()
    assert (empty.placements.status == "abstained").all()


def test_production_grouping_uses_subclonal_mixture_and_skips_region_mask(monkeypatch):
    calls = api.fit_shared_boundaries(
        prepared_from_bundle(constant_bundle()),
        regions=(("chr1", 0, 10_000_001), ("chr2", 0, 10_000_001)),
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0.1),
        options=api.SharedBoundaryOptions(centromeres=()),
    )

    def forbidden(*args, **kwargs):
        pytest.fail("production grouping must not compute unused region_mask")

    monkeypatch.setattr(type(calls), "region_mask", forbidden)
    grouped = api.group_clones(calls, options=api.SubclonalMixtureOptions(restarts=1))
    assert grouped.method == "subclonal_mixture"
    assert grouped.metadata["grouping_scope"] == "all_nuclear_segments"
    assert np.isnan(grouped.support).all()
    assert grouped.metadata["support_kind"] == "unavailable"
    table = grouped.groups_table()
    assert {
        "barcode",
        "group",
        "cells",
        "fit_group",
        "status",
        "clade",
        "log_margin",
        "clade_log_margin",
    }.issubset(table.columns)
    assert "support" not in table.columns
    assert list(grouped.tree_edges_table().columns) == [
        "parent",
        "child",
        "parent_is_observed",
        "child_is_observed",
        "expected_events",
        "reset_probability",
        "n_diff_segments",
        "n_supported_segments",
        "n_rna_only_segments",
        "n_opposed_segments",
        "allele_log_bf",
        "allele_support",
    ]
