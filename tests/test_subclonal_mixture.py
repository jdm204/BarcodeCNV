"""Tests for subclonal_mixture clone grouping on joint-cut calls."""

import numpy as np
import pandas as pd
import pytest
from _helpers import _dual_calls, constant_bundle, sample_calls

from barcodecnv import api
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
from barcodecnv.prep.evidence import prepared_from_bundle


def test_options_validation():
    api.SubclonalMixtureOptions()
    api.SegmentNuisanceOptions()
    api.GroupingPriorOptions()
    with pytest.raises(ValueError, match="ase_outlier_probability"):
        api.SegmentNuisanceOptions(ase_outlier_probability=1.0)
    with pytest.raises(ValueError, match="rna_drift_sd"):
        api.SegmentNuisanceOptions(rna_drift_sd=-0.1)
    with pytest.raises(ValueError, match="subclonal_probability"):
        api.GroupingPriorOptions(subclonal_probability=0.0)
    with pytest.raises(ValueError, match="placement_odds"):
        api.SubclonalMixtureOptions(placement_odds=1.0)
    with pytest.raises(ValueError, match="subclonal state-sharing"):
        api.GroupingPriorOptions(two_state_weight=0.7, three_state_weight=0.5)
    with pytest.raises(ValueError, match="reference_bias_bound"):
        api.SegmentNuisanceOptions(reference_bias_bound=0.0)
    with pytest.raises(ValueError, match="rna_drift_df"):
        api.SegmentNuisanceOptions(rna_drift_df=0.0)
    with pytest.raises(ValueError, match="rna_drift_bound"):
        api.SegmentNuisanceOptions(rna_drift_bound=-0.5)
    with pytest.raises(ValueError, match="reference_mode"):
        api.SubclonalMixtureOptions(reference_mode="bad")
    with pytest.raises(ValueError, match="mismatch_alpha_threshold"):
        api.SegmentNuisanceOptions(mismatch_alpha_threshold=0.0)
    with pytest.raises(ValueError, match="mismatch_alpha_ratio"):
        api.SegmentNuisanceOptions(mismatch_alpha_ratio=1.0)
    with pytest.raises(ValueError, match="baseline_ploidy_grid"):
        api.SubclonalMixtureOptions(baseline_ploidy_grid=())
    with pytest.raises(ValueError, match="structure"):
        api.SubclonalMixtureOptions(structure="invalid")
    with pytest.raises(ValueError, match="edge_prior_alpha"):
        api.GroupingPriorOptions(edge_prior_alpha=0.0)
    with pytest.raises(ValueError, match="gene_island_pad_bp"):
        api.SegmentNuisanceOptions(gene_island_pad_bp=-1)
    with pytest.raises(TypeError, match="SegmentNuisanceOptions"):
        api.SubclonalMixtureOptions(nuisance="bad")
    with pytest.raises(TypeError, match="GroupingPriorOptions"):
        api.SubclonalMixtureOptions(prior="bad")
    with pytest.raises(TypeError, match="SharedBoundaryResult"):
        group_subclonal_mixture("not_calls")
    with pytest.raises(TypeError, match="SubclonalMixtureOptions"):
        api.InferenceOptions(grouping_options="invalid")


def test_resolve_grouping_options_supports_nested_and_legacy_flat_dicts():
    from dataclasses import asdict

    from barcodecnv.grouping.subclonal_mixture import resolve_grouping_options

    expected = api.SubclonalMixtureOptions(
        reference_mode="self",
        restarts=2,
        nuisance=api.SegmentNuisanceOptions(
            rna_drift_sd=0.42, ase_nodes=7, gene_island_pad_bp=12_000
        ),
        prior=api.GroupingPriorOptions(concentration=0.35, edge_prior_alpha=0.25),
    )
    nested = resolve_grouping_options({"method_options": asdict(expected)})
    assert nested == expected

    legacy_flat = resolve_grouping_options(
        {
            "method_options": {
                "reference_mode": "self",
                "restarts": 2,
                "rna_drift_sd": 0.42,
                "ase_nodes": 7,
                "gene_island_pad_bp": 12_000,
                "concentration": 0.35,
                "edge_prior_alpha": 0.25,
            }
        }
    )
    assert legacy_flat == expected


def test_layer1_matches_assess_regions_at_zero_nuisance():
    # Dual parity check
    h1 = np.full((12, 4), 10, dtype=np.int64)
    h2 = np.full((12, 4), 10, dtype=np.int64)
    h1[:, :2] = 18
    h2[:, :2] = 2
    calls = _dual_calls(n_barcodes=4, n_loci=12, h1_matrix=h1, h2_matrix=h2)
    orig = calls.assess_regions()
    opts = api.SubclonalMixtureOptions(
        center_barcodes=False,
        nuisance=api.SegmentNuisanceOptions(
            ase_outlier_probability=0.0,
            rna_drift_sd=0.0,
            reference_bias_sd=0.0,
        ),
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
        ll_grid = _assemble_ll_grid(channels, baseline_ploidy=ploidy).ll_grid
        return ll_grid, channels.state_labels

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
    ase_nuisance = api.SegmentNuisanceOptions(
        ase_outlier_probability=0.05, rna_drift_sd=0.08, reference_bias_sd=0.15
    )
    res_ase = group_subclonal_mixture(
        calls_ase,
        genes=genes_df,
        options=api.SubclonalMixtureOptions(nuisance=ase_nuisance),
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
        options=api.SubclonalMixtureOptions(nuisance=ase_nuisance),
    )
    assert res_cna.n_groups == 2
    g = res_cna.grouping.groups
    assert len(set(g[:3])) == 1 and len(set(g[3:])) == 1 and g[0] != g[3]
    assert (res_cna.placements.status == "assigned").all()

    # Verify group_clones default method matches group_subclonal_mixture
    via_default = api.group_clones(
        calls_cna,
        genes=genes_df,
        options=api.SubclonalMixtureOptions(nuisance=ase_nuisance),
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
    placements = _predictive_abstention(ll, mu_w, prior, fit.membership, barcodes, opts)

    # All 4 distinct genotypes must be separated cleanly despite only 1 varying segment
    assert fit.n_groups == 4
    z = fit.membership
    assert len(set(z[0:6])) == 1
    assert len(set(z[6:8])) == 1
    assert len(set(z[8:10])) == 1
    assert len(set(z[10:12])) == 1
    assert len({z[0], z[6], z[8], z[10]}) == 4
    # Segment 0 subclonal, clonal altered segments 1..5 stay clonal!
    assert fit.subclonal_probability[0] > 0.99
    assert np.all(fit.subclonal_probability[1:] < 0.05)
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
    assert res.options.regulatory_probability == 0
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
        "connects_primary",
    ]


def test_ploidy_winner_retains_own_offset_grid(monkeypatch):
    """Evaluating another ploidy must leave the earlier candidate intact."""
    from types import SimpleNamespace

    from barcodecnv.grouping import subclonal_mixture as mixture

    calls = sample_calls()
    options = api.SubclonalMixtureOptions(structure="flat")
    channels = _build_evidence_channels(
        calls, np.arange(len(calls.segments)), None, options, ploidy_grid=(2.0, 3.0)
    )
    expected = _assemble_ll_grid(channels, baseline_ploidy=2.0)
    assert expected.segment_ll_marginal is not None
    original_weights = channels.offset_log_weights.copy()
    for candidates in [(2.0, 3.0), (3.0, 2.0)]:
        scores = iter(1e9 if p == 2 else 0 for p in candidates)
        monkeypatch.setattr(
            mixture,
            "_fit_partition",
            lambda *_, scores=scores: SimpleNamespace(score=next(scores)),
        )
        winner, _, _ = mixture._fit_and_select_baseline_ploidy(
            channels, candidates, 2.0, options
        )
        assert winner.ploidy == 2.0
        for key in ("offset_nodes", "mu_log_w", "ll_grid", "segment_ll_marginal"):
            np.testing.assert_array_equal(getattr(winner, key), getattr(expected, key))
        np.testing.assert_array_equal(channels.offset_log_weights, original_weights)


def test_tree_phase_owned_by_grouping_options():
    from dataclasses import replace

    calls = _dual_calls()
    opts = api.SubclonalMixtureOptions(threads=1, restarts=1)
    assert "shared_phase" in api.group_clones(calls, options=opts).metadata
    calls.metadata["resolved"] = {"phase_model": "prepared_prior"}

    def records(c, options=opts):
        return _build_evidence_channels(
            c, np.arange(len(c.segments)), None, options
        ).phase_records

    assert records(calls)
    disabled = replace(opts, shared_phase=False)
    assert not records(calls, disabled)
    for c, options in (
        (calls, disabled),
        (calls, replace(opts, structure="flat")),
        (replace(calls, shared_phase=np.full(24, 0.75)), opts),
    ):
        result = api.group_clones(c, options=options)
        assert result.model_spec().options.regulatory_probability == 0
    assert not records(calls, replace(opts, structure="flat"))
    assert not records(replace(calls, shared_phase=np.full(24, 0.75)))
    from barcodecnv.calling.phase_paths import PhasePathPosterior

    paths = PhasePathPosterior.from_blocks(24, [])
    assert not records(replace(calls, phase_paths=paths))
    assert (
        api.InferenceOptions(grouping_options=disabled).resolved_grouping_options()
        == disabled
    )
    assert (
        not api.InferenceOptions(shared_phase=False)
        .resolved_grouping_options()
        .shared_phase
    )
    with pytest.raises(ValueError, match="shared_phase"):
        replace(opts, shared_phase="no")


def test_empty_marker_segment_keeps_phase_alignment():
    from barcodecnv.grouping.segment_evidence import compute_allele_channel

    calls = _dual_calls()
    calls.segments.at[0, "marker_indices"] = np.empty(0, dtype=int)
    records = []
    _, af = compute_allele_channel(calls, np.array([0]), phase_records=records)
    assert len(records) == 1
    assert records[0].emissions.shape == (0, len(calls.model.states), 2)
    assert len(records[0].transitions) == 0
    assert not af.any()


def test_assigned_tree_recomputes_clone_states_without_unplaced_observations():
    from dataclasses import replace

    from barcodecnv.grouping.segment_evidence import compute_allele_channel

    h1 = np.full((12, 6), 10, dtype=int)
    h1[:, :3] = 20
    calls = _dual_calls(n_loci=12, h1_matrix=h1, h2_matrix=20 - h1)
    opts = api.SubclonalMixtureOptions(threads=1)
    result = api.group_clones(calls, options=opts)
    assert set(result.groups) == {1, 2}
    fitted = result.call_clone_states(allow_self_ref_clonal=True)
    phase = result.metadata["shared_phase"]
    np.testing.assert_allclose(
        fitted.probabilities.transpose(1, 0, 2), phase["probabilities"], atol=1e-9
    )

    # Permuting final observed memberships must permute their evidence even
    # though the fitted memberships, branch and placement diagnostics stay put.
    swapped = replace(result, groups=3 - result.groups)
    shifted = swapped.call_clone_states(allow_self_ref_clonal=True)
    np.testing.assert_allclose(
        shifted.probabilities, fitted.probabilities[::-1], atol=1e-8
    )
    assert shifted.metadata["input"] == "assigned_shared_phase_tree"

    assigned = result.groups == 1
    reduced = replace(result, groups=assigned.astype(int))
    post = reduced.call_clone_states(allow_self_ref_clonal=True)
    assert post.groups.tolist() == [1]
    assert np.isfinite(post.probabilities).all()

    # Compare the masked shared-ASE likelihood to physically dropping rows.
    subset = _dual_calls(
        n_loci=12,
        n_barcodes=int(assigned.sum()),
        h1_matrix=h1[:, assigned],
        h2_matrix=20 - h1[:, assigned],
    )
    masked, dropped = [], []
    compute_allele_channel(calls, [0], phase_members=assigned, phase_records=masked)
    compute_allele_channel(subset, [0], phase_records=dropped)
    for key in ("outliers", "barcode", "locus", "emissions"):
        np.testing.assert_allclose(getattr(masked[0], key), getattr(dropped[0], key))


def test_regulatory_tree_and_assigned_calls():
    h1 = np.full((24, 6), 10)
    h1[:12, :3] = 20
    calls = _dual_calls(h1_matrix=h1, h2_matrix=20 - h1)
    fitted = api.group_clones(
        calls,
        options=api.SubclonalMixtureOptions(threads=1, restarts=1),
    )
    assert fitted.model_spec().options.regulatory_probability == 0.05
    assert "shared_phase" in fitted.metadata
    assert fitted.call_clone_states() is not None


@pytest.mark.parametrize("units", [1, 2])
def test_regulatory_merge_distinguishes_one_from_repeated_imbalance(units):
    # Identical RNA and equal coverage. Only the number of independently
    # informative allele units differs between the two challenges.
    h1 = np.ones((12, 12), dtype=int)
    h2 = h1.copy()
    h1[:units, :6] = 50
    h2[:units, :6] = 0
    h1[:units, 6:] = h2[:units, 6:] = 25
    calls = _dual_calls(n_barcodes=12, n_loci=12, h1_matrix=h1, h2_matrix=h2)
    opts = api.SubclonalMixtureOptions(
        regulatory_probability=0.0, threads=1, restarts=1
    )
    original = api.group_clones(calls, options=opts)
    assert max(original.metadata["fit_groups"]) == 2
    result = api.group_clones(
        calls,
        options=api.SubclonalMixtureOptions(threads=1, restarts=1),
    )
    if units == 1:
        assert max(result.metadata["fit_groups"]) == 1
        (comparison,) = result.metadata["regulatory_comparisons"]
        assert comparison["original"] > 0 > comparison["paired"]
        assert comparison["accepted"]
    else:
        assert result.metadata["fit_groups"] == original.metadata["fit_groups"]
