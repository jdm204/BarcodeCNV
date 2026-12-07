"""Unit tests for v0.3.1 inference fixes: pre-Stage-1 reference resolution,
self-reference noise_only + alpha floor, Spike-and-CV allele-only shared phase
paths, separated Stage-1/Layer-1 depth_outlier_probability, RegionLayout gap
merging, and enriched resolved provenance metadata.
"""

import json

import matplotlib
import numpy as np
import pytest
from scipy import sparse

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from barcodecnv import (
    HaplotypeCNModelLarge,
    InferenceOptions,
    TotalCNModel3States,
    infer,
    with_reference,
)
from barcodecnv.calling.phase_paths import infer_shared_phase_paths
from barcodecnv.io.bundle import CellBundle, Grid, Loci
from barcodecnv.plotting.genomic_plot import RegionLayout
from barcodecnv.prep.evidence import prepared_from_bundle


def _synthetic_dual_bundle(
    *, seed: int = 101, bad_external_ref: bool = False, diploid_only: bool = False
):
    """Build a small 6-barcode dual cohort (optional chr1 2+1 gain on 3 bcs)."""
    rng = np.random.default_rng(seed)
    n_genes = 24
    n_snps = 48
    # Interleave genes (24) and SNPs (48) across 1–13 Mb on chr1 (~12 SNPs per 5 Mb window)
    gene_pos = np.linspace(1_000_000, 12_500_000, n_genes, dtype=np.int64)
    snp_pos = np.linspace(1_125_000, 12_875_000, n_snps, dtype=np.int64)
    all_pos = np.concatenate([gene_pos, snp_pos])
    is_gene = np.concatenate(
        [np.ones(n_genes, dtype=bool), np.zeros(n_snps, dtype=bool)]
    )
    order = np.argsort(all_pos, kind="mergesort")
    starts = all_pos[order]
    ends = starts + 50_000
    is_gene = is_gene[order]
    n_markers = len(starts)
    chroms = tuple(["chr1"] * n_markers)
    grid = Grid(chroms, starts, ends)

    gene_markers = np.flatnonzero(is_gene).astype(np.int64)
    snp_markers = np.flatnonzero(~is_gene).astype(np.int64)
    snp_pos_ordered = starts[snp_markers]
    snp_cm = np.linspace(0.0, 2.0, n_snps)
    loci = Loci(snp_markers, snp_pos_ordered, snp_cm)

    gene_ids = tuple(f"G{i:03d}" for i in range(n_genes))
    barcodes = tuple(f"BC{b}" for b in range(6))
    cells_per_bc = 5
    cell_ids = tuple(f"C{i:03d}" for i in range(6 * cells_per_bc))
    bc_labels = tuple(bc for bc in barcodes for _ in range(cells_per_bc))
    libs = np.full(len(cell_ids), 10_000.0, dtype=np.float64)

    true_ref = np.full(n_genes, 0.5 / n_genes, dtype=np.float64)
    expr = np.zeros((n_genes, len(cell_ids)), dtype=np.int64)
    h1 = np.zeros((n_snps, len(cell_ids)), dtype=np.int64)
    h2 = np.zeros((n_snps, len(cell_ids)), dtype=np.int64)

    for c_idx, bc in enumerate(bc_labels):
        is_gain = (not diploid_only) and (bc in ("BC0", "BC1", "BC2"))
        for g_i in range(n_genes):
            scale = 1.5 if (is_gain and g_i >= n_genes // 2) else 1.0
            expr[g_i, c_idx] = rng.poisson(libs[c_idx] * true_ref[g_i] * scale)
        for s_i in range(n_snps):
            if is_gain and s_i >= n_snps // 2:
                # 2:1 imbalance with a deliberate Beagle switch error midway
                p_h1 = 0.67 if s_i < (3 * n_snps // 4) else 0.33
            else:
                p_h1 = 0.50
            depth = 12
            a = rng.binomial(depth, p_h1)
            h1[s_i, c_idx] = a
            h2[s_i, c_idx] = depth - a

    if bad_external_ref:
        raw = np.exp(rng.normal(0.0, 2.5, n_genes))
        ref_use = 0.5 * raw / raw.sum()
    else:
        ref_use = true_ref

    bundle = CellBundle(
        grid=grid,
        loci=loci,
        gene_ids=gene_ids,
        gene_markers=gene_markers,
        reference_fractions=ref_use,
        cell_ids=cell_ids,
        barcode_labels=bc_labels,
        libraries=libs,
        expression=sparse.csc_matrix(expr),
        h1=sparse.csc_matrix(h1),
        h2=sparse.csc_matrix(h2),
        het=np.ones(n_snps, dtype=np.float64),
    )
    return prepared_from_bundle(bundle, kind="dual")


def test_infer_shared_phase_paths_keeps_imbalanced_and_rejects_diploid():
    model = HaplotypeCNModelLarge(baseline_ploidy=2)

    prep_gain = _synthetic_dual_bundle(seed=101, diploid_only=False)
    pp, stats = infer_shared_phase_paths(
        prep_gain, model, max_iterations=30, seed=42, return_stats=True
    )
    assert pp is not None
    assert stats["windows_kept"] >= 1
    assert stats["windows_kept"] < stats["windows_total"]
    probs = pp.probabilities
    assert probs.shape == (len(prep_gain.bundle.loci.marker),)
    # Gained half (SNPs 24..47) carries finite learned phase; balanced start is dropped
    assert np.isfinite(probs[24:]).any()
    assert np.isnan(probs[:12]).all()

    prep_dip = _synthetic_dual_bundle(seed=202, diploid_only=True)
    pp_dip, stats_dip = infer_shared_phase_paths(
        prep_dip, model, max_iterations=30, seed=42, return_stats=True
    )
    assert pp_dip is None
    assert stats_dip["windows_kept"] == 0
    assert stats_dip["loci_covered"] == 0


def test_self_reference_uses_noise_only_alpha_floor_and_records_resolved(tmp_path):
    prep = with_reference(_synthetic_dual_bundle(seed=102), "self")
    out = tmp_path / "self_dual"
    res = infer(
        prep,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(search_threads=2, likelihood_threads=2),
        out=out,
    )
    resolved = res.metadata["resolved"]
    assert resolved["reference_mode_used"] == "self_input"
    assert resolved["calibration_mode_used"] == "noise_only"
    assert resolved["stage1_mode"] == "decoupled_self_ref"
    assert resolved["stage1_depth_outlier_probability_used"] == pytest.approx(0.30)
    assert resolved["layer1_depth_outlier_probability_used"] == pytest.approx(0.05)
    assert resolved["stage1_mu_used"] == pytest.approx(0.0)
    assert resolved["stage1_alpha_used"] >= 0.05 - 1e-12
    assert resolved["shared_phase_used"] is True
    assert resolved["phase_paths_used"] is True
    assert resolved["shared_phase_windows_kept"] >= 1
    assert resolved["grouping_structure"] == "tree"
    assert (
        resolved["n_assigned"] + resolved["n_clade_placed"] + resolved["n_abstained"]
        == resolved["n_barcodes"]
    )
    assert res.calls.shared_phase is not None
    assert res.calls.phase_paths is not None

    saved_meta = json.loads((out / "summary.json").read_text())["metadata"]
    assert saved_meta["resolved"]["calibration_mode_used"] == "noise_only"
    assert saved_meta["resolved"][
        "stage1_depth_outlier_probability_used"
    ] == pytest.approx(0.30)
    assert saved_meta["resolved"][
        "layer1_depth_outlier_probability_used"
    ] == pytest.approx(0.05)
    assert saved_meta["resolved"]["shared_phase_used"] is True


def test_mismatched_external_ref_falls_back_identically_for_counts_and_dual(tmp_path):
    prep_dual = _synthetic_dual_bundle(seed=103, bad_external_ref=True)
    prep_counts = prep_dual.counts

    for kind, prep, model in (
        ("counts", prep_counts, TotalCNModel3States(baseline_ploidy=2)),
        ("dual", prep_dual, HaplotypeCNModelLarge(baseline_ploidy=2)),
    ):
        res = infer(
            prep,
            model=model,
            options=InferenceOptions(search_threads=2, likelihood_threads=2),
            out=tmp_path / f"fallback_{kind}",
        )
        resolved = res.metadata["resolved"]
        assert resolved["reference_mode_used"] == "self_fallback"
        assert resolved["reference_mismatch_detected"] is True
        assert resolved["external_alpha"] is not None
        assert resolved["self_reference_alpha"] is not None
        assert resolved["calibration_mode_used"] == "noise_only"
        assert resolved["stage1_mode"] == (
            "decoupled_self_ref" if kind == "dual" else "coupled"
        )
        assert resolved["stage1_depth_outlier_probability_used"] == pytest.approx(0.30)
        assert resolved["layer1_depth_outlier_probability_used"] == pytest.approx(0.05)
        assert resolved["stage1_mu_used"] == pytest.approx(0.0)
        assert resolved["stage1_alpha_used"] >= 0.05 - 1e-12


def test_explicit_depth_outlier_probability_override_applies_to_both_stages():
    prep = with_reference(_synthetic_dual_bundle(seed=105), "self")
    res = infer(
        prep,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            depth_outlier_probability=0.15,
            shared_phase=False,
            search_threads=2,
            likelihood_threads=2,
        ),
    )
    resolved = res.metadata["resolved"]
    assert resolved["depth_outlier_probability_requested"] == pytest.approx(0.15)
    assert resolved["stage1_depth_outlier_probability_used"] == pytest.approx(0.15)
    assert resolved["layer1_depth_outlier_probability_used"] == pytest.approx(0.15)


def test_shared_phase_can_be_disabled():
    prep = with_reference(_synthetic_dual_bundle(seed=104), "self")
    res = infer(
        prep,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            shared_phase=False, search_threads=2, likelihood_threads=2
        ),
    )
    resolved = res.metadata["resolved"]
    assert resolved["shared_phase_requested"] is False
    assert resolved["shared_phase_used"] is False
    assert resolved["phase_paths_used"] is False
    assert resolved["shared_phase_windows_kept"] == 0
    assert res.calls.shared_phase is None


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


def test_triploid_model_logs_native_baseline_ploidy_inferred():
    prep = with_reference(_synthetic_dual_bundle(seed=106), "self")
    res = infer(
        prep,
        model=HaplotypeCNModelLarge(baseline_ploidy=3),
        options=InferenceOptions(
            shared_phase=False, search_threads=2, likelihood_threads=2
        ),
    )
    assert res.metadata["resolved"]["baseline_ploidy"] == 3
    assert res.metadata["resolved"]["baseline_ploidy_inferred"] == pytest.approx(3.0)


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
    import matplotlib.pyplot as plt

    prep = with_reference(_synthetic_dual_bundle(seed=107), "self")
    res = infer(
        prep,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            shared_phase=False, search_threads=2, likelihood_threads=2
        ),
    )
    fig = res.plot_signals()
    try:
        assert fig.axes[0].collections[0].get_cmap().name == "RdBu_r"
        assert fig.axes[1].collections[0].get_cmap().name == "RdBu_r"
        # Default depth-faded HF draws RGB array with symmetric colorbar
        assert fig.axes[2].collections[0].get_array().ndim == 3
        assert "faded to grey" in fig.axes[2].get_title(loc="left")
    finally:
        plt.close(fig)
    fig_raw = res.plot_signals(hf_fade_depth=None)
    try:
        assert fig_raw.axes[2].collections[0].get_cmap().name == "hf_symmetric"
    finally:
        plt.close(fig_raw)


def test_self_reference_suppresses_clonal_calls_while_external_keeps_them():
    prep_self = with_reference(_synthetic_dual_bundle(seed=108), "self")
    res_self = infer(
        prep_self,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            shared_phase=False, search_threads=2, likelihood_threads=2
        ),
    )
    cs_self = res_self.call_clone_states()
    assert cs_self.metadata["clonal_calls_suppressed"] is True
    # Clonal regions (all clones agree) must have state=None and NaN support
    t_self = cs_self.table()
    assessed = cs_self.metadata["assessed_region_mask"]
    for r, is_ok in enumerate(assessed):
        sub = t_self[t_self["region_id"] == f"R{r + 1:03d}"]
        if not is_ok:
            assert sub["state"].isna().all()
            assert sub["conditional_support"].isna().all()
    # Explicit override restores clonal calls
    cs_override = res_self.call_clone_states(allow_self_ref_clonal=True)
    assert cs_override.metadata["clonal_calls_suppressed"] is False
    assert cs_override.table()["state"].notna().all()

    # External reference retains clonal calls and uses decoupled_external with p_out=0.05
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
    resolved_ext = res_ext.metadata["resolved"]
    assert resolved_ext["reference_mode_used"] == "external"
    assert resolved_ext["stage1_mode"] == "decoupled_external"
    assert resolved_ext["stage1_depth_outlier_probability_used"] == pytest.approx(0.05)
    assert resolved_ext["layer1_depth_outlier_probability_used"] == pytest.approx(0.05)
    cs_ext = res_ext.call_clone_states()
    assert cs_ext.metadata["clonal_calls_suppressed"] is False
    assert cs_ext.table()["state"].notna().all()


def test_clone_tree_shared_mu_ref_split_seeding_recovers_subclonal_shift():
    from barcodecnv.grouping.clone_tree import fit_f81_clone_tree
    from barcodecnv.grouping.subclonal_mixture import SubclonalMixtureOptions

    # Construct a synthetic (Q=5, B=8, R=20, S=2) tensor where barcodes 0..3 have
    # state 1 on segments 0..1 and barcodes 4..7 have state 0, while a wide shared
    # mu_ref grid allows each barcode individually to absorb the shift into private q!
    q_count, b_count, r_count, s_count = 5, 8, 20, 2
    mu_vals = np.array([-0.5, -0.25, 0.0, 0.25, 0.5])
    mu_log_w = -0.5 * (mu_vals / 0.35) ** 2
    mu_log_w -= np.log(np.sum(np.exp(mu_log_w)))
    prior = np.array([0.85, 0.15])
    ll = np.zeros((q_count, b_count, r_count, s_count))
    # State 0 expects 0.0 + mu; state 1 expects -0.45 + mu
    expected = np.array([0.0, -0.45])
    obs = np.zeros((b_count, r_count))
    obs[:4, :2] = -0.45  # 4 barcodes share a 2-segment deletion
    for q, mu in enumerate(mu_vals):
        for s, ex in enumerate(expected):
            ll[q, :, :, s] = -0.5 * ((obs - (ex + mu)) / 0.08) ** 2
    opts = SubclonalMixtureOptions(restarts=1)
    fit = fit_f81_clone_tree(
        ll, mu_log_w, prior, opts, init_z=np.zeros(b_count, dtype=np.int64)
    )
    assert fit["k"] == 2
    assert len(set(fit["z"][:4])) == 1 and len(set(fit["z"][4:])) == 1
    assert fit["z"][0] != fit["z"][4]


def test_merge_breakpoint_coordinates_preserves_narrow_rna_focal_event():
    from types import SimpleNamespace

    import pandas as pd

    from barcodecnv.calling.shared_boundaries import _merge_breakpoint_coordinates

    rna_calls = SimpleNamespace(
        boundaries=pd.DataFrame(
            [
                {
                    "chromosome": "chr1",
                    "coordinate": 1_000_000,
                    "kind": "inferred_change",
                },
                {
                    "chromosome": "chr1",
                    "coordinate": 1_250_000,
                    "kind": "inferred_change",
                },
                {
                    "chromosome": "chr1",
                    "coordinate": 5_100_000,
                    "kind": "inferred_change",
                },
            ]
        ),
        segments=pd.DataFrame(),
    )
    allele_calls = SimpleNamespace(
        boundaries=pd.DataFrame(
            [
                {
                    "chromosome": "chr1",
                    "coordinate": 5_000_000,
                    "kind": "inferred_change",
                },
            ]
        ),
        segments=pd.DataFrame(),
    )
    merged = _merge_breakpoint_coordinates(
        rna_calls, allele_calls, merge_window_bp=500_000
    )
    # Both ends of the 250 kb RNA-only focal event survive; only the 5.1 Mb RNA cut
    # within 500 kb of the 5.0 Mb allele cut is deduplicated cross-channel.
    assert merged["chr1"] == [1_000_000, 1_250_000, 5_000_000]

    # When an allele cut corroborates the left boundary (1.00 Mb) of a narrow
    # 250 kb focal RNA event (1.00 Mb, 1.25 Mb), one-to-one matching consumes
    # the allele cut on 1.00 Mb and preserves the opposite endpoint (1.25 Mb).
    allele_left = SimpleNamespace(
        boundaries=pd.DataFrame(
            [
                {
                    "chromosome": "chr1",
                    "coordinate": 1_000_000,
                    "kind": "inferred_change",
                },
                {
                    "chromosome": "chr1",
                    "coordinate": 5_000_000,
                    "kind": "inferred_change",
                },
            ]
        ),
        segments=pd.DataFrame(),
    )
    merged_left = _merge_breakpoint_coordinates(
        rna_calls, allele_left, merge_window_bp=500_000
    )
    assert merged_left["chr1"] == [1_000_000, 1_250_000, 5_000_000]

    # When both endpoints are corroborated by distinct allele cuts, one-to-one
    # matching collapses each pair cleanly without dropping either endpoint.
    allele_both = SimpleNamespace(
        boundaries=pd.DataFrame(
            [
                {
                    "chromosome": "chr1",
                    "coordinate": 1_000_000,
                    "kind": "inferred_change",
                },
                {
                    "chromosome": "chr1",
                    "coordinate": 1_260_000,
                    "kind": "inferred_change",
                },
            ]
        ),
        segments=pd.DataFrame(),
    )
    merged_both = _merge_breakpoint_coordinates(
        rna_calls, allele_both, merge_window_bp=500_000
    )
    assert merged_both["chr1"] == [1_000_000, 1_260_000, 5_100_000]


def test_self_ref_cohort_table_and_ascn_plot_agree_with_suppressed_clonal_calls():
    import matplotlib.pyplot as plt

    prep = with_reference(_synthetic_dual_bundle(seed=109), "self")
    res = infer(
        prep,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            shared_phase=False, search_threads=2, likelihood_threads=2
        ),
    )
    # Decoupled merged calls must not claim joint-search convergence
    assert (
        res.calls.metadata["search"]
        == "merged fixed cuts (no joint relocation/deletion)"
    )
    assert not res.calls.search["converged"].any()

    cs = res.call_clone_states()
    assert cs.metadata["clonal_calls_suppressed"] is True
    ct = cs.cohort_table()
    assert ct["p_all_baseline"].isna().all()
    assert ct["p_common_altered"].isna().all()
    assert ct["log_bf_common_altered_vs_baseline"].isna().all()

    fig = cs.plot_ascn(group=int(cs.groups[0]))
    try:
        ax = fig.axes[0]
        major = [line for line in ax.lines if line.get_color() == "#be4b26"]
        n_assessed = sum(cs.metadata["assessed_region_mask"])
        assert len(major) == n_assessed
    finally:
        plt.close(fig)


def test_decoupled_dual_propagates_depth_family_model_settings_and_allele_bias(
    monkeypatch,
):
    from barcodecnv.calling import shared_boundaries as sb
    from barcodecnv.calling.model import estimate_parameters

    prep = with_reference(_synthetic_dual_bundle(seed=110), "self")
    model = HaplotypeCNModelLarge(
        baseline_ploidy=2,
        depth_family="nb",
        correlation_length_bp=15_000_000.0,
        baseline_probability=0.72,
    )
    seen_models = []
    real_fit = sb.fit_shared_boundaries

    def spy_fit(*args, **kwargs):
        seen_models.append(kwargs.get("model"))
        return real_fit(*args, **kwargs)

    calls = sb.fit_decoupled_dual_boundaries(prep, model=model, _fit_fn=spy_fit)
    rna_model = seen_models[0]
    assert rna_model.depth_family == "nb"
    assert rna_model.correlation_length_bp == pytest.approx(15_000_000.0)
    assert rna_model.baseline_probability == pytest.approx(0.72)
    expected_bias = float(estimate_parameters(prep.bundle.prepared()).allele_logit_bias)
    assert calls.parameters.allele_logit_bias == pytest.approx(expected_bias)


def test_infer_honours_single_reference_decision_and_standalone_fallback_matches_calls():
    from dataclasses import replace

    from barcodecnv.grouping.segment_evidence import (
        _is_self_referenced_prepared,
        _resolve_grouping_calls,
    )
    from barcodecnv.grouping.subclonal_mixture import (
        SubclonalMixtureOptions,
        group_clones,
    )

    prep_ext = _synthetic_dual_bundle(seed=111)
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
    # Simulate an infer() call that resolved external pre-Stage-1, then calibrated alpha > 0.50:
    # _resolve_grouping_calls must honour the pre-Stage-1 decision rather than flipping mid-pipeline.
    high_alpha_calls = replace(
        res_ext.calls,
        parameters=replace(res_ext.calls.parameters, alpha=0.75),
        metadata={
            **res_ext.calls.metadata,
            "reference_resolution": dict(
                reference_mode_used="external",
                external_alpha=0.45,
                self_reference_alpha=None,
                reference_mismatch_detected=False,
            ),
        },
    )
    resolved_calls, using_self, diag = _resolve_grouping_calls(
        high_alpha_calls, SubclonalMixtureOptions(reference_mode="auto")
    )
    assert using_self is False
    assert diag["reference_mode_used"] == "external"
    assert not _is_self_referenced_prepared(resolved_calls.prepared)

    # Standalone group_clones() without reference_resolution that switches to
    # self-reference (both explicit reference_mode="self" and automatic
    # reference_mode="auto" fallback) must recompute regional state evidence
    # under the selected self-reference/parameters rather than reusing cached
    # external-reference likelihoods, while keeping discovery provenance intact.
    from barcodecnv.calling.region_states import assess_region_states
    from barcodecnv.prep.evidence import with_self_reference

    prep_bad = _synthetic_dual_bundle(seed=112, bad_external_ref=True)
    res_bad_ext = infer(
        prep_bad,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            reference_mode="external",
            shared_phase=False,
            search_threads=2,
            likelihood_threads=2,
        ),
    )
    ext_calls = replace(
        res_bad_ext.calls,
        metadata={
            k: v
            for k, v in res_bad_ext.calls.metadata.items()
            if k != "reference_resolution"
        },
    )
    ext_ll = ext_calls.assess_regions().log_likelihoods.copy()
    assert ext_calls.state_evidence is not None

    for req_mode, expected_mode in (("self", "self"), ("auto", "self_fallback")):
        grouped = group_clones(
            ext_calls, options=SubclonalMixtureOptions(reference_mode=req_mode)
        )
        assert grouped.metadata["reference_mode_used"] == expected_mode
        assert _is_self_referenced_prepared(grouped.calls.prepared)
        # Discovery reference remains identifiable on retained discovery outputs
        disc_calls = grouped.calls.metadata["discovery_reference"]
        disc_group = grouped.metadata["discovery_reference"]
        assert disc_calls["mode"] == "external"
        assert disc_calls["alpha"] == pytest.approx(float(ext_calls.parameters.alpha))
        assert disc_group == disc_calls
        # Regional evidence used by clone_states matches a fresh self-ref calculation
        # and does NOT reuse the cached external-reference likelihoods.
        fresh_self = assess_region_states(
            replace(
                ext_calls,
                prepared=with_self_reference(ext_calls.prepared),
                parameters=grouped.calls.parameters,
                state_evidence=None,
            )
        )
        used_ev = grouped.calls.assess_regions()
        np.testing.assert_allclose(
            used_ev.log_likelihoods, fresh_self.log_likelihoods, atol=1e-12
        )
        assert not np.allclose(used_ev.log_likelihoods, ext_ll)
        cs = grouped.call_clone_states()
        assert cs.metadata["clonal_calls_suppressed"] is True
        cs_used = grouped.call_clone_states(allow_self_ref_clonal=True)
        cs_fresh = replace(
            grouped, calls=replace(grouped.calls, state_evidence=fresh_self)
        ).call_clone_states(allow_self_ref_clonal=True)
        np.testing.assert_allclose(
            cs_used.probabilities, cs_fresh.probabilities, atol=1e-12
        )

    # Direct replace() changing prepared reference or parameters also invalidates
    # cached state_evidence automatically without requiring state_evidence=None.
    rebound_ref = replace(ext_calls, prepared=with_self_reference(ext_calls.prepared))
    assert rebound_ref.state_evidence is None
    np.testing.assert_allclose(
        rebound_ref.assess_regions().log_likelihoods,
        assess_region_states(replace(rebound_ref, state_evidence=None)).log_likelihoods,
        atol=1e-12,
    )
    rebound_param = replace(
        ext_calls, parameters=replace(ext_calls.parameters, alpha=0.10, mu=0.0)
    )
    assert rebound_param.state_evidence is None
    np.testing.assert_allclose(
        rebound_param.assess_regions().log_likelihoods,
        assess_region_states(
            replace(rebound_param, state_evidence=None)
        ).log_likelihoods,
        atol=1e-12,
    )


def test_explicit_external_reference_mode_errors_when_unavailable():
    from dataclasses import replace

    from barcodecnv.grouping.subclonal_mixture import (
        SubclonalMixtureOptions,
        group_clones,
    )

    prep_base = _synthetic_dual_bundle(seed=120)
    # 1. Prepared evidence with no external reference (zero reference_fractions)
    prep_no_ref = prepared_from_bundle(
        replace(
            prep_base.bundle,
            reference_fractions=np.zeros_like(prep_base.bundle.reference_fractions),
        ),
        kind="dual",
    )
    with pytest.raises(ValueError, match="reference_mode='external'"):
        infer(
            prep_no_ref,
            model=HaplotypeCNModelLarge(baseline_ploidy=2),
            options=InferenceOptions(reference_mode="external", shared_phase=False),
        )

    # 2. Prepared evidence backed by cohort self-reference
    prep_self = with_reference(prep_base, "self")
    with pytest.raises(ValueError, match="reference_mode='external'"):
        infer(
            prep_self,
            model=HaplotypeCNModelLarge(baseline_ploidy=2),
            options=InferenceOptions(reference_mode="external", shared_phase=False),
        )

    # 3. Conflicting reference="self" + reference_mode="external"
    with pytest.raises(ValueError, match="reference='self'"):
        infer(
            prep_base,
            reference="self",
            model=HaplotypeCNModelLarge(baseline_ploidy=2),
            options=InferenceOptions(reference_mode="external", shared_phase=False),
        )

    # 4. Standalone group_clones on self-referenced calls with reference_mode="external"
    res_self = infer(
        prep_self,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            shared_phase=False, search_threads=2, likelihood_threads=2
        ),
    )
    with pytest.raises(ValueError, match="reference_mode='external'"):
        group_clones(
            res_self.calls,
            options=SubclonalMixtureOptions(reference_mode="external"),
        )


def test_inference_options_single_owner_merging_and_conflict_rejection():
    from barcodecnv import SharedBoundaryOptions, SubclonalMixtureOptions

    # Thread-only override in grouping_options must preserve top-level reference_mode & placement_odds
    opts = InferenceOptions(
        reference_mode="self",
        placement_odds=33.0,
        grouping_options=SubclonalMixtureOptions(threads=2),
    )
    g_opts = opts.resolved_grouping_options()
    assert g_opts.reference_mode == "self"
    assert g_opts.placement_odds == pytest.approx(33.0)
    assert g_opts.threads == 2

    # Non-conflicting boundary_options override preserves top-level boundary_penalty
    b_combined = InferenceOptions(
        boundary_penalty=7.5,
        boundary_options=SharedBoundaryOptions(max_boundaries=12),
    )
    b_opts = b_combined.resolved_boundary_options()
    assert b_opts.boundary_penalty == pytest.approx(7.5)
    assert b_opts.max_boundaries == 12

    # Matching explicit settings on both levels are accepted
    matched = InferenceOptions(
        reference_mode="self",
        grouping_options=SubclonalMixtureOptions(reference_mode="self", threads=2),
    )
    assert matched.resolved_grouping_options().reference_mode == "self"

    # Conflicting settings raise ValueError immediately
    with pytest.raises(ValueError, match="Conflicting 'reference_mode'"):
        InferenceOptions(
            reference_mode="self",
            grouping_options=SubclonalMixtureOptions(reference_mode="external"),
        )
    with pytest.raises(ValueError, match="Conflicting 'placement_odds'"):
        InferenceOptions(
            placement_odds=33.0,
            grouping_options=SubclonalMixtureOptions(placement_odds=5.0),
        )
    with pytest.raises(ValueError, match="Conflicting 'boundary_penalty'"):
        InferenceOptions(
            boundary_penalty=7.5,
            boundary_options=SharedBoundaryOptions(boundary_penalty=3.0),
        )

    # End-to-end: thread-only grouping_options executes self-ref & logs requested="self"
    prep_ext = _synthetic_dual_bundle(seed=121)
    res = infer(
        prep_ext,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            reference_mode="self",
            placement_odds=33.0,
            shared_phase=False,
            likelihood_threads=2,
            grouping_options=SubclonalMixtureOptions(threads=2, restarts=1),
        ),
    )
    assert res.metadata["resolved"]["reference_mode_requested"] == "self"
    assert res.metadata["resolved"]["reference_mode_used"] == "self"
    assert res.metadata["options"]["placement_odds"] == pytest.approx(33.0)

    # Run metadata derives reference_mode_requested from grouping_options when set there
    res_nested = infer(
        prep_ext,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            shared_phase=False,
            likelihood_threads=2,
            grouping_options=SubclonalMixtureOptions(
                reference_mode="self", threads=2, restarts=1
            ),
        ),
    )
    assert res_nested.metadata["resolved"]["reference_mode_requested"] == "self"
    assert res_nested.metadata["resolved"]["reference_mode_used"] == "self"


def test_save_propagates_clone_state_errors_and_records_skip_reason(
    tmp_path, monkeypatch
):
    from dataclasses import replace

    prep = with_reference(_synthetic_dual_bundle(seed=122), "self")
    res = infer(
        prep,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            shared_phase=False, search_threads=2, likelihood_threads=2
        ),
    )

    # 1. Unexpected failure in call_clone_states must propagate instead of being swallowed
    def boom(*args, **kwargs):
        raise RuntimeError("clone state calculation failed")

    unpopulated = replace(res, subclonal_states=None, composed_clone_states=None)
    monkeypatch.setattr(unpopulated, "call_clone_states", boom)
    with pytest.raises(RuntimeError, match="clone state calculation failed"):
        unpopulated.save(tmp_path / "failing_save", plots=False)

    monkeypatch.undo()
    # 2. Assigned grouping writes subclonal_states.tsv and records status="written"
    ok_dir = tmp_path / "ok_save"
    res.save(ok_dir, plots=False)
    assert (ok_dir / "subclonal_states.tsv").exists()
    ok_meta = json.loads((ok_dir / "summary.json").read_text())
    assert ok_meta["subclonal_states"]["status"] == "written"
    assert ok_meta["subclonal_states"]["path"] == "subclonal_states.tsv"
    assert ok_meta["subclonal_states"]["n_regions"] >= 1

    # 3. Grouping with no assigned barcodes skips clone/subclonal states and records reason
    unassigned = replace(
        res,
        groups=np.zeros_like(res.groups),
        subclonal_states=None,
        composed_clone_states=None,
    )
    skip_dir = tmp_path / "unassigned_save"
    unassigned.save(skip_dir, plots=False)
    assert not (skip_dir / "subclonal_states.tsv").exists()
    assert not (skip_dir / "clone_states.tsv").exists()
    skip_meta = json.loads((skip_dir / "summary.json").read_text())
    assert skip_meta["subclonal_states"] == {
        "status": "skipped",
        "reason": "no_assigned_barcodes",
    }
    assert skip_meta["clone_states"] == {
        "status": "skipped",
        "reason": "no_assigned_barcodes",
    }


def test_python_quickstart_examples_are_executable(tmp_path):
    import pandas as pd

    import barcodecnv as bc

    prep = with_reference(_synthetic_dual_bundle(seed=123), "self")
    out = tmp_path / "quickstart_results"
    result = bc.infer(
        prep,
        model=bc.HaplotypeCNModelLarge(baseline_ploidy=2),
        options=bc.InferenceOptions(
            shared_phase=False, search_threads=2, likelihood_threads=2
        ),
        out=out,
    )
    groups = result.groups_table()
    edges = result.tree_edges_table()
    events = result.calls.events_table()
    clone_states = result.call_clone_states()

    # Build a small 1-based gene annotation matching the bundle's genes and run gene_table()
    b = prep.bundle
    genes_df = pd.DataFrame(
        {
            "chromosome": [b.grid.chrom[i] for i in b.gene_markers],
            "start": [int(b.grid.start[i]) + 1 for i in b.gene_markers],
            "end": [int(b.grid.end[i]) for i in b.gene_markers],
            "gene": list(b.gene_ids),
            "gene_name": list(b.gene_ids),
        }
    )
    clone_genes = clone_states.gene_table(genes_df)

    assert len(groups) == 6
    assert isinstance(edges, pd.DataFrame)
    assert isinstance(events, pd.DataFrame)
    assert not clone_genes.empty

    fig_sig = result.plot_signals()
    fig_cs = clone_states.plot()
    try:
        assert fig_sig is not None
        assert fig_cs is not None
        if not edges.empty:
            fig_tree = result.plot_tree()
            try:
                assert fig_tree is not None
            finally:
                plt.close(fig_tree)
    finally:
        plt.close(fig_sig)
        plt.close(fig_cs)

    reloaded = bc.load_result(out)
    assert len(reloaded.groups_table()) == 6


def test_call_boundaries_plus_group_clones_reproduces_infer_for_dual_and_counts(
    tmp_path,
):
    import pandas as pd

    import barcodecnv as bc

    prep_dual = with_reference(_synthetic_dual_bundle(seed=124), "self")
    prep_counts = prep_dual.counts

    for kind, prep, model in (
        ("dual", prep_dual, bc.HaplotypeCNModelLarge(baseline_ploidy=2)),
        ("counts", prep_counts, bc.TotalCNModel3States(baseline_ploidy=2)),
    ):
        opts = bc.InferenceOptions(
            seed=7311,
            search_threads=2,
            likelihood_threads=2,
        )
        direct = bc.infer(prep, model=model, options=opts)
        calls = bc.call_boundaries(
            prep, model=model, options=opts, out=tmp_path / f"calls_{kind}"
        )
        split = bc.group_clones(calls, options=opts.resolved_grouping_options())

        pd.testing.assert_frame_equal(
            calls.boundaries, direct.calls.boundaries, check_like=False
        )
        pd.testing.assert_frame_equal(
            calls.segments, direct.calls.segments, check_like=False
        )
        np.testing.assert_array_equal(split.groups, direct.groups)
        pd.testing.assert_frame_equal(split.groups_table(), direct.groups_table())
        pd.testing.assert_frame_equal(
            split.tree_edges_table(), direct.tree_edges_table()
        )
        pd.testing.assert_frame_equal(
            split.call_clone_states().table(), direct.call_clone_states().table()
        )
        # Dual call_boundaries matches infer()'s shared-phase and decoupled Stage 1
        if kind == "dual":
            assert calls.metadata["resolved"]["stage1_mode"] == "decoupled_self_ref"
            assert calls.metadata["resolved"]["shared_phase_used"] is True
        reloaded_calls = bc.load_result(tmp_path / f"calls_{kind}")
        pd.testing.assert_frame_equal(reloaded_calls.segments, calls.segments)
