"""Tests for GroupingModelSpec propagation, locus units, gene islands, and contraction."""

from types import SimpleNamespace

import matplotlib
import numpy as np
import pandas as pd
import pytest
from _helpers import _synthetic_subclonal_dual_calls

matplotlib.use("Agg")

import barcodecnv as bcnv
from barcodecnv import api
from barcodecnv.calling.model import HaplotypeCNModel1, Parameters
from barcodecnv.core.genome import locus_unit_spans as _locus_unit_spans
from barcodecnv.grouping.partition_fit import PartitionFit
from barcodecnv.grouping.segment_evidence import (
    _load_gene_islands,
)


@pytest.fixture(scope="module")
def subclonal_dual_calls():
    return _synthetic_subclonal_dual_calls()


def test_locus_unit_flank_attaches_utr_snps_without_merging_genes():
    genes = pd.DataFrame(
        {
            "chromosome": ["chr1", "chr1", "chr1"],
            "start": [10_000, 15_000, 200_000],
            "end": [12_000, 17_000, 205_000],
        }
    )
    islands = _load_gene_islands(genes)
    # 3 distinct genes stay 3 separate islands (never merged by flank padding)
    assert len(islands["chr1"][0]) == 3

    # Positions:
    # - 10_500 inside gene 0
    # - 15_500 inside gene 1 (only 3 kb from gene 0 end — must NOT merge!)
    # - 27_000 is 10 kb downstream of gene 1 (within 25 kb flank -> attaches to gene 1)
    # - 100_000 is >25 kb from both gene 1 and gene 2 (stays intergenic)
    # - 190_000 is 10 kb upstream of gene 2 (within 25 kb flank -> attaches to gene 2)
    # - 202_000 inside gene 2
    positions = np.array(
        [10_500, 15_500, 27_000, 100_000, 190_000, 202_000], dtype=np.int64
    )

    u0_s, u0_e = _locus_unit_spans(positions, "chr1", islands, flank_bp=0)
    # Without flank: [0], [1], [2, 3, 4] (intergenic gap), [5]
    assert list(zip(u0_s.tolist(), u0_e.tolist())) == [
        (0, 1),
        (1, 2),
        (2, 5),
        (5, 6),
    ]

    u25_s, u25_e = _locus_unit_spans(positions, "chr1", islands, flank_bp=25_000)
    # With 25 kb flank:
    # - gene 0: [0] (distinct from gene 1!)
    # - gene 1 + 10 kb downstream UTR SNP: [1, 2]
    # - far intergenic SNP: [3]
    # - 10 kb upstream UTR SNP + gene 2: [4, 5]
    assert list(zip(u25_s.tolist(), u25_e.tolist())) == [
        (0, 1),
        (1, 3),
        (3, 4),
        (4, 6),
    ]


def test_cohort_diagnostics_flags_expression_skew_and_rna_only_splits():
    """Cohort diagnostics warn on extreme expression skew / RNA-only dual splits without altering calls."""
    from barcodecnv.grouping.subclonal_mixture import _compute_cohort_diagnostics

    # 1. RNA-only dual splits across 6 variable segments (0/6 allele-supported, 2 opposed)
    q_cnt, b_cnt, r_cnt, s_cnt = 1, 4, 6, 4
    ll_grid = np.zeros((q_cnt, b_cnt, r_cnt, s_cnt), dtype=float)
    # Clones 0 (bcs 0,1) = baseline (s=0); Clone 1 (bcs 2,3) = altered (s=1) on all 6 segs
    ll_grid[0, 0:2, :, 0] = 10.0
    ll_grid[0, 2:4, :, 1] = 10.0
    af_ll = np.zeros((b_cnt, r_cnt, s_cnt), dtype=float)
    # On segments 0 and 1, BAF actively opposes s=1 vs s=0 (-3.0 total); segments 2..5 uninformative (0)
    af_ll[2:4, 0:2, 1] = -2.0
    channels = SimpleNamespace(
        channels=SimpleNamespace(
            dual=True,
            grid=SimpleNamespace(alleles=af_ll),
        ),
        mu_log_w=np.array([0.0]),
        segment_ll_marginal=None,
    )
    state_prior = np.array([0.8, 0.1, 0.05, 0.05])
    fit = PartitionFit(
        membership=np.array([0, 0, 1, 1]),
        n_groups=2,
        score=0.0,
        log_clonal=np.zeros(r_cnt),
        log_subclonal=np.zeros(r_cnt),
        subclonal_probability=np.ones(r_cnt),
    )
    bc_offset = np.array([0.0, 0.05, -0.1, -0.6])  # max|offset| = 0.6 > 0.35

    class _DummyCalls:
        class prepared:
            bundle = None

        model = None

    diag = _compute_cohort_diagnostics(
        _DummyCalls(),
        channels,
        ll_grid,
        state_prior,
        fit,
        bc_offset,
        using_self_ref=True,
        threads=1,
    )
    assert diag["expression_heterogeneity_warning"] is True
    assert np.isclose(diag["max_abs_barcode_offset"], 0.6)
    cc = diag["channel_concordance"]
    assert cc["n_variable_segments"] == 6
    assert cc["n_allele_supported"] == 0
    assert cc["n_allele_opposed"] == 2
    assert cc["n_rna_only"] == 4
    assert cc["rna_only_warning"] is True

    # 2. Shared cohort-wide allelic imbalance (identical af_ll across all barcodes favouring
    #    two altered states s=1 and s=3 equally over baseline s=0, while RNA separates
    #    Clone 0 -> s=1 vs Clone 1 -> s=3): earns ZERO allele support for the split!
    ll_shared = np.zeros((q_cnt, b_cnt, r_cnt, s_cnt), dtype=float)
    ll_shared[0, 0:2, :, 1] = 20.0
    ll_shared[0, 2:4, :, 3] = 20.0
    af_shared = np.zeros((b_cnt, r_cnt, s_cnt), dtype=float)
    af_shared[:, :, 1] = 10.0
    af_shared[:, :, 3] = 10.0
    diag_shared = _compute_cohort_diagnostics(
        _DummyCalls(),
        SimpleNamespace(
            channels=SimpleNamespace(
                dual=True,
                grid=SimpleNamespace(alleles=af_shared),
            ),
            mu_log_w=np.array([0.0]),
            segment_ll_marginal=None,
        ),
        ll_shared,
        state_prior,
        fit,
        np.array([0.0, 0.01, -0.01, 0.01]),
        using_self_ref=True,
        threads=1,
    )
    cc_shared = diag_shared["channel_concordance"]
    assert cc_shared["n_variable_segments"] == 6
    assert cc_shared["n_allele_supported"] == 0
    assert cc_shared["n_allele_opposed"] == 0
    assert cc_shared["n_rna_only"] == 6
    assert cc_shared["rna_only_warning"] is True

    # 3. Positive control: allele ratios genuinely differ between groups
    #    (Clone 0 favours s=0, Clone 1 favours s=1 on 4/6 segments) -> no warnings
    af_ok = np.zeros((b_cnt, r_cnt, s_cnt), dtype=float)
    af_ok[0:2, 0:4, 0] = 5.0
    af_ok[2:4, 0:4, 1] = 5.0
    diag_ok = _compute_cohort_diagnostics(
        _DummyCalls(),
        SimpleNamespace(
            channels=SimpleNamespace(
                dual=True,
                grid=SimpleNamespace(alleles=af_ok),
            ),
            mu_log_w=np.array([0.0]),
            segment_ll_marginal=None,
        ),
        ll_grid,
        state_prior,
        fit,
        np.array([0.0, 0.02, -0.02, 0.01]),
        using_self_ref=True,
        threads=1,
    )
    assert diag_ok["expression_heterogeneity_warning"] is False
    assert diag_ok["channel_concordance"]["n_allele_supported"] == 4
    assert diag_ok["channel_concordance"]["n_allele_opposed"] == 0
    assert diag_ok["channel_concordance"]["rna_only_warning"] is False


def test_infer_to_compose_preserves_grouping_options_and_explicit_gene_islands(
    tmp_path, monkeypatch, subclonal_dual_calls
):
    """Astra 9ba27ce Finding #1: infer() -> compose_clone_states() retains fitted grouping options and explicit genes= islands."""
    from barcodecnv.grouping import segment_evidence as se

    calls = subclonal_dual_calls
    prep = calls.prepared

    # Build an explicit gene annotation collapsing all chr1..chr6 spans into ONE island per chromosome
    c1_rows = calls.segments[calls.segments["chromosome"] == "chr1"]
    c1_start = int(c1_rows["start"].min())
    c1_end = int(c1_rows["end"].max())
    one_island_genes = pd.DataFrame(
        [
            {
                "gene": f"ISLAND_{ch}",
                "chromosome": ch,
                "start": 1,
                "end": 50_000_000,
            }
            for ch in ("chr1", "chr2", "chr3", "chr4", "chr5", "chr6")
        ]
    )

    nondefault_grp_opts = api.SubclonalMixtureOptions(
        restarts=1,
        clonal_anchor=False,
        nuisance=api.SegmentNuisanceOptions(rna_drift_sd=0.8, reference_bias_sd=0.0),
    )
    inf_opts = bcnv.InferenceOptions(
        boundary_options=api.SharedBoundaryOptions(
            centromeres=(), boundary_penalty=30.0
        ),
        grouping_options=nondefault_grp_opts,
    )
    grouping = bcnv.infer(
        prep,
        genes=one_island_genes,
        options=inf_opts,
        out=tmp_path / "infer_out",
    )
    # The request retains automatic defaults. Downstream calls use the actual fit.
    assert (
        grouping.metadata["options"]["grouping_options"]["regulatory_probability"]
        is None
    )
    assert grouping.fitted_options.regulatory_probability == 0.05
    assert grouping.fitted_options.nuisance == nondefault_grp_opts.nuisance
    assert grouping.model_spec().options is grouping.fitted_options
    assert grouping.gene_islands is not None
    assert len(grouping.gene_islands["chr1"][0]) == 1

    # Supply a ClonalProfileResult that splits chr1 in half -> forces _score_clone_subintervals()
    mid = (c1_start + c1_end) // 2
    split_prof = bcnv.ClonalProfileResult(
        segments=pd.DataFrame(
            [
                dict(
                    chromosome="chr1",
                    start=c1_start,
                    end=mid,
                    mb=(mid - c1_start) / 1e6,
                    n_active_genes=16,
                    state="1+1",
                    copy_number=2.0,
                    expected_fold=1.0,
                    obs_dosage=1.0,
                    het_gene_fraction=0.70,
                    n_allele_genes=16,
                    posterior_support=0.99,
                    is_baseline=True,
                    caveat="",
                    ancestral_supported=True,
                    allelic_status="resolved",
                ),
                dict(
                    chromosome="chr1",
                    start=mid,
                    end=c1_end,
                    mb=(c1_end - mid) / 1e6,
                    n_active_genes=16,
                    state="2+1",
                    copy_number=3.0,
                    expected_fold=1.5,
                    obs_dosage=1.5,
                    het_gene_fraction=0.70,
                    n_allele_genes=16,
                    posterior_support=0.99,
                    is_baseline=False,
                    caveat="",
                    ancestral_supported=True,
                    allelic_status="resolved",
                ),
            ]
        ),
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        kind="dual",
        metadata={"reference_mode": "reference_free"},
    )

    seen_calls: list[tuple[float, float, int]] = []
    orig_build = se._build_evidence_channels

    def _spy_build(calls_arg, included_arg, islands_arg, opts_arg, *args, **kwargs):
        from collections.abc import Mapping

        n_c1 = (
            len(islands_arg["chr1"][0])
            if isinstance(islands_arg, Mapping) and "chr1" in islands_arg
            else -1
        )
        seen_calls.append(
            (
                float(opts_arg.nuisance.rna_drift_sd),
                float(opts_arg.nuisance.reference_bias_sd),
                n_c1,
            )
        )
        return orig_build(
            calls_arg, included_arg, islands_arg, opts_arg, *args, **kwargs
        )

    monkeypatch.setattr(se, "_build_evidence_channels", _spy_build)

    comp_direct = bcnv.compose_clone_states(grouping, clonal_profile=split_prof)
    assert len(seen_calls) >= 1
    for drift, bias, n_c1 in seen_calls:
        assert drift == pytest.approx(0.8)
        assert bias == pytest.approx(0.0)
        assert n_c1 == 1

    # Reloaded snapshot must preserve both options and 1-island gene_islands identically
    reloaded = bcnv.load_result(tmp_path / "infer_out", prepared=prep)
    assert reloaded.fitted_options == grouping.fitted_options
    assert reloaded.gene_islands is not None
    assert len(reloaded.gene_islands["chr1"][0]) == 1
    seen_calls.clear()
    comp_reloaded = bcnv.compose_clone_states(reloaded, clonal_profile=split_prof)
    assert len(seen_calls) >= 1
    for drift, bias, n_c1 in seen_calls:
        assert drift == pytest.approx(0.8)
        assert bias == pytest.approx(0.0)
        assert n_c1 == 1
    pd.testing.assert_frame_equal(comp_direct.table(), comp_reloaded.table())


def test_collapse_unsupported_edges_noop_preserves_likelihoods_and_state_probabilities(
    subclonal_dual_calls,
):
    """Astra 979f597 Finding #1: no-op edge contraction retains offset grid, islands, and exact state posteriors."""
    from barcodecnv.grouping.tree_contraction import collapse_unsupported_edges

    calls = subclonal_dual_calls
    grouping = bcnv.group_clones(
        calls,
        options=api.SubclonalMixtureOptions(
            restarts=1,
            clonal_anchor=False,
            nuisance=api.SegmentNuisanceOptions(
                rna_drift_sd=0.055, reference_bias_sd=0.20
            ),
        ),
    )
    assert grouping.segment_offset_log_likelihoods is not None
    assert grouping.segment_offset_log_likelihoods.shape[0] > 1
    assert grouping.gene_islands is not None

    before_cs = bcnv.call_clone_states(grouping)
    # Threshold well below any supported edge -> zero edges contracted (no-op branch)
    after_grp = collapse_unsupported_edges(grouping, min_allele_log_bf=-100.0)
    assert after_grp.metadata["edge_collapse"]["n_edges_collapsed"] == 0
    np.testing.assert_array_equal(after_grp.groups, grouping.groups)
    assert after_grp.segment_log_likelihoods is not None
    assert after_grp.segment_offset_log_likelihoods is not None
    assert (
        after_grp.segment_offset_log_likelihoods.shape
        == grouping.segment_offset_log_likelihoods.shape
    )
    assert after_grp.gene_islands is not None
    after_cs = bcnv.call_clone_states(after_grp)
    np.testing.assert_allclose(
        after_cs.probabilities, before_cs.probabilities, atol=1e-12
    )
    pd.testing.assert_frame_equal(after_cs.table(), before_cs.table())


def test_exported_subclonal_states_allele_support_matches_live_explicit_gene_islands(
    tmp_path, subclonal_dual_calls
):
    """Astra 979f597 Finding #2: call_clone_states() and exported subclonal_states.tsv honour stored gene_islands."""
    calls = subclonal_dual_calls
    prep = calls.prepared

    one_island_genes = pd.DataFrame(
        [
            {
                "gene": f"ISLAND_{ch}",
                "chromosome": ch,
                "start": 1,
                "end": 50_000_000,
            }
            for ch in ("chr1", "chr2", "chr3", "chr4", "chr5", "chr6")
        ]
    )
    grp_opts = api.SubclonalMixtureOptions(
        restarts=1,
        clonal_anchor=False,
        nuisance=api.SegmentNuisanceOptions(rna_drift_sd=0.055, reference_bias_sd=0.20),
    )
    out_dir = tmp_path / "infer_allele_export"
    grouping = bcnv.group_clones(
        calls, genes=one_island_genes, options=grp_opts, out=out_dir
    )

    live_explicit = bcnv.call_clone_states(grouping, genes=one_island_genes).table()
    live_default = bcnv.call_clone_states(grouping).table()
    reloaded = bcnv.load_result(out_dir, prepared=prep)
    reloaded_default = bcnv.call_clone_states(reloaded).table()

    # Live (with or without re-passing genes=) and reloaded must match identically
    pd.testing.assert_frame_equal(live_default, live_explicit)
    pd.testing.assert_frame_equal(reloaded_default, live_explicit)

    # Exported subclonal_states.tsv must match live allele_support and allele_log_bf on chr1
    exported = pd.read_csv(out_dir / "subclonal_states.tsv", sep="\t")
    sub_rids = set(exported["region_id"].astype(str))
    live_sub = live_explicit[live_explicit["region_id"].isin(sub_rids)].reset_index(
        drop=True
    )
    assert list(exported["state"]) == list(live_sub["state"])
    assert list(exported["independent_phase_allele_support"]) == list(
        live_sub["independent_phase_allele_support"]
    )
    np.testing.assert_allclose(
        exported["independent_phase_allele_log_bf"].to_numpy(dtype=float),
        live_sub["independent_phase_allele_log_bf"].to_numpy(dtype=float),
        atol=1e-9,
        equal_nan=True,
    )
    # With a single chr1 island, LOIO drops the only island -> chr1 gain is rna_only
    c1_exp = exported[(exported["chromosome"] == "chr1") & (exported["state"] != "1+1")]
    assert not c1_exp.empty
    assert (c1_exp["independent_phase_allele_support"] == "rna_only").all()

    # Explicit override with multi-island annotation still takes precedence over stored islands
    b = prep.bundle
    multi_genes = pd.DataFrame(
        {
            "gene": list(b.gene_ids),
            "chromosome": [b.grid.chrom[i] for i in b.gene_markers],
            "start": b.gene_starts,
            "end": b.gene_ends,
        }
    )
    override_tbl = bcnv.call_clone_states(grouping, genes=multi_genes).table()
    c1_ov = override_tbl[
        (override_tbl["chromosome"] == "chr1") & (override_tbl["state"] != "1+1")
    ]
    assert not c1_ov.empty
    assert (c1_ov["independent_phase_allele_support"] == "allele_supported").all()


def test_explicit_missing_genes_file_raises_and_contraction_rejects_conflicting_genes(
    tmp_path, subclonal_dual_calls
):
    """Astra 9d15cb7 Findings #1 & #2: missing genes= path raises FileNotFoundError; conflicting override on contraction raises ValueError."""
    from barcodecnv.grouping.tree_contraction import collapse_unsupported_edges

    calls = subclonal_dual_calls
    one_island_genes = pd.DataFrame(
        [
            {
                "gene": f"ISLAND_{ch}",
                "chromosome": ch,
                "start": 1,
                "end": 50_000_000,
            }
            for ch in ("chr1", "chr2", "chr3", "chr4", "chr5", "chr6")
        ]
    )
    opts = api.SubclonalMixtureOptions(
        restarts=1,
        clonal_anchor=False,
        nuisance=api.SegmentNuisanceOptions(rna_drift_sd=0.055, reference_bias_sd=0.20),
    )
    grp_one = bcnv.group_clones(calls, genes=one_island_genes, options=opts)
    grp_multi = bcnv.group_clones(calls, options=opts)

    missing_gtf = tmp_path / "does_not_exist.gtf"
    # 1. Missing explicit annotation file must fail fast instead of falling back to markers
    with pytest.raises(FileNotFoundError):
        bcnv.call_clone_states(grp_one, genes=missing_gtf)
    with pytest.raises(FileNotFoundError):
        collapse_unsupported_edges(grp_one, genes=missing_gtf)
    with pytest.raises(FileNotFoundError):
        bcnv.group_clones(calls, genes=missing_gtf, options=opts)

    # 2. Conflicting genes= override on collapse_unsupported_edges must raise ValueError
    #    even when stored edge score exceeds threshold (before any no-op short-circuit)
    with pytest.raises(ValueError, match="refit"):
        collapse_unsupported_edges(
            grp_multi, min_allele_log_bf=40.0, genes=one_island_genes
        )

    # Supplying the matching fitted annotation succeeds cleanly
    same_res = collapse_unsupported_edges(
        grp_one, min_allele_log_bf=-100.0, genes=one_island_genes
    )
    np.testing.assert_array_equal(same_res.groups, grp_one.groups)


def test_gene_annotation_gtf_tsv_dataframe_identical_islands_and_allele_support(
    tmp_path, subclonal_dual_calls
):
    """Astra ed29f63 Findings #1 & #2: GTF, TSV, and DataFrame (with aliases, shuffled rows,
    and starts crossing powers of ten) yield identical merged gene islands and allele support."""
    from barcodecnv.grouping.segment_evidence import _load_gene_islands

    # 1. Shuffled overlapping + disjoint spans crossing powers of 10 (75k .. 100Mb)
    records = [
        ("G5", "11", 100_336_856, 100_400_000),
        ("G3", "11", 9_500_000, 9_600_000),
        ("G1b", "11", 90_000, 110_000),  # overlaps G1a -> merges to 75_780..110_000
        ("G4", "11", 10_500_000, 10_600_000),
        ("G2", "11", 500_000, 520_000),
        ("G1a", "11", 75_780, 95_000),
    ]
    expected_starts = np.array([75_780, 500_000, 9_500_000, 10_500_000, 100_336_856])
    expected_ends = np.array([110_000, 520_000, 9_600_000, 10_600_000, 100_400_000])

    gtf_path = tmp_path / "chr11.gtf"
    gtf_path.write_text(
        "".join(
            f'chr{ch}\ttest\tgene\t{st}\t{en}\t.\t+\t.\tgene_id "{gid}"; gene_name "{gid}";\n'
            for gid, ch, st, en in records
        )
    )
    df_alias = pd.DataFrame(
        records, columns=["gene_id", "chrom", "gene_start", "gene_end"]
    )
    tsv_path = tmp_path / "chr11.tsv"
    df_alias.to_csv(tsv_path, sep="\t", index=False)
    df_span_only = pd.DataFrame(
        [(ch, st, en) for _, ch, st, en in records], columns=["chrom", "start", "end"]
    )

    for src in (gtf_path, tsv_path, df_alias, df_span_only):
        islands = _load_gene_islands(src)
        assert islands is not None and "chr11" in islands
        np.testing.assert_array_equal(islands["chr11"][0], expected_starts)
        np.testing.assert_array_equal(islands["chr11"][1], expected_ends)

    # Invalid spans must raise consistently for TSV and DataFrame
    bad_order = pd.DataFrame(
        {"gene": ["G1"], "chrom": ["chr1"], "start": [200], "end": [100]}
    )
    bad_tsv = tmp_path / "bad_order.tsv"
    bad_order.to_csv(bad_tsv, sep="\t", index=False)
    with pytest.raises(ValueError, match="precede"):
        _load_gene_islands(bad_order)
    with pytest.raises(ValueError, match="precede"):
        _load_gene_islands(bad_tsv)

    # 2. End-to-end Stage-2 parity across GTF, TSV, and DataFrame on 6-barcode dual fixture
    #    (32 genes per chromosome with starts crossing 1e6 and 1e7, shuffled, with chrom alias)
    calls = subclonal_dual_calls
    prep = calls.prepared
    b = prep.bundle
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(b.gene_ids))
    bundle_rows = [
        (
            str(b.gene_ids[i]),
            str(b.grid.chrom[int(b.gene_markers[i])]).removeprefix("chr"),
            int(b.gene_starts[i]),
            int(b.gene_ends[i]),
        )
        for i in perm
    ]
    full_gtf = tmp_path / "full.gtf"
    full_gtf.write_text(
        "".join(
            f'chr{ch}\ttest\tgene\t{st}\t{en}\t.\t+\t.\tgene_id "{gid}"; gene_name "{gid}";\n'
            for gid, ch, st, en in bundle_rows
        )
    )
    full_df = pd.DataFrame(
        bundle_rows, columns=["gene_id", "chrom", "gene_start", "gene_end"]
    )
    full_tsv = tmp_path / "full.tsv"
    full_df.to_csv(full_tsv, sep="\t", index=False)

    grp_opts = api.SubclonalMixtureOptions(
        restarts=1,
        clonal_anchor=False,
        nuisance=api.SegmentNuisanceOptions(rna_drift_sd=0.055, reference_bias_sd=0.20),
    )
    res_gtf = bcnv.group_clones(
        calls, genes=full_gtf, options=grp_opts, out=tmp_path / "out_gtf"
    )
    res_tsv = bcnv.group_clones(
        calls, genes=full_tsv, options=grp_opts, out=tmp_path / "out_tsv"
    )
    res_df = bcnv.group_clones(
        calls, genes=full_df, options=grp_opts, out=tmp_path / "out_df"
    )

    for ch in res_gtf.gene_islands:
        np.testing.assert_array_equal(
            res_tsv.gene_islands[ch][0], res_gtf.gene_islands[ch][0]
        )
        np.testing.assert_array_equal(
            res_tsv.gene_islands[ch][1], res_gtf.gene_islands[ch][1]
        )
        np.testing.assert_array_equal(
            res_df.gene_islands[ch][0], res_gtf.gene_islands[ch][0]
        )
        np.testing.assert_array_equal(
            res_df.gene_islands[ch][1], res_gtf.gene_islands[ch][1]
        )

    sub_gtf = pd.read_csv(tmp_path / "out_gtf/subclonal_states.tsv", sep="\t")
    sub_tsv = pd.read_csv(tmp_path / "out_tsv/subclonal_states.tsv", sep="\t")
    sub_df = pd.read_csv(tmp_path / "out_df/subclonal_states.tsv", sep="\t")
    for other in (sub_tsv, sub_df):
        assert list(other["state"]) == list(sub_gtf["state"])
        assert list(other["independent_phase_allele_support"]) == list(
            sub_gtf["independent_phase_allele_support"]
        )
        np.testing.assert_allclose(
            other["independent_phase_allele_log_bf"].to_numpy(dtype=float),
            sub_gtf["independent_phase_allele_log_bf"].to_numpy(dtype=float),
            atol=1e-9,
            equal_nan=True,
        )

    # 3. Single-island DataFrame with 'chrom' alias must match TSV (rna_only, never marker-level),
    #    and a position-only genes= table must never discard fitted spans on call_clone_states().
    one_df_alias = pd.DataFrame(
        [
            {"gene_id": f"ISLAND_{ch}", "chrom": ch, "start": 1, "end": 50_000_000}
            for ch in ("chr1", "chr2", "chr3", "chr4", "chr5", "chr6")
        ]
    )
    one_tsv = tmp_path / "one_island.tsv"
    one_df_alias.to_csv(one_tsv, sep="\t", index=False)
    one_from_df = bcnv.group_clones(
        calls, genes=one_df_alias, options=grp_opts, out=tmp_path / "out_one_df"
    )
    one_from_tsv = bcnv.group_clones(
        calls, genes=one_tsv, options=grp_opts, out=tmp_path / "out_one_tsv"
    )
    assert set(one_from_df.gene_islands) == set(one_from_tsv.gene_islands)
    for ch in one_from_df.gene_islands:
        np.testing.assert_array_equal(
            one_from_df.gene_islands[ch][0], one_from_tsv.gene_islands[ch][0]
        )
        np.testing.assert_array_equal(
            one_from_df.gene_islands[ch][1], one_from_tsv.gene_islands[ch][1]
        )
    s_one_df = pd.read_csv(tmp_path / "out_one_df/subclonal_states.tsv", sep="\t")
    s_one_tsv = pd.read_csv(tmp_path / "out_one_tsv/subclonal_states.tsv", sep="\t")
    assert list(s_one_df["independent_phase_allele_support"]) == list(
        s_one_tsv["independent_phase_allele_support"]
    )
    np.testing.assert_allclose(
        s_one_df["independent_phase_allele_log_bf"].to_numpy(dtype=float),
        s_one_tsv["independent_phase_allele_log_bf"].to_numpy(dtype=float),
        atol=1e-9,
        equal_nan=True,
    )
    c1_one = s_one_df[(s_one_df["chromosome"] == "chr1") & (s_one_df["state"] != "1+1")]
    assert (
        not c1_one.empty
        and (c1_one["independent_phase_allele_support"] == "rna_only").all()
    )

    pos_only_df = pd.DataFrame(
        {
            "gene_id": [str(g) for g in b.gene_ids],
            "chrom": [str(b.grid.chrom[int(m)]) for m in b.gene_markers],
            "position": ((b.gene_starts + b.gene_ends) // 2).astype(int),
        }
    )
    cs_live = bcnv.call_clone_states(one_from_df).table()
    cs_pos_only = bcnv.call_clone_states(one_from_df, genes=pos_only_df).table()
    pd.testing.assert_frame_equal(cs_pos_only, cs_live)


def test_grouping_model_spec_shared_across_downstream_stages_and_contraction(
    tmp_path, monkeypatch, subclonal_dual_calls
):
    """Unified GroupingModelSpec keeps options, ploidy, nuclear offsets, and islands aligned across all downstream stages."""
    from barcodecnv.grouping import segment_evidence as se
    from barcodecnv.grouping.subclonal_mixture import GroupingModelSpec
    from barcodecnv.grouping.tree_contraction import collapse_unsupported_edges

    calls = subclonal_dual_calls
    prep = calls.prepared
    one_island = pd.DataFrame(
        [
            {"gene_id": f"ISLAND_{ch}", "chrom": ch, "start": 1, "end": 50_000_000}
            for ch in ("chr1", "chr2", "chr3", "chr4", "chr5", "chr6")
        ]
    )
    grp_opts = api.SubclonalMixtureOptions(
        restarts=1,
        clonal_anchor=False,
        nuisance=api.SegmentNuisanceOptions(
            rna_drift_sd=0.42, reference_bias_sd=0.0, ase_nodes=7
        ),
    )
    out_dir = tmp_path / "spec_out"
    grouping = bcnv.group_clones(calls, genes=one_island, options=grp_opts, out=out_dir)
    reloaded = bcnv.load_result(out_dir, prepared=prep)

    spec_live = grouping.model_spec()
    spec_reload = reloaded.model_spec()
    assert isinstance(spec_live, GroupingModelSpec)
    assert spec_live.options == spec_reload.options
    assert spec_live.options.nuisance.rna_drift_sd == pytest.approx(0.42)
    assert spec_live.options.nuisance.reference_bias_sd == pytest.approx(0.0)
    assert spec_live.options.nuisance.ase_nodes == 7
    assert spec_live.baseline_ploidy == pytest.approx(spec_reload.baseline_ploidy)
    assert spec_live.barcode_nuclear_offsets is not None
    np.testing.assert_allclose(
        spec_live.barcode_nuclear_offsets, spec_reload.barcode_nuclear_offsets
    )
    assert (
        spec_live.gene_islands is not None
        and len(spec_live.gene_islands["chr1"][0]) == 1
    )
    assert (
        spec_reload.gene_islands is not None
        and len(spec_reload.gene_islands["chr1"][0]) == 1
    )

    # Verify active edge contraction routes through build_evidence_channels with bc_offset_override
    seen_bc_override: list[bool] = []
    orig_build = se._build_evidence_channels

    def _spy_build(*args, **kwargs):
        seen_bc_override.append(kwargs.get("bc_offset_override") is not None)
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(se, "_build_evidence_channels", _spy_build)
    contracted = collapse_unsupported_edges(grouping, min_allele_log_bf=1e6)
    assert seen_bc_override == [True]
    assert contracted.fitted_options is grouping.fitted_options
    assert contracted.model_spec().options == spec_live.options
    assert (
        contracted.model_spec().gene_islands is not None
        and len(contracted.model_spec().gene_islands["chr1"][0]) == 1
    )


def test_resources_genome_check_and_model_spec_invariants(
    tmp_path, subclonal_dual_calls
):
    """Astra 83ad7ca release finding + model_spec follow-ups:
    1. Mismatched Resources.genome raises before scoring (with or without out=); GRCh38 matches hg38.
    2. Multi-ploidy scan rebuild reproduces fitted likelihoods exactly (both zero & nonzero widths).
    3. model_spec() derives locus_units from resolved islands and handles detached no-segments snapshots.
    4. build_grouping_evidence() aligns all state-indexed arrays and rejects unknown target_labels.
    """
    from dataclasses import replace

    from barcodecnv.grouping.subclonal_mixture import build_grouping_evidence
    from barcodecnv.grouping.tree_contraction import collapse_unsupported_edges
    from barcodecnv.prep.evidence import with_self_reference

    calls = subclonal_dual_calls
    prep = calls.prepared
    one_island_df = pd.DataFrame(
        [
            {"gene": f"ISLAND_{ch}", "chromosome": ch, "start": 1, "end": 50_000_000}
            for ch in ("chr1", "chr2", "chr3", "chr4", "chr5", "chr6")
        ]
    )
    gtf_path = tmp_path / "one_island.gtf"
    gtf_path.write_text(
        "".join(
            f'{r.chromosome}\ttest\tgene\t{r.start}\t{r.end}\t.\t+\t.\tgene_id "{r.gene}";\n'
            for r in one_island_df.itertuples(index=False)
        )
    )

    res_hg19 = bcnv.Resources.from_paths(genes=gtf_path, genome="hg19")
    res_grch38 = bcnv.Resources.from_paths(genes=gtf_path, genome="GRCh38")
    inf_opts = bcnv.InferenceOptions(
        boundary_options=api.SharedBoundaryOptions(
            centromeres=(), boundary_penalty=30.0
        ),
        grouping_options=api.SubclonalMixtureOptions(
            restarts=1,
            clonal_anchor=False,
            nuisance=api.SegmentNuisanceOptions(
                rna_drift_sd=0.055, reference_bias_sd=0.20
            ),
        ),
    )

    # 1. Mismatched Resources.genome fails fast in-memory AND on export; GRCh38 matches hg38
    with pytest.raises(ValueError, match="disagree"):
        bcnv.infer(prep, genes=res_hg19, options=inf_opts)
    with pytest.raises(ValueError, match="disagree"):
        bcnv.infer(prep, genes=res_hg19, options=inf_opts, out=tmp_path / "bad_out")

    grp_exp = bcnv.infer(
        prep, genes=res_grch38, options=inf_opts, out=tmp_path / "grch38_out"
    )
    grp_ok = bcnv.group_clones(
        grp_exp.calls, genes=res_grch38, options=inf_opts.grouping_options
    )
    np.testing.assert_array_equal(grp_ok.groups, grp_exp.groups)
    with pytest.raises(ValueError, match="disagree"):
        bcnv.call_clone_states(grp_ok, genes=res_hg19)
    with pytest.raises(ValueError, match="disagree"):
        collapse_unsupported_edges(grp_ok, genes=res_hg19)

    # 2. Multi-ploidy 2N/3N scan rebuild reproduces exact barcode/state log-likelihoods
    #    both for zero nuisance widths (exact RNA) and nonzero nuisance widths (same spline grid)
    prep_self = with_self_reference(prep)
    calls_self = api.fit_shared_boundaries(
        prep_self,
        model=HaplotypeCNModel1(),
        parameters=Parameters(alpha=0.05, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    for drift, bias in [(0.0, 0.0), (0.055, 0.20)]:
        opts_scan = api.SubclonalMixtureOptions(
            baseline_ploidy_grid=(2.0, 3.0),
            restarts=1,
            clonal_anchor=False,
            nuisance=api.SegmentNuisanceOptions(
                rna_drift_sd=drift, reference_bias_sd=bias
            ),
        )
        grp_scan = bcnv.group_clones(calls_self, options=opts_scan)
        inc = np.arange(len(calls_self.segments), dtype=int)
        from barcodecnv.grouping.segment_evidence import marginalize_offset_grid

        _, ch_g, ll_g, mu_w, _, _ = build_grouping_evidence(grp_scan, calls_self, inc)
        rebuilt = (
            ch_g.segment_ll_marginal
            if ch_g.segment_ll_marginal is not None
            else marginalize_offset_grid(ll_g, mu_w)
        )
        rebuilt = rebuilt - np.max(rebuilt, axis=-1, keepdims=True)
        np.testing.assert_allclose(
            rebuilt, grp_scan.segment_log_likelihoods, atol=1e-11
        )

    # 3. model_spec() derives locus_units from resolved islands and handles detached no-segments snapshots
    marker_grp = replace(
        grp_ok,
        gene_islands=None,
        metadata={**grp_ok.metadata, "locus_units": "markers"},
    )
    assert marker_grp.model_spec().locus_units == "markers"
    spec_ov = marker_grp.model_spec(genes=one_island_df)
    assert spec_ov.gene_islands is not None
    assert spec_ov.locus_units == "gene_islands"

    empty_grp = bcnv.group_clones(
        calls,
        options=api.SubclonalMixtureOptions(
            exclude_chromosomes=("chr1", "chr2", "chr3", "chr4", "chr5", "chr6"),
            restarts=1,
            clonal_anchor=False,
        ),
    )
    empty_dir = tmp_path / "empty_snap"
    empty_grp.save(empty_dir)
    detached = bcnv.load_result(empty_dir)
    assert detached.calls.prepared is None
    det_spec = detached.model_spec()
    assert det_spec.gene_islands is None
    assert det_spec.locus_units == "markers"

    # 4. build_grouping_evidence() aligns all state-indexed arrays and rejects unknown target_labels
    inc_all = np.arange(len(grp_ok.calls.segments), dtype=int)
    _, ch_nat, ll_nat, _, sp_nat, lbl_nat = build_grouping_evidence(
        grp_ok, grp_ok.calls, inc_all
    )
    assert ch_nat.channels.aligned((*lbl_nat, lbl_nat[0])) is None
    rev_lbl = tuple(reversed(lbl_nat))
    _, ch_rev, ll_rev, _, sp_rev, lbl_out = build_grouping_evidence(
        grp_ok, grp_ok.calls, inc_all, target_labels=rev_lbl
    )
    assert lbl_out == rev_lbl
    assert tuple(ch_rev.channels.state_labels) == rev_lbl
    np.testing.assert_allclose(ll_rev, ll_nat[:, :, :, ::-1], atol=1e-12)
    np.testing.assert_allclose(sp_rev, sp_nat[::-1], atol=1e-12)
    np.testing.assert_allclose(
        ch_rev.channels.grid.alleles,
        ch_nat.channels.grid.alleles[:, :, ::-1],
        atol=1e-12,
    )

    with pytest.raises(ValueError, match="disagree"):
        build_grouping_evidence(
            grp_ok,
            grp_ok.calls,
            inc_all,
            target_labels=(*lbl_nat[:-1], "INVALID_STATE"),
        )


def test_model_spec_gene_islands_immutable_and_fractional_ploidy_grid_exact(
    subclonal_dual_calls,
):
    """Astra edc48db model_spec follow-ups: gene_islands are read-only and fractional ploidy grids replay exactly."""

    from barcodecnv.grouping.subclonal_mixture import build_grouping_evidence
    from barcodecnv.prep.evidence import with_self_reference

    calls = subclonal_dual_calls
    one_island = pd.DataFrame(
        [
            {"gene": f"ISLAND_{ch}", "chromosome": ch, "start": 1, "end": 50_000_000}
            for ch in ("chr1", "chr2", "chr3", "chr4", "chr5", "chr6")
        ]
    )
    grp = bcnv.group_clones(
        calls,
        genes=one_island,
        options=api.SubclonalMixtureOptions(restarts=1, clonal_anchor=False),
    )

    # 1. Mutating spec.gene_islands must fail and never alter fitted grouping state
    spec = grp.model_spec()
    assert spec.gene_islands is not None and "chr1" in spec.gene_islands
    with pytest.raises(TypeError):
        del spec.gene_islands["chr1"]  # type: ignore[attr-defined]
    with pytest.raises(TypeError):
        spec.gene_islands["chr1"] = (np.array([1]), np.array([2]))  # type: ignore[index]
    with pytest.raises(ValueError):
        spec.gene_islands["chr1"][0][0] = 999
    assert "chr1" in grp.gene_islands

    # 2. Fractional ploidy grid (2.0, 7/3) preserves exact floats & replays with 0 nats difference
    prep_self = with_self_reference(calls.prepared)
    calls_self = api.fit_shared_boundaries(
        prep_self,
        model=HaplotypeCNModel1(),
        parameters=Parameters(alpha=0.05, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    frac_grid = (2.0, 7.0 / 3.0)
    grp_frac = bcnv.group_clones(
        calls_self,
        options=api.SubclonalMixtureOptions(
            baseline_ploidy_grid=frac_grid, restarts=1, clonal_anchor=False
        ),
    )
    assert grp_frac.model_spec().ploidy_grid == frac_grid
    inc = np.arange(len(calls_self.segments), dtype=int)
    from barcodecnv.grouping.segment_evidence import marginalize_offset_grid

    _, ch_g, ll_g, mu_w, _, _ = build_grouping_evidence(grp_frac, calls_self, inc)
    rebuilt = (
        ch_g.segment_ll_marginal
        if ch_g.segment_ll_marginal is not None
        else marginalize_offset_grid(ll_g, mu_w)
    )
    rebuilt = rebuilt - np.max(rebuilt, axis=-1, keepdims=True)
    np.testing.assert_allclose(rebuilt, grp_frac.segment_log_likelihoods, atol=1e-12)

    # 3. Near-equal ploidy candidates (2.0, 2.000001) retain two distinct score entries
    near_grid = (2.0, 2.000001)
    grp_near = bcnv.group_clones(
        calls_self,
        options=api.SubclonalMixtureOptions(
            baseline_ploidy_grid=near_grid, restarts=1, clonal_anchor=False
        ),
    )
    assert len(grp_near.metadata["baseline_ploidy_scores"]) == 2
    assert grp_near.model_spec().ploidy_grid == near_grid


def test_gene_island_resolution_prefers_verified_provenance_gtf(tmp_path):
    """_resolve_gene_islands prefers verified provenance GTF over expressed-only bundle spans."""
    from dataclasses import replace

    from _helpers import _dual_calls

    from barcodecnv.grouping.segment_evidence import _resolve_gene_islands
    from barcodecnv.prep.downloads import digest
    from barcodecnv.prep.evidence import prepared_from_bundle

    calls = _dual_calls(n_barcodes=4, n_loci=12)
    # Full GTF-like table containing an extra unexpressed gene G_EXTRA not in bundle
    gtf_tsv = tmp_path / "genes.tsv"
    gtf_tsv.write_text(
        "gene\tchromosome\tstart\tend\n"
        "G000\tchr1\t90000\t110000\n"
        "G_EXTRA\tchr1\t5000000\t5050000\n"
    )
    sha = digest(gtf_tsv)
    # Give bundle explicit gene_starts/gene_ends (only G000..G011) AND provenance pointing to gtf_tsv
    b = replace(
        calls.prepared.bundle,
        gene_starts=np.arange(1, 13, dtype=np.int64) * 100_000,
        gene_ends=np.arange(1, 13, dtype=np.int64) * 100_000 + 1000,
    )
    prov = {
        **calls.prepared.provenance,
        "inputs": {"genes": {"path": str(gtf_tsv), "sha256": sha}},
    }
    calls_with_prov = replace(
        calls, prepared=prepared_from_bundle(b, kind="dual", provenance=prov)
    )
    islands = _resolve_gene_islands(calls_with_prov)
    assert islands is not None and "chr1" in islands
    # Must include G_EXTRA's island at 5_000_000 from verified provenance GTF, not just bundle spans
    assert 5_000_000 in islands["chr1"][0].tolist()

    # Tampering with provenance GTF must now be detected via SHA-256 verification
    gtf_tsv.write_text("gene\tchromosome\tstart\tend\nG000\tchr1\t1\t2\n")
    with pytest.raises(ValueError, match="changed since preparation"):
        _resolve_gene_islands(calls_with_prov)


def test_cohort_diagnostics_alpha_p05_ignores_clonal_anchor_debiasing(
    subclonal_dual_calls,
):
    """_compute_cohort_diagnostics evaluates alpha_p05 on un-debiased self-ref fractions."""
    from barcodecnv.calling.depth_controls import DepthOptions
    from barcodecnv.grouping.clonal_anchors import apply_clonal_self_ref_anchors
    from barcodecnv.grouping.reference_resolution import _estimate_reference_alpha
    from barcodecnv.grouping.tree_contraction import _compute_cohort_diagnostics

    unanchored = subclonal_dual_calls
    anchors = [
        {
            "chromosome": f"chr{c}",
            "start": 0,
            "end": 50_000_000,
            "expected_fold": 2.0,
        }
        for c in (1, 2, 3)
    ]
    anchored, _, changed = apply_clonal_self_ref_anchors(unanchored, anchors)
    assert changed and anchored is not None

    # Raw _estimate_reference_alpha on anchored bundle sees artificial 2x skew (> 0.08)
    raw_anchored_alpha = _estimate_reference_alpha(
        anchored.prepared.bundle,
        anchored.model,
        None,
        depth_opts=DepthOptions(0.05, likelihood_threads=1),
        center_offset=False,
    )
    assert raw_anchored_alpha > 0.08

    b_cnt = len(unanchored.barcodes)
    r_cnt = len(unanchored.segments)
    s_cnt = len(unanchored.model.states)
    ll_grid = np.zeros((1, b_cnt, r_cnt, s_cnt), dtype=float)
    channels = SimpleNamespace(
        channels=SimpleNamespace(
            dual=True,
            grid=SimpleNamespace(alleles=np.zeros((b_cnt, r_cnt, s_cnt), dtype=float)),
        ),
        mu_log_w=np.array([0.0]),
        segment_ll_marginal=None,
    )
    state_prior = np.full(s_cnt, 1.0 / s_cnt)
    fit = PartitionFit(
        membership=np.zeros(b_cnt, dtype=int),
        n_groups=1,
        score=0.0,
        log_clonal=np.zeros(r_cnt),
        log_subclonal=np.zeros(r_cnt),
        subclonal_probability=np.zeros(r_cnt),
    )
    bc_offset = np.zeros(b_cnt)

    diag_unanchored = _compute_cohort_diagnostics(
        unanchored,
        channels,
        ll_grid,
        state_prior,
        fit,
        bc_offset,
        using_self_ref=True,
        threads=1,
    )
    diag_anchored = _compute_cohort_diagnostics(
        anchored,
        channels,
        ll_grid,
        state_prior,
        fit,
        bc_offset,
        using_self_ref=True,
        threads=1,
    )
    assert diag_anchored["alpha_p05"] == diag_unanchored["alpha_p05"]
    assert diag_anchored["expression_heterogeneity_warning"] is False
