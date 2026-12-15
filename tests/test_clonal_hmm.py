"""Tests for Layer-1 Clonal HMM inference, reference projection, and bound diagnostics."""

import matplotlib
import numpy as np
import pandas as pd
import pytest
from _helpers import _synthetic_clonal_hmm_bundle
from scipy.sparse import csc_matrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import barcodecnv as bcnv
from barcodecnv.io.bundle import CellBundle
from barcodecnv.io.data import Grid, Loci
from barcodecnv.prep.evidence import prepared_from_bundle


def test_infer_clonal_profile_dual_2n_3n_and_counts():
    # Options validation
    with pytest.raises(ValueError, match="baseline_ploidy"):
        bcnv.ClonalHMMOptions(baseline_ploidy=4.0)
    with pytest.raises(ValueError, match="switch_penalty"):
        bcnv.ClonalHMMOptions(switch_penalty=0.0)
    with pytest.raises(ValueError, match="loh_snp_rate_ratio"):
        bcnv.ClonalHMMOptions(loh_snp_rate_ratio=1.5)

    # Dual 2N cohort: auto-selects 2N and recovers sub-arm chr3 gain, chr5 CN-LOH, chr17p 1+0
    prep_2n = _synthetic_clonal_hmm_bundle(dual=True, ploidy=2)
    res_2n = bcnv.infer_clonal_profile(prep_2n)
    assert isinstance(res_2n, bcnv.ClonalProfileResult)
    assert res_2n.kind == "dual"
    assert res_2n.ploidy == 2.0
    assert res_2n.ploidy_log_evidence[2.0] > res_2n.ploidy_log_evidence[3.0]

    ev_2n = res_2n.events()
    chr3_ev = ev_2n[ev_2n["chromosome"] == "chr3"]
    assert len(chr3_ev) == 1
    assert chr3_ev.iloc[0]["state"] == "2+1"
    assert chr3_ev.iloc[0]["start"] > 50_000_000  # sub-arm breakpoint recovered!

    chr5_ev = ev_2n[ev_2n["chromosome"] == "chr5"]
    assert len(chr5_ev) == 1
    assert chr5_ev.iloc[0]["state"] == "2+0"

    chr17_ev = ev_2n[ev_2n["chromosome"] == "chr17"]
    assert len(chr17_ev) == 1
    assert chr17_ev.iloc[0]["state"] == "1+0"
    assert chr17_ev.iloc[0]["end"] < 40_000_000  # sub-arm p-arm loss recovered!
    assert chr17_ev.iloc[0]["posterior_support"] > 0.8

    fig_2n = res_2n.plot()
    assert fig_2n is not None
    plt.close(fig_2n)

    # Dual 3N cohort: auto-selects 3N and separates 3+0 CN-LOH, LOH loss, and 2+2 gain
    prep_3n = _synthetic_clonal_hmm_bundle(dual=True, ploidy=3)
    res_3n = bcnv.infer_clonal_profile(prep_3n)
    assert res_3n.ploidy == 3.0
    assert res_3n.ploidy_log_evidence[3.0] > res_3n.ploidy_log_evidence[2.0]
    ev_3n = res_3n.events()
    assert (ev_3n.loc[ev_3n["chromosome"] == "chr5", "state"] == "3+0").any()
    chr8_states = set(ev_3n.loc[ev_3n["chromosome"] == "chr8", "state"])
    assert "2+2" in chr8_states
    assert bool(chr8_states & {"1+0", "2+0"})

    # Counts-only mode recovers strong chr17p loss and chr3q gain without alleles
    prep_cnt = _synthetic_clonal_hmm_bundle(dual=False, ploidy=2)
    res_cnt = bcnv.infer_clonal_profile(prep_cnt)
    assert res_cnt.kind == "counts"
    assert res_cnt.ploidy == 2.0
    ev_cnt = res_cnt.events()
    assert (ev_cnt.loc[ev_cnt["chromosome"] == "chr17", "state"] == "loss").any()
    assert (ev_cnt.loc[ev_cnt["chromosome"] == "chr3", "state"] == "gain").any()

    fig_cnt = res_cnt.plot()
    assert fig_cnt is not None
    plt.close(fig_cnt)


def test_shrunk_external_reference_and_self_ref_fallback_preservation():
    from barcodecnv.prep.evidence import with_self_reference

    prep_2n = _synthetic_clonal_hmm_bundle(dual=True, ploidy=2)
    b = prep_2n.bundle
    rng = np.random.default_rng(999)

    # Construct a diploid normal external reference (removing the synthetic clonal
    # CN shifts on chr3q=1.55x and chr17p=0.48x) plus heavy-tailed cell-type marker
    # outliers (10% of genes off by ~10x).
    mean_x = np.asarray(b.expression.mean(axis=1), dtype=np.float64).ravel()
    chroms = np.asarray(b.grid.chrom)[b.gene_markers]
    starts = np.asarray(b.grid.start)[b.gene_markers]
    true_cn_scale = np.ones(len(mean_x), dtype=np.float64)
    true_cn_scale[(chroms == "chr3") & (starts >= 65_000_000)] = 1.55
    true_cn_scale[(chroms == "chr17") & (starts < 38_000_000)] = 0.48
    diploid_mu = mean_x / true_cn_scale
    noise = rng.normal(0.0, 0.35, size=len(mean_x))
    outliers = rng.random(len(mean_x)) < 0.10
    noise[outliers] += rng.choice([-2.5, 2.5], size=int(outliers.sum()))
    ext_profile = np.maximum(diploid_mu * np.exp(noise), 1e-6)
    ext_profile /= ext_profile.sum()
    ext_map = dict(zip(b.gene_ids, ext_profile.tolist()))

    # 1. Explicit imperfect external reference activates shrunk_external mode
    res_shrunk = bcnv.infer_clonal_profile(prep_2n, reference=ext_map)
    assert res_shrunk.metadata["reference_mode"] == "shrunk_external"
    assert 0.25 < res_shrunk.metadata["reference_shrinkage_beta1"] <= 1.0
    assert res_shrunk.metadata["reference_info_gain"] > 1.3
    assert res_shrunk.ploidy == 2.0
    ev = res_shrunk.events()
    assert (ev.loc[ev["chromosome"] == "chr17", "state"] == "1+0").any()
    assert (ev.loc[ev["chromosome"] == "chr5", "state"] == "2+0").any()
    assert (ev.loc[ev["chromosome"] == "chr3", "state"] == "2+1").any()

    # 2. Pure noise external reference shrinks away and falls back cleanly to reference_free
    rand_vals = rng.lognormal(0.0, 1.0, size=len(b.gene_ids))
    rand_map = dict(zip(b.gene_ids, (rand_vals / rand_vals.sum()).tolist()))
    res_rand = bcnv.infer_clonal_profile(prep_2n, reference=rand_map)
    assert res_rand.metadata["reference_mode"] == "reference_free"

    # 3. with_self_reference preserves original_external_reference so clonal HMM
    # automatically recovers it after a Stage-1/Stage-2 self-ref fallback!
    prep_ext = bcnv.with_reference(prep_2n, ext_map)
    prep_self = with_self_reference(prep_ext)
    res_after_fallback = bcnv.infer_clonal_profile(prep_self)
    assert res_after_fallback.metadata["reference_mode"] == "shrunk_external"
    assert res_after_fallback.metadata["reference_shrinkage_beta1"] > 0.25

    # Explicit reference="none" forces pure reference_free even when ext ref is preserved
    res_forced_free = bcnv.infer_clonal_profile(prep_self, reference="none")
    assert res_forced_free.metadata["reference_mode"] == "reference_free"


def test_missing_snp_catalogue_never_fabricates_loh():
    # Dropping chr1's SNP catalogue (both with and without MeasuredAlleles) must
    # leave diploid chr1 as 1+1 with allelic_status='unresolved', never 2+0.
    for with_ma in (True, False):
        prep = _synthetic_clonal_hmm_bundle(
            dual=True,
            ploidy=2,
            include_measured_alleles=with_ma,
            drop_chrom_snps=("chr1",),
        )
        res = bcnv.infer_clonal_profile(prep, reference="none")
        chr1 = res.table().query("chromosome == 'chr1'")
        assert not chr1.empty
        assert (chr1["state"] == "1+1").all()
        assert (chr1["allelic_status"] == "unresolved").all()
        if with_ma:
            assert res.metadata["loh_density_mode"] == "measured_alleles"
            assert (chr1["n_callable_sites"] == 0).all()
            # Positive control: chr5 CN-LOH and chr17p 1+0 STILL recovered from callable HOM sites!
            ev = res.events()
            assert (ev.loc[ev["chromosome"] == "chr5", "state"] == "2+0").any()
            assert (ev.loc[ev["chromosome"] == "chr17", "state"] == "1+0").any()
        else:
            assert res.metadata["loh_density_mode"] == "unavailable_no_measured_alleles"


def test_regional_reference_error_detected_while_real_2p2_preserved():
    prep = _synthetic_clonal_hmm_bundle(dual=True, ploidy=2)
    b = prep.bundle
    mean_x = np.asarray(b.expression.mean(axis=1), dtype=np.float64).ravel()
    chroms = np.asarray(b.grid.chrom)[b.gene_markers]
    starts = np.asarray(b.grid.start)[b.gene_markers]

    # Controlled well-matched diploid reference (dividing out true chr3q/chr17p CNAs)
    true_cn = np.ones(len(mean_x), dtype=np.float64)
    true_cn[(chroms == "chr3") & (starts >= 65_000_000)] = 1.55
    true_cn[(chroms == "chr17") & (starts < 38_000_000)] = 0.48
    base_ref = np.maximum(mean_x / true_cn, 1e-6)

    for factor in (1.5, 2.0):
        err_ref = base_ref.copy()
        err_ref[chroms == "chr1"] /= factor
        err_ref /= err_ref.sum()
        res_err = bcnv.infer_clonal_profile(
            prep, reference=dict(zip(b.gene_ids, err_ref.tolist()))
        )
        assert res_err.metadata["reference_mode"] == "shrunk_external"
        chr1 = res_err.table().query("chromosome == 'chr1'")
        assert (chr1["state"] == "1+1").all()
        assert (chr1["ref_free_state"] == "1+1").all()
        assert np.allclose(chr1["obs_dosage_ref_free"], 1.0, atol=0.25)

    # Positive control: genuine 2+2 CNA (2.0x tumour expr on chr1, matched 1.0x ref)
    rng = np.random.default_rng(77)
    expr_2p2 = b.expression.toarray().copy()
    c1_idx = np.flatnonzero(chroms == "chr1")
    lam_2p2 = np.maximum(mean_x[c1_idx, None] * 2.0, 0.05)
    gamma_2p2 = rng.gamma(
        shape=2.5, scale=lam_2p2 / 2.5, size=(len(c1_idx), expr_2p2.shape[1])
    )
    expr_2p2[c1_idx] = rng.poisson(gamma_2p2).astype(expr_2p2.dtype)
    from dataclasses import replace

    b2 = replace(
        b,
        expression=csc_matrix(expr_2p2),
        libraries=np.maximum(expr_2p2.sum(axis=0).astype(np.float64), 1.0),
    )
    prep_2p2 = prepared_from_bundle(b2, kind="dual")
    prep_2p2 = replace(prep_2p2, measured_alleles=prep.measured_alleles)
    good_ref = base_ref / base_ref.sum()
    res_2p2 = bcnv.infer_clonal_profile(
        prep_2p2, reference=dict(zip(b.gene_ids, good_ref.tolist()))
    )
    chr1_2p2 = res_2p2.table().query("chromosome == 'chr1'")
    assert (chr1_2p2["state"] == "2+2").all()
    assert (chr1_2p2["log_bf_cna_vs_ref_offset"] > 5.0).all()


def test_pooled_vs_subclonal_ancestral_corroboration():
    from dataclasses import replace

    prep = _synthetic_clonal_hmm_bundle(dual=True, ploidy=2)
    b = prep.bundle
    bcs = np.asarray(b.barcode_labels)
    uniq_bcs = list(dict.fromkeys(bcs.tolist()))
    assert len(uniq_bcs) == 6

    # Modify chr3q SNPs with identical pooled totals (48:24 per SNP) in two ways:
    #   (A) Shared ancestral: all 6 barcodes have 8:4
    #   (B) Subclonal split: 3 barcodes have 10:2 and 3 barcodes have 6:6
    s_chrom = np.asarray(b.grid.chrom)[b.loci.marker]
    s_pos = np.asarray(b.loci.position)
    chr3q_snps = np.flatnonzero((s_chrom == "chr3") & (s_pos >= 65_000_000))
    assert len(chr3q_snps) >= 20

    def _with_chr3q_pattern(pairs_per_bc):
        h1_arr = b.h1.toarray().copy()
        h2_arr = b.h2.toarray().copy()
        h1_arr[chr3q_snps, :] = 0
        h2_arr[chr3q_snps, :] = 0
        for bc_i, bc in enumerate(uniq_bcs):
            cols = np.flatnonzero(bcs == bc)
            k1, k2 = pairs_per_bc[bc_i]
            # Put counts on the first cell of each barcode (exact per-barcode totals)
            h1_arr[chr3q_snps, cols[0]] = k1
            h2_arr[chr3q_snps, cols[0]] = k2
        b_new = replace(b, h1=csc_matrix(h1_arr), h2=csc_matrix(h2_arr))
        p_new = prepared_from_bundle(b_new, kind="dual")
        return replace(p_new, measured_alleles=prep.measured_alleles)

    prep_shared = _with_chr3q_pattern([(8, 4)] * 6)
    prep_split = _with_chr3q_pattern([(10, 2)] * 3 + [(6, 6)] * 3)

    res_shared = bcnv.infer_clonal_profile(prep_shared, reference="none")
    res_split = bcnv.infer_clonal_profile(prep_split, reference="none")

    ev_sh = res_shared.events().query("chromosome == 'chr3'")
    ev_sp = res_split.events().query("chromosome == 'chr3'")
    assert len(ev_sh) == 1 and len(ev_sp) == 1
    assert ev_sh.iloc[0]["state"] == "2+1"
    assert ev_sp.iloc[0]["state"] == "2+1"

    assert bool(ev_sh.iloc[0]["ancestral_supported"]) is True
    assert float(ev_sh.iloc[0]["ancestral_log_bf"]) > 5.0
    assert int(ev_sh.iloc[0]["n_barcodes_conflicting"]) == 0

    assert bool(ev_sp.iloc[0]["ancestral_supported"]) is False
    assert float(ev_sp.iloc[0]["ancestral_log_bf"]) < -20.0
    assert int(ev_sp.iloc[0]["n_barcodes_conflicting"]) >= 3


def test_exact_interval_snp_mapping_unsorted_and_nested():
    from barcodecnv.core.numerics.clonal_hmm import _map_positions_to_genes

    # Unsorted, overlapping, and nested genes:
    #   g0: [500_000, 520_000]  (out of order!)
    #   g1: [100_000, 300_000]  (large host gene)
    #   g2: [150_000, 160_000]  (nested shorter gene inside g1)
    #   g3: [220_000, 230_000]  (nested shorter gene inside g1)
    #   g4: [330_000, 340_000]  (30 kb after g1)
    g_starts = np.array([500_000, 100_000, 150_000, 220_000, 330_000], dtype=np.int64)
    g_ends = np.array([520_000, 300_000, 160_000, 230_000, 340_000], dtype=np.int64)
    s_pos = np.array(
        [
            70_000,  # >25 kb before g1 -> -1
            80_000,  # 20 kb before g1 -> g1
            155_000,  # inside both g1 and g2 -> shorter g2 wins!
            200_000,  # inside g1 only (despite g2 ending before it) -> g1!
            315_000,  # equidistant 15 kb from g1 end and g4 start -> shorter g4 wins!
            310_000,  # 10 kb from g1 end vs 20 kb from g4 -> g1!
            490_000,  # 10 kb before unsorted g0 -> g0!
            600_000,  # >25 kb after g0 -> -1
        ],
        dtype=np.int64,
    )
    fast = _map_positions_to_genes(s_pos, g_starts, g_ends, flank_bp=25_000)
    assert fast.tolist() == [-1, 1, 2, 1, 4, 1, 0, -1]

    # Randomized brute-force equivalence test
    rng = np.random.default_rng(101)
    gs = rng.integers(0, 1_000_000, size=60, dtype=np.int64)
    ge = gs + rng.integers(500, 80_000, size=60, dtype=np.int64)
    sp = rng.integers(0, 1_050_000, size=300, dtype=np.int64)
    got = _map_positions_to_genes(sp, gs, ge, flank_bp=25_000)
    lens = ge - gs
    for j, p in enumerate(sp):
        d = np.maximum(0, np.maximum(gs - p, p - ge))
        ok = np.flatnonzero(d <= 25_000)
        exp = (
            -1
            if not len(ok)
            else int(
                min(ok, key=lambda i: (int(d[i]), int(lens[i]), int(gs[i]), int(i)))
            )
        )
        assert int(got[j]) == exp


def test_api_consistency_reference_chain_and_counts_ploidy_validation():
    from barcodecnv.calling.clonal_hmm import _resolve_external_reference_map
    from barcodecnv.prep.evidence import with_self_reference

    prep = _synthetic_clonal_hmm_bundle(dual=True, ploidy=2)
    genes = prep.bundle.gene_ids
    vals_a = np.arange(1, len(genes) + 1, dtype=np.float64)
    vals_a /= vals_a.sum()
    vals_b = np.arange(len(genes), 0, -1, dtype=np.float64)
    vals_b /= vals_b.sum()
    ref_a = dict(zip(genes, vals_a.tolist()))
    ref_b = dict(zip(genes, vals_b.tolist()))

    # A -> self -> B -> self must recover B, never stale A!
    p_a = bcnv.with_reference(prep, ref_a)
    p_self1 = with_self_reference(p_a)
    p_b = bcnv.with_reference(p_self1, ref_b)
    p_self2 = with_self_reference(p_b)

    rec = _resolve_external_reference_map(p_self2, None)
    assert rec is not None
    # ref_b gives G0000 the largest fraction and G_last the smallest (opposite of ref_a)
    assert rec[genes[0]] > rec[genes[-1]]

    # Counts-only infer_clonal_profile defaults to 2N when baseline_ploidy=None
    # and supports opt-in 3N (2/3/4 ladder) when baseline_ploidy=3.0 is explicit.
    prep_cnt = _synthetic_clonal_hmm_bundle(dual=False, ploidy=3)
    res_cnt_default = bcnv.infer_clonal_profile(prep_cnt)
    assert res_cnt_default.ploidy == 2.0
    assert res_cnt_default.metadata["ploidy_source"] == "default_2n"

    res_cnt_3n = bcnv.infer_clonal_profile(
        prep_cnt, options=bcnv.ClonalHMMOptions(baseline_ploidy=3.0)
    )
    assert res_cnt_3n.ploidy == 3.0
    assert res_cnt_3n.metadata["ploidy_source"] == "user_specified"
    assert set(res_cnt_3n.segments["copy_number"].unique()) <= {2.0, 3.0, 4.0}
    assert res_cnt_3n.segments["caveat"].str.contains("counts-only 3N").all()


def test_clonal_hmm_uses_physical_phase_transitions():
    from dataclasses import replace

    prep = _synthetic_clonal_hmm_bundle(dual=True, ploidy=2)
    b = prep.bundle
    n_loci = len(b.loci.position)
    assert n_loci > 10

    # Construct two extreme physical transition chains on the same loci:
    #   (A) 99.9% same-phase between adjacent SNPs
    #   (B) 99.9% opposite-phase between adjacent SNPs (contradicting consistent h1 > h2!)
    same_mat = np.log(np.array([[0.999, 0.001], [0.001, 0.999]], dtype=np.float64))
    flip_mat = np.log(np.array([[0.001, 0.999], [0.999, 0.001]], dtype=np.float64))
    same_tr = np.broadcast_to(same_mat, (n_loci - 1, 2, 2)).copy()
    flip_tr = np.broadcast_to(flip_mat, (n_loci - 1, 2, 2)).copy()

    def _with_phys(tr):
        loci_new = replace(b.loci, physical_transitions=tr)
        b_new = replace(b, loci=loci_new)
        p_new = prepared_from_bundle(b_new, kind="dual")
        return replace(p_new, measured_alleles=prep.measured_alleles)

    prep_same = _with_phys(same_tr)
    prep_flip = _with_phys(flip_tr)

    # 1. Discovery + ploidy log-evidence must respond strongly to supplied physical links
    res_same = bcnv.infer_clonal_profile(prep_same, reference="none")
    res_flip = bcnv.infer_clonal_profile(prep_flip, reference="none")
    assert res_same.metadata["physical_phase_used"] is True
    assert res_flip.metadata["physical_phase_used"] is True
    assert res_same.ploidy_log_evidence[2.0] > res_flip.ploidy_log_evidence[2.0] + 10.0

    # 2. Regional reference-offset check must also use physical phase links
    mean_x = np.asarray(b.expression.mean(axis=1), dtype=np.float64).ravel()
    chroms = np.asarray(b.grid.chrom)[b.gene_markers]
    starts = np.asarray(b.grid.start)[b.gene_markers]
    true_cn = np.ones(len(mean_x), dtype=np.float64)
    true_cn[(chroms == "chr3") & (starts >= 65_000_000)] = 1.55
    true_cn[(chroms == "chr17") & (starts < 38_000_000)] = 0.48
    ref_prof = np.maximum(mean_x / true_cn, 1e-6)
    ref_prof /= ref_prof.sum()
    ref_dict = dict(zip(b.gene_ids, ref_prof.tolist()))

    ref_same = bcnv.infer_clonal_profile(prep_same, reference=ref_dict)
    ref_flip = bcnv.infer_clonal_profile(prep_flip, reference=ref_dict)
    chr3_same = ref_same.table().query("chromosome == 'chr3' and state == '2+1'")
    assert len(chr3_same) == 1
    bf_same = float(chr3_same["log_bf_cna_vs_ref_offset"].iloc[0])
    # Under opposite-phase links, chr3q 2+1 either collapses to 1+1 or loses BF sharply
    chr3_flip_2p1 = ref_flip.table().query("chromosome == 'chr3' and state == '2+1'")
    if not chr3_flip_2p1.empty:
        bf_flip = float(chr3_flip_2p1["log_bf_cna_vs_ref_offset"].iloc[0])
        assert bf_same > bf_flip + 5.0
    else:
        assert (ref_flip.table().query("chromosome == 'chr3'")["state"] == "1+1").all()

    # Directly verify _phase_integrated_seg_ll (used in regional reference-offset check)
    from barcodecnv.core.numerics.clonal_hmm import _phase_integrated_seg_ll

    t_seg = 12
    em_seg = np.tile(np.array([[2.0, -2.0]]), (t_seg, 1))
    pos_seg = np.arange(t_seg, dtype=np.int64) * 100_000 + 1_000_000
    cm_seg = np.arange(t_seg, dtype=np.float64) * 0.1
    has_r = np.ones(t_seg, dtype=bool)
    snp_ix = np.arange(t_seg, dtype=np.int64)
    ll_same = _phase_integrated_seg_ll(
        em_seg,
        pos_seg,
        cm_seg,
        has_r,
        chrom="chr3",
        snp_idx_seg=snp_ix,
        physical_transitions=same_tr[: t_seg - 1],
    )
    ll_flip = _phase_integrated_seg_ll(
        em_seg,
        pos_seg,
        cm_seg,
        has_r,
        chrom="chr3",
        snp_idx_seg=snp_ix,
        physical_transitions=flip_tr[: t_seg - 1],
    )
    assert ll_same > ll_flip + 20.0


def test_adjacent_clonal_segments_share_one_breakpoint_with_overlapping_genes():
    from dataclasses import replace

    prep = _synthetic_clonal_hmm_bundle(dual=True, ploidy=2)
    b = prep.bundle
    # Artificially inflate gene_ends so every gene span overlaps its neighbours by 200 kb
    starts = b.gene_starts.copy()
    ends = b.gene_ends + 200_000
    b_ov = replace(b, gene_starts=starts, gene_ends=ends)
    prep_ov = prepared_from_bundle(b_ov, kind="dual")
    prep_ov = replace(prep_ov, measured_alleles=prep.measured_alleles)

    res = bcnv.infer_clonal_profile(prep_ov, reference="none")
    df = res.table()
    # Verify chr3 and chr17 actually have multiple clonal states
    assert len(df.query("chromosome == 'chr3'")) >= 2
    assert len(df.query("chromosome == 'chr17'")) >= 2
    # Every base on every chromosome must belong to at most one clonal segment
    for _ch, grp in df.groupby("chromosome", sort=False):
        grp = grp.sort_values(["start", "end"]).reset_index(drop=True)
        assert (grp["end"] >= grp["start"]).all()
        for i in range(len(grp) - 1):
            assert int(grp.loc[i, "end"]) <= int(grp.loc[i + 1, "start"])


def test_masked_paralog_sites_excluded_from_clonal_loh():
    from barcodecnv.prep.paralogs import (
        ParalogOptions,
        ParalogResource,
        collapse_paralogs,
    )

    prep = _synthetic_clonal_hmm_bundle(dual=True, ploidy=2)
    b = prep.bundle
    chroms = np.asarray(b.grid.chrom)[b.gene_markers]
    chr5_genes = {b.gene_ids[i]: 98.0 for i in np.flatnonzero(chroms == "chr5")}

    # Mask ONLY chr5 (leaving chr17p 1+0 LOH unmasked as positive control)
    empty_pairs = pd.DataFrame(
        columns=["gene_a", "gene_b", "chrom", "gap_bp", "max_perc_id"]
    )
    res_chr5 = ParalogResource(
        genome="hg38",
        tandem_pairs=empty_pairs,
        high_id_genes=chr5_genes,
        source="mask-chr5",
    )
    masked_chr5 = collapse_paralogs(
        prep,
        resource=res_chr5,
        options=ParalogOptions(collapse_tandem=False, mask_paralog_snps=True),
    )
    # Raw measured_alleles catalogue is retained untouched for audit
    assert masked_chr5.measured_alleles is prep.measured_alleles

    prof = bcnv.infer_clonal_profile(masked_chr5, reference="none")
    df = prof.table()
    c5 = df[df["chromosome"] == "chr5"]
    assert not c5.empty
    assert int(c5["n_callable_sites"].sum()) == 0
    assert int(c5["n_allele_genes"].sum()) == 0
    assert (c5["allelic_status"] == "unresolved").all()
    assert not (c5["state"] == "2+0").any()
    assert prof.metadata["paralog_snp_mask_applied"] is True
    assert prof.metadata["measured_alleles_sites_masked"] > 0

    # Positive control: unmasked chr17p 1+0 LOH remains resolved and supported
    c17_loss = df[(df["chromosome"] == "chr17") & (df["state"] == "1+0")]
    assert len(c17_loss) == 1
    assert c17_loss.iloc[0]["allelic_status"] == "resolved"
    assert bool(c17_loss.iloc[0]["ancestral_supported"]) is True
    assert int(c17_loss.iloc[0]["n_callable_sites"]) > 0

    # Masking every gene leaves zero callable sites across the genome
    res_all = ParalogResource(
        genome="hg38",
        tandem_pairs=empty_pairs,
        high_id_genes={gid: 99.0 for gid in b.gene_ids},
        source="mask-all",
    )
    masked_all = collapse_paralogs(
        prep,
        resource=res_all,
        options=ParalogOptions(collapse_tandem=False, mask_paralog_snps=True),
    )
    prof_all = bcnv.infer_clonal_profile(
        masked_all,
        reference="none",
        options=bcnv.ClonalHMMOptions(baseline_ploidy=2.0),
    )
    assert prof_all.metadata["loh_density_mode"] == "unavailable_no_callable_sites"
    df_all = prof_all.table()
    assert int(df_all["n_callable_sites"].sum()) == 0
    assert (df_all["allelic_status"] == "unresolved").all()
    assert not df_all.loc[df_all["state"] == "2+0", "ancestral_supported"].any()
    c5_all = df_all[df_all["chromosome"] == "chr5"]
    assert not c5_all.empty
    assert (c5_all["state"] == "1+1").all()
    assert c5_all["is_baseline"].all()


def test_clonal_reference_projection_matches_with_reference():
    from barcodecnv.calling.clonal_hmm import _resolve_external_reference_map
    from barcodecnv.prep.paralogs import (
        ParalogOptions,
        ParalogResource,
        collapse_paralogs,
    )

    prep = _synthetic_clonal_hmm_bundle(dual=False, ploidy=2)
    b = prep.bundle
    # Create a 5-gene tandem cluster on chr1 (genes 0..4)
    g = b.gene_ids[:5]
    pairs = pd.DataFrame(
        [(g[i], g[i + 1], "1", 10_000, 90.0) for i in range(4)],
        columns=["gene_a", "gene_b", "chrom", "gap_bp", "max_perc_id"],
    )
    res = ParalogResource(
        genome="hg38",
        tandem_pairs=pairs,
        high_id_genes={},
        source="tandem-5",
    )
    collapsed = collapse_paralogs(
        prep,
        resource=res,
        options=ParalogOptions(
            collapse_tandem=True, tandem_max_gap_bp=2_000_000, mask_paralog_snps=False
        ),
    )
    rep_gene = g[2]
    assert rep_gene in collapsed.bundle.gene_ids
    assert g[0] not in collapsed.bundle.gene_ids

    mean_x = np.asarray(b.expression.mean(axis=1), dtype=np.float64).ravel()
    ext_vals = np.maximum(mean_x, 1e-6)
    ext_vals = ext_vals / ext_vals.sum()
    ext_profile = dict(zip(b.gene_ids, ext_vals.tolist()))
    expected_cluster_total = sum(ext_profile[m] for m in g)

    # Both entry points must see the exact summed cluster baseline
    ref_direct = _resolve_external_reference_map(collapsed, ext_profile)
    assert ref_direct is not None
    assert ref_direct[rep_gene] == pytest.approx(expected_cluster_total)

    attached = bcnv.with_reference(collapsed, ext_profile)
    prof_attached = bcnv.infer_clonal_profile(attached)
    prof_direct = bcnv.infer_clonal_profile(collapsed, reference=ext_profile)

    assert (
        prof_direct.metadata["reference_mode"]
        == prof_attached.metadata["reference_mode"]
    )
    assert prof_direct.metadata["reference_shrinkage_beta1"] == pytest.approx(
        prof_attached.metadata["reference_shrinkage_beta1"]
    )
    pd.testing.assert_frame_equal(prof_direct.table(), prof_attached.table())


def test_fit_left_truncated_normal_bounded_against_exponential_degeneracy():
    from barcodecnv.core.numerics.distributions import (
        fit_left_truncated_normal as _fit_left_truncated_normal,
    )

    rng = np.random.default_rng(123)
    # 1. Well-behaved interior Gaussian left-truncated at u_min -> exact interior recovery
    u_min = -2.2
    raw = rng.normal(loc=-1.2, scale=1.4, size=12_000)
    u_gauss = raw[raw >= u_min]
    mu_g, sig_g = _fit_left_truncated_normal(u_gauss, u_min)
    assert abs(mu_g - (-1.2)) < 0.15
    assert abs(sig_g - 1.4) < 0.12

    # 2. Strongly right-skewed / heavy-tailed excess (Var > Mean^2) where unconstrained
    #    MLE diverges to mu -> -inf, sigma -> +inf (previously (-339, 19.5) on RBL2).
    u_heavy = u_min + np.concatenate(
        [rng.exponential(scale=0.8, size=3000), rng.uniform(5.0, 12.0, size=60)]
    )
    mu_h, sig_h = _fit_left_truncated_normal(u_heavy, u_min)
    assert np.isfinite(mu_h) and np.isfinite(sig_h)
    assert 0.2 <= sig_h <= 4.0 + 1e-9
    t_h = (u_min - mu_h) / sig_h
    assert -2.0 - 1e-9 <= t_h <= 2.0 + 1e-9


def test_clonal_hmm_reports_active_bounds_and_bound_sensitive_calls():
    from scipy.sparse import csc_matrix

    from barcodecnv.calling.clonal_hmm import _fit_left_truncated_normal_detailed
    from barcodecnv.prep.evidence import prepared_from_bundle

    # 1. Direct detailed helper distinguishes interior vs active upper bound
    rng = np.random.default_rng(123)
    u_min = -2.2
    raw = rng.normal(loc=-1.2, scale=1.4, size=8_000)
    _, _, _, active_int = _fit_left_truncated_normal_detailed(raw[raw >= u_min], u_min)
    assert active_int == ()
    u_heavy = u_min + np.concatenate(
        [rng.exponential(scale=0.8, size=3000), rng.uniform(5.0, 12.0, size=60)]
    )
    _, _, t_heavy, active_heavy = _fit_left_truncated_normal_detailed(u_heavy, u_min)
    assert "t_upper" in active_heavy
    assert t_heavy == pytest.approx(2.0, abs=1e-3)

    # 2. Interior clonal HMM run records no active bounds and zero bound-sensitive calls
    def _make_counts_bundle(lam_per_gene: np.ndarray, *, rng_b) -> object:
        n_cells_b = 160
        n_chrom_b = 6
        g_per_c_b = len(lam_per_gene) // n_chrom_b
        chroms_b, starts_b, ends_b, gids_b = [], [], [], []
        for c in range(n_chrom_b):
            for j in range(g_per_c_b):
                chroms_b.append(f"chr{c + 1}")
                starts_b.append(1_000_000 + j * 500_000)
                ends_b.append(1_050_000 + j * 500_000)
                gids_b.append(f"G{c}_{j}")
        rates_b = rng_b.gamma(
            2.0, lam_per_gene[:, None] / 2.0, size=(len(lam_per_gene), n_cells_b)
        )
        counts_b = rng_b.poisson(rates_b)
        grid_b = Grid(
            tuple(chroms_b),
            np.array(starts_b, dtype=np.int64),
            np.array(ends_b, dtype=np.int64),
        )
        cb_b = CellBundle(
            grid=grid_b,
            cell_ids=tuple(f"c{i}" for i in range(n_cells_b)),
            barcode_labels=tuple(f"BC{i % 4}" for i in range(n_cells_b)),
            libraries=np.maximum(counts_b.sum(axis=0).astype(float), 100.0),
            gene_ids=tuple(gids_b),
            gene_markers=np.arange(len(lam_per_gene), dtype=np.int64),
            reference_fractions=np.zeros(len(lam_per_gene), dtype=np.float64),
            expression=csc_matrix(counts_b),
            loci=Loci(np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, float)),
            h1=csc_matrix((0, n_cells_b), dtype=np.int64),
            h2=csc_matrix((0, n_cells_b), dtype=np.int64),
            het=np.empty(0, float),
            gene_starts=np.array(starts_b, dtype=np.int64),
            gene_ends=np.array(ends_b, dtype=np.int64),
        )
        return prepared_from_bundle(cb_b, kind="counts")

    rng_int = np.random.default_rng(99)
    lam_int = np.exp(rng_int.normal(loc=-1.4, scale=1.4, size=6 * 220))
    prep_int = _make_counts_bundle(lam_int, rng_b=rng_int)
    cp_int = bcnv.infer_clonal_profile(prep_int, reference="none")
    assert cp_int.metadata["trunc_norm_active_bounds"] == []
    assert cp_int.metadata["trunc_norm_bound_active"] is False
    assert cp_int.metadata["n_bound_sensitive_segments"] == 0
    assert cp_int.metadata["trunc_norm_relaxed_t"] is None
    assert "bound_sensitive" in cp_int.segments.columns
    assert not cp_int.segments["bound_sensitive"].any()
    assert cp_int.segments["relaxed_bound_state"].isna().all()

    # 3. Right-skewed cohort hitting t_upper flags the bound-sensitive chr2 call
    rng2 = np.random.default_rng(42)
    g_per_c = 220
    n_genes = 6 * g_per_c
    excess = np.concatenate(
        [rng2.exponential(0.90, size=n_genes - 80), rng2.uniform(3.5, 5.5, size=80)]
    )
    rng2.shuffle(excess)
    excess[g_per_c : 2 * g_per_c] = rng2.exponential(0.78, size=g_per_c)
    prep_bs = _make_counts_bundle(np.exp(-2.0 + excess), rng_b=rng2)
    cp_bs = bcnv.infer_clonal_profile(prep_bs, reference="none")

    assert cp_bs.metadata["trunc_norm_bound_active"] is True
    assert "t_upper" in cp_bs.metadata["trunc_norm_active_bounds"]
    assert cp_bs.metadata["trunc_norm_relaxed_t"] > cp_bs.metadata["trunc_norm_t"]
    assert cp_bs.metadata["n_bound_sensitive_segments"] >= 1
    assert cp_bs.metadata["n_bound_sensitive_downgraded"] >= 1

    chr2 = cp_bs.segments[cp_bs.segments["chromosome"] == "chr2"]
    assert len(chr2) == 1
    row = chr2.iloc[0]
    assert row["state"] == "neutral"
    assert bool(row["is_baseline"]) is True
    assert row["copy_number"] == pytest.approx(2.0)
    assert row["expected_fold"] == pytest.approx(1.0)
    assert row["relaxed_bound_state"] == "neutral"
    assert bool(row["bound_sensitive"]) is True
    assert "downgraded to neutral" in str(row["caveat"])
    # Downgraded reference-free counts-only call must be absent from events(),
    # while columns remain exposed on both table() and events().
    ev = cp_bs.events()
    assert {
        "posterior_support",
        "corroboration_status",
        "bound_sensitive",
        "relaxed_bound_state",
    } <= set(ev.columns)
    assert not (ev["chromosome"] == "chr2").any()


def test_bound_sensitivity_identical_parameters_produces_zero_flags(monkeypatch):
    """Supplying identical (mu, sigma) to both passes must produce zero bound_sensitive flags."""
    from barcodecnv.calling import clonal_hmm as chmm

    # Use the regional-reference-error fixture where primary post-processing
    # reverts raw Viterbi 2+2 -> 1+1 on chr1 (previously caused false flip!).
    prep = _synthetic_clonal_hmm_bundle(dual=True, ploidy=2)
    b = prep.bundle
    chr1_mask = np.asarray(b.grid.chrom)[b.gene_markers] == "chr1"
    ext_profile = {
        gid: (0.0005 if is_c1 else 0.001) for gid, is_c1 in zip(b.gene_ids, chr1_mask)
    }
    prep_ref = bcnv.with_reference(prep, ext_profile)

    orig_fit = chmm._fit_left_truncated_normal_detailed
    cached: dict[str, tuple[float, float, float]] = {}

    def _identical_active_fit(
        u, u_min, *, t_bounds=chmm._LTN_T_BOUNDS, sig_bounds=chmm._LTN_SIG_BOUNDS
    ):
        if "val" not in cached:
            mu, sig, t, _ = orig_fit(u, u_min, t_bounds=t_bounds, sig_bounds=sig_bounds)
            cached["val"] = (mu, sig, t)
        mu, sig, t = cached["val"]
        return mu, sig, t, ("t_upper",)

    monkeypatch.setattr(
        chmm, "_fit_left_truncated_normal_detailed", _identical_active_fit
    )
    cp = bcnv.infer_clonal_profile(prep_ref, reference=prep_ref)
    assert cp.metadata["trunc_norm_bound_active"] is True
    assert cp.metadata["n_bound_sensitive_segments"] == 0
    assert not cp.segments["bound_sensitive"].any()
    assert (cp.segments["relaxed_bound_state"] == cp.segments["state"]).all()


def test_bound_sensitivity_matches_independent_refit_on_regional_ref_error(monkeypatch):
    """Astra Review 3: relaxed-bound diagnostic must use effective (mu, sigma) in ref-offset decision."""
    from barcodecnv.calling import clonal_hmm as chmm

    prep = _synthetic_clonal_hmm_bundle(dual=True, ploidy=2)
    b = prep.bundle
    chr1_mask = np.asarray(b.grid.chrom)[b.gene_markers] == "chr1"
    ext_profile = {
        gid: (0.0005 if is_c1 else 0.001) for gid, is_c1 in zip(b.gene_ids, chr1_mask)
    }
    prep_ref = bcnv.with_reference(prep, ext_profile)

    orig_fit = chmm._fit_left_truncated_normal_detailed
    call_n = {"n": 0}
    base_params: dict[str, tuple[float, float, float]] = {}

    def _shifted_active_fit(
        u, u_min, *, t_bounds=chmm._LTN_T_BOUNDS, sig_bounds=chmm._LTN_SIG_BOUNDS
    ):
        call_n["n"] += 1
        if "val" not in base_params:
            mu, sig, t, _ = orig_fit(u, u_min, t_bounds=t_bounds, sig_bounds=sig_bounds)
            base_params["val"] = (mu, sig, t)
        mu, sig, t = base_params["val"]
        if call_n["n"] == 1:
            return mu, sig, t, ("t_upper",)
        return mu - 0.6, sig, (u_min - (mu - 0.6)) / sig, ()

    monkeypatch.setattr(
        chmm, "_fit_left_truncated_normal_detailed", _shifted_active_fit
    )
    cp_diag = bcnv.infer_clonal_profile(prep_ref, reference=prep_ref)

    # Independent refit directly at (mu - 0.6, sig) with no active bounds
    mu0, sig0, _ = base_params["val"]
    monkeypatch.setattr(
        chmm,
        "_fit_left_truncated_normal_detailed",
        lambda u, u_min, **kw: (mu0 - 0.6, sig0, (u_min - (mu0 - 0.6)) / sig0, ()),
    )
    cp_indep = bcnv.infer_clonal_profile(prep_ref, reference=prep_ref)

    c1_diag = cp_diag.segments[cp_diag.segments["chromosome"] == "chr1"].iloc[0]
    c1_indep = cp_indep.segments[cp_indep.segments["chromosome"] == "chr1"].iloc[0]
    assert c1_diag["state"] == "1+1"
    assert c1_indep["state"] == "2+2"
    assert c1_diag["relaxed_bound_state"] == c1_indep["state"]
    assert bool(c1_diag["bound_sensitive"]) is True


def test_clonal_hmm_phase_marginalised_decoding_no_low_support_2_1():
    """Regression: symmetric states (2+2) must not lose to 2+1 in joint Viterbi."""
    from barcodecnv.core.numerics.clonal_hmm import _forward_backward_viterbi

    rng = np.random.default_rng(7)
    t_len = 80
    # 2 states: state 0 = 2+1 (asymmetric phase), state 1 = 2+2 (symmetric phase).
    # Give state 1 identical emissions across phases and state 0 noisy +/-0.55
    # per-SNP phase fluctuations across unlinked SNPs (dcm = 50 cM).
    # Marginalised over 2 phases, E[0.5*(exp(+0.55)+exp(-0.55))] = cosh(0.55) < exp(0.25),
    # so true posterior strongly prefers state 1 (2+2), whereas joint (state, phase)
    # Viterbi could cherry-pick the lucky phase at every SNP for state 0.
    em = np.zeros((t_len, 2, 2), dtype=np.float64)
    sign = rng.choice([-1.0, 1.0], size=t_len)
    em[:, 0, 0] = 0.55 * sign
    em[:, 0, 1] = -0.55 * sign
    em[:, 1, 0] = 0.25
    em[:, 1, 1] = 0.25
    pos = np.arange(t_len, dtype=np.int64) * 500_000 + 1_000_000
    cm = np.arange(t_len, dtype=np.float64) * 50.0
    has_r = np.ones(t_len, dtype=bool)
    log_init = np.log(np.array([0.5, 0.5]))

    _, st_path, _, post_st = _forward_backward_viterbi(
        em,
        pos,
        cm,
        has_r,
        log_init,
        chrom="chr20",
        switch_penalty=30.0,
        centromere_penalty_scale=0.35,
    )
    assert (st_path == 1).all()
    assert float(post_st[:, 1].mean()) > 0.95
    # Every decoded position must match the posterior MAP (never near-zero support)
    chosen_post = post_st[np.arange(t_len), st_path]
    assert float(chosen_post.min()) >= 0.5


def test_clonal_hmm_phase_uninformative_allele_invariance():
    """Astra Blocker #2: phase-uninformative allele flag must not erase a clonal call."""
    from barcodecnv.core.numerics.clonal_hmm import _forward_backward_viterbi

    t_len = 11
    em = np.zeros((t_len, 2, 2), dtype=np.float64)
    # Central marker favours state 1 by 12.5 nats (> 2*5.0 switch penalty -> ~92.4% posterior)
    em[5, 1, :] = 12.5
    pos = np.arange(t_len, dtype=np.int64) * 1_000_000 + 1_000_000
    cm = np.arange(t_len, dtype=np.float64)
    log_init = np.log(np.array([0.5, 0.5]))

    hr0 = np.zeros(t_len, dtype=bool)
    hr1 = np.zeros(t_len, dtype=bool)
    hr1[0] = True  # phase-uninformative observation at marker 0

    ev0, st0, _, post0 = _forward_backward_viterbi(
        em,
        pos,
        cm,
        hr0,
        log_init,
        chrom="chr1",
        switch_penalty=5.0,
        centromere_penalty_scale=0.35,
    )
    ev1, st1, _, post1 = _forward_backward_viterbi(
        em,
        pos,
        cm,
        hr1,
        log_init,
        chrom="chr1",
        switch_penalty=5.0,
        centromere_penalty_scale=0.35,
    )
    assert np.isclose(ev0, ev1)
    np.testing.assert_allclose(post0, post1)
    assert post0[5, 1] > 0.90
    assert st0[5] == 1
    assert np.array_equal(st0, st1)


def test_clonal_hmm_decoder_exact_phase_reset_and_reversal():
    """Astra re-review Finding #1: exact phase-marginalised MAP with phase reset at switches."""
    import itertools

    from scipy.special import logsumexp

    from barcodecnv.core.numerics.clonal_hmm import (
        _build_gene_phase_transitions,
        _forward_backward_viterbi,
    )

    # 1. Exact 6-marker reproduction from Astra re-review
    t_len, k_states = 6, 2
    em = np.zeros((t_len, k_states, 2), dtype=float)
    em[:3, 1, 0] = -7.0
    em[:3, 1, 1] = -17.0
    em[3:, 1, 0] = -8.0
    em[3:, 1, 1] = 8.0
    pos = np.array([1_000_000 + i * 10_000 for i in range(t_len)], dtype=float)
    cm = np.array([0.01 * i for i in range(t_len)], dtype=float)
    has_r = np.ones(t_len, dtype=bool)
    log_init = np.log(np.array([0.5, 0.5], dtype=float))
    sw_pen = 20.0

    ph = _build_gene_phase_transitions(pos, cm, has_r, None, chrom="chr1")

    def _exact_path_ll(em_arr, ph_arr, log_i, sw, path):
        k = em_arr.shape[1]
        f = np.array(
            [
                log_i[path[0]] - np.log(2.0) + em_arr[0, path[0], 0],
                log_i[path[0]] - np.log(2.0) + em_arr[0, path[0], 1],
            ]
        )
        for t in range(1, len(path)):
            if path[t] == path[t - 1]:
                nf0 = (
                    logsumexp([f[0] + ph_arr[t - 1, 0, 0], f[1] + ph_arr[t - 1, 1, 0]])
                    + em_arr[t, path[t], 0]
                )
                nf1 = (
                    logsumexp([f[0] + ph_arr[t - 1, 0, 1], f[1] + ph_arr[t - 1, 1, 1]])
                    + em_arr[t, path[t], 1]
                )
            else:
                tot = logsumexp(f) - sw - np.log(k - 1) - np.log(2.0)
                nf0 = tot + em_arr[t, path[t], 0]
                nf1 = tot + em_arr[t, path[t], 1]
            f = np.array([nf0, nf1])
        return float(logsumexp(f))

    scores = {
        p: _exact_path_ll(em, ph, log_init, sw_pen, p)
        for p in itertools.product(range(k_states), repeat=t_len)
    }
    best_exhaustive = max(scores, key=scores.get)
    assert best_exhaustive == (0, 0, 0, 1, 1, 1)
    assert scores[(0, 0, 0, 1, 1, 1)] - scores[(0, 0, 0, 0, 0, 0)] == pytest.approx(
        3.2964, abs=1e-3
    )

    ev_fwd, st_fwd, _, post_fwd = _forward_backward_viterbi(
        em,
        pos,
        cm,
        has_r,
        log_init,
        chrom="chr1",
        switch_penalty=sw_pen,
        centromere_penalty_scale=0.5,
    )
    assert tuple(st_fwd.tolist()) == (0, 0, 0, 1, 1, 1)
    assert np.isclose(ev_fwd, float(logsumexp(list(scores.values()))), atol=1e-9)
    assert np.all(post_fwd[3:, 1] > 0.96)

    # Reversing the same evidence must yield the exact reversed path
    ev_rev, st_rev, _, post_rev = _forward_backward_viterbi(
        em[::-1].copy(),
        pos,
        cm,
        has_r,
        log_init,
        chrom="chr1",
        switch_penalty=sw_pen,
        centromere_penalty_scale=0.5,
    )
    assert tuple(st_rev.tolist()) == (1, 1, 1, 0, 0, 0)
    assert np.isclose(ev_rev, ev_fwd, atol=1e-9)
    np.testing.assert_allclose(post_rev, post_fwd[::-1], atol=1e-9)

    # 2. Random 3-state (mixed symmetric + asymmetric) exhaustive verification
    rng = np.random.default_rng(123)
    for _ in range(10):
        em_r = rng.normal(0.0, 5.0, size=(5, 3, 2))
        em_r[:, 1, 1] = em_r[:, 1, 0]
        pos_r = np.cumsum(rng.integers(5_000, 300_000, size=5)).astype(float)
        cm_r = pos_r * 1e-6
        hr_r = rng.random(5) < 0.7
        li_r = np.log(np.array([0.2, 0.5, 0.3]))
        ph_r = _build_gene_phase_transitions(pos_r, cm_r, hr_r, None, chrom="chr1")
        all_s = {
            p: _exact_path_ll(em_r, ph_r, li_r, 5.0, p)
            for p in itertools.product(range(3), repeat=5)
        }
        ev_r, st_r, _, _ = _forward_backward_viterbi(
            em_r,
            pos_r,
            cm_r,
            hr_r,
            li_r,
            chrom="chr1",
            switch_penalty=5.0,
            centromere_penalty_scale=0.5,
        )
        assert tuple(st_r.tolist()) == max(all_s, key=all_s.get)
        assert np.isclose(ev_r, float(logsumexp(list(all_s.values()))), atol=1e-8)


def test_self_fallback_grouping_preserves_shrunk_external_clonal_profile():
    """Auto self_fallback must keep shrunk_external clonal calling, while explicit 'self' stays reference_free."""
    from dataclasses import replace

    rng = np.random.default_rng(707)
    for dual in (False, True):
        prep = _synthetic_clonal_hmm_bundle(dual=dual, ploidy=2)
        b = prep.bundle
        mean_x = np.asarray(b.expression.mean(axis=1), dtype=np.float64).ravel()
        chroms = np.asarray(b.grid.chrom)[b.gene_markers]
        starts = np.asarray(b.grid.start)[b.gene_markers]
        true_cn = np.ones(len(mean_x), dtype=np.float64)
        true_cn[(chroms == "chr3") & (starts >= 65_000_000)] = 1.55
        true_cn[(chroms == "chr17") & (starts < 38_000_000)] = 0.48
        noise = rng.normal(0.0, 0.35, size=len(mean_x))
        ext = np.maximum((mean_x / true_cn) * np.exp(noise), 1e-6)
        ext /= ext.sum()
        prep_ext = bcnv.with_reference(prep, dict(zip(b.gene_ids, ext.tolist())))

        calls = bcnv.fit_shared_boundaries(prep_ext)
        calls_high_alpha = replace(
            calls,
            parameters=replace(calls.parameters, alpha=2.0),
            metadata={
                k: v for k, v in calls.metadata.items() if k != "reference_resolution"
            },
            state_evidence=None,
        )

        # 1. reference_mode="auto" -> self_fallback -> shrunk_external clonal HMM
        grp_auto = bcnv.group_clones(
            calls_high_alpha,
            options=bcnv.SubclonalMixtureOptions(
                reference_mode="auto", restarts=1, threads=1
            ),
        )
        assert grp_auto.metadata["reference_mode_used"] == "self_fallback"
        cp_auto = grp_auto.call_clonal_profile()
        assert cp_auto.metadata["reference_mode"] == "shrunk_external"
        assert cp_auto.metadata["reference_shrinkage_beta1"] > 0.25
        grp_auto_uncached = replace(grp_auto, clonal_profile=None)
        comp_auto = bcnv.compose_clone_states(grp_auto_uncached)
        assert comp_auto.clonal_profile.metadata["reference_mode"] == "shrunk_external"

        # 2. Explicit reference_mode="self" opts out of external reference -> reference_free
        # across grouping.call_clonal_profile(), standalone infer_clonal_profile(grouping),
        # and compose_clone_states(grouping), even when input was already self-referenced.
        grp_self = bcnv.group_clones(
            calls_high_alpha,
            options=bcnv.SubclonalMixtureOptions(
                reference_mode="self", restarts=1, threads=1
            ),
        )
        assert grp_self.metadata["reference_mode_used"] == "self"
        assert (
            grp_self.call_clonal_profile().metadata["reference_mode"]
            == "reference_free"
        )
        assert (
            bcnv.infer_clonal_profile(grp_self).metadata["reference_mode"]
            == "reference_free"
        )
        # Explicit reference= still takes precedence over grouping's reference_mode="self"
        ext_map = dict(zip(b.gene_ids, ext.tolist()))
        assert (
            bcnv.infer_clonal_profile(grp_self, reference=ext_map).metadata[
                "reference_mode"
            ]
            == "shrunk_external"
        )
        grp_self_uncached = replace(grp_self, clonal_profile=None)
        comp_self = bcnv.compose_clone_states(grp_self_uncached)
        assert comp_self.clonal_profile.metadata["reference_mode"] == "reference_free"

        # Already self-referenced input with preserved original_external_reference
        # grouped with explicit reference_mode="self" (records self_input + options=self).
        from barcodecnv.prep.evidence import with_self_reference

        prep_already_self = with_self_reference(prep_ext)
        assert prep_already_self.original_external_reference is not None
        calls_self_in = bcnv.fit_shared_boundaries(prep_already_self)
        grp_self_in = bcnv.group_clones(
            calls_self_in,
            options=bcnv.SubclonalMixtureOptions(
                reference_mode="self", restarts=1, threads=1
            ),
        )
        assert grp_self_in.metadata["reference_mode_used"] == "self_input"
        assert (
            grp_self_in.call_clonal_profile().metadata["reference_mode"]
            == "reference_free"
        )
        assert (
            bcnv.infer_clonal_profile(grp_self_in).metadata["reference_mode"]
            == "reference_free"
        )


def test_adaptive_min_cell_fraction_and_counts_shrunk_amp_state():
    """Verify 3A adaptive detection floor, 3B counts switch_penalty, and 3C shrunk_external amp state."""
    from scipy.sparse import csc_matrix

    from barcodecnv.core.cn_states import parse_cn_state
    from barcodecnv.core.numerics.clonal_hmm import _resolve_min_cell_fraction
    from barcodecnv.grouping.clonal_anchors import _map_clonal_state_label
    from barcodecnv.plotting.style import CN_STATE_COLORS
    from barcodecnv.prep.evidence import prepared_from_bundle

    # 3A: Adaptive detection floor stays 0.10 on small/deep cohorts, lowers on shallow large cohorts
    assert _resolve_min_cell_fraction(807, 106_774.0, None) == pytest.approx(0.10)
    assert _resolve_min_cell_fraction(772, 5_358.0, None) == pytest.approx(0.10)
    assert _resolve_min_cell_fraction(11_697, 5_799.0, None) == pytest.approx(
        0.10 * 5_799.0 / 10_000.0
    )
    assert _resolve_min_cell_fraction(33_404, 2_548.0, None) == pytest.approx(0.03)
    assert _resolve_min_cell_fraction(50_000, 800.0, None) == pytest.approx(0.03)
    assert _resolve_min_cell_fraction(33_404, 2_548.0, 0.05) == pytest.approx(0.05)

    # 3C: Canonical state parser, palette, and anchor mapping support "amp"
    assert parse_cn_state("amp", baseline_ploidy=2, is_dual=False) == (6, False)
    assert parse_cn_state("amp", baseline_ploidy=3, is_dual=False) == (9, False)
    assert _map_clonal_state_label("amp", "counts", ploidy=2.0) == "6"
    assert _map_clonal_state_label("amp", "counts", ploidy=3.0) == "9"
    assert "amp" in CN_STATE_COLORS and "6" in CN_STATE_COLORS

    # Synthetic counts-only cohort with a focal 22-gene 4.2x amplicon on chr11
    rng = np.random.default_rng(2026)
    n_cells = 160
    n_chrom = 6
    g_per_c = 120
    n_genes = n_chrom * g_per_c
    chroms, starts, ends, gids = [], [], [], []
    base_lam = np.exp(rng.normal(-0.5, 0.9, size=n_genes))
    true_fold = np.ones(n_genes, dtype=np.float64)
    for c in range(n_chrom):
        ch = "chr11" if c == 2 else f"chr{c + 1}"
        for j in range(g_per_c):
            idx = c * g_per_c + j
            chroms.append(ch)
            starts.append(1_000_000 + j * 400_000)
            ends.append(1_050_000 + j * 400_000)
            gids.append(f"G{c}_{j}")
            if ch == "chr11" and 50 <= j < 72:
                true_fold[idx] = 4.2
    rates = rng.gamma(
        3.0, (base_lam * true_fold)[:, None] / 3.0, size=(n_genes, n_cells)
    )
    counts = rng.poisson(rates)
    grid = Grid(
        tuple(chroms), np.array(starts, dtype=np.int64), np.array(ends, dtype=np.int64)
    )
    ext_vals = np.maximum(base_lam * np.exp(rng.normal(0.0, 0.25, size=n_genes)), 1e-6)
    ext_vals /= ext_vals.sum()
    cb = CellBundle(
        grid=grid,
        cell_ids=tuple(f"c{i}" for i in range(n_cells)),
        barcode_labels=tuple(f"BC{i % 4}" for i in range(n_cells)),
        libraries=np.maximum(counts.sum(axis=0).astype(float), 100.0),
        gene_ids=tuple(gids),
        gene_markers=np.arange(n_genes, dtype=np.int64),
        reference_fractions=ext_vals,
        expression=csc_matrix(counts),
        loci=Loci(np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, float)),
        h1=csc_matrix((0, n_cells), dtype=np.int64),
        h2=csc_matrix((0, n_cells), dtype=np.int64),
        het=np.empty(0, float),
        gene_starts=np.array(starts, dtype=np.int64),
        gene_ends=np.array(ends, dtype=np.int64),
    )
    prep = prepared_from_bundle(cb, kind="counts")

    # Shrunk-external counts mode: sw_pen=7.0, recovers focal chr11 amplicon as "amp" (CN=6)
    cp_ext = bcnv.infer_clonal_profile(prep)
    assert cp_ext.metadata["reference_mode"] == "shrunk_external"
    assert cp_ext.metadata["switch_penalty"] == pytest.approx(7.0)
    assert cp_ext.metadata["min_cell_fraction_source"] == "auto"
    ev = cp_ext.events()
    chr11_amp = ev[(ev["chromosome"] == "chr11") & (ev["state"] == "amp")]
    assert len(chr11_amp) == 1
    assert chr11_amp.iloc[0]["copy_number"] == pytest.approx(6.0)
    assert chr11_amp.iloc[0]["expected_fold"] == pytest.approx(3.0)
    assert (ev["chromosome"] == "chr11").all()  # zero false positives on diploid chroms

    # Reference-free counts mode stays on 3-state ladder (never emits "amp")
    cp_rf = bcnv.infer_clonal_profile(prep, reference="none")
    assert cp_rf.metadata["reference_mode"] == "reference_free"
    assert "amp" not in set(cp_rf.segments["state"])

    # Explicit min_cell_fraction override is preserved
    cp_user = bcnv.infer_clonal_profile(
        prep, options=bcnv.ClonalHMMOptions(min_cell_fraction=0.05)
    )
    assert cp_user.metadata["min_cell_fraction"] == pytest.approx(0.05)
    assert cp_user.metadata["min_cell_fraction_source"] == "user_specified"


def test_shrunk_external_ref_free_state_matches_standalone_reference_free():
    """Astra review 2: ref_free_state in shrunk_external counts mode must use the 3-state ref-free ladder."""
    from scipy.sparse import csc_matrix

    from barcodecnv.prep.evidence import prepared_from_bundle

    rng = np.random.default_rng(3141)
    n_cells = 160
    n_chrom = 6
    g_per_c = 120
    n_genes = n_chrom * g_per_c
    chroms, starts, ends, gids = [], [], [], []
    base_lam = np.exp(rng.normal(-0.5, 0.9, size=n_genes))
    true_fold = np.ones(n_genes, dtype=np.float64)
    for c in range(n_chrom):
        ch = f"chr{c + 1}"
        for j in range(g_per_c):
            idx = c * g_per_c + j
            chroms.append(ch)
            starts.append(1_000_000 + j * 400_000)
            ends.append(1_050_000 + j * 400_000)
            gids.append(f"G{c}_{j}")
            if ch == "chr2":
                true_fold[idx] = 1.75  # strong whole-chr gain
            elif ch == "chr4" and 40 <= j < 65:
                true_fold[idx] = 4.2  # focal amp
    rates = rng.gamma(
        3.0, (base_lam * true_fold)[:, None] / 3.0, size=(n_genes, n_cells)
    )
    counts = rng.poisson(rates)
    grid = Grid(
        tuple(chroms), np.array(starts, dtype=np.int64), np.array(ends, dtype=np.int64)
    )
    ext_vals = np.maximum(base_lam * np.exp(rng.normal(0.0, 0.25, size=n_genes)), 1e-6)
    ext_vals /= ext_vals.sum()
    cb = CellBundle(
        grid=grid,
        cell_ids=tuple(f"c{i}" for i in range(n_cells)),
        barcode_labels=tuple(f"BC{i % 4}" for i in range(n_cells)),
        libraries=np.maximum(counts.sum(axis=0).astype(float), 100.0),
        gene_ids=tuple(gids),
        gene_markers=np.arange(n_genes, dtype=np.int64),
        reference_fractions=ext_vals,
        expression=csc_matrix(counts),
        loci=Loci(np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, float)),
        h1=csc_matrix((0, n_cells), dtype=np.int64),
        h2=csc_matrix((0, n_cells), dtype=np.int64),
        het=np.empty(0, float),
        gene_starts=np.array(starts, dtype=np.int64),
        gene_ends=np.array(ends, dtype=np.int64),
    )
    prep = prepared_from_bundle(cb, kind="counts")

    cp_ext = bcnv.infer_clonal_profile(prep)
    cp_rf = bcnv.infer_clonal_profile(prep, reference="none")
    assert cp_ext.metadata["reference_mode"] == "shrunk_external"
    assert cp_rf.metadata["reference_mode"] == "reference_free"
    # Reference-free comparison must never emit panel-only "amp"
    assert "amp" not in set(cp_ext.segments["ref_free_state"])

    # Compare per-gene over overlapping active genes between shrunk_external and reference="none"
    g_ch = np.asarray(chroms)
    g_pos = np.asarray(starts, dtype=np.int64)
    frac = np.asarray((counts > 0).sum(axis=1), dtype=float) / n_cells
    act = frac >= cp_ext.metadata["min_cell_fraction"]
    a_ch = g_ch[act]
    a_pos = g_pos[act]
    rf_gene = np.full(len(a_pos), "", dtype=object)
    for row in cp_rf.segments.itertuples():
        m = (a_ch == row.chromosome) & (a_pos >= row.start) & (a_pos <= row.end)
        rf_gene[m] = str(row.state)

    for row in cp_ext.segments.itertuples():
        m = (a_ch == row.chromosome) & (a_pos >= row.start) & (a_pos <= row.end)
        vals = [v for v in rf_gene[m] if v]
        assert vals
        modal_rf = max(dict.fromkeys(vals), key=vals.count)
        assert row.ref_free_state == modal_rf
    # chr2 gain agrees between shrunk_external and standalone ref-free -> not ref_dependent
    c2 = cp_ext.segments[cp_ext.segments["chromosome"] == "chr2"]
    assert (c2["state"] == "gain").all()
    assert (c2["ref_free_state"] == "gain").all()
    assert not c2["ref_dependent_call"].any()


@pytest.mark.parametrize(
    ("orig_k", "n_neut", "p_neut_on_neut", "p_orig_on_orig", "expect_drop", "expect_p"),
    [
        # 5/5 ties retain the original call symmetrically for both loss (0) and gain (2)
        (0, 5, 0.99, 0.99, False, 0.50),
        (2, 5, 0.99, 0.99, False, 0.50),
        # 6 weakly neutral (0.51) + 4 strongly loss (0.99) -> 0.31 < 0.69 -> retain loss
        (0, 6, 0.51, 0.99, False, 0.31),
        # 4 neutral + 6 loss -> retain loss
        (0, 4, 0.95, 0.98, False, 0.392),
        # 9 neutral (0.98) + 1 weak loss (0.51, 0.49 neutral) -> downgrade (0.931)
        (0, 9, 0.98, 0.51, True, 0.931),
        # 10/10 decoded neutral downgrades even when marginal neutral (0.48) < orig (0.50)
        (0, 10, 0.48, 0.50, True, 0.48),
        # 0/10 genes changed (not bound-sensitive): never downgrades even if marginal neutral > orig
        (0, 0, 0.99, 0.45, False, 0.55),
    ],
)
def test_bound_sensitive_downgrade_rule_parameterized(
    orig_k, n_neut, p_neut_on_neut, p_orig_on_orig, expect_drop, expect_p
):
    """Shared downgrade helper is symmetric on ties and consistent with per-gene support."""
    from barcodecnv.calling.clonal_hmm import _should_downgrade_bound_sensitive_interval

    base_k = 1
    n_genes = 10
    rel_states = np.full(n_genes, orig_k, dtype=np.int32)
    rel_states[:n_neut] = base_k
    rel_post = np.zeros((n_genes, 3), dtype=np.float64)
    rel_post[:n_neut, base_k] = p_neut_on_neut
    rel_post[:n_neut, orig_k] = (
        p_orig_on_orig if n_neut == n_genes else (1.0 - p_neut_on_neut)
    )
    rel_post[n_neut:, orig_k] = p_orig_on_orig
    rel_post[n_neut:, base_k] = 1.0 - p_orig_on_orig

    drop, mean_neut = _should_downgrade_bound_sensitive_interval(
        rel_states, rel_post, orig_k, base_k
    )
    assert drop is expect_drop
    assert mean_neut == pytest.approx(expect_p, abs=1e-6)


def test_bound_sensitivity_exact_interval_support_and_no_neutral_promotion(monkeypatch):
    """Downgraded support averages relaxed per-gene P(neutral) over the exact reported
    interval only, and primary neutral segments are never promoted while remaining flagged."""
    from types import SimpleNamespace

    from barcodecnv.calling import clonal_hmm as chmm

    states = chmm._STATES_COUNTS
    n_genes = 20
    ctx = SimpleNamespace(
        dual=False,
        ltn_active_bounds=("t_upper",),
        act_idx=np.arange(n_genes, dtype=np.int64),
        shrunk_ref=SimpleNamespace(use_shrunk_ref=False),
    )
    opts = bcnv.ClonalHMMOptions()

    # Wider 20-gene relaxed neutral segment (0.62 inside sl, 0.98 outside -> avg 0.80):
    # downgraded 10-gene interval must report exact 0.62, and 4/10 neutral->gain stays neutral.
    def _fake_solve(*args, **kwargs):
        rel_rows = [
            {"state": "neutral", "posterior_support": 0.80},
            {"state": "gain", "posterior_support": 0.92},
            {"state": "neutral", "posterior_support": 0.95},
        ]
        rel_slices = [
            np.arange(0, 10, dtype=np.int64),
            np.arange(10, 14, dtype=np.int64),
            np.arange(14, 20, dtype=np.int64),
        ]
        gene_post = np.zeros((n_genes, 3), dtype=np.float64)
        gene_post[0:10, 1] = 0.62
        gene_post[0:10, 0] = 0.38
        gene_post[10:14, 2] = 0.92
        gene_post[10:14, 1] = 0.08
        gene_post[14:20, 1] = 0.95
        return 0.0, rel_rows, rel_slices, [], gene_post

    monkeypatch.setattr(chmm, "_solve_clonal_ploidy", _fake_solve)
    rows = [
        {
            "state": "loss",
            "copy_number": 1.0,
            "expected_fold": 0.5,
            "ref_free_state": "loss",
            "posterior_support": 0.58,
            "is_baseline": False,
            "caveat": "",
        },
        {
            "state": "neutral",
            "copy_number": 2.0,
            "expected_fold": 1.0,
            "ref_free_state": "neutral",
            "posterior_support": 0.90,
            "is_baseline": True,
            "caveat": "",
        },
    ]
    slices = [np.arange(0, 10, dtype=np.int64), np.arange(10, 20, dtype=np.int64)]
    _, _, _, n_bs, n_dg = chmm._evaluate_bound_sensitivity(
        ctx,
        states,
        2.0,
        rows,
        slices,
        7.0,
        np.zeros(1),
        np.zeros(1),
        0.0,
        opts,
        relaxed_ltn=(-1.0, 1.0, 0.5),
    )
    assert n_bs == 2 and n_dg == 1
    assert rows[0]["state"] == "neutral" and rows[0]["is_baseline"] is True
    assert rows[0]["posterior_support"] == pytest.approx(0.62)
    assert rows[1]["state"] == "neutral" and rows[1]["is_baseline"] is True
    assert rows[1]["bound_sensitive"] is True
