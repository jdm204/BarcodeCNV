"""Tests for v0.4 features: flanking SNP units, clonal HMM, composition, and diagnostics."""

import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_matrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import barcodecnv as bcnv
from barcodecnv import api
from barcodecnv.calling.model import HaplotypeCNModel1, Parameters
from barcodecnv.grouping.segment_evidence import (
    _load_gene_islands,
    _locus_unit_spans,
)
from barcodecnv.io.bundle import CellBundle
from barcodecnv.io.data import Grid, Loci
from barcodecnv.prep.evidence import prepared_from_bundle


def test_v04_options_validation():
    opts_default = api.SubclonalMixtureOptions()
    assert opts_default.gene_island_pad_bp == 25_000
    assert opts_default.reference_nodes == 7
    assert not hasattr(opts_default, "dosage_attenuation_grid")

    with pytest.raises(ValueError, match="gene_island_pad_bp"):
        api.SubclonalMixtureOptions(gene_island_pad_bp=-1)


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


def _synthetic_subclonal_dual_calls():
    """Build a 6-barcode dual cohort with 6 chromosomes (1 segment per chrom).

    Barcodes B00..B02 carry a 2+1 gain on chr1 (1.5x RNA, 67:33 alleles across
    32 genes, 40 reads/SNP) while B03..B05 are diploid 1+1 across all chromosomes.
    """
    n_barcodes = 6
    n_chroms = 6
    genes_per_chrom = 32
    n_genes = n_chroms * genes_per_chrom

    chroms, starts, ends = [], [], []
    for c in range(1, n_chroms + 1):
        for g in range(genes_per_chrom):
            chroms.append(f"chr{c}")
            s = (g + 1) * 500_000
            starts.append(s)
            ends.append(s + 20_000)

    starts = np.asarray(starts, dtype=np.int64)
    ends = np.asarray(ends, dtype=np.int64)
    grid = Grid(chrom=tuple(chroms), start=starts, end=ends)
    loci = Loci(
        marker=np.arange(n_genes, dtype=np.int64),
        position=starts + 5_000,
        genetic_cm=np.arange(n_genes, dtype=np.float64) * 0.02,
    )
    base_count = np.full((n_genes, n_barcodes), 120, dtype=np.int64)
    h1 = np.full((n_genes, n_barcodes), 20, dtype=np.int64)
    h2 = np.full((n_genes, n_barcodes), 20, dtype=np.int64)

    # chr1: B00..B02 carry a 2+1 gain (1.5x RNA, 27:13 alleles)
    base_count[:genes_per_chrom, :3] = 180
    h1[:genes_per_chrom, :3] = 27
    h2[:genes_per_chrom, :3] = 13

    ref_frac = np.full(n_genes, 1.0 / (2 * n_genes), dtype=np.float64)
    libraries = np.full(n_barcodes, 120.0 / ref_frac[0], dtype=np.float64)
    bundle = CellBundle(
        grid=grid,
        loci=loci,
        gene_ids=tuple(f"G{i:03d}" for i in range(n_genes)),
        gene_markers=np.arange(n_genes, dtype=np.int64),
        gene_starts=starts,
        gene_ends=ends,
        reference_fractions=ref_frac,
        cell_ids=tuple(f"C{i:02d}" for i in range(n_barcodes)),
        barcode_labels=tuple(f"B{i:02d}" for i in range(n_barcodes)),
        libraries=libraries,
        expression=csc_matrix(base_count),
        h1=csc_matrix(h1),
        h2=csc_matrix(h2),
        het=np.ones(n_genes, dtype=np.float64),
    )
    prepared = prepared_from_bundle(bundle, kind="dual")
    return api.fit_shared_boundaries(
        prepared,
        model=HaplotypeCNModel1(),
        parameters=Parameters(alpha=0.04, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )


def _synthetic_clonal_hmm_bundle(
    *,
    dual: bool = True,
    ploidy: int = 2,
    include_measured_alleles: bool = True,
    drop_chrom_snps: tuple[str, ...] = (),
):
    """Build a synthetic cohort with arm- and sub-arm clonal events for Clonal HMM."""
    from dataclasses import replace

    from barcodecnv.prep.measured_alleles import MeasuredAlleles

    rng = np.random.default_rng(2026 + ploidy)
    n_cells = 140
    if ploidy == 2:
        specs = [
            ("chr1", 1_000_000, 120, 1.00, 0.70, 0.50),
            ("chr2", 1_000_000, 120, 1.00, 0.70, 0.50),
            ("chr3", 1_000_000, 60, 1.00, 0.70, 0.50),
            ("chr3", 70_000_000, 80, 1.55, 0.70, 0.67),
            ("chr4", 1_000_000, 120, 1.00, 0.70, 0.50),
            ("chr5", 1_000_000, 100, 1.00, 0.04, 0.96),
            ("chr17", 1_000_000, 80, 0.48, 0.04, 0.96),
            ("chr17", 40_000_000, 80, 1.00, 0.70, 0.50),
        ]
    else:
        specs = [
            ("chr1", 1_000_000, 120, 1.00, 0.70, 0.67),
            ("chr2", 1_000_000, 120, 1.00, 0.70, 0.67),
            ("chr3", 1_000_000, 120, 1.00, 0.70, 0.67),
            ("chr4", 1_000_000, 120, 1.00, 0.70, 0.67),
            ("chr5", 1_000_000, 100, 1.00, 0.04, 0.96),
            ("chr8", 1_000_000, 80, 0.55, 0.04, 0.96),
            ("chr8", 50_000_000, 100, 1.35, 0.70, 0.50),
        ]

    chroms, starts, ends = [], [], []
    expr_rows = []
    snp_markers, snp_pos, snp_cm, h1_rows, h2_rows = [], [], [], [], []
    ma_records, ma_ref_rows, ma_alt_rows = [], [], []
    marker_cursor = 0
    cm_cursor = 0.0
    nb_r = 2.5
    drop_set = set(drop_chrom_snps)

    for chrom, base, n_g, scale, het_prob, maf in specs:
        gene_mu = rng.lognormal(mean=np.log(0.9), sigma=0.75, size=n_g)
        for j in range(n_g):
            pos = base + j * 400_000
            chroms.append(chrom)
            starts.append(pos)
            ends.append(pos + 20_000)
            lam = gene_mu[j] * scale
            gamma_rate = rng.gamma(shape=nb_r, scale=lam / nb_r, size=n_cells)
            counts = rng.poisson(gamma_rate)
            expr_rows.append(counts)
            if dual and chrom not in drop_set:
                is_het_gene = rng.random() < het_prob
                if is_het_gene:
                    snp_markers.append(marker_cursor)
                    snp_pos.append(pos + 5_000)
                    cm_cursor += 0.2
                    snp_cm.append(cm_cursor)
                    tot = np.zeros(n_cells, dtype=np.int64)
                    tot[:30] = 2
                    a1 = rng.binomial(tot, maf)
                    a2 = tot - a1
                    h1_rows.append(a1)
                    h2_rows.append(a2)
                    if include_measured_alleles:
                        ma_records.append(
                            (chrom, str(pos + 5_000), ".", "A", "G", ".", "PASS", ".")
                        )
                        ma_ref_rows.append(a1)
                        ma_alt_rows.append(a2)
                elif include_measured_alleles:
                    # Callable homozygous site at the same gene (deep HOM coverage)
                    ma_records.append(
                        (chrom, str(pos + 5_000), ".", "A", "G", ".", "PASS", ".")
                    )
                    tot_hom = np.zeros(n_cells, dtype=np.int64)
                    tot_hom[:24] = 2  # depth 48 across cohort (4 cells per barcode)
                    ma_ref_rows.append(tot_hom)
                    ma_alt_rows.append(np.zeros(n_cells, dtype=np.int64))
            marker_cursor += 1

    expr_mat = np.vstack(expr_rows).astype(np.int64)
    n_genes = expr_mat.shape[0]
    starts_arr = np.asarray(starts, dtype=np.int64)
    ends_arr = np.asarray(ends, dtype=np.int64)
    grid = Grid(chrom=tuple(chroms), start=starts_arr, end=ends_arr)
    if dual and snp_markers:
        loci = Loci(
            marker=np.asarray(snp_markers, dtype=np.int64),
            position=np.asarray(snp_pos, dtype=np.int64),
            genetic_cm=np.asarray(snp_cm, dtype=np.float64),
        )
        h1_mat = csc_matrix(np.vstack(h1_rows).astype(np.int64))
        h2_mat = csc_matrix(np.vstack(h2_rows).astype(np.int64))
        het = np.ones(len(snp_markers), dtype=np.float64)
    else:
        loci = Loci(
            marker=np.array([], dtype=np.int64),
            position=np.array([], dtype=np.int64),
            genetic_cm=np.array([], dtype=np.float64),
        )
        h1_mat = csc_matrix((0, n_cells), dtype=np.int64)
        h2_mat = csc_matrix((0, n_cells), dtype=np.int64)
        het = np.array([], dtype=np.float64)

    libraries = np.maximum(expr_mat.sum(axis=0).astype(np.float64), 1.0)
    cell_ids = tuple(f"C{i:03d}" for i in range(n_cells))
    bundle = CellBundle(
        grid=grid,
        loci=loci,
        gene_ids=tuple(f"G{i:04d}" for i in range(n_genes)),
        gene_markers=np.arange(n_genes, dtype=np.int64),
        gene_starts=starts_arr,
        gene_ends=ends_arr,
        reference_fractions=np.full(n_genes, 1.0 / n_genes, dtype=np.float64),
        cell_ids=cell_ids,
        barcode_labels=tuple(f"B{i % 6:02d}" for i in range(n_cells)),
        libraries=libraries,
        expression=csc_matrix(expr_mat),
        h1=h1_mat,
        h2=h2_mat,
        het=het,
    )
    prep = prepared_from_bundle(bundle, kind="dual" if dual else "counts")
    if dual and include_measured_alleles and ma_records:
        ma = MeasuredAlleles(
            cell_ids=cell_ids,
            records=tuple(ma_records),
            ref=csc_matrix(np.vstack(ma_ref_rows).astype(np.int64)),
            alt=csc_matrix(np.vstack(ma_alt_rows).astype(np.int64)),
        )
        prep = replace(prep, measured_alleles=ma)
    return prep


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


def test_compose_clone_states_fills_disjoint_clonal_and_keeps_subclonal():
    from barcodecnv.prep.evidence import with_self_reference

    # Build a synthetic self-referenced dual cohort with 2 clones that differ on chr1
    # while sharing clonal chr2..chr6 baseline.
    calls_gain = _synthetic_subclonal_dual_calls()
    prep_self = with_self_reference(calls_gain.prepared)
    calls_self = api.fit_shared_boundaries(
        prep_self,
        model=HaplotypeCNModel1(),
        parameters=Parameters(alpha=0.05, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    grouping = bcnv.group_clones(
        calls_self,
        options=api.SubclonalMixtureOptions(
            rna_drift_sd=0.055,
            reference_bias_sd=0.20,
        ),
    )
    raw_cs = bcnv.call_clone_states(grouping)
    raw_tbl = raw_cs.table()
    # Under self-reference, clonal (non-varying) regions are suppressed (state is None)
    assert raw_tbl["state"].isna().any()
    assert raw_tbl["state"].notna().any()

    composed = bcnv.compose_clone_states(grouping)
    assert isinstance(composed, bcnv.ComposedCloneStatesResult)
    ctbl = composed.table()
    assert len(ctbl) >= len(raw_tbl)
    assert (ctbl["call_source"] == "subclonal").sum() == raw_tbl["state"].notna().sum()
    assert (ctbl["call_source"] == "clonal_hmm").sum() >= raw_tbl["state"].isna().sum()
    assert ctbl["state"].notna().all()
    assert ctbl["clonal_background"].notna().all()

    # Subclonal rows on diploid (f=1.0) background keep their exact state untouched
    sub_ctbl = ctbl[ctbl["call_source"] == "subclonal"]
    sub_raw = raw_tbl[raw_tbl["state"].notna()]
    assert (sub_ctbl["state"].values == sub_raw["state"].values).all()

    fig = composed.plot()
    assert fig is not None
    plt.close(fig)


def test_call_clone_states_gates_subclonal_by_layer2_probability():
    from dataclasses import replace

    from barcodecnv.prep.evidence import with_self_reference

    calls_gain = _synthetic_subclonal_dual_calls()
    prep_self = with_self_reference(calls_gain.prepared)
    calls_self = api.fit_shared_boundaries(
        prep_self,
        model=HaplotypeCNModel1(),
        parameters=Parameters(alpha=0.05, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    grouping = bcnv.group_clones(
        calls_self,
        options=api.SubclonalMixtureOptions(
            rna_drift_sd=0.055,
            reference_bias_sd=0.20,
        ),
    )
    n_segs = len(grouping.calls.segments)
    # Explicitly force all segments to subclonal_probability = 0.01 (Layer-2 clonal)
    meta_clonal = {
        **grouping.metadata,
        "segment_subclonal_probability": [0.01] * n_segs,
    }
    grp_clonal = replace(grouping, metadata=meta_clonal)
    cs_clonal = bcnv.call_clone_states(grp_clonal)
    assert cs_clonal.table()["state"].isna().all()


def test_compose_clone_states_loh_conflict_veto_and_opt_in_uncertainty():
    from dataclasses import replace

    from barcodecnv.prep.evidence import with_self_reference

    calls_gain = _synthetic_subclonal_dual_calls()
    prep_self = with_self_reference(calls_gain.prepared)
    calls_self = api.fit_shared_boundaries(
        prep_self,
        model=HaplotypeCNModel1(),
        parameters=Parameters(alpha=0.05, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    grouping = bcnv.group_clones(
        calls_self,
        options=api.SubclonalMixtureOptions(
            rna_drift_sd=0.055,
            reference_bias_sd=0.20,
        ),
    )
    c_segs = pd.DataFrame(
        [
            dict(
                chromosome="chr1",
                start=1,
                end=20_000_000,
                mb=20.0,
                n_active_genes=32,
                state="2+0",
                copy_number=2.0,
                expected_fold=1.0,
                obs_dosage=1.0,
                het_gene_fraction=0.05,
                n_allele_genes=0,
                posterior_support=0.88,
                is_baseline=False,
                ancestral_supported=True,
                allelic_status="resolved",
                caveat="",
            )
        ]
    )
    fake_prof = bcnv.ClonalProfileResult(
        segments=c_segs,
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        kind="dual",
        metadata={"reference_mode": "reference_free"},
    )

    # 1. Default enforce_clonal_loh=False preserves states and flags decisive LOH conflict
    comp_default = bcnv.compose_clone_states(grouping, clonal_profile=fake_prof)
    assert comp_default.metadata["enforce_clonal_loh"] is False
    chr1_def = comp_default.table()
    chr1_def = chr1_def[
        (chr1_def["chromosome"] == "chr1") & (chr1_def["call_source"] == "subclonal")
    ]
    assert len(chr1_def) == 2
    assert (chr1_def["raw_loh_mass"] < 1e-10).all()
    assert chr1_def["loh_conflict"].all()
    assert not chr1_def["loh_conditioned"].any()
    assert not any(str(st).endswith("+0") for st in chr1_def["state"])

    # 2. Even with enforce_clonal_loh=True, decisive counterevidence (raw_loh_mass << 1e-3)
    #    vetoes LOH forcing rather than producing a forced support=1.0 call!
    comp_optin = bcnv.compose_clone_states(
        grouping, clonal_profile=fake_prof, enforce_clonal_loh=True
    )
    chr1_opt = comp_optin.table()
    chr1_opt = chr1_opt[
        (chr1_opt["chromosome"] == "chr1") & (chr1_opt["call_source"] == "subclonal")
    ]
    assert comp_optin.metadata["n_rows_loh_conditioned"] == 0
    assert comp_optin.metadata["n_rows_loh_conflicts"] == len(chr1_opt)
    assert chr1_opt["loh_conflict"].all()
    assert not any(str(st).endswith("+0") for st in chr1_opt["state"])

    # 3. Positive control: LOH-compatible clone (substantial raw_loh_mass) with
    #    ancestral_supported=True applies conditioning AND propagates clonal uncertainty (< 1.0)
    raw_cs = bcnv.call_clone_states(grouping)
    probs = raw_cs.probabilities.copy()
    labels = list(raw_cs.state_labels)
    idx_10 = labels.index("1+0")
    idx_20 = labels.index("2+0")
    idx_11 = labels.index("1+1")
    # Put 60% mass on 1+1, 35% on 2+0, 5% on 1+0 for chr1 (region 0)
    probs[:, 0, :] = 0.0
    probs[:, 0, idx_11] = 0.60
    probs[:, 0, idx_20] = 0.35
    probs[:, 0, idx_10] = 0.05
    cs_compat = replace(raw_cs, probabilities=probs)

    comp_compat = bcnv.compose_clone_states(
        cs_compat,
        clonal_profile=fake_prof,
        anchor_subclonal_to_clonal=False,
        enforce_clonal_loh=True,
    )
    chr1_c = comp_compat.table()
    chr1_c = chr1_c[
        (chr1_c["chromosome"] == "chr1") & (chr1_c["call_source"] == "subclonal")
    ]
    assert comp_compat.metadata["n_rows_loh_conditioned"] == len(chr1_c)
    assert not chr1_c["loh_conflict"].any()
    assert np.allclose(chr1_c["raw_loh_mass"], 0.40)
    assert all(str(st) == "2+0" for st in chr1_c["state"])
    # Expected propagated support: 0.88 * (0.35 / 0.40) + 0.12 * 0.35 = 0.812 (< 1.0!)
    assert np.allclose(
        chr1_c["conditional_support"], 0.88 * (0.35 / 0.40) + 0.12 * 0.35
    )


def test_finding1_missing_snp_catalogue_never_fabricates_loh():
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


def test_finding2_regional_reference_error_detected_while_real_2p2_preserved():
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


def test_finding3_pooled_vs_subclonal_ancestral_corroboration():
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


def test_finding5_exact_half_open_partition_breakpoint_rescore_and_call_source():
    from barcodecnv.grouping.compose import _intersect_clonal_segments

    # 1. Exact half-open partition: never snap distant requests, never drop internal gaps
    sub = pd.DataFrame(
        [
            dict(
                chromosome="chr1",
                start=10,
                end=20,
                state="1+0",
                posterior_support=0.95,
                caveat="",
                het_gene_fraction=0.02,
                ancestral_supported=True,
                allelic_status="resolved",
            ),
            dict(
                chromosome="chr1",
                start=30,
                end=40,
                state="1+1",
                posterior_support=0.99,
                caveat="",
                het_gene_fraction=0.70,
                ancestral_supported=True,
                allelic_status="resolved",
            ),
        ]
    )
    far = _intersect_clonal_segments(200, 250, sub, "dual")
    assert len(far) == 1
    assert (far[0].start, far[0].end, far[0].state) == (200, 250, None)

    span = _intersect_clonal_segments(0, 50, sub, "dual")
    assert [(p.start, p.end, p.state) for p in span] == [
        (0, 10, None),
        (10, 20, "1+0"),
        (20, 30, None),
        (30, 40, "1+1"),
        (40, 50, None),
    ]

    # 2. External-reference non-varying regions are labelled clonal_external, NOT subclonal
    calls_gain = _synthetic_subclonal_dual_calls()
    grouping_ext = bcnv.group_clones(
        calls_gain,
        options=api.SubclonalMixtureOptions(
            rna_drift_sd=0.055,
            reference_bias_sd=0.20,
        ),
    )
    comp_ext = bcnv.compose_clone_states(grouping_ext)
    tbl_ext = comp_ext.table()
    # chr2..chr6 are identical across both clones -> clonal_external, not subclonal!
    c26 = tbl_ext[tbl_ext["chromosome"] != "chr1"]
    assert (c26["call_source"] == "clonal_external").all()
    c1 = tbl_ext[tbl_ext["chromosome"] == "chr1"]
    assert (c1["call_source"] == "subclonal").all()

    # 3. Varying region straddling a clonal LOH/het breakpoint splits and scores each side
    split_prof = bcnv.ClonalProfileResult(
        segments=pd.DataFrame(
            [
                dict(
                    chromosome="chr1",
                    start=499_999,
                    end=8_000_000,
                    mb=7.5,
                    n_active_genes=15,
                    state="2+0",
                    copy_number=2.0,
                    expected_fold=1.0,
                    obs_dosage=1.0,
                    het_gene_fraction=0.05,
                    n_allele_genes=0,
                    posterior_support=0.95,
                    is_baseline=False,
                    ancestral_supported=True,
                    allelic_status="resolved",
                    caveat="",
                ),
                dict(
                    chromosome="chr1",
                    start=8_000_000,
                    end=16_020_000,
                    mb=8.0,
                    n_active_genes=17,
                    state="1+1",
                    copy_number=2.0,
                    expected_fold=1.0,
                    obs_dosage=1.0,
                    het_gene_fraction=0.75,
                    n_allele_genes=17,
                    posterior_support=0.99,
                    is_baseline=True,
                    ancestral_supported=True,
                    allelic_status="resolved",
                    caveat="",
                ),
            ]
        ),
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        kind="dual",
        metadata={"reference_mode": "reference_free"},
    )
    comp_split = bcnv.compose_clone_states(
        grouping_ext, clonal_profile=split_prof, enforce_clonal_loh=True
    )
    c1_sp = comp_split.table().query("chromosome == 'chr1'")
    # Split into 2 pieces per clone (4 rows total); right piece has clonal_background == '1+1'
    assert len(c1_sp) == 4
    right = c1_sp[c1_sp["start"] == 8_000_000]
    assert (right["clonal_background"] == "1+1").all()
    assert not right["loh_conflict"].any()
    left = c1_sp[c1_sp["start"] == 499_999]
    assert (left["clonal_background"] == "2+0").all()
    assert left["loh_conflict"].all()


def test_finding6_exact_interval_snp_mapping_unsorted_and_nested():
    from barcodecnv.calling.clonal_hmm import _map_positions_to_genes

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


def test_composed_clone_states_snapshot_round_trip(tmp_path):
    from barcodecnv.prep.evidence import with_self_reference

    calls_gain = _synthetic_subclonal_dual_calls()
    prep_self = with_self_reference(calls_gain.prepared)
    calls_self = api.fit_shared_boundaries(
        prep_self,
        model=HaplotypeCNModel1(),
        parameters=Parameters(alpha=0.05, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    grouping = bcnv.group_clones(
        calls_self,
        options=api.SubclonalMixtureOptions(
            rna_drift_sd=0.055,
            reference_bias_sd=0.20,
        ),
    )

    # Supply a custom clonal_profile that intentionally differs from an automatic refit
    custom_segs = pd.DataFrame(
        [
            dict(
                chromosome="chr1",
                start=499_999,
                end=16_020_000,
                mb=15.52,
                n_active_genes=32,
                state="2+0",
                copy_number=2.0,
                expected_fold=1.0,
                obs_dosage=1.0,
                obs_dosage_ref_free=1.0,
                ref_free_state="2+0",
                log_bf_cna_vs_ref_offset=float("nan"),
                ref_dependent_call=False,
                het_gene_fraction=0.03,
                n_allele_genes=0,
                n_callable_sites=32,
                n_callable_genes=32,
                callable_het_rate=0.03,
                allelic_status="resolved",
                posterior_support=0.91,
                is_baseline=False,
                n_barcodes_informative=6,
                n_barcodes_supporting=6,
                n_barcodes_conflicting=0,
                ancestral_log_bf=25.0,
                ancestral_supported=True,
                caveat="custom supplied profile",
            ),
            dict(
                chromosome="chr2",
                start=499_999,
                end=16_020_000,
                mb=15.52,
                n_active_genes=32,
                state="2+1",
                copy_number=3.0,
                expected_fold=1.5,
                obs_dosage=1.48,
                obs_dosage_ref_free=1.48,
                ref_free_state="2+1",
                log_bf_cna_vs_ref_offset=float("nan"),
                ref_dependent_call=False,
                het_gene_fraction=0.70,
                n_allele_genes=32,
                n_callable_sites=32,
                n_callable_genes=32,
                callable_het_rate=0.70,
                allelic_status="resolved",
                posterior_support=0.94,
                is_baseline=False,
                n_barcodes_informative=6,
                n_barcodes_supporting=6,
                n_barcodes_conflicting=0,
                ancestral_log_bf=30.0,
                ancestral_supported=True,
                caveat="custom supplied chr2",
            ),
        ]
    )
    custom_prof = bcnv.ClonalProfileResult(
        segments=custom_segs,
        ploidy=2.0,
        ploidy_log_evidence={2.0: -123.45, 3.0: -199.0},
        kind="dual",
        metadata={"reference_mode": "custom_external_test"},
    )
    composed = bcnv.compose_clone_states(grouping, clonal_profile=custom_prof)

    out = composed.save(tmp_path / "composed_snap")
    assert (out / "snapshot/stage.json").is_file()
    assert (out / "clone_states.tsv").is_file()
    assert (out / "clonal_segments.tsv").is_file()

    loaded = bcnv.load_result(out)
    assert isinstance(loaded, bcnv.ComposedCloneStatesResult)
    loaded2 = bcnv.ComposedCloneStatesResult.load(out)
    assert isinstance(loaded2, bcnv.ComposedCloneStatesResult)

    # Exact preservation of supplied clonal profile, composed table, conflicts, metadata & plot
    pd.testing.assert_frame_equal(loaded.table(), composed.table())
    pd.testing.assert_frame_equal(
        loaded.clonal_profile.table(), composed.clonal_profile.table()
    )
    assert loaded.clonal_profile.metadata == custom_prof.metadata
    assert loaded.clonal_profile.ploidy_log_evidence == custom_prof.ploidy_log_evidence
    assert loaded.metadata == composed.metadata
    assert (
        loaded.table()["loh_conflict"].sum() == composed.table()["loh_conflict"].sum()
    )

    fig = loaded.plot()
    assert fig is not None
    plt.close(fig)


def test_followup_finding1_rejected_background_stays_unassessed_on_fill_path():
    from barcodecnv.prep.evidence import with_self_reference

    calls_gain = _synthetic_subclonal_dual_calls()
    prep_self = with_self_reference(calls_gain.prepared)
    calls_self = api.fit_shared_boundaries(
        prep_self,
        model=HaplotypeCNModel1(),
        parameters=Parameters(alpha=0.05, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    grouping = bcnv.group_clones(
        calls_self,
        options=api.SubclonalMixtureOptions(rna_drift_sd=0.055, reference_bias_sd=0.20),
    )

    # Supply a clonal profile where chr2 (suppressed/fill path under self-ref) has a
    # high-support pooled candidate (2+0, 0.96) that FAILED ancestral corroboration.
    rej_segs = pd.DataFrame(
        [
            dict(
                chromosome="chr2",
                start=499_999,
                end=16_020_000,
                mb=15.52,
                n_active_genes=32,
                state="2+0",
                copy_number=2.0,
                expected_fold=1.0,
                obs_dosage=1.0,
                het_gene_fraction=0.03,
                n_allele_genes=0,
                posterior_support=0.96,
                is_baseline=False,
                ancestral_supported=False,
                corroboration_status="rejected",
                allelic_status="resolved",
                caveat="",
            ),
            dict(
                chromosome="chr3",
                start=499_999,
                end=16_020_000,
                mb=15.52,
                n_active_genes=32,
                state="1+1",
                copy_number=2.0,
                expected_fold=1.0,
                obs_dosage=1.0,
                het_gene_fraction=0.70,
                n_allele_genes=32,
                posterior_support=0.99,
                is_baseline=True,
                ancestral_supported=True,
                corroboration_status="supported",
                allelic_status="resolved",
                caveat="",
            ),
        ]
    )
    prof = bcnv.ClonalProfileResult(
        segments=rej_segs,
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        kind="dual",
        metadata={"reference_mode": "reference_free"},
    )
    comp = bcnv.compose_clone_states(grouping, clonal_profile=prof)
    tbl = comp.table()

    # Rejected chr2: pooled candidate & support preserved in background columns,
    # but genotype is NOT filled (state=None, call_source='unassessed').
    c2 = tbl[tbl["chromosome"] == "chr2"]
    assert len(c2) == 2
    assert c2["state"].isna().all()
    assert c2["conditional_support"].isna().all()
    assert (c2["call_source"] == "unassessed").all()
    assert (c2["clonal_background"] == "2+0").all()
    assert np.allclose(c2["clonal_support"], 0.96)
    assert (~c2["clonal_ancestral_supported"]).all()

    # Corroborated chr3 fills cleanly.
    c3 = tbl[tbl["chromosome"] == "chr3"]
    assert (c3["state"] == "1+1").all()
    assert (c3["call_source"] == "clonal_hmm").all()


def test_followup_finding2_single_barcode_baseline_scoring_and_minority_exception():
    from dataclasses import replace

    from scipy.special import logsumexp

    from barcodecnv.calling.clonal_hmm import _STATES_2N, _ancestral_bayes_factor

    # 1. Single-barcode cohort reports corroboration as unassessed (never ancestral_supported=True)
    prep = _synthetic_clonal_hmm_bundle(dual=True, ploidy=2)
    b = prep.bundle
    b_one = replace(b, barcode_labels=("B00",) * len(b.cell_ids))
    prep_one = replace(
        prepared_from_bundle(b_one, kind="dual"), measured_alleles=prep.measured_alleles
    )
    res_one = bcnv.infer_clonal_profile(prep_one, reference="none")
    tbl_one = res_one.table()
    assert (tbl_one["corroboration_status"] == "unassessed").all()
    assert (~tbl_one["ancestral_supported"]).all()
    assert (tbl_one["n_barcodes_informative"] == 0).all()
    assert tbl_one["ancestral_log_bf"].isna().all()

    # 2. Multi-barcode baseline segments are genuinely scored (finite ancestral_log_bf)
    res_multi = bcnv.infer_clonal_profile(prep, reference="none")
    base_segs = res_multi.table().query("is_baseline")
    assert not base_segs.empty
    assert np.isfinite(base_segs["ancestral_log_bf"]).all()
    assert (base_segs["corroboration_status"] == "supported").all()
    assert base_segs["ancestral_supported"].all()

    # 3. 17-barcode minority-exception control: 16 strongly favour 2+0 while 1 favours
    #    1+1 by 20 LL units -> shared-with-exception alternative beats universal 2+0!
    log_init = np.log(np.array([s[4] for s in _STATES_2N], dtype=np.float64))
    log_init -= float(logsumexp(log_init))
    idx_20 = [s[0] for s in _STATES_2N].index("2+0")
    idx_11 = [s[0] for s in _STATES_2N].index("1+1")

    ll_exc = np.full((17, len(_STATES_2N)), -50.0)
    ll_exc[:16, idx_20] = 0.0
    ll_exc[16, idx_11] = 0.0
    ll_exc[16, idx_20] = -20.0
    bf_exc, n_info, n_supp, n_conf = _ancestral_bayes_factor(ll_exc, idx_20, log_init)
    assert n_info == 17 and n_supp == 16 and n_conf == 1
    assert bf_exc < -10.0

    # Unanimous 17 barcodes strongly support universal 2+0
    ll_uni = np.full((17, len(_STATES_2N)), -50.0)
    ll_uni[:, idx_20] = 0.0
    bf_uni, n_info_u, n_supp_u, n_conf_u = _ancestral_bayes_factor(
        ll_uni, idx_20, log_init
    )
    assert n_info_u == 17 and n_supp_u == 17 and n_conf_u == 0
    assert bf_uni > 10.0


def test_followup_finding3_half_open_boundary_rescoring_and_reanchoring():
    from barcodecnv.grouping.compose import (
        _debiased_self_ref_calls,
        _score_clone_subintervals,
    )
    from barcodecnv.prep.evidence import with_self_reference

    calls_gain = _synthetic_subclonal_dual_calls()
    prep_self = with_self_reference(calls_gain.prepared)
    calls_self = api.fit_shared_boundaries(
        prep_self,
        model=HaplotypeCNModel1(),
        parameters=Parameters(alpha=0.05, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    grouping = bcnv.group_clones(
        calls_self,
        options=api.SubclonalMixtureOptions(rna_drift_sd=0.055, reference_bias_sd=0.20),
    )
    cs = bcnv.call_clone_states(grouping)

    # First marker on chr1 is 1-based [500_000, 520_000] == 0-based half-open [499_999, 520_000).
    # Piece [499_999, 500_000) overlaps its first base and MUST return valid posteriors;
    # piece [520_000, 520_001) lies past its exclusive end and MUST return None.
    scored = _score_clone_subintervals(
        cs, [("chr1", 499_999, 500_000), ("chr1", 520_000, 520_001)]
    )
    assert scored[("chr1", 499_999, 500_000)] is not None
    assert np.allclose(scored[("chr1", 499_999, 500_000)]["posts"].sum(axis=1), 1.0)
    assert scored[("chr1", 520_000, 520_001)] is None

    # Re-anchoring: gene starting at 1-based 1_000_000 (0-based 999_999) sits right on
    # the cut between [499_999, 999_999) (fold 2.0) and [999_999, 16_020_000) (fold 1.5).
    # It must be divided by EXACTLY the right-side fold (1.5), never both (3.0)!
    cut = 999_999
    segs = pd.DataFrame(
        [
            dict(
                chromosome="chr1",
                start=499_999,
                end=cut,
                expected_fold=2.0,
                ancestral_supported=True,
            ),
            dict(
                chromosome="chr1",
                start=cut,
                end=16_020_000,
                expected_fold=1.5,
                ancestral_supported=True,
            ),
        ]
    )
    prof = bcnv.ClonalProfileResult(
        segments=segs,
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        kind="dual",
        metadata={"reference_mode": "reference_free"},
    )
    orig_ref = grouping.calls.prepared.bundle.reference_fractions.copy()
    debiased = _debiased_self_ref_calls(grouping, prof)
    assert debiased is not None
    new_ref = debiased.calls.prepared.bundle.reference_fractions
    # Ratio relative to an untouched chr2 gene removes any global sum <= 1 scaling
    b = grouping.calls.prepared.bundle
    chr2_g = int(np.flatnonzero(np.asarray(b.grid.chrom)[b.gene_markers] == "chr2")[0])
    scale = new_ref[chr2_g] / orig_ref[chr2_g]
    # Gene 0 on chr1 has 1-based start 500_000 -> 0-based 499_999 -> left piece (fold 2.0)
    assert np.isclose(new_ref[0] / (orig_ref[0] * scale), 1.0 / 2.0)
    # Gene 1 on chr1 has 1-based start 1_000_000 -> 0-based 999_999 == cut -> right piece ONLY (fold 1.5)
    assert np.isclose(new_ref[1] / (orig_ref[1] * scale), 1.0 / 1.5)


def test_astra_fix1_clonal_hmm_uses_physical_phase_transitions():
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
    from barcodecnv.calling.clonal_hmm import _phase_integrated_seg_ll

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


def test_astra_fix2_adjacent_clonal_segments_share_one_breakpoint_with_overlapping_genes():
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


def test_astra_fix3_compose_preserves_grouping_ploidy_and_rejects_incompatible():
    calls_2n = _synthetic_subclonal_dual_calls()
    grp_opts = api.SubclonalMixtureOptions(rna_drift_sd=0.055, reference_bias_sd=0.20)
    grouping_2n = bcnv.group_clones(calls_2n, options=grp_opts)

    # 1. Passing a 4N grouping must raise a clear error instead of returning a 2N composition
    calls_4n = api.fit_shared_boundaries(
        calls_2n.prepared,
        model=HaplotypeCNModel1(baseline_ploidy=4),
        parameters=Parameters(alpha=0.04, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    grouping_4n = bcnv.group_clones(calls_4n, options=grp_opts)
    with pytest.raises(ValueError, match="4N"):
        bcnv.compose_clone_states(grouping_4n, reference="none")

    # 2. Passing a 3N grouping must inherit 3N into clonal discovery automatically
    calls_3n = api.fit_shared_boundaries(
        calls_2n.prepared,
        model=HaplotypeCNModel1(baseline_ploidy=3),
        parameters=Parameters(alpha=0.04, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    grouping_3n = bcnv.group_clones(calls_3n, options=grp_opts)
    composed_3n = bcnv.compose_clone_states(grouping_3n, reference="none")
    assert composed_3n.clonal_profile.ploidy == 3.0

    # 3. Supplying a clonal_profile whose ploidy disagrees with the grouping must raise
    prof_2n = bcnv.infer_clonal_profile(
        grouping_2n,
        reference="none",
        options=bcnv.ClonalHMMOptions(baseline_ploidy=2.0),
    )
    with pytest.raises(ValueError, match="incompatible"):
        bcnv.compose_clone_states(grouping_3n, clonal_profile=prof_2n)

    # 4. Conflicting clonal_options.baseline_ploidy must also raise
    with pytest.raises(ValueError, match="incompatible"):
        bcnv.compose_clone_states(
            grouping_3n,
            reference="none",
            clonal_options=bcnv.ClonalHMMOptions(baseline_ploidy=2.0),
        )


def test_astra_v04_finding1_masked_paralog_sites_excluded_from_clonal_loh():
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


def test_astra_v04_finding2_clonal_reference_projection_matches_with_reference():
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


def test_astra_v04_finding6_compose_rejects_incompatible_evidence_kind():
    from barcodecnv.calling.total_cn import TotalCNModel3States
    from barcodecnv.calling.workspaces import DepthParameters

    calls_dual = _synthetic_subclonal_dual_calls()
    grp_opts = api.SubclonalMixtureOptions(rna_drift_sd=0.055, reference_bias_sd=0.20)
    grouping_dual = bcnv.group_clones(calls_dual, options=grp_opts)

    prof_counts = bcnv.infer_clonal_profile(
        calls_dual.prepared.counts,
        reference="none",
        options=bcnv.ClonalHMMOptions(baseline_ploidy=2.0),
    )
    assert prof_counts.kind == "counts"
    with pytest.raises(ValueError, match="kind"):
        bcnv.compose_clone_states(grouping_dual, clonal_profile=prof_counts)

    calls_counts = api.fit_shared_boundaries(
        calls_dual.prepared.counts,
        model=TotalCNModel3States(),
        parameters=DepthParameters(alpha=0.04, mu=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    grouping_counts = bcnv.group_clones(calls_counts, options=grp_opts)
    prof_dual = bcnv.infer_clonal_profile(
        calls_dual.prepared,
        reference="none",
        options=bcnv.ClonalHMMOptions(baseline_ploidy=2.0),
    )
    assert prof_dual.kind == "dual"
    with pytest.raises(ValueError, match="kind"):
        bcnv.compose_clone_states(grouping_counts, clonal_profile=prof_dual)


def test_astra_followup_reference_canonicalisation_dotted_symbols_and_par_y():
    from barcodecnv.calling.clonal_hmm import _resolve_external_reference_map
    from barcodecnv.prep.evidence import PreparedCountsEvidence

    gene_ids = (
        "AC001234.1",
        "AC001234.2",
        "ENSG00000182378",
        "ENSG00000182378_PAR_Y",
    )
    starts = np.array([10_000, 20_000, 30_000, 40_000], dtype=np.int64)
    ends = starts + 5_000
    cb = CellBundle(
        grid=Grid(("chr1", "chr1", "chrX", "chrY"), starts, ends),
        loci=Loci([], [], []),
        gene_ids=gene_ids,
        gene_markers=np.arange(4, dtype=np.int64),
        reference_fractions=np.zeros(4, dtype=float),
        cell_ids=("c1", "c2"),
        barcode_labels=("B1", "B2"),
        libraries=np.array([100.0, 100.0]),
        expression=csc_matrix(np.ones((4, 2), dtype=np.int64) * 5),
        h1=csc_matrix((0, 2), dtype=np.int64),
        h2=csc_matrix((0, 2), dtype=np.int64),
        het=np.array([], dtype=float),
        gene_starts=starts,
        gene_ends=ends,
    )
    prep = PreparedCountsEvidence(bundle=cb, genome="hg38")
    ref = {"AC001234.1": 0.1, "ENSG00000182378.13_PAR_Y": 0.1}

    attached = bcnv.with_reference(prep, ref)
    np.testing.assert_allclose(
        attached.bundle.reference_fractions, [0.1, 0.0, 0.0, 0.1]
    )

    direct = _resolve_external_reference_map(prep, ref)
    assert direct == {
        "AC001234.1": pytest.approx(0.1),
        "ENSG00000182378_PAR_Y": pytest.approx(0.1),
    }

    # Ambiguous versioned Ensembl keys must fail identically through both entry points
    ambiguous = {"ENSG00000182378.12": 0.1, "ENSG00000182378.13": 0.0}
    with pytest.raises(ValueError, match="ambiguous"):
        bcnv.with_reference(prep, ambiguous)
    with pytest.raises(ValueError, match="ambiguous"):
        _resolve_external_reference_map(prep, ambiguous)


def test_astra_followup_prepared_reference_paralog_grouping_and_legacy_mask_guard():
    from dataclasses import replace

    from barcodecnv.calling.clonal_hmm import _resolve_external_reference_map
    from barcodecnv.prep.paralogs import (
        ParalogOptions,
        ParalogResource,
        collapse_paralogs,
    )

    # 1. Prepared reference with different paralog grouping from target
    prep = _synthetic_clonal_hmm_bundle(dual=False, ploidy=2)
    b = prep.bundle
    g = b.gene_ids[:5]
    pairs = pd.DataFrame(
        [(g[i], g[i + 1], "1", 10_000, 90.0) for i in range(4)],
        columns=["gene_a", "gene_b", "chrom", "gap_bp", "max_perc_id"],
    )
    res = ParalogResource(
        genome="hg38", tandem_pairs=pairs, high_id_genes={}, source="tandem-5"
    )
    collapsed = collapse_paralogs(
        prep,
        resource=res,
        options=ParalogOptions(
            collapse_tandem=True, tandem_max_gap_bp=2_000_000, mask_paralog_snps=False
        ),
    )
    ext_profile = {gid: 0.001 for gid in b.gene_ids}
    for i, val in enumerate([0.01, 0.02, 0.03, 0.04, 0.05]):
        ext_profile[g[i]] = val
    ref_collapsed_with_orig = bcnv.with_reference(collapsed, ext_profile)

    # With preserved original per-gene profile, uncollapsed target recovers 0.01..0.05
    rec_uncollapsed = _resolve_external_reference_map(prep, ref_collapsed_with_orig)
    assert rec_uncollapsed is not None
    for i, val in enumerate([0.01, 0.02, 0.03, 0.04, 0.05]):
        assert rec_uncollapsed[g[i]] == pytest.approx(val)

    # Without preserved uncollapsed profile: matching grouping succeeds, mismatched rejects
    prov_no_orig = {
        k: v for k, v in ref_collapsed_with_orig.provenance.items() if k != "reference"
    }
    ref_collapsed_only = replace(
        ref_collapsed_with_orig, provenance=prov_no_orig, reference_fit=None
    )
    rec_matching = _resolve_external_reference_map(collapsed, ref_collapsed_only)
    assert rec_matching is not None
    assert rec_matching[g[2]] == pytest.approx(0.15)
    with pytest.raises(ValueError, match="incompatibly"):
        _resolve_external_reference_map(prep, ref_collapsed_only)

    # 2. Legacy dev artifact with snps_masked > 0 and no snp_mask_spans raises explicitly
    dual_prep = _synthetic_clonal_hmm_bundle(dual=True, ploidy=2)
    empty_pairs = pd.DataFrame(
        columns=["gene_a", "gene_b", "chrom", "gap_bp", "max_perc_id"]
    )
    res_mask = ParalogResource(
        genome="hg38",
        tandem_pairs=empty_pairs,
        high_id_genes={dual_prep.bundle.gene_ids[0]: 99.0},
        source="legacy-check",
    )
    masked = collapse_paralogs(
        dual_prep,
        resource=res_mask,
        options=ParalogOptions(collapse_tandem=False, mask_paralog_snps=True),
    )
    legacy_par = {
        k: v for k, v in masked.provenance["paralogs"].items() if k != "snp_mask_spans"
    }
    legacy_masked = replace(
        masked, provenance={**masked.provenance, "paralogs": legacy_par}
    )
    with pytest.raises(ValueError, match="snp_mask_spans"):
        bcnv.infer_clonal_profile(legacy_masked, reference="none")


def test_fit_left_truncated_normal_bounded_against_exponential_degeneracy():
    from barcodecnv.calling.clonal_hmm import _fit_left_truncated_normal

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
    from barcodecnv.io.bundle import CellBundle
    from barcodecnv.io.data import Grid, Loci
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

    chr2 = cp_bs.segments[cp_bs.segments["chromosome"] == "chr2"]
    assert len(chr2) == 1
    row = chr2.iloc[0]
    assert row["state"] == "loss"
    assert row["relaxed_bound_state"] == "neutral"
    assert bool(row["bound_sensitive"]) is True
    # Exposed alongside posterior_support and corroboration_status in events() too
    ev = cp_bs.events()
    assert {
        "posterior_support",
        "corroboration_status",
        "bound_sensitive",
        "relaxed_bound_state",
    } <= set(ev.columns)
    assert bool(ev.loc[ev["chromosome"] == "chr2", "bound_sensitive"].iloc[0]) is True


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
    channels = {
        "dual": True,
        "af_ll": af_ll,
        "mu_log_w": np.array([0.0]),
    }
    state_prior = np.array([0.8, 0.1, 0.05, 0.05])
    fit = {"w": np.ones(r_cnt), "z": np.array([0, 0, 1, 1]), "k": 2}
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
        {"dual": True, "af_ll": af_shared, "mu_log_w": np.array([0.0])},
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
        {"dual": True, "af_ll": af_ok, "mu_log_w": np.array([0.0])},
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


def test_self_ref_anchoring_majority_dosage_on_clonal_plus_subclonal():
    """Self-ref de-biasing anchors majority-supported clonal backgrounds even with subclonal divergence."""
    from types import SimpleNamespace

    from barcodecnv.grouping.compose import (
        _debiased_self_ref_calls,
        _segment_anchor_mode,
    )
    from barcodecnv.prep.evidence import with_self_reference

    def _row(**kw):
        defaults = dict(
            expected_fold=1.5,
            ancestral_supported=False,
            obs_dosage=1.82,
            n_barcodes_informative=17,
            n_barcodes_supporting=11,
            n_barcodes_conflicting=5,
            bound_sensitive=False,
        )
        defaults.update(kw)
        return SimpleNamespace(**defaults)

    # 1. Ancestral-supported non-baseline segment -> "ancestral"
    assert (
        _segment_anchor_mode(_row(ancestral_supported=True), has_anc_col=True)
        == "ancestral"
    )
    # 2. Clonal 2+1 + subclonal divergence (strict majority + obs_dosage > sqrt(1.5)) -> "majority_dosage"
    assert _segment_anchor_mode(_row(), has_anc_col=True) == "majority_dosage"
    # 3. Symmetric clonal loss (fold=0.5, obs_dosage < sqrt(0.5)=0.707) -> "majority_dosage"
    assert (
        _segment_anchor_mode(
            _row(
                expected_fold=0.5,
                obs_dosage=0.60,
                n_barcodes_supporting=12,
                n_barcodes_conflicting=4,
            ),
            has_anc_col=True,
        )
        == "majority_dosage"
    )
    assert (
        _segment_anchor_mode(
            _row(
                expected_fold=0.5,
                obs_dosage=0.80,
                n_barcodes_supporting=12,
                n_barcodes_conflicting=4,
            ),
            has_anc_col=True,
        )
        is None
    )
    # 4. Purely subclonal / near-diploid dosage (chr6q/chr16p/chr20p/chr19-like) -> None
    assert (
        _segment_anchor_mode(
            _row(obs_dosage=1.08, n_barcodes_supporting=9, n_barcodes_conflicting=6),
            has_anc_col=True,
        )
        is None
    )
    assert (
        _segment_anchor_mode(
            _row(
                expected_fold=2.0,
                obs_dosage=1.31,
                n_barcodes_informative=20,
                n_barcodes_supporting=17,
                n_barcodes_conflicting=2,
            ),
            has_anc_col=True,
        )
        is None
    )
    # 5. Non-majority supporting (5/100 supporting vs 2 conflicting) or bound_sensitive -> None
    assert (
        _segment_anchor_mode(
            _row(
                n_barcodes_informative=100,
                n_barcodes_supporting=5,
                n_barcodes_conflicting=2,
            ),
            has_anc_col=True,
        )
        is None
    )
    assert _segment_anchor_mode(_row(bound_sensitive=True), has_anc_col=True) is None
    # 6. Baseline fold=1.0 -> None
    assert (
        _segment_anchor_mode(
            _row(expected_fold=1.0, ancestral_supported=True), has_anc_col=True
        )
        is None
    )

    # End-to-end check: _debiased_self_ref_calls rescales majority-dosage chr1 (2+1)
    # while leaving near-diploid rejected chr2 (obs_dosage=1.05) untouched, and
    # compose_clone_states still refuses to fill unassessed clonal rows when ancestral_supported=False.
    calls_gain = _synthetic_subclonal_dual_calls()
    prep_self = with_self_reference(calls_gain.prepared)
    calls_self = bcnv.fit_shared_boundaries(
        prep_self,
        regions=(("chr1", 0, 16_020_000), ("chr2", 0, 16_020_000)),
        model=bcnv.HaplotypeCNModel1(),
        options=bcnv.SharedBoundaryOptions(centromeres=()),
    )
    grouping = bcnv.group_clones(
        calls_self,
        options=bcnv.SubclonalMixtureOptions(restarts=1),
    )
    segs = pd.DataFrame(
        [
            dict(
                chromosome="chr1",
                start=0,
                end=16_020_000,
                state="2+1",
                posterior_support=0.95,
                caveat="",
                expected_fold=1.5,
                obs_dosage=1.80,
                n_barcodes_informative=6,
                n_barcodes_supporting=4,
                n_barcodes_conflicting=2,
                ancestral_supported=False,
                bound_sensitive=False,
                allelic_status="resolved",
                het_gene_fraction=0.5,
            ),
            dict(
                chromosome="chr2",
                start=0,
                end=16_020_000,
                state="2+1",
                posterior_support=0.95,
                caveat="",
                expected_fold=1.5,
                obs_dosage=1.05,
                n_barcodes_informative=6,
                n_barcodes_supporting=4,
                n_barcodes_conflicting=2,
                ancestral_supported=False,
                bound_sensitive=False,
                allelic_status="resolved",
                het_gene_fraction=0.5,
            ),
        ]
    )
    prof = bcnv.ClonalProfileResult(
        segments=segs,
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        kind="dual",
        metadata={"reference_mode": "reference_free"},
    )
    orig_ref = grouping.calls.prepared.bundle.reference_fractions.copy()
    debiased = _debiased_self_ref_calls(grouping, prof)
    assert debiased is not None
    new_ref = debiased.calls.prepared.bundle.reference_fractions
    b = grouping.calls.prepared.bundle
    g_chrom = np.asarray(b.grid.chrom)[b.gene_markers]
    chr1_i = int(np.flatnonzero(g_chrom == "chr1")[0])
    chr2_i = int(np.flatnonzero(g_chrom == "chr2")[0])
    scale = new_ref[chr2_i] / orig_ref[chr2_i]
    # chr1 is anchored (divided by 1.5); chr2 stays unanchored (ratio == 1.0)
    assert np.isclose(new_ref[chr1_i] / (orig_ref[chr1_i] * scale), 1.0 / 1.5)

    composed = bcnv.compose_clone_states(grouping, clonal_profile=prof)
    tbl = composed.table()
    # Unassessed clonal rows must STILL not be filled as clonal_hmm when ancestral_supported=False
    assert not (tbl["call_source"] == "clonal_hmm").any()


def test_stage2_clonal_anchoring_and_no_double_debias(monkeypatch):
    """Pre-Stage-2 clonal anchoring de-biases self-ref once and never double-divides."""
    from barcodecnv.calling import clonal_hmm
    from barcodecnv.grouping.compose import (
        _debiased_self_ref_calls,
        apply_clonal_self_ref_anchors,
        extract_clonal_anchors,
    )
    from barcodecnv.prep.evidence import with_self_reference

    calls_gain = _synthetic_subclonal_dual_calls()
    prep_self = with_self_reference(calls_gain.prepared)
    calls_self = bcnv.fit_shared_boundaries(
        prep_self,
        regions=(("chr1", 0, 16_020_000), ("chr2", 0, 16_020_000)),
        model=bcnv.HaplotypeCNModel1(),
        options=bcnv.SharedBoundaryOptions(centromeres=()),
    )

    def _make_prof(chrom, state, fold, obs):
        segs = pd.DataFrame(
            [
                dict(
                    chromosome=chrom,
                    start=0,
                    end=16_020_000,
                    state=state,
                    posterior_support=0.99,
                    caveat="",
                    expected_fold=fold,
                    obs_dosage=obs,
                    n_barcodes_informative=6,
                    n_barcodes_supporting=6,
                    n_barcodes_conflicting=0,
                    ancestral_supported=True,
                    bound_sensitive=False,
                    allelic_status="resolved",
                    het_gene_fraction=0.5,
                )
            ]
        )
        return bcnv.ClonalProfileResult(
            segments=segs,
            ploidy=2.0,
            ploidy_log_evidence={2.0: 0.0},
            kind="dual",
            metadata={"reference_mode": "reference_free"},
        )

    prof_chr1 = _make_prof("chr1", "2+1", 1.5, 1.50)
    prof_chr2 = _make_prof("chr2", "1+0", 0.5, 0.50)
    monkeypatch.setattr(clonal_hmm, "infer_clonal_profile", lambda *a, **kw: prof_chr1)

    # 1. Opt-out clonal_anchor=False leaves self-ref un-anchored.
    g_off = bcnv.group_clones(
        calls_self,
        options=bcnv.SubclonalMixtureOptions(restarts=1, clonal_anchor=False),
    )
    assert g_off.metadata["self_reference_clonal_debiased"] is False
    raw_ref = g_off.calls.prepared.bundle.reference_fractions.copy()
    raw_mu = float(g_off.calls.parameters.mu)

    # 2. Default clonal_anchor=True anchors chr1 before Stage 2.
    g_on = bcnv.group_clones(
        calls_self,
        options=bcnv.SubclonalMixtureOptions(restarts=1, clonal_anchor=True),
    )
    assert g_on.metadata["self_reference_clonal_debiased"] is True
    assert len(g_on.metadata["self_reference_clonal_anchors"]) == 1
    ref_on = g_on.calls.prepared.bundle.reference_fractions
    mu_on = float(g_on.calls.parameters.mu)
    b = g_on.calls.prepared.bundle
    g_chrom = np.asarray(b.grid.chrom)[b.gene_markers]
    chr1_i = int(np.flatnonzero(g_chrom == "chr1")[0])
    chr2_i = int(np.flatnonzero(g_chrom == "chr2")[0])
    scale = ref_on[chr2_i] / raw_ref[chr2_i]
    assert np.isclose(ref_on[chr1_i] / (raw_ref[chr1_i] * scale), 1.0 / 1.5)

    # 3. Re-running _debiased_self_ref_calls with the same clonal profile must NOT double-divide.
    debiased_same = _debiased_self_ref_calls(g_on, prof_chr1)
    assert debiased_same is g_on
    assert np.array_equal(
        debiased_same.calls.prepared.bundle.reference_fractions, ref_on
    )
    assert float(debiased_same.calls.parameters.mu) == mu_on

    # 4. Re-running with a different clonal profile inverts Stage-2's chr1 anchor cleanly.
    debiased_alt = _debiased_self_ref_calls(g_on, prof_chr2)
    assert debiased_alt is not None
    scratch_calls, _, _ = apply_clonal_self_ref_anchors(
        g_off.calls, extract_clonal_anchors(prof_chr2)
    )
    assert np.allclose(
        debiased_alt.calls.prepared.bundle.reference_fractions,
        scratch_calls.prepared.bundle.reference_fractions,
        rtol=1e-12,
        atol=1e-12,
    )
    assert np.isclose(
        float(debiased_alt.calls.parameters.mu),
        float(scratch_calls.parameters.mu),
        rtol=1e-12,
        atol=1e-12,
    )
    assert np.isclose(raw_mu, float(g_off.calls.parameters.mu))


def test_counts_only_3n_clonal_hmm_and_composition(tmp_path):
    import json

    from barcodecnv.calling.clonal_hmm import _segment_caveat
    from barcodecnv.calling.total_cn import TotalCNModel3States
    from barcodecnv.prep.evidence import with_self_reference

    # 1. Direct counts-only 3N clonal HMM recovers chr8p loss (CN2) and chr8q gain (CN4)
    prep_3n = _synthetic_clonal_hmm_bundle(dual=False, ploidy=3)
    res_3n = bcnv.infer_clonal_profile(
        prep_3n, options=bcnv.ClonalHMMOptions(baseline_ploidy=3.0)
    )
    assert res_3n.kind == "counts"
    assert res_3n.ploidy == 3.0
    assert list(res_3n.ploidy_log_evidence.keys()) == [3.0]
    assert res_3n.metadata["ploidy_source"] == "user_specified"
    assert "unverified without allele" in res_3n.metadata["note"]

    segs = res_3n.segments
    assert set(segs["copy_number"].unique()) <= {2.0, 3.0, 4.0}
    assert segs["caveat"].str.contains("counts-only 3N").all()
    chr8 = segs[segs["chromosome"] == "chr8"]
    assert (chr8["state"] == "loss").any()
    assert (chr8["state"] == "gain").any()
    assert np.allclose(
        chr8.loc[chr8["state"] == "loss", "expected_fold"].to_numpy(), 2.0 / 3.0
    )
    assert np.allclose(
        chr8.loc[chr8["state"] == "gain", "expected_fold"].to_numpy(), 4.0 / 3.0
    )
    assert np.allclose(
        segs.loc[segs["state"] == "neutral", "copy_number"].to_numpy(), 3.0
    )

    fig_cp = res_3n.plot()
    assert "assumed baseline 3N" in fig_cp.axes[0].get_title(loc="left")
    plt.close(fig_cp)

    # chr22 caveat fires in reference-free counts-only mode and chains cleanly with 3N caveat
    cav22 = _segment_caveat(
        "chr22", 1, 40_000_000, counts_only_ref_free=True, counts_only_3n=True
    )
    assert "chr22" in cav22 and "counts-only 3N" in cav22
    assert _segment_caveat("chr22", 1, 40_000_000) == ""

    # 2. End-to-end counts-only 3N infer() + save() writes clonal_segments.tsv,
    #    composed 2/3/4 clone_states.tsv, and all expected plots.
    prep_self = with_self_reference(prep_3n)
    out_dir = tmp_path / "counts_3n_run"
    result = bcnv.infer(
        prep_self,
        model=TotalCNModel3States(baseline_ploidy=3),
        options=bcnv.InferenceOptions(
            reference_mode="self",
            boundary_penalty=30.0,
            save_snapshot=False,
        ),
        out=out_dir,
    )

    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["clonal_segments"]["status"] == "written"
    assert summary["clonal_segments"]["ploidy"] == 3.0
    assert summary["clonal_segments"]["ploidy_source"] == "user_specified"

    assert (out_dir / "clonal_segments.tsv").is_file()
    assert (out_dir / "clone_states.tsv").is_file()
    assert (out_dir / "plots" / "clonal_segments.png").is_file()
    assert (out_dir / "plots" / "clone_states.png").is_file()
    assert (out_dir / "plots" / "calls_genome_pooled.png").is_file()
    assert (out_dir / "plots" / "signals.png").is_file()

    cs_df = pd.read_csv(out_dir / "clone_states.tsv", sep="\t", dtype={"state": str})
    called_states = set(cs_df["state"].dropna().unique())
    assert called_states == {"2", "3", "4"}
    covered = cs_df[cs_df["clonal_background"].notna()]
    assert not covered.empty
    assert covered["clonal_caveat"].fillna("").str.contains("counts-only 3N").all()
    assert result.composed_clone_states is not None
    fig_comp = result.composed_clone_states.plot()
    assert "assumed 3N" in fig_comp.axes[0].get_title(loc="left")
    plt.close(fig_comp)


def test_compose_split_subintervals_without_segment_log_likelihoods():
    """Regression: _score_clone_subintervals works when segment_log_likelihoods is None."""
    from dataclasses import replace

    calls = _synthetic_subclonal_dual_calls()
    grouping = bcnv.group_clones(
        calls,
        options=api.SubclonalMixtureOptions(
            rna_drift_sd=0.055,
            reference_bias_sd=0.20,
            restarts=1,
        ),
    )
    grouping_no_sll = replace(grouping, segment_log_likelihoods=None)
    # Build a clonal profile with an interior breakpoint splitting chr1 in half
    # so split_subintervals is non-empty and exercises the else-branch fallback.
    segs = pd.DataFrame(
        [
            dict(
                chromosome="chr1",
                start=0,
                end=8_000_000,
                mb=8.0,
                n_active_genes=16,
                state="1+1",
                copy_number=2.0,
                expected_fold=1.0,
                obs_dosage=1.0,
                het_gene_fraction=0.7,
                n_allele_genes=16,
                posterior_support=0.99,
                is_baseline=True,
                caveat="",
                ancestral_supported=True,
            ),
            dict(
                chromosome="chr1",
                start=8_000_000,
                end=20_000_000,
                mb=12.0,
                n_active_genes=16,
                state="2+1",
                copy_number=3.0,
                expected_fold=1.5,
                obs_dosage=1.5,
                het_gene_fraction=0.7,
                n_allele_genes=16,
                posterior_support=0.99,
                is_baseline=False,
                caveat="",
                ancestral_supported=True,
            ),
        ]
    )
    cp = bcnv.ClonalProfileResult(
        segments=segs,
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        kind="dual",
        metadata={"reference_mode": "reference_free"},
    )
    comp = bcnv.compose_clone_states(
        grouping_no_sll,
        clonal_profile=cp,
        anchor_subclonal_to_clonal=False,
    )
    tbl = comp.table()
    chr1_rows = tbl[tbl["chromosome"] == "chr1"]
    assert chr1_rows["region_id"].str.contains(r"\.").any()
    assert chr1_rows["state"].notna().all()


def test_clonal_hmm_phase_marginalised_decoding_no_low_support_2_1():
    """Regression: symmetric states (2+2) must not lose to 2+1 in joint Viterbi."""
    from barcodecnv.calling.clonal_hmm import _forward_backward_viterbi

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


def test_compose_no_telomeric_sliver_and_preserves_stage2_offset_grid():
    """Regression: assessed regions do not split on outer clonal-HMM overhangs,
    and _debiased_self_ref_calls preserves Stage-2 Q-node offset quadrature.
    """
    from barcodecnv.grouping.compose import (
        _coalesce_assessed_pieces,
        _debiased_self_ref_calls,
        _intersect_clonal_segments,
    )
    from barcodecnv.prep.evidence import with_self_reference

    # 1. Telomeric overhang without any clonal state transition stays unsplit
    sub = pd.DataFrame(
        [
            dict(
                chromosome="chr2",
                start=217_729,
                end=242_078_722,
                state="neutral",
                posterior_support=0.98,
                caveat="",
                het_gene_fraction=float("nan"),
                ancestral_supported=False,
                allelic_status="unavailable",
            )
        ]
    )
    raw_pieces = _intersect_clonal_segments(
        197_518_214, 242_132_315, sub, "counts", ploidy=2.0
    )
    assert len(raw_pieces) == 2  # unassessed path retains exact 53.6 kb gap
    coalesced = _coalesce_assessed_pieces(raw_pieces)
    assert len(coalesced) == 1
    assert (coalesced[0].start, coalesced[0].end, coalesced[0].state) == (
        197_518_214,
        242_132_315,
        "2",
    )

    # 2. _debiased_self_ref_calls rebuilds Stage-2 Q-node offset grids instead of
    #    setting segment_log_likelihoods=None
    calls = _synthetic_subclonal_dual_calls()
    prep_self = with_self_reference(calls.prepared)
    calls_self = api.fit_shared_boundaries(
        prep_self,
        model=HaplotypeCNModel1(),
        parameters=Parameters(alpha=0.05, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    grouping = bcnv.group_clones(
        calls_self,
        options=api.SubclonalMixtureOptions(
            rna_drift_sd=0.055,
            reference_bias_sd=0.20,
            restarts=1,
            clonal_anchor=False,
        ),
    )
    assert grouping.segment_log_likelihoods is not None
    assert grouping.segment_offset_log_likelihoods is not None
    q_orig = grouping.segment_offset_log_likelihoods.shape[0]
    assert q_orig > 1

    prof = bcnv.ClonalProfileResult(
        segments=pd.DataFrame(
            [
                dict(
                    chromosome="chr2",
                    start=0,
                    end=20_000_000,
                    mb=20.0,
                    n_active_genes=32,
                    state="2+1",
                    copy_number=3.0,
                    expected_fold=1.5,
                    obs_dosage=1.5,
                    het_gene_fraction=0.7,
                    n_allele_genes=32,
                    posterior_support=0.99,
                    is_baseline=False,
                    caveat="",
                    ancestral_supported=True,
                )
            ]
        ),
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        kind="dual",
        metadata={"reference_mode": "reference_free"},
    )
    debiased = _debiased_self_ref_calls(grouping, prof)
    assert debiased is not None
    assert debiased.segment_log_likelihoods is not None
    assert debiased.segment_offset_log_likelihoods is not None
    assert debiased.segment_offset_log_likelihoods.shape[0] == q_orig
    assert debiased.segment_offset_log_weights is not None
    assert len(debiased.segment_offset_log_weights) == q_orig


def test_compose_gates_ref_free_expression_only_krab_znf_and_chr22_caveats():
    """Regression: reference-free expression-only KRAB-ZNF/chr22 calls are not
    auto-promoted into clone_states.tsv or self-reference anchors.
    """
    from barcodecnv.grouping.compose import extract_clonal_anchors
    from barcodecnv.prep.evidence import with_self_reference

    krab_cav = (
        "overlaps chr19q KRAB-ZNF cluster (expression baseline can shift without CNA)"
    )
    chr22_cav = "chr22 is gene/housekeeping-rich (reference-free expression detection can inflate apparent dosage without CNA)"

    def _prof(kind, state, fold, cav, ref_mode="reference_free"):
        return bcnv.ClonalProfileResult(
            segments=pd.DataFrame(
                [
                    dict(
                        chromosome="chr19",
                        start=0,
                        end=58_000_000,
                        mb=58.0,
                        n_active_genes=100,
                        state=state,
                        copy_number=3.0 if fold > 1 else 2.0,
                        expected_fold=fold,
                        obs_dosage=fold,
                        het_gene_fraction=0.7 if kind == "dual" else float("nan"),
                        n_allele_genes=50 if kind == "dual" else 0,
                        posterior_support=0.96,
                        is_baseline=(abs(fold - 1.0) < 1e-6),
                        caveat=cav,
                        ancestral_supported=True,
                    )
                ]
            ),
            ploidy=2.0,
            ploidy_log_evidence={2.0: 0.0},
            kind=kind,
            metadata={"reference_mode": ref_mode},
        )

    # Blocked from self-ref anchoring: ref-free counts gain & ref-free dual balanced 2+2
    assert extract_clonal_anchors(_prof("counts", "gain", 1.5, krab_cav)) == []
    assert extract_clonal_anchors(_prof("counts", "gain", 1.5, chr22_cav)) == []
    assert extract_clonal_anchors(_prof("dual", "2+2", 2.0, krab_cav)) == []
    # Allowed: dual allele-imbalanced 2+1 on chr19, or shrunk external reference
    assert len(extract_clonal_anchors(_prof("dual", "2+1", 1.5, krab_cav))) == 1
    assert (
        len(
            extract_clonal_anchors(
                _prof("counts", "gain", 1.5, krab_cav, ref_mode="shrunk_reference")
            )
        )
        == 1
    )

    # Also verify compose_clone_states withholds ref-free dual 2+2 on KRAB-ZNF from
    # clonal_hmm promotion while retaining clonal_background & clonal_caveat
    calls = _synthetic_subclonal_dual_calls()
    prep_self = with_self_reference(calls.prepared)
    calls_self = api.fit_shared_boundaries(
        prep_self,
        model=HaplotypeCNModel1(),
        parameters=Parameters(alpha=0.05, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    grouping = bcnv.group_clones(
        calls_self,
        options=api.SubclonalMixtureOptions(
            rna_drift_sd=0.055,
            reference_bias_sd=0.20,
            restarts=1,
            clonal_anchor=False,
        ),
    )
    prof_chr2_krab = bcnv.ClonalProfileResult(
        segments=pd.DataFrame(
            [
                dict(
                    chromosome="chr2",
                    start=0,
                    end=20_000_000,
                    mb=20.0,
                    n_active_genes=32,
                    state="2+2",
                    copy_number=4.0,
                    expected_fold=2.0,
                    obs_dosage=1.4,
                    het_gene_fraction=0.7,
                    n_allele_genes=32,
                    posterior_support=0.99,
                    is_baseline=False,
                    caveat=krab_cav,
                    ancestral_supported=True,
                ),
                dict(
                    chromosome="chr3",
                    start=0,
                    end=20_000_000,
                    mb=20.0,
                    n_active_genes=32,
                    state="2+1",
                    copy_number=3.0,
                    expected_fold=1.5,
                    obs_dosage=1.5,
                    het_gene_fraction=0.7,
                    n_allele_genes=32,
                    posterior_support=0.99,
                    is_baseline=False,
                    caveat=krab_cav,
                    ancestral_supported=True,
                ),
            ]
        ),
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        kind="dual",
        metadata={"reference_mode": "reference_free"},
    )
    comp = bcnv.compose_clone_states(
        grouping, clonal_profile=prof_chr2_krab, anchor_subclonal_to_clonal=False
    )
    tbl = comp.table()
    c2 = tbl[tbl["chromosome"] == "chr2"]
    assert (c2["call_source"] == "unassessed").all()
    assert c2["state"].isna().all()
    assert (c2["clonal_background"] == "2+2").all()
    assert c2["clonal_caveat"].str.contains("KRAB-ZNF").all()
    # Allele-imbalanced 2+1 on chr3 is still promoted
    c3 = tbl[tbl["chromosome"] == "chr3"]
    assert (c3["call_source"] == "clonal_hmm").all()
    assert (c3["state"] == "2+1").all()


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


def test_preprocess_partial_cm_fallback_and_clear_error(tmp_path):
    """Regression: partial/blank cM values fall back to resources.genetic_map or fail clearly."""
    from barcodecnv.io.loading import load_cells

    genes = pd.DataFrame(
        {"gene": ["G1"], "chromosome": ["chr12"], "start": [100_000], "end": [120_000]}
    )
    cells_df = pd.DataFrame({"cell": ["C1", "C2"], "barcode": ["B1", "B1"]})
    expr_in = api.ExpressionInput(
        csc_matrix(np.array([[10, 12]], dtype=np.int64)),
        ("G1",),
        ("C1", "C2"),
        np.array([10.0, 12.0], dtype=np.float64),
        barcode_labels=("B1", "B1"),
    )
    alleles_partial = pd.DataFrame(
        {
            "cell": ["C1", "C2"],
            "CHROM": ["chr12", "chr12"],
            "POS": [105_000, 133_204_265],
            "h1": [5, 4],
            "h2": [5, 6],
            "cM": [0.12, np.nan],
        }
    )
    genes_path = tmp_path / "genes.tsv"
    cells_path = tmp_path / "cells.tsv"
    alleles_path = tmp_path / "alleles.tsv"
    genes.to_csv(genes_path, sep="\t", index=False)
    cells_df.to_csv(cells_path, sep="\t", index=False)
    alleles_partial.to_csv(alleles_path, sep="\t", index=False)

    # Without genetic_map: clear ValueError mentioning missing/non-numeric and --genetic-map
    with pytest.raises(ValueError, match="missing/non-numeric.*--genetic-map"):
        load_cells(expr_in, cells_path, genes_path, alleles=alleles_path)

    ref_path = tmp_path / "ref.tsv"
    pd.DataFrame({"gene": ["G1"], "fraction": [1.0]}).to_csv(
        ref_path, sep="\t", index=False
    )
    with pytest.raises(ValueError, match="missing/non-numeric.*--genetic-map"):
        bcnv.preprocess(
            expr_in,
            alleles=alleles_path,
            genes=genes_path,
            reference=ref_path,
            resources=bcnv.Resources.from_paths(genes=genes_path),
        )

    # Via preprocess() with a Resources genetic_map: falls back cleanly instead of crashing
    gmap_dir = tmp_path / "maps"
    gmap_dir.mkdir()
    (gmap_dir / "plink.chr12.GRCh38.map").write_text(
        "12 p0 0.0 1\n12 p1 170.0 140000000\n"
    )
    res_set = bcnv.Resources.from_paths(genes=genes_path, genetic_map=gmap_dir)
    prep = bcnv.preprocess(
        expr_in,
        alleles=alleles_path,
        genes=genes_path,
        reference=ref_path,
        resources=res_set,
    )
    assert prep.kind == "dual"
    assert len(prep.bundle.loci) == 2
    assert np.isfinite(prep.bundle.loci.genetic_cm).all()


def test_clonal_hmm_phase_uninformative_allele_invariance():
    """Astra Blocker #2: phase-uninformative allele flag must not erase a clonal call."""
    from barcodecnv.calling.clonal_hmm import _forward_backward_viterbi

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


def test_compose_restricts_clonal_support_to_hmm_covered_coordinates():
    """Astra Blocker #3: long uncovered tails and internal gaps never inherit clonal support."""
    from barcodecnv.grouping.compose import (
        _coalesce_assessed_pieces,
        _intersect_clonal_segments,
    )

    # 1. Long outer uncovered tails around a 10–11 Mb HMM segment in a 0–20 Mb region
    sub_single = pd.DataFrame(
        [
            dict(
                chromosome="chr1",
                start=10_000_000,
                end=11_000_000,
                state="1+0",
                posterior_support=0.99,
                caveat="",
                het_gene_fraction=0.01,
                ancestral_supported=True,
                allelic_status="resolved",
            )
        ]
    )
    raw_long = _intersect_clonal_segments(0, 20_000_000, sub_single, "dual")
    coal_long = _coalesce_assessed_pieces(raw_long)
    assert [(p.start, p.end, p.state, p.ancestral_supported) for p in coal_long] == [
        (0, 10_000_000, None, False),
        (10_000_000, 11_000_000, "1+0", True),
        (11_000_000, 20_000_000, None, False),
    ]
    assert np.isnan(coal_long[0].support)
    assert np.isnan(coal_long[2].support)

    # 2. Internal uncovered gap between two flanking clonal segments is never bridged
    sub_flank = pd.DataFrame(
        [
            dict(
                chromosome="chr1",
                start=0,
                end=5_000_000,
                state="1+0",
                posterior_support=0.99,
                caveat="",
                het_gene_fraction=0.01,
                ancestral_supported=True,
                allelic_status="resolved",
            ),
            dict(
                chromosome="chr1",
                start=15_000_000,
                end=20_000_000,
                state="1+1",
                posterior_support=0.98,
                caveat="",
                het_gene_fraction=0.70,
                ancestral_supported=True,
                allelic_status="resolved",
            ),
        ]
    )
    raw_gap = _intersect_clonal_segments(0, 20_000_000, sub_flank, "dual")
    coal_gap = _coalesce_assessed_pieces(raw_gap)
    assert [(p.start, p.end, p.state, p.ancestral_supported) for p in coal_gap] == [
        (0, 5_000_000, "1+0", True),
        (5_000_000, 15_000_000, None, False),
        (15_000_000, 20_000_000, "1+1", True),
    ]


def test_preprocess_partial_cm_ignores_excluded_cells(tmp_path):
    """Astra finding: blank cM rows on excluded cells must not crash or override map."""
    genes = pd.DataFrame(
        {"gene": ["G1"], "chromosome": ["chr12"], "start": [100_000], "end": [120_000]}
    )
    expr_in = api.ExpressionInput(
        csc_matrix(np.array([[10, 12]], dtype=np.int64)),
        ("G1",),
        ("C1", "C2"),
        np.array([10.0, 12.0], dtype=np.float64),
        barcode_labels=("B1", "B1"),
    )
    # Participating cells C1, C2 have complete cM (0.12, 1.45); excluded C_OUT has blank cM
    alleles_df = pd.DataFrame(
        {
            "cell": ["C1", "C2", "C_OUT"],
            "CHROM": ["chr12", "chr12", "chr12"],
            "POS": [105_000, 115_000, 133_204_265],
            "h1": [5, 4, 3],
            "h2": [5, 6, 3],
            "cM": [0.12, 1.45, np.nan],
        }
    )
    genes_path = tmp_path / "genes.tsv"
    alleles_path = tmp_path / "alleles.tsv"
    ref_path = tmp_path / "ref.tsv"
    genes.to_csv(genes_path, sep="\t", index=False)
    alleles_df.to_csv(alleles_path, sep="\t", index=False)
    pd.DataFrame({"gene": ["G1"], "fraction": [1.0]}).to_csv(
        ref_path, sep="\t", index=False
    )

    # Without fallback map: succeeds using participating cells' cM values
    prep_no_map = bcnv.preprocess(
        expr_in,
        alleles=alleles_path,
        genes=genes_path,
        reference=ref_path,
        resources=bcnv.Resources.from_paths(genes=genes_path),
    )
    np.testing.assert_allclose(prep_no_map.bundle.loci.genetic_cm, [0.12, 1.45])

    # With a very different fallback map configured: participating cells' cM values are kept!
    gmap_dir = tmp_path / "maps"
    gmap_dir.mkdir()
    (gmap_dir / "plink.chr12.GRCh38.map").write_text(
        "12 p0 50.0 1\n12 p1 170.0 140000000\n"
    )
    prep_with_map = bcnv.preprocess(
        expr_in,
        alleles=alleles_path,
        genes=genes_path,
        reference=ref_path,
        resources=bcnv.Resources.from_paths(genes=genes_path, genetic_map=gmap_dir),
    )
    np.testing.assert_allclose(prep_with_map.bundle.loci.genetic_cm, [0.12, 1.45])


def test_clonal_hmm_decoder_exact_phase_reset_and_reversal():
    """Astra re-review Finding #1: exact phase-marginalised MAP with phase reset at switches."""
    import itertools

    from scipy.special import logsumexp

    from barcodecnv.calling.clonal_hmm import (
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


def test_compose_stage2_cut_inside_short_internal_gap_stays_unassessed():
    """Astra re-review Finding #2: splitting a Stage-2 interval inside a short internal HMM gap never manufactures clonal support."""
    from barcodecnv.grouping.compose import (
        _coalesce_assessed_pieces,
        _intersect_clonal_segments,
    )

    # HMM covers 1+0 on [0, 10.0 Mb) (support 0.99) and 1+1 on [10.4, 20.0 Mb) (support 0.98)
    segs = pd.DataFrame(
        [
            dict(
                chromosome="chr1",
                start=0,
                end=10_000_000,
                state="1+0",
                posterior_support=0.99,
                caveat="",
                het_gene_fraction=0.01,
                ancestral_supported=True,
                allelic_status="resolved",
            ),
            dict(
                chromosome="chr1",
                start=10_400_000,
                end=20_000_000,
                state="1+1",
                posterior_support=0.98,
                caveat="",
                het_gene_fraction=0.70,
                ancestral_supported=True,
                allelic_status="resolved",
            ),
        ]
    )
    cmin, cmax = int(segs["start"].min()), int(segs["end"].max())

    # Single Stage-2 region [0, 20 Mb): 400 kb internal gap stays unassessed
    p_single = _coalesce_assessed_pieces(
        _intersect_clonal_segments(0, 20_000_000, segs, "dual"),
        chrom_hmm_min=cmin,
        chrom_hmm_max=cmax,
    )
    assert [(p.start, p.end, p.state) for p in p_single] == [
        (0, 10_000_000, "1+0"),
        (10_000_000, 10_400_000, None),
        (10_400_000, 20_000_000, "1+1"),
    ]

    # Split at 10.2 Mb inside the 400 kb gap: neither half may absorb into the internal gap
    p_left = _coalesce_assessed_pieces(
        _intersect_clonal_segments(0, 10_200_000, segs, "dual"),
        chrom_hmm_min=cmin,
        chrom_hmm_max=cmax,
    )
    p_right = _coalesce_assessed_pieces(
        _intersect_clonal_segments(10_200_000, 20_000_000, segs, "dual"),
        chrom_hmm_min=cmin,
        chrom_hmm_max=cmax,
    )
    assert [(p.start, p.end, p.state) for p in p_left] == [
        (0, 10_000_000, "1+0"),
        (10_000_000, 10_200_000, None),
    ]
    assert np.isnan(p_left[1].support)
    assert [(p.start, p.end, p.state) for p in p_right] == [
        (10_200_000, 10_400_000, None),
        (10_400_000, 20_000_000, "1+1"),
    ]
    assert np.isnan(p_right[0].support)

    # Genuinely terminal outer telomeric overhangs (<= 500 kb & <= 5%) still coalesce
    segs_term = segs.copy()
    segs_term.loc[0, "start"] = 200_000
    segs_term.loc[1, "end"] = 19_800_000
    cmin_t, cmax_t = int(segs_term["start"].min()), int(segs_term["end"].max())
    p_left_t = _coalesce_assessed_pieces(
        _intersect_clonal_segments(0, 10_200_000, segs_term, "dual"),
        chrom_hmm_min=cmin_t,
        chrom_hmm_max=cmax_t,
    )
    p_right_t = _coalesce_assessed_pieces(
        _intersect_clonal_segments(10_200_000, 20_000_000, segs_term, "dual"),
        chrom_hmm_min=cmin_t,
        chrom_hmm_max=cmax_t,
    )
    assert [(p.start, p.end, p.state) for p in p_left_t] == [
        (0, 10_000_000, "1+0"),
        (10_000_000, 10_200_000, None),
    ]
    assert [(p.start, p.end, p.state) for p in p_right_t] == [
        (10_200_000, 10_400_000, None),
        (10_400_000, 20_000_000, "1+1"),
    ]

    # End-to-end compose_clone_states check with an assessed Stage-2 region split
    # inside a 400 kb internal HMM gap: neither half may manufacture clonal support.
    calls = _synthetic_subclonal_dual_calls()
    c1_rows = calls.segments[calls.segments["chromosome"] == "chr1"]
    assert not c1_rows.empty
    c1_start = int(c1_rows["start"].min())
    c1_end = int(c1_rows["end"].max())
    # Split chr1 cleanly via a synthetic centromere at the midpoint of its markers
    c1_idx = np.asarray(c1_rows.iloc[0]["marker_indices"], dtype=int)
    mid = int(calls.grid.start[c1_idx[len(c1_idx) // 2]])

    split_calls = api.fit_shared_boundaries(
        calls.prepared,
        model=HaplotypeCNModel1(),
        parameters=Parameters(alpha=0.05, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(
            centromeres=(("chr1", mid - 1, mid + 1),),
            centromere_policy="split",
            boundary_penalty=30.0,
        ),
    )
    c1_split = split_calls.segments[split_calls.segments["chromosome"] == "chr1"]
    assert len(c1_split) == 2
    left_end = int(c1_split.iloc[0]["end"])
    right_start = int(c1_split.iloc[1]["start"])
    gap_lo = left_end - 150_000
    gap_hi = right_start + 150_000
    grouping = bcnv.group_clones(
        split_calls,
        options=api.SubclonalMixtureOptions(
            rna_drift_sd=0.055,
            reference_bias_sd=0.20,
            restarts=1,
            clonal_anchor=False,
        ),
    )
    prof = bcnv.ClonalProfileResult(
        segments=pd.DataFrame(
            [
                dict(
                    chromosome="chr1",
                    start=c1_start,
                    end=gap_lo,
                    mb=(gap_lo - c1_start) / 1e6,
                    n_active_genes=20,
                    state="1+0",
                    copy_number=1.0,
                    expected_fold=0.5,
                    obs_dosage=0.5,
                    het_gene_fraction=0.01,
                    n_allele_genes=20,
                    posterior_support=0.99,
                    is_baseline=False,
                    caveat="",
                    ancestral_supported=True,
                    allelic_status="resolved",
                ),
                dict(
                    chromosome="chr1",
                    start=gap_hi,
                    end=c1_end,
                    mb=(c1_end - gap_hi) / 1e6,
                    n_active_genes=20,
                    state="1+1",
                    copy_number=2.0,
                    expected_fold=1.0,
                    obs_dosage=1.0,
                    het_gene_fraction=0.70,
                    n_allele_genes=20,
                    posterior_support=0.98,
                    is_baseline=True,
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
    composed = bcnv.compose_clone_states(grouping, clonal_profile=prof)
    ctbl = composed.table()
    gap_rows = ctbl[
        (ctbl["chromosome"] == "chr1")
        & (ctbl["start"] >= gap_lo)
        & (ctbl["end"] <= gap_hi)
    ]
    assert not gap_rows.empty
    assert gap_rows["clonal_background"].isna().all()
    assert gap_rows["clonal_support"].isna().all()
    assert (
        gap_rows["call_source"].isin(["unassessed", "subclonal"])
        & ~gap_rows["call_source"].isin(["clonal_hmm", "composed"])
    ).all()


def test_infer_to_compose_preserves_grouping_options_and_explicit_gene_islands(
    tmp_path, monkeypatch
):
    """Astra 9ba27ce Finding #1: infer() -> compose_clone_states() retains fitted grouping options and explicit genes= islands."""
    from barcodecnv.grouping import segment_evidence as se

    calls = _synthetic_subclonal_dual_calls()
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
        rna_drift_sd=0.8,
        reference_bias_sd=0.0,
        restarts=1,
        clonal_anchor=False,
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
    # Verify outer options overwrote metadata['options'] while method_options & gene_islands survive
    assert "grouping_options" in grouping.metadata["options"]
    assert grouping.metadata["method_options"]["rna_drift_sd"] == pytest.approx(0.8)
    assert grouping.metadata["method_options"]["reference_bias_sd"] == pytest.approx(
        0.0
    )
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
            (float(opts_arg.rna_drift_sd), float(opts_arg.reference_bias_sd), n_c1)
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


def test_collapse_unsupported_edges_noop_preserves_likelihoods_and_state_probabilities():
    """Astra 979f597 Finding #1: no-op edge contraction retains offset grid, islands, and exact state posteriors."""
    from barcodecnv.grouping.tree_contraction import collapse_unsupported_edges

    calls = _synthetic_subclonal_dual_calls()
    grouping = bcnv.group_clones(
        calls,
        options=api.SubclonalMixtureOptions(
            rna_drift_sd=0.055,
            reference_bias_sd=0.20,
            restarts=1,
            clonal_anchor=False,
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
    tmp_path,
):
    """Astra 979f597 Finding #2: call_clone_states() and exported subclonal_states.tsv honour stored gene_islands."""
    calls = _synthetic_subclonal_dual_calls()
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
    inf_opts = bcnv.InferenceOptions(
        boundary_options=api.SharedBoundaryOptions(
            centromeres=(), boundary_penalty=30.0
        ),
        grouping_options=api.SubclonalMixtureOptions(
            rna_drift_sd=0.055,
            reference_bias_sd=0.20,
            restarts=1,
            clonal_anchor=False,
        ),
    )
    out_dir = tmp_path / "infer_allele_export"
    grouping = bcnv.infer(prep, genes=one_island_genes, options=inf_opts, out=out_dir)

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
    assert list(exported["allele_support"]) == list(live_sub["allele_support"])
    np.testing.assert_allclose(
        exported["allele_log_bf"].to_numpy(dtype=float),
        live_sub["allele_log_bf"].to_numpy(dtype=float),
        atol=1e-9,
        equal_nan=True,
    )
    # With a single chr1 island, LOIO drops the only island -> chr1 gain is rna_only
    c1_exp = exported[(exported["chromosome"] == "chr1") & (exported["state"] != "1+1")]
    assert not c1_exp.empty
    assert (c1_exp["allele_support"] == "rna_only").all()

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
    assert (c1_ov["allele_support"] == "allele_supported").all()


def test_explicit_missing_genes_file_raises_and_contraction_rejects_conflicting_genes(
    tmp_path,
):
    """Astra 9d15cb7 Findings #1 & #2: missing genes= path raises FileNotFoundError; conflicting override on contraction raises ValueError."""
    from barcodecnv.grouping.tree_contraction import collapse_unsupported_edges

    calls = _synthetic_subclonal_dual_calls()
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
        rna_drift_sd=0.055,
        reference_bias_sd=0.20,
        restarts=1,
        clonal_anchor=False,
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
    tmp_path,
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

    # 2. End-to-end infer() parity across GTF, TSV, and DataFrame on 6-barcode dual fixture
    #    (32 genes per chromosome with starts crossing 1e6 and 1e7, shuffled, with chrom alias)
    calls = _synthetic_subclonal_dual_calls()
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

    inf_opts = bcnv.InferenceOptions(
        boundary_options=api.SharedBoundaryOptions(
            centromeres=(), boundary_penalty=30.0
        ),
        grouping_options=api.SubclonalMixtureOptions(
            rna_drift_sd=0.055,
            reference_bias_sd=0.20,
            restarts=1,
            clonal_anchor=False,
        ),
    )
    res_gtf = bcnv.infer(
        prep, genes=full_gtf, options=inf_opts, out=tmp_path / "out_gtf"
    )
    res_tsv = bcnv.infer(
        prep, genes=full_tsv, options=inf_opts, out=tmp_path / "out_tsv"
    )
    res_df = bcnv.infer(prep, genes=full_df, options=inf_opts, out=tmp_path / "out_df")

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
        assert list(other["allele_support"]) == list(sub_gtf["allele_support"])
        np.testing.assert_allclose(
            other["allele_log_bf"].to_numpy(dtype=float),
            sub_gtf["allele_log_bf"].to_numpy(dtype=float),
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
    one_from_df = bcnv.infer(
        prep, genes=one_df_alias, options=inf_opts, out=tmp_path / "out_one_df"
    )
    one_from_tsv = bcnv.infer(
        prep, genes=one_tsv, options=inf_opts, out=tmp_path / "out_one_tsv"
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
    assert list(s_one_df["allele_support"]) == list(s_one_tsv["allele_support"])
    np.testing.assert_allclose(
        s_one_df["allele_log_bf"].to_numpy(dtype=float),
        s_one_tsv["allele_log_bf"].to_numpy(dtype=float),
        atol=1e-9,
        equal_nan=True,
    )
    c1_one = s_one_df[(s_one_df["chromosome"] == "chr1") & (s_one_df["state"] != "1+1")]
    assert not c1_one.empty and (c1_one["allele_support"] == "rna_only").all()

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
    tmp_path, monkeypatch
):
    """Unified GroupingModelSpec keeps options, ploidy, nuclear offsets, and islands aligned across all downstream stages."""
    from barcodecnv.grouping import segment_evidence as se
    from barcodecnv.grouping.subclonal_mixture import GroupingModelSpec
    from barcodecnv.grouping.tree_contraction import collapse_unsupported_edges

    calls = _synthetic_subclonal_dual_calls()
    prep = calls.prepared
    one_island = pd.DataFrame(
        [
            {"gene_id": f"ISLAND_{ch}", "chrom": ch, "start": 1, "end": 50_000_000}
            for ch in ("chr1", "chr2", "chr3", "chr4", "chr5", "chr6")
        ]
    )
    inf_opts = bcnv.InferenceOptions(
        boundary_options=api.SharedBoundaryOptions(
            centromeres=(), boundary_penalty=30.0
        ),
        grouping_options=api.SubclonalMixtureOptions(
            rna_drift_sd=0.42,
            reference_bias_sd=0.0,
            ase_nodes=7,
            restarts=1,
            clonal_anchor=False,
        ),
    )
    out_dir = tmp_path / "spec_out"
    grouping = bcnv.infer(prep, genes=one_island, options=inf_opts, out=out_dir)
    reloaded = bcnv.load_result(out_dir, prepared=prep)

    spec_live = grouping.model_spec()
    spec_reload = reloaded.model_spec()
    assert isinstance(spec_live, GroupingModelSpec)
    assert spec_live.options == spec_reload.options
    assert spec_live.options.rna_drift_sd == pytest.approx(0.42)
    assert spec_live.options.reference_bias_sd == pytest.approx(0.0)
    assert spec_live.options.ase_nodes == 7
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
    assert contracted.model_spec().options == spec_live.options
    assert (
        contracted.model_spec().gene_islands is not None
        and len(contracted.model_spec().gene_islands["chr1"][0]) == 1
    )


def test_resources_genome_check_and_model_spec_invariants(tmp_path):
    """Astra 83ad7ca release finding + model_spec follow-ups:
    1. Mismatched Resources.genome raises before scoring (with or without out=); GRCh38 matches hg38.
    2. Multi-ploidy scan rebuild reproduces fitted likelihoods exactly (both zero & nonzero widths).
    3. model_spec() derives locus_units from resolved islands and handles detached no-segments snapshots.
    4. build_grouping_evidence() aligns all state-indexed arrays and rejects unknown target_labels.
    """
    from dataclasses import replace

    from scipy.special import logsumexp

    from barcodecnv.grouping.subclonal_mixture import build_grouping_evidence
    from barcodecnv.grouping.tree_contraction import collapse_unsupported_edges
    from barcodecnv.prep.evidence import with_self_reference

    calls = _synthetic_subclonal_dual_calls()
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
            rna_drift_sd=0.055,
            reference_bias_sd=0.20,
            restarts=1,
            clonal_anchor=False,
        ),
    )

    # 1. Mismatched Resources.genome fails fast in-memory AND on export; GRCh38 matches hg38
    with pytest.raises(ValueError, match="disagree"):
        bcnv.infer(prep, genes=res_hg19, options=inf_opts)
    with pytest.raises(ValueError, match="disagree"):
        bcnv.infer(prep, genes=res_hg19, options=inf_opts, out=tmp_path / "bad_out")

    grp_ok = bcnv.infer(prep, genes=res_grch38, options=inf_opts)
    grp_exp = bcnv.infer(
        prep, genes=res_grch38, options=inf_opts, out=tmp_path / "grch38_out"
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
            rna_drift_sd=drift,
            reference_bias_sd=bias,
            baseline_ploidy_grid=(2.0, 3.0),
            restarts=1,
            clonal_anchor=False,
        )
        grp_scan = bcnv.group_clones(calls_self, options=opts_scan)
        inc = np.arange(len(calls_self.segments), dtype=int)
        _, _, ll_g, mu_w, _, _ = build_grouping_evidence(grp_scan, calls_self, inc)
        rebuilt = logsumexp(ll_g + mu_w[:, None, None, None], axis=0)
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
    rev_lbl = tuple(reversed(lbl_nat))
    _, ch_rev, ll_rev, _, sp_rev, lbl_out = build_grouping_evidence(
        grp_ok, grp_ok.calls, inc_all, target_labels=rev_lbl
    )
    assert lbl_out == rev_lbl
    assert tuple(ch_rev["state_labels"]) == rev_lbl
    np.testing.assert_allclose(ll_rev, ll_nat[:, :, :, ::-1], atol=1e-12)
    np.testing.assert_allclose(sp_rev, sp_nat[::-1], atol=1e-12)
    np.testing.assert_allclose(ch_rev["af_ll"], ch_nat["af_ll"][:, :, ::-1], atol=1e-12)

    with pytest.raises(ValueError, match="disagree"):
        build_grouping_evidence(
            grp_ok,
            grp_ok.calls,
            inc_all,
            target_labels=(*lbl_nat[:-1], "INVALID_STATE"),
        )


def test_preprocess_fit_reference_and_panel_builder_resources_handle_in_genes(
    tmp_path,
):
    """Astra edc48db release finding: Resources handles in genes= validate genome and hash underlying gene file."""
    import json

    genes_tsv = tmp_path / "genes.tsv"
    genes_tsv.write_text(
        "gene\tgene_name\tchromosome\tstart\tend\n"
        "ENSG00000001\tG1\tchr1\t1000000\t1010000\n"
        "ENSG00000002\tG2\tchr1\t2500000\t2510000\n"
    )
    cfg_hg38 = tmp_path / "resources_hg38.json"
    cfg_hg38.write_text(
        json.dumps({"genome": "hg38", "resources": {"genes": str(genes_tsv)}}, indent=2)
    )
    cfg_hg19 = tmp_path / "resources_hg19.json"
    cfg_hg19.write_text(
        json.dumps({"genome": "hg19", "resources": {"genes": str(genes_tsv)}}, indent=2)
    )
    cfg_grch38 = tmp_path / "resources_grch38.json"
    cfg_grch38.write_text(
        json.dumps(
            {"genome": "GRCh38", "resources": {"genes": str(genes_tsv)}}, indent=2
        )
    )

    res_hg38 = api.load_resources(cfg_hg38)
    res_hg19 = api.load_resources(cfg_hg19)
    res_grch38 = api.load_resources(cfg_grch38)

    expr = api.ExpressionInput(
        csc_matrix(np.array([[10, 12], [20, 18]], dtype=np.int64)),
        ("ENSG00000001", "ENSG00000002"),
        ("c1", "c2"),
        np.array([30.0, 30.0]),
        barcode_labels=("B1", "B1"),
    )
    counts_ev = api.CountsEvidence(expr, genome="hg38")

    # 1. Wrong-build Resources handle rejected in preprocess(), fit_reference(), panel_from_table()
    with pytest.raises(ValueError, match="disagree"):
        bcnv.preprocess(counts_ev, genes=res_hg19)

    panel_hg38 = bcnv.ReferencePanel(
        id="p38",
        genome="hg38",
        annotation="test",
        genes=("ENSG00000001", "ENSG00000002"),
        profiles=("A",),
        expression=np.array([[0.4], [0.6]]),
        metadata=pd.DataFrame({"id": ["A"]}),
        provenance={},
    )
    with pytest.raises(ValueError, match="disagree"):
        api.fit_reference(expr, genes=res_hg19, reference_panel=panel_hg38)

    tbl_df = pd.DataFrame({"gene": ["G1", "G2"], "pA": [10.0, 20.0]})
    with pytest.raises(ValueError, match="disagree"):
        bcnv.panel_from_table(tbl_df, genes=res_hg19, genome="hg38")

    # 2. GRCh38 alias works with hg38 counts in both resources= and genes=
    p_grch_res = bcnv.preprocess(counts_ev, resources=res_grch38)
    p_grch_genes = bcnv.preprocess(counts_ev, genes=res_grch38)
    assert p_grch_res.genome == "hg38"
    assert p_grch_genes.genome == "hg38"

    # 3. Editing underlying genes.tsv while leaving resources.json untouched invalidates reuse=
    prep1 = bcnv.preprocess(counts_ev, genes=res_hg38)
    assert int(prep1.bundle.grid.start[0]) == 1_005_000

    genes_tsv.write_text(
        "gene\tgene_name\tchromosome\tstart\tend\n"
        "ENSG00000001\tG1\tchr1\t2000000\t2010000\n"
        "ENSG00000002\tG2\tchr1\t2500000\t2510000\n"
    )
    prep_fresh = bcnv.preprocess(counts_ev, genes=res_hg38)
    assert int(prep_fresh.bundle.grid.start[0]) == 2_005_000
    with pytest.raises(ValueError, match="differ in annotation"):
        bcnv.preprocess(counts_ev, genes=res_hg38, reuse=prep1)


def test_model_spec_gene_islands_immutable_and_fractional_ploidy_grid_exact():
    """Astra edc48db model_spec follow-ups: gene_islands are read-only and fractional ploidy grids replay exactly."""
    from scipy.special import logsumexp

    from barcodecnv.grouping.subclonal_mixture import build_grouping_evidence
    from barcodecnv.prep.evidence import with_self_reference

    calls = _synthetic_subclonal_dual_calls()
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
    _, _, ll_g, mu_w, _, _ = build_grouping_evidence(grp_frac, calls_self, inc)
    rebuilt = logsumexp(ll_g + mu_w[:, None, None, None], axis=0)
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
