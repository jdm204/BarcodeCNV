"""Tests for v0.4 prototypes: Layer-1 dosage attenuation, flanking SNP units, and reference-free clonal arm screen."""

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
    _compute_robust_segment_evidence,
    _load_gene_islands,
    _locus_unit_spans,
)
from barcodecnv.grouping.subclonal_mixture import group_subclonal_mixture
from barcodecnv.io.bundle import CellBundle
from barcodecnv.io.data import Grid, Loci
from barcodecnv.io.evidence import prepared_from_bundle


def test_v04_options_validation():
    opts_default = api.SubclonalMixtureOptions()
    assert opts_default.gene_island_pad_bp == 25_000
    assert opts_default.dosage_attenuation_grid == (0.55, 0.75, 1.0)
    assert opts_default.dosage_attenuation_weights is None

    # Disabling attenuation works cleanly without touching weights
    opts_off = api.SubclonalMixtureOptions(dosage_attenuation_grid=None)
    assert opts_off.dosage_attenuation_grid is None

    # Custom grid without weights uses uniform weights cleanly
    opts_custom = api.SubclonalMixtureOptions(dosage_attenuation_grid=(0.6, 1.0))
    assert opts_custom.dosage_attenuation_grid == (0.6, 1.0)

    # Custom grid with matching weights works
    opts_weighted = api.SubclonalMixtureOptions(
        dosage_attenuation_grid=(0.6, 1.0),
        dosage_attenuation_weights=(0.4, 0.6),
    )
    assert opts_weighted.dosage_attenuation_weights == (0.4, 0.6)

    with pytest.raises(ValueError, match="gene_island_pad_bp"):
        api.SubclonalMixtureOptions(gene_island_pad_bp=-1)
    with pytest.raises(ValueError, match="dosage_attenuation_grid"):
        api.SubclonalMixtureOptions(dosage_attenuation_grid=())
    with pytest.raises(ValueError, match="dosage_attenuation_grid"):
        api.SubclonalMixtureOptions(dosage_attenuation_grid=(0.0, 1.0))
    with pytest.raises(ValueError, match="dosage_attenuation_grid"):
        api.SubclonalMixtureOptions(dosage_attenuation_grid=(2.0,))
    with pytest.raises(ValueError, match="dosage_attenuation_weights"):
        api.SubclonalMixtureOptions(
            dosage_attenuation_grid=(0.6, 1.0),
            dosage_attenuation_weights=(1.0,),
        )
    with pytest.raises(ValueError, match="dosage_attenuation_weights"):
        api.SubclonalMixtureOptions(
            dosage_attenuation_grid=None,
            dosage_attenuation_weights=(0.5, 0.5),
        )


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


def _synthetic_attenuated_dual_calls(*, attenuated_gain: bool):
    """Build a 6-barcode dual cohort with 6 chromosomes (1 segment per chrom).

    When ``attenuated_gain=True``, barcodes B00..B02 carry a higher-copy-background
    ``2+2 -> 3+2`` gain on chr1: RNA fold = 1.24x (attenuated vs diploid 1.5x)
    and allelic ratio = 62:38 across 32 genes (1 SNP/gene, 40 reads/SNP).
    """
    rng = np.random.default_rng(42)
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

    if attenuated_gain:
        # chr1: B00..B02 have 1.25x RNA (150 vs 120, attenuated relative to 1.5x)
        # and ~62:38 alleles (25:15) across 32 independent genes
        base_count[:genes_per_chrom, :3] = 150
        h1[:genes_per_chrom, :3] = 25
        h2[:genes_per_chrom, :3] = 15
    else:
        # Pure Poisson/binomial noise around diploid null
        base_count = rng.poisson(120, size=(n_genes, n_barcodes)).astype(np.int64)
        tot_a = np.full((n_genes, n_barcodes), 40, dtype=np.int64)
        h1 = rng.binomial(tot_a, 0.5).astype(np.int64)
        h2 = tot_a - h1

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


def test_dosage_attenuation_boosts_higher_copy_gain_without_null_false_splits():
    calls_gain = _synthetic_attenuated_dual_calls(attenuated_gain=True)
    opts_att = api.SubclonalMixtureOptions(
        dosage_attenuation_grid=(0.55, 0.75, 1.0),
        rna_drift_sd=0.055,
        reference_bias_sd=0.20,
    )
    opts_rigid = api.SubclonalMixtureOptions(
        dosage_attenuation_grid=None,
        rna_drift_sd=0.055,
        reference_bias_sd=0.20,
    )
    res_att = group_subclonal_mixture(calls_gain, options=opts_att)
    res_rigid = group_subclonal_mixture(calls_gain, options=opts_rigid)

    # Layer-1 tensor expands along Q for the 3 attenuation nodes
    ll_att, mw_att, _, _, _ = _compute_robust_segment_evidence(
        calls_gain, np.arange(len(calls_gain.segments)), None, opts_att
    )
    ll_rigid, mw_rigid, _, _, _ = _compute_robust_segment_evidence(
        calls_gain, np.arange(len(calls_gain.segments)), None, opts_rigid
    )
    assert ll_att.shape[0] == 3 * ll_rigid.shape[0]
    assert len(mw_att) == ll_att.shape[0]

    # Attenuation strictly increases the subclonal log-BF on chr1 and recovers the 2 clones
    bf_att = float(
        res_att.segments.loc[
            res_att.segments["chromosome"] == "chr1", "log_bf_subclonal"
        ].iloc[0]
    )
    bf_rigid = float(
        res_rigid.segments.loc[
            res_rigid.segments["chromosome"] == "chr1", "log_bf_subclonal"
        ].iloc[0]
    )
    assert bf_att > bf_rigid + 1.0
    assert res_att.n_groups == 2
    g = res_att.grouping.groups
    assert len(set(g[:3])) == 1 and len(set(g[3:])) == 1 and g[0] != g[3]

    # Diploid null cohort must NOT produce false splits under dosage attenuation
    calls_null = _synthetic_attenuated_dual_calls(attenuated_gain=False)
    res_null = group_subclonal_mixture(calls_null, options=opts_att)
    assert res_null.n_groups == 1


def _synthetic_clonal_arm_bundle(*, dual: bool = True):
    """Build a synthetic multi-arm cohort with known clonal arm events."""
    rng = np.random.default_rng(1234)
    n_cells = 120
    # 10 arms (8 diploid baseline + 17p LOH loss + 5q CN-LOH + 3q imbalanced gain + 19q caveated + Xq sex)
    arm_specs = [
        # (chrom, start_base, cn_scale, snp_density, maf) -- in canonical genomic order
        ("chr1", 10_000_000, 1.00, 1.0, 0.50),  # chr1p baseline
        ("chr1", 150_000_000, 1.00, 1.0, 0.50),  # chr1q baseline
        ("chr2", 10_000_000, 1.00, 1.0, 0.50),  # chr2p baseline
        ("chr2", 120_000_000, 1.00, 1.0, 0.50),  # chr2q baseline
        ("chr3", 110_000_000, 1.55, 1.0, 0.68),  # chr3q clonal_imbalanced_gain
        ("chr4", 10_000_000, 1.00, 1.0, 0.50),  # chr4p baseline
        ("chr4", 80_000_000, 1.00, 1.0, 0.50),  # chr4q baseline
        ("chr5", 70_000_000, 1.00, 0.05, 0.50),  # chr5q clonal_cn_loh
        ("chr7", 10_000_000, 1.00, 1.0, 0.50),  # chr7p baseline
        ("chr7", 90_000_000, 1.00, 1.0, 0.50),  # chr7q baseline
        ("chr17", 5_000_000, 0.50, 0.05, 0.50),  # chr17p clonal_loh_loss
        ("chr19", 35_000_000, 0.98, 1.0, 0.50),  # chr19q baseline with KRAB-ZNF caveat
        ("chrX", 80_000_000, 0.85, 0.04, 0.50),  # chrXq sex_chromosome
    ]
    genes_per_arm = 80
    chroms, starts, ends = [], [], []
    expr_rows = []
    snp_markers, snp_pos, h1_rows, h2_rows = [], [], [], []
    marker_cursor = 0

    for chrom, base, scale, snp_dens, maf in arm_specs:
        # Base per-gene expression mean (log-normal around 0.6 UMI/cell so >10% cells express)
        gene_mu = rng.lognormal(mean=np.log(0.6), sigma=0.35, size=genes_per_arm)
        for j in range(genes_per_arm):
            pos = base + j * 100_000
            chroms.append(chrom)
            starts.append(pos)
            ends.append(pos + 10_000)
            counts = rng.poisson(gene_mu[j] * scale, size=n_cells)
            expr_rows.append(counts)
            if dual and rng.random() < snp_dens:
                snp_markers.append(marker_cursor)
                snp_pos.append(pos + 5_000)
                # Total depth ~60 reads across cohort per SNP
                tot = np.zeros(n_cells, dtype=np.int64)
                tot[:30] = 2
                p_major = maf if (j % 2 == 0) else (1.0 - maf)
                a1 = rng.binomial(tot, p_major)
                a2 = tot - a1
                h1_rows.append(a1)
                h2_rows.append(a2)
            marker_cursor += 1

    expr_mat = np.vstack(expr_rows).astype(np.int64)
    n_genes = expr_mat.shape[0]
    grid = Grid(
        chrom=tuple(chroms),
        start=np.asarray(starts, dtype=np.int64),
        end=np.asarray(ends, dtype=np.int64),
    )
    if dual:
        loci = Loci(
            marker=np.asarray(snp_markers, dtype=np.int64),
            position=np.asarray(snp_pos, dtype=np.int64),
            genetic_cm=np.arange(len(snp_markers), dtype=np.float64) * 0.01,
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
    bundle = CellBundle(
        grid=grid,
        loci=loci,
        gene_ids=tuple(f"G{i:04d}" for i in range(n_genes)),
        gene_markers=np.arange(n_genes, dtype=np.int64),
        reference_fractions=np.full(n_genes, 1.0 / n_genes, dtype=np.float64),
        cell_ids=tuple(f"C{i:03d}" for i in range(n_cells)),
        barcode_labels=tuple(f"B{i % 6:02d}" for i in range(n_cells)),
        libraries=libraries,
        expression=csc_matrix(expr_mat),
        h1=h1_mat,
        h2=h2_mat,
        het=het,
    )
    return prepared_from_bundle(bundle, kind="dual" if dual else "counts")


def test_screen_clonal_arms_dual_and_counts():
    prep_dual = _synthetic_clonal_arm_bundle(dual=True)
    res_dual = bcnv.screen_clonal_arms(prep_dual, n_bootstrap=100, seed=7)
    assert isinstance(res_dual, bcnv.ClonalScreenResult)
    assert res_dual.kind == "dual"

    tbl = res_dual.table().set_index("arm")
    assert res_dual.metadata["baseline_allelic_regime"] == "even_ploidy_like"
    assert tbl.loc["chr17p", "screen_call"] == "clonal_loh_loss"
    assert tbl.loc["chr5q", "screen_call"] == "clonal_cn_loh"
    assert tbl.loc["chr3q", "screen_call"] == "clonal_imbalanced_gain"
    assert tbl.loc["chr3q", "allele_theta"] >= 0.62
    assert tbl.loc["chr3q", "allele_llr"] >= 10.0
    assert tbl.loc["chr1p", "screen_call"] == "baseline_like"
    assert tbl.loc["chr1p", "allele_theta"] < 0.56
    assert tbl.loc["chrXq", "screen_call"] == "sex_chromosome"
    assert "KRAB-ZNF" in tbl.loc["chr19q", "caveat"]
    assert "sex-chromosome" in tbl.loc["chrXq", "caveat"]

    # Candidates exclude baseline_like and sex_chromosome by default
    cands = set(res_dual.candidates()["arm"])
    assert {"chr17p", "chr5q", "chr3q"}.issubset(cands)
    assert "chrXq" not in cands
    assert "chr1p" not in cands
    assert "chrXq" in set(res_dual.candidates(include_sex=True)["arm"])

    fig_dual = res_dual.plot()
    assert fig_dual is not None
    plt.close(fig_dual)

    # Counts-only mode recovers strong clonal loss and gain candidates without alleles
    prep_counts = _synthetic_clonal_arm_bundle(dual=False)
    res_counts = bcnv.screen_clonal_arms(prep_counts, n_bootstrap=100, seed=7)
    assert res_counts.kind == "counts"
    tbl_c = res_counts.table().set_index("arm")
    assert (tbl_c["allele_status"] == "unavailable").all()
    assert tbl_c.loc["chr17p", "screen_call"] == "clonal_loss_candidate"
    assert tbl_c.loc["chr3q", "screen_call"] == "clonal_gain_candidate"
    assert tbl_c.loc["chr5q", "screen_call"] == "baseline_like"
    assert tbl_c.loc["chrXq", "screen_call"] == "sex_chromosome"

    fig_counts = res_counts.plot()
    assert fig_counts is not None
    plt.close(fig_counts)

    # Validation
    with pytest.raises(ValueError, match="min_cell_fraction"):
        bcnv.screen_clonal_arms(prep_dual, min_cell_fraction=1.0)
    with pytest.raises(ValueError, match="min_active_genes"):
        bcnv.screen_clonal_arms(prep_dual, min_active_genes=2)
    with pytest.raises(TypeError, match="PreparedEvidence"):
        bcnv.screen_clonal_arms("invalid")


def _synthetic_clonal_hmm_bundle(*, dual: bool = True, ploidy: int = 2):
    """Build a synthetic cohort with arm- and sub-arm clonal events for Clonal HMM."""
    rng = np.random.default_rng(2026 + ploidy)
    n_cells = 140
    # 6 chromosomes; when ploidy == 2:
    #   chr1: diploid 1+1
    #   chr2: diploid 1+1
    #   chr3: 0..60Mb 1+1, 60..140Mb 2+1 (sub-arm gain!)
    #   chr4: diploid 1+1
    #   chr5: whole-chrom 2+0 CN-LOH (1.0x expr, depleted het SNPs)
    #   chr17: 0..22Mb 1+0 LOH loss (0.45x expr, depleted het SNPs), 25..80Mb 1+1
    # When ploidy == 3:
    #   chr1, chr2, chr3, chr4: triploid 2+1 baseline (1.0x expr, 67:33 alleles)
    #   chr5: 3+0 CN-LOH (1.0x expr, depleted het SNPs)
    #   chr8: 0..42Mb 1+0/2+0 LOH loss (0.55x expr, depleted het SNPs), 50..140Mb 2+2 gain (1.35x, 50:50)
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
    marker_cursor = 0
    cm_cursor = 0.0
    nb_r = 2.5

    for chrom, base, n_g, scale, het_prob, maf in specs:
        gene_mu = rng.lognormal(mean=np.log(0.9), sigma=0.75, size=n_g)
        for j in range(n_g):
            pos = base + j * 400_000
            chroms.append(chrom)
            starts.append(pos)
            ends.append(pos + 20_000)
            # Negative Binomial counts (Gamma-Poisson) matching scRNA-seq overdispersion
            lam = gene_mu[j] * scale
            gamma_rate = rng.gamma(shape=nb_r, scale=lam / nb_r, size=n_cells)
            counts = rng.poisson(gamma_rate)
            expr_rows.append(counts)
            if dual and rng.random() < het_prob:
                snp_markers.append(marker_cursor)
                snp_pos.append(pos + 5_000)
                cm_cursor += 0.2
                snp_cm.append(cm_cursor)
                tot = np.zeros(n_cells, dtype=np.int64)
                tot[:30] = 2  # depth 60 across cohort
                a1 = rng.binomial(tot, maf)
                a2 = tot - a1
                h1_rows.append(a1)
                h2_rows.append(a2)
            marker_cursor += 1

    expr_mat = np.vstack(expr_rows).astype(np.int64)
    n_genes = expr_mat.shape[0]
    starts_arr = np.asarray(starts, dtype=np.int64)
    ends_arr = np.asarray(ends, dtype=np.int64)
    grid = Grid(chrom=tuple(chroms), start=starts_arr, end=ends_arr)
    if dual:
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
    bundle = CellBundle(
        grid=grid,
        loci=loci,
        gene_ids=tuple(f"G{i:04d}" for i in range(n_genes)),
        gene_markers=np.arange(n_genes, dtype=np.int64),
        gene_starts=starts_arr,
        gene_ends=ends_arr,
        reference_fractions=np.full(n_genes, 1.0 / n_genes, dtype=np.float64),
        cell_ids=tuple(f"C{i:03d}" for i in range(n_cells)),
        barcode_labels=tuple(f"B{i % 6:02d}" for i in range(n_cells)),
        libraries=libraries,
        expression=csc_matrix(expr_mat),
        h1=h1_mat,
        h2=h2_mat,
        het=het,
    )
    return prepared_from_bundle(bundle, kind="dual" if dual else "counts")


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
    from barcodecnv.io.evidence import with_self_reference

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
    from barcodecnv.io.evidence import with_self_reference

    # Build a synthetic self-referenced dual cohort with 2 clones that differ on chr1
    # while sharing clonal chr2..chr6 baseline.
    calls_gain = _synthetic_attenuated_dual_calls(attenuated_gain=True)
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
            dosage_attenuation_grid=(0.55, 0.75, 1.0),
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

    from barcodecnv.io.evidence import with_self_reference

    calls_gain = _synthetic_attenuated_dual_calls(attenuated_gain=True)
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
            dosage_attenuation_grid=(0.55, 0.75, 1.0),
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


def test_compose_clone_states_enforces_clonal_loh_ladder():
    from barcodecnv.io.evidence import with_self_reference

    calls_gain = _synthetic_attenuated_dual_calls(attenuated_gain=True)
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
            dosage_attenuation_grid=(0.55, 0.75, 1.0),
            rna_drift_sd=0.055,
            reference_bias_sd=0.20,
        ),
    )
    # Construct a clonal profile marking chr1 as high-confidence clonal LOH (2+0, het=0.05)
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
                posterior_support=0.99,
                is_baseline=False,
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
    comp = bcnv.compose_clone_states(grouping, clonal_profile=fake_prof)
    chr1_sub = comp.table()
    chr1_sub = chr1_sub[
        (chr1_sub["chromosome"] == "chr1") & (chr1_sub["call_source"] == "subclonal")
    ]
    assert len(chr1_sub) > 0
    assert comp.metadata["n_rows_loh_conditioned"] == len(chr1_sub)
    # Every clone on a high-confidence clonal LOH block must stay on the LOH ladder (*+0)
    assert all(str(st).endswith("+0") for st in chr1_sub["state"])
