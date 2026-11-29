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
