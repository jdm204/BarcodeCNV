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
    assert opts_default.dosage_attenuation_grid is None
    assert opts_default.dosage_attenuation_weights is None
    assert opts_default.reference_nodes == 7

    # Explicit opt-in three-point grid uses uniform weights cleanly
    opts_on = api.SubclonalMixtureOptions(dosage_attenuation_grid=(0.55, 0.75, 1.0))
    assert opts_on.dosage_attenuation_grid == (0.55, 0.75, 1.0)
    assert opts_on.dosage_attenuation_weights is None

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
    assert not hasattr(bcnv, "screen_clonal_arms")
    prep_dual = _synthetic_clonal_arm_bundle(dual=True)
    res_dual = bcnv.diagnostics.screen_clonal_arms(prep_dual, n_bootstrap=100, seed=7)
    assert isinstance(res_dual, bcnv.diagnostics.ClonalScreenResult)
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
    res_counts = bcnv.diagnostics.screen_clonal_arms(
        prep_counts, n_bootstrap=100, seed=7
    )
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
        bcnv.diagnostics.screen_clonal_arms(prep_dual, min_cell_fraction=1.0)
    with pytest.raises(ValueError, match="min_active_genes"):
        bcnv.diagnostics.screen_clonal_arms(prep_dual, min_active_genes=2)
    with pytest.raises(TypeError, match="PreparedEvidence"):
        bcnv.diagnostics.screen_clonal_arms("invalid")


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


def test_compose_clone_states_loh_conflict_veto_and_opt_in_uncertainty():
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
    from barcodecnv.calling.clonal_hmm import _intersect_clonal_segments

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
    calls_gain = _synthetic_attenuated_dual_calls(attenuated_gain=True)
    grouping_ext = bcnv.group_clones(
        calls_gain,
        options=api.SubclonalMixtureOptions(
            dosage_attenuation_grid=(0.55, 0.75, 1.0),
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
    from barcodecnv.io.evidence import with_self_reference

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

    # Counts-only infer_clonal_profile rejects unsupported baseline_ploidy=3.0
    prep_cnt = _synthetic_clonal_hmm_bundle(dual=False, ploidy=2)
    with pytest.raises(ValueError, match="counts-only"):
        bcnv.infer_clonal_profile(
            prep_cnt, options=bcnv.ClonalHMMOptions(baseline_ploidy=3.0)
        )


def test_composed_clone_states_snapshot_round_trip(tmp_path):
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
    assert (out / "stage.json").is_file()
    assert (out / "composed_clone_states.tsv").is_file()
    assert (out / "clonal_profile.tsv").is_file()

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
