"""Shared synthetic bundle and call builders for integration and regression tests."""

from dataclasses import replace

import numpy as np
from scipy.sparse import csc_matrix

from barcodecnv import api
from barcodecnv.calling.model import HaplotypeCNModel1, Parameters
from barcodecnv.io.bundle import CellBundle
from barcodecnv.io.data import Grid, Loci
from barcodecnv.prep.evidence import prepared_from_bundle
from barcodecnv.prep.measured_alleles import MeasuredAlleles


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
