"""Shared synthetic bundle, fixture, and call builders for tests."""

import gzip
import hashlib
import shutil
from dataclasses import replace

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmwrite
from scipy.sparse import coo_matrix, csc_matrix

from barcodecnv import api
from barcodecnv.calling.depth_controls import DepthOptions
from barcodecnv.calling.model import HaplotypeCNModel1, Parameters
from barcodecnv.calling.phase_paths import PhasePathPosterior
from barcodecnv.calling.region_states import RegionStateEvidence
from barcodecnv.calling.shared_boundaries import SharedBoundaryOptions
from barcodecnv.calling.workspaces import DepthParameters
from barcodecnv.cells.cell_evidence import PreparedCellEvidence
from barcodecnv.grouping.grouping_result import (
    CountsCloneGroupingResult,
    DualCloneGroupingResult,
)
from barcodecnv.io.bundle import CellBundle
from barcodecnv.io.data import AlleleCounts, GeneCounts, Grid, Loci, PreparedCounts
from barcodecnv.prep.evidence import prepared_from_bundle
from barcodecnv.prep.measured_alleles import DerivedAlleles, MeasuredAlleles
from barcodecnv.prep.reference import ReferencePanel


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
        expression=csc_matrix(expr),
        h1=csc_matrix(h1),
        h2=csc_matrix(h2),
        het=np.ones(n_snps, dtype=np.float64),
    )
    return prepared_from_bundle(bundle, kind="dual")


# ---------------------------------------------------------------------------
# Bundles, expression inputs, and preprocessed panels
# ---------------------------------------------------------------------------


def example_bundle():
    rng = np.random.default_rng(782)
    genes = 60
    cells = 160
    membership = np.repeat(np.arange(8), 20)
    means = np.full((genes, cells), 20.0)
    means[:20, membership < 4] = 30
    means[20:40, membership >= 4] = 30
    counts = rng.poisson(means)
    pos = np.tile(np.arange(1, 21) * 1_000_000, 3)
    return CellBundle(
        Grid(tuple(np.repeat(["chr1", "chr2", "chr3"], 20)), pos, pos),
        Loci([], [], []),
        tuple(f"g{i}" for i in range(genes)),
        np.arange(genes),
        np.full(genes, 0.002),
        tuple(f"cell{i}" for i in range(cells)),
        tuple(f"0{i}" for i in membership),
        np.full(cells, 10000.0),
        csc_matrix(counts),
        csc_matrix((0, cells)),
        csc_matrix((0, cells)),
        np.array([]),
    )


def constant_bundle(dual=False):
    b = example_bundle()
    b = replace(b, expression=csc_matrix(np.full(b.expression.shape, 20)))
    if dual:
        a = np.full(b.expression.shape, 5)
        bb = a.copy()
        selected = np.ix_(np.arange(20), np.flatnonzero(b.membership < 4))
        a[selected] = 9
        bb[selected] = 1
        b = replace(
            b,
            loci=Loci(
                np.arange(60),
                b.grid.start,
                np.tile(np.arange(20) * 0.01, 3),
            ),
            het=np.ones(60),
            h1=csc_matrix(a),
            h2=csc_matrix(bb),
        )
    return b


def expression_objects():
    bundle = example_bundle()
    adata = ad.AnnData(
        bundle.expression.T.tocsr(copy=True),
        obs=pd.DataFrame({"total": bundle.libraries}, index=bundle.cell_ids),
        var=pd.DataFrame(index=bundle.gene_ids),
    )
    labels = pd.DataFrame({"cell": bundle.cell_ids, "barcode": bundle.barcode_labels})
    genes = pd.DataFrame(
        {
            "gene": bundle.gene_ids,
            "chromosome": bundle.grid.chrom,
            "position": bundle.grid.start,
        }
    )
    panel = ReferencePanel(
        "single",
        "hg38",
        "test",
        (*bundle.gene_ids, "outside"),
        ("normal",),
        np.r_[np.full(60, 0.002), 0.88][:, None],
        pd.DataFrame({"id": ["normal"]}),
        {},
    )
    return adata, labels, genes, panel


def fixture_anndata():
    data = example_bundle()
    return ad.AnnData(
        data.expression.T.tocsr(),
        obs=pd.DataFrame({"total_counts": data.libraries}, index=data.cell_ids),
        var=pd.DataFrame(index=data.gene_ids),
    )


def model_example():
    grid = Grid(
        ("chr1",) * 4 + ("chr2",) * 2,
        [1, 1000001, 2000001, 3000001, 1, 1000001],
        [1, 1000001, 2000001, 3000001, 1, 1000001],
    )
    genes = GeneCounts(
        np.repeat([0, 1], 6),
        np.tile(np.arange(6), 2),
        [18, 20, 23, 19, 10, 11, 10, 11, 9, 10, 19, 21],
        np.full(12, 10.0),
        np.ones(12),
    )
    loci = Loci(
        [0, 2, 4, 5],
        [1, 2000001, 1, 1000001],
        [0.0, 0.2, 0.0, 0.1],
    )
    alleles = AlleleCounts(
        [0, 0, 0, 1, 1, 1],
        [0, 1, 2, 0, 1, 3],
        [14, 16, 5, 6, 5, 14],
        [6, 4, 5, 4, 5, 6],
        np.ones(6),
    )
    return PreparedCounts(grid, ("01", "02"), genes, alleles, loci)


def joint_depth_example():
    return PreparedCounts(
        Grid(("chr1", "chr1"), [1, 1_000_001], [1, 1_000_001]),
        ("b",),
        GeneCounts([0, 0], [0, 1], [4, 6], [10.0, 10.0], [1.0, 1.0]),
        AlleleCounts([0, 0], [0, 1], [9, 2], [1, 8], [1.0, 1.0]),
        Loci([0, 1], [1, 1_000_001], [0.0, 0.3]),
    )


def triploid_example():
    # AAB background followed by an AB segment: same library normalization,
    # three-to-two dosage and movement towards balanced allelic counts.
    n = 32
    ix = np.arange(n)
    pos = ix * 1_000_000 + 1
    return PreparedCounts(
        Grid(("chr1",) * n, pos, pos),
        ("barcode",),
        GeneCounts(
            np.zeros(n, int),
            ix,
            np.r_[np.full(16, 150), np.full(16, 100)],
            np.full(n, 150.0),
            np.ones(n),
        ),
        AlleleCounts(
            np.zeros(n, int),
            ix,
            np.r_[np.full(16, 60), np.full(16, 30)],
            np.full(n, 30),
            np.ones(n),
        ),
        Loci(ix, pos, ix * 0.01),
    )


def write_vcf(path, records, samples=False):
    with gzip.open(path, "wt") as f:
        f.write(
            "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO"
            + ("\tFORMAT\tDONOR" if samples else "")
            + "\n"
        )
        f.write("\n".join(records) + "\n")


def make_panel(root, sites):
    """Generate a tiny GRCh38 panel for the real counter."""
    import subprocess

    import pytest

    from barcodecnv.core.genome import HG38_SPEC

    if not shutil.which("bcftools"):
        pytest.skip("bcftools required to generate BGZF test panels")
    panel = root / "panel.vcf.gz"
    header = "##fileformat=VCFv4.2\n" + "".join(
        f"##contig=<ID={c},length={HG38_SPEC.chrom_lengths[c]}>\n"
        for c in dict.fromkeys(site[0] for site in sites)
    )
    body = "".join(
        f"{c}\t{pos}\t.\t{ref}\t{alt}\t.\tPASS\t.\n" for c, pos, ref, alt in sites
    )
    vcf = header + "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n" + body
    subprocess.run(
        ["bcftools", "view", "-Oz", "-o", panel, "-"], input=vcf, text=True, check=True
    )
    return panel


def native_inputs(root, cells, sites, ref_counts, alt_counts):
    """Emit one alignment per UMI and site with known per-cell counts."""
    import subprocess

    import pytest

    from barcodecnv.core.genome import HG38_SPEC

    if not shutil.which("samtools"):
        pytest.skip("samtools required to generate indexed BAM fixtures")
    make_panel(root, sites)
    chroms = dict.fromkeys(site[0] for site in sites)
    lines = ["@HD\tVN:1.6\tSO:coordinate"]
    lines.extend(f"@SQ\tSN:{c}\tLN:{HG38_SPEC.chrom_lengths[c]}" for c in chroms)
    for i, (chrom, pos, ref, alt) in enumerate(sites):
        for cell, nref, nalt in zip(cells, ref_counts[i], alt_counts[i], strict=True):
            for j, base in enumerate(ref * nref + alt * nalt):
                lines.append(
                    f"r{len(lines)}\t0\t{chrom}\t{pos}\t60\t30M\t*\t0\t0\t{base * 30}\t{'I' * 30}\tCB:Z:{cell}\tUB:Z:u{i}_{j}"
                )
    bam = root / "cached.bam"
    subprocess.run(
        ["samtools", "view", "-bo", bam, "-"],
        input="\n".join(lines) + "\n",
        text=True,
        check=True,
    )
    subprocess.run(["samtools", "index", bam], check=True)


def count_fixture(
    root,
    cells,
    chroms,
    *,
    bam=None,
    target="fixture-counts",
    jobs=1,
    tags=("CB", "UB"),
    length=30,
    min_count=2,
):
    import subprocess

    from barcodecnv.prep.allele_counting import resolve_counter

    cell_file = root / "count-cells.txt"
    cell_file.write_text("\n".join(cells) + "\n")
    subprocess.run(
        [
            resolve_counter({}, "hg38"),
            bam or root / "cached.bam",
            cell_file,
            root / "panel.vcf.gz",
            root / target,
            str(jobs),
            chroms,
            *tags,
            "20",
            str(length),
            str(min_count),
        ],
        check=True,
    )
    return root / target


def preprocessing_fixtures(root):
    cells = ["c1", "c2"]
    sites = [("chr1", 100, "A", "G"), ("chr1", 200, "C", "T"), ("chr1", 300, "G", "A")]
    native_inputs(
        root, cells, sites, [[3, 3], [1, 2], [4, 2]], [[3, 1], [2, 5], [2, 2]]
    )
    cs = count_fixture(root, cells, "chr1")
    phased = root / "phased.vcf.gz"
    write_vcf(
        phased,
        [
            "chr1\t100\t.\tA\tG\t.\tPASS\t.\tGT:GQ\t0|1:60",
            "chr1\t200\t.\tC\tT\t.\tPASS\t.\tGT:GP:PQ\t1|0:0.1,0.8,0.1:20",
            # Same coordinate but different ALT must NOT match.
            "chr1\t300\t.\tG\tC\t.\tPASS\t.\tGT\t0|1",
        ],
        True,
    )
    return cs, phased


def prepared_args(root, phased):
    outs = root / "outs"
    matrix = outs / "filtered_feature_bc_matrix"
    matrix.mkdir(parents=True)
    for suffix in ("", ".bai"):
        shutil.copyfile(
            root / ("cached.bam" + suffix), outs / ("possorted_genome_bam.bam" + suffix)
        )
    (matrix / "features.tsv").write_text(
        "g1\tG1\tGene Expression\ng2\tG2\tGene Expression\n"
    )
    (matrix / "barcodes.tsv").write_text("c1\nc2\n")
    mmwrite(matrix / "matrix.mtx", coo_matrix([[10, 20], [30, 40]]))
    (root / "cells.tsv").write_text(
        "cell_barcode\tlineage_barcode\n" + "c1\t001\nc2\t002\n"
    )
    (root / "genes.tsv").write_text(
        "gene\tchromosome\tposition\ng1\t1\t110\ng2\t1\t210\n"
    )
    (root / "reference.tsv").write_text("gene\tfraction\ng1\t0.25\ng2\t0.75\n")
    maps = root / "maps"
    maps.mkdir()
    (maps / "chr1.map").write_text("chr1 a 0 1\nchr1 b 1 1001\n")
    return [
        "--outs",
        str(outs),
        "--lineage-barcodes",
        str(root / "cells.tsv"),
        "--reference",
        str(root / "reference.tsv"),
        "--genes",
        str(root / "genes.tsv"),
        "--genetic-map",
        str(maps),
        "--snp-vcf",
        str(root / "panel.vcf.gz"),
        "--phased-vcf",
        str(phased),
        "--chromosomes",
        "1",
        "--out",
        str(root / "output"),
    ]


def write_panel(directory, genes, matrix):
    """Test-only writer of the documented Julia on-disk format."""
    directory.mkdir()
    with h5py.File(directory / "expression.h5", "w") as f:
        f["expression"] = np.asarray(matrix).T
        for key, values in [
            ("gene_ids", genes),
            ("gene_symbols", genes),
            ("profile_ids", ["a", "b"]),
        ]:
            f.create_dataset(key, data=values, dtype=h5py.string_dtype())
    metadata = pd.DataFrame({"id": ["a", "b"]})
    for key in (
        "study",
        "donor",
        "tissue",
        "cell_type",
        "cell_state",
        "capture",
        "platform",
        "processing",
        "n_cells",
    ):
        metadata[key] = ""
    metadata.to_csv(directory / "profiles.tsv", sep="\t", index=False)
    (directory / "panel.toml").write_text(
        'schema_version=1\nunits="fraction"\nid="fixture"\ngenome="hg38"\nannotation="fixture"\n'
    )
    lines = ["complete=true", "version=1", "[files]"]
    for path in sorted(directory.iterdir()):
        lines.append(f'"{path.name}"="{hashlib.sha256(path.read_bytes()).hexdigest()}"')
    (directory / "dataset.toml").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Calling, shared-boundary, and grouping builders
# ---------------------------------------------------------------------------


def _fixed_options(**kwargs):
    kwargs.setdefault("learn_reset_probabilities", False)
    kwargs.setdefault("centromere_policy", "split")
    return SharedBoundaryOptions(**kwargs)


def count_boundary_prepared(cn, exposure=200, *, random_sparse=False):
    cn = np.asarray(cn)
    barcodes, n = cn.shape
    exposure = np.broadcast_to(np.asarray(exposure), (barcodes,))
    x = np.rint(cn * exposure[:, None] / 2).astype(int)
    if random_sparse:
        x[-1] = np.random.default_rng(10).poisson(cn[-1] * exposure[-1] / 2)
    positions = np.arange(1, n + 1) * 10_000
    bundle = api.CellBundle(
        Grid(("chr1",) * n, positions, positions),
        Loci([], [], []),
        tuple(f"g{i}" for i in range(n)),
        np.arange(n),
        np.full(n, 0.001),
        tuple(f"c{i}" for i in range(barcodes)),
        tuple(f"b{i}" for i in range(barcodes)),
        exposure * 1000.0,
        csc_matrix(x.T),
        csc_matrix((0, barcodes)),
        csc_matrix((0, barcodes)),
        np.array([]),
    )
    return api.prepared_from_bundle(bundle)


def count_boundary_fit(source, **kwargs):
    return api.fit_shared_boundaries(
        source,
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0),
        depth_options=DepthOptions(0),
        options=kwargs.pop("options", _fixed_options(centromeres=())),
        **kwargs,
    )


def sample_calls(regions=None):
    return api.fit_shared_boundaries(
        prepared_from_bundle(example_bundle()),
        regions=regions,
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0.1),
        depth_options=DepthOptions(0),
        options=api.SharedBoundaryOptions(centromeres=()),
    )


def sample_region_evidence(x, labels=None):
    b, r, s = x.shape
    return RegionStateEvidence(
        barcodes=tuple(f"B{i}" for i in range(b)),
        state_labels=tuple(labels or map(str, range(s))),
        chromosomes=("chr1",) * r,
        starts=np.arange(r) * 100 + 1,
        ends=np.arange(r) * 100 + 100,
        marker_starts=np.arange(r),
        marker_stops=np.arange(r) + 1,
        log_likelihoods=x,
    )


def switched_prepared():
    b = example_bundle()
    # Two adjacent loci with an input phase switch; two barcodes amplify opposite
    # homologs. Start at an internal grid marker to exercise regional resets.
    h1 = np.full((2, len(b.cell_ids)), 3)
    h2 = h1.copy()
    for group, first, second in ((0, 4, 2), (1, 2, 4)):
        selected = b.membership == group
        h1[:, selected] = np.array([first, second])[:, None]
        h2[:, selected] = np.array([second, first])[:, None]
    b = replace(
        b,
        expression=csc_matrix(np.full(b.expression.shape, 20)),
        loci=Loci([1, 2], [2_000_000, 3_000_000], [0, 0.00001]),
        het=np.ones(2),
        h1=csc_matrix(h1),
        h2=csc_matrix(h2),
    )
    return prepared_from_bundle(b, kind="dual")


def source_calls(
    dual=False,
    *,
    model=None,
    regions=(("chr1", 0, 10_000_001), ("chr2", 0, 10_000_001)),
):
    prepared = prepared_from_bundle(
        constant_bundle(dual=dual), kind="dual" if dual else "counts"
    )
    if model is None:
        model = (
            api.HaplotypeCNModel1(depth_family="nb")
            if dual
            else api.TotalCNModel3States(depth_family="nb")
        )
    params = Parameters(0.2, 0.1, 0.03) if dual else DepthParameters(0.2, 0.1)
    phase_paths = None
    if dual:
        n = len(prepared.bundle.loci)
        q = np.full((n, 2), np.log(0.5))
        tr = np.full((n - 1, 2, 2), np.nan)
        tr[:19] = np.log([[0.9, 0.1], [0.1, 0.9]])
        phase_paths = PhasePathPosterior(q, tr)
    calls = api.fit_shared_boundaries(
        prepared,
        regions=regions,
        model=model,
        parameters=params if regions != () else None,
        phase_paths=phase_paths,
        options=api.SharedBoundaryOptions(centromeres=()),
    )
    calls.metadata["test_tuple"] = ("001", 2)
    return calls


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


def clone_states_grouping(dual=True, empty=False):
    prepared = prepared_from_bundle(
        constant_bundle(dual=dual), kind="dual" if dual else "counts"
    )
    regions = () if empty else (("chr1", 0, 5_000_000), ("chr1", 6_000_000, 11_000_000))
    calls = api.fit_shared_boundaries(
        prepared,
        regions=regions,
        model=api.HaplotypeCNModelLarge(depth_family="nb")
        if dual
        else api.TotalCNModel3States(depth_family="nb"),
        parameters=Parameters(0.1) if dual else DepthParameters(0.1),
        options=api.SharedBoundaryOptions(centromeres=()),
    )
    e = calls.assess_regions()
    a = e.state_labels.index("3+0" if dual else "3")
    b = e.state_labels.index("2+1" if dual else "2")
    x = np.full_like(e.log_likelihoods, -40.0)
    x[:, :, a] = 0
    if not empty:
        x[4, -1, a] = -40
        x[4, -1, b] = 0
        x[5] = 0  # no information, not a conflicting vote
    calls = replace(calls, state_evidence=replace(e, log_likelihoods=x))
    cls = DualCloneGroupingResult if dual else CountsCloneGroupingResult
    return cls(
        calls=calls,
        groups=np.array([1] * 6 + [2, 0]),
        support=np.ones(8),
        method="subclonal_mixture",
        metadata={},
    )


def cell_assignment_grouping(dual=True):
    b = example_bundle()
    if dual:
        a = np.where(b.membership[None, :] < 4, 9, 1)
        a = np.tile(a, (60, 1))
        b = replace(
            b,
            loci=Loci(np.arange(60), b.grid.start, np.tile(np.arange(20) * 0.01, 3)),
            het=np.ones(60),
            h1=sparse.csc_matrix(a),
            h2=sparse.csc_matrix(10 - a),
        )
    prepared = prepared_from_bundle(b, kind="dual" if dual else "counts")
    if dual:
        records = tuple(
            (b.grid.chrom[i], str(pos), ".", "A", "G", ".", "PASS", ".")
            for i, pos in enumerate(b.loci.position)
        )
        m = MeasuredAlleles(b.cell_ids, records, b.h1, b.h2)
        derived = DerivedAlleles(
            np.arange(60), np.zeros(60, bool), np.ones(60), ("test",) * 60
        )
        prepared = replace(prepared, measured_alleles=m, allele_derivation=derived)
    calls = api.fit_shared_boundaries(
        prepared,
        regions=(("chr1", 0, 20_000_001), ("chr2", 0, 20_000_001)),
        model=api.HaplotypeCNModel1(depth_family="nb")
        if dual
        else api.TotalCNModel3States(depth_family="nb"),
        parameters=Parameters(0.1) if dual else DepthParameters(0.1),
        shared_phase=np.ones(60) if dual else None,
        options=api.SharedBoundaryOptions(centromeres=()),
    )
    cls = DualCloneGroupingResult if dual else CountsCloneGroupingResult
    return cls(
        calls=calls,
        groups=np.array([2] * 4 + [7] * 4),
        method="test",
        support=np.ones(8),
        metadata={"region_filter": "all"},
    )


def cell_assignment_targets(g):
    p = g.calls.prepared
    b = p.bundle
    cells = tuple("new-" + c for c in b.cell_ids)
    expression = api.ExpressionInput(b.expression, b.gene_ids, cells, b.libraries)
    measured = replace(p.measured_alleles, cell_ids=cells) if g.kind == "dual" else None
    return PreparedCellEvidence(expression, measured)
