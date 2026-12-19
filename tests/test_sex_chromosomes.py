"""Tests for donor sex inference, PAR1/PAR2 splits, XCI masking, and chrY anchoring."""

from __future__ import annotations

import matplotlib
import numpy as np
from scipy.sparse import csc_matrix

matplotlib.use("Agg")

import pandas as pd

from barcodecnv import (
    InferenceOptions,
    call_clone_states,
    infer,
    infer_donor_sex,
)
from barcodecnv.core.genome import (
    HG38_PAR1_END,
    HG38_PAR2_START,
    mask_sex_nonpar_het,
    sex_region_kind,
)
from barcodecnv.core.haploid import (
    format_haploid_state_label,
    is_haploid_sex_region,
)
from barcodecnv.io.bundle import CellBundle
from barcodecnv.io.data import Grid, Loci
from barcodecnv.plotting.clone_state_plotting import plot_clone_states
from barcodecnv.prep.evidence import (
    cohort_self_reference,
    prepared_from_bundle,
)
from barcodecnv.prep.sex_chromosomes import anchor_external_chry_reference


def _make_sex_bundle(
    *,
    barcodes: list[str],
    autosome_counts: np.ndarray,  # (B, n_auto)
    par1_counts: np.ndarray,  # (B, n_par1)
    xnp_counts: np.ndarray,  # (B, n_xnp)
    par2_counts: np.ndarray,  # (B, n_par2)
    yp_counts: np.ndarray,  # (B, 2) -> RPS4Y1, ZFY
    yq_counts: np.ndarray,  # (B, 4) -> USP9Y, DDX3Y, UTY, EIF1AY
    xist_counts: np.ndarray | None = None,  # (B,) or None (omit XIST gene)
    library_size: float = 100_000.0,
    snp_specs: list[tuple[str, int, np.ndarray, np.ndarray]] | None = None,
    ref_fractions: np.ndarray | None = None,
) -> CellBundle:
    """Build a minimal 1-cell-per-barcode CellBundle with GRCh38 sex coordinates."""
    n_bc = len(barcodes)
    chroms: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    gene_ids: list[str] = []
    blocks: list[np.ndarray] = []

    # Autosome chr1 genes
    n_auto = autosome_counts.shape[1]
    for i in range(n_auto):
        chroms.append("chr1")
        starts.append(1_000_000 + i * 200_000)
        ends.append(1_050_000 + i * 200_000)
        gene_ids.append(f"ENSG00000100{i:03d}")
    blocks.append(autosome_counts)

    # chrX PAR1 (< 2_781_479)
    for i in range(par1_counts.shape[1]):
        chroms.append("chrX")
        starts.append(200_000 + i * 200_000)
        ends.append(250_000 + i * 200_000)
        gene_ids.append(f"ENSG00000200{i:03d}")
    blocks.append(par1_counts)

    # chrX non-PAR (including XIST at 73.8 Mb when provided)
    for i in range(xnp_counts.shape[1]):
        chroms.append("chrX")
        starts.append(10_000_000 + i * 1_000_000)
        ends.append(10_050_000 + i * 1_000_000)
        gene_ids.append(f"ENSG00000300{i:03d}")
    blocks.append(xnp_counts)

    if xist_counts is not None:
        chroms.append("chrX")
        starts.append(73_820_651)
        ends.append(73_852_753)
        gene_ids.append("ENSG00000229807")  # XIST
        blocks.append(xist_counts[:, None])

    # chrX PAR2 (>= 155_701_382)
    for i in range(par2_counts.shape[1]):
        chroms.append("chrX")
        starts.append(155_750_000 + i * 50_000)
        ends.append(155_780_000 + i * 50_000)
        gene_ids.append(f"ENSG00000400{i:03d}")
    blocks.append(par2_counts)

    # chrYp canonical markers (RPS4Y1, ZFY)
    yp_specs = [
        ("ENSG00000129824", 2_841_602, 2_867_268),  # RPS4Y1
        ("ENSG00000067646", 2_935_281, 2_982_506),  # ZFY
    ]
    for gid, st, en in yp_specs[: yp_counts.shape[1]]:
        chroms.append("chrY")
        starts.append(st)
        ends.append(en)
        gene_ids.append(gid)
    blocks.append(yp_counts)

    # chrYq canonical markers (USP9Y, DDX3Y, UTY, EIF1AY)
    yq_specs = [
        ("ENSG00000114374", 12_701_231, 12_860_839),  # USP9Y
        ("ENSG00000067048", 12_904_108, 12_920_478),  # DDX3Y
        ("ENSG00000183878", 13_248_379, 13_480_673),  # UTY
        ("ENSG00000198692", 20_575_725, 20_593_154),  # EIF1AY
    ]
    for gid, st, en in yq_specs[: yq_counts.shape[1]]:
        chroms.append("chrY")
        starts.append(st)
        ends.append(en)
        gene_ids.append(gid)
    blocks.append(yq_counts)

    expr_bc = np.concatenate(blocks, axis=1).astype(np.float64)  # (B, G)
    n_genes = expr_bc.shape[1]

    # Sort genes by (chrom order, start)
    chrom_order = {"chr1": 1, "chrX": 23, "chrY": 24}
    order = sorted(
        range(n_genes), key=lambda i: (chrom_order[chroms[i]], starts[i], ends[i])
    )
    chroms = [chroms[i] for i in order]
    starts = [starts[i] for i in order]
    ends = [ends[i] for i in order]
    gene_ids = [gene_ids[i] for i in order]
    expr_bc = expr_bc[:, order]

    # Grid combines genes + optional SNPs in sorted coordinate order
    all_items: list[tuple[int, int, int, str, int, int, str, int]] = []
    for gi in range(n_genes):
        all_items.append(
            (
                chrom_order[chroms[gi]],
                starts[gi],
                ends[gi],
                chroms[gi],
                starts[gi],
                ends[gi],
                "gene",
                gi,
            )
        )
    if snp_specs:
        for si, (sc, sp, _, _) in enumerate(snp_specs):
            all_items.append((chrom_order[sc], sp, sp, sc, sp, sp, "snp", si))
    all_items.sort(key=lambda t: (t[0], t[1], t[2], 0 if t[6] == "gene" else 1))

    grid_chrom: list[str] = []
    grid_start: list[int] = []
    grid_end: list[int] = []
    gene_markers = np.empty(n_genes, dtype=np.int64)
    snp_markers = np.empty(len(snp_specs or []), dtype=np.int64)
    for mi, item in enumerate(all_items):
        _, _, _, ch, st, en, kind, idx = item
        grid_chrom.append(ch)
        grid_start.append(st)
        grid_end.append(en)
        if kind == "gene":
            gene_markers[idx] = mi
        else:
            snp_markers[idx] = mi

    grid = Grid(
        tuple(grid_chrom),
        np.array(grid_start, dtype=np.int64),
        np.array(grid_end, dtype=np.int64),
    )
    if ref_fractions is None:
        ref_arr = np.zeros(n_genes, dtype=np.float64)
    else:
        ref_arr = np.asarray(ref_fractions, dtype=np.float64)[order]

    if snp_specs:
        n_snps = len(snp_specs)
        snp_pos = np.array([s[1] for s in snp_specs], dtype=np.int64)
        h1 = np.stack([s[2] for s in snp_specs], axis=0).astype(np.int64)  # (S, B)
        h2 = np.stack([s[3] for s in snp_specs], axis=0).astype(np.int64)
        loci = Loci(snp_markers, snp_pos, np.arange(n_snps, dtype=np.float64) * 0.1)
        het = np.ones(n_snps, dtype=np.float64)
    else:
        loci = Loci(
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )
        h1 = np.zeros((0, n_bc), dtype=np.int64)
        h2 = np.zeros((0, n_bc), dtype=np.int64)
        het = np.empty(0, dtype=np.float64)

    libs = np.maximum(expr_bc.sum(axis=1), float(library_size))
    return CellBundle(
        grid=grid,
        cell_ids=tuple(f"cell_{b}" for b in barcodes),
        barcode_labels=tuple(barcodes),
        libraries=libs,
        gene_ids=tuple(gene_ids),
        gene_markers=gene_markers,
        reference_fractions=ref_arr,
        expression=csc_matrix(expr_bc.T),
        loci=loci,
        h1=csc_matrix(h1),
        h2=csc_matrix(h2),
        het=het,
        gene_starts=np.array(starts, dtype=np.int64),
        gene_ends=np.array(ends, dtype=np.int64),
    )


def test_sex_region_helpers_and_haploid_labels():
    assert sex_region_kind("chrX", 100_000, 200_000) == "chrX_PAR1"
    assert (
        sex_region_kind("chrX", 2_752_083, 2_816_108) == "chrX_nonPAR"
    )  # XG straddles
    assert sex_region_kind("chrX", 50_000_000, 50_100_000) == "chrX_nonPAR"
    assert sex_region_kind("chrX", 155_800_000, 155_900_000) == "chrX_PAR2"
    assert sex_region_kind("chrY", 2_841_602, 2_867_268) == "chrYp"
    assert sex_region_kind("chrY", 13_248_379, 13_480_673) == "chrYq"
    assert sex_region_kind("chr1", 1_000_000, 2_000_000) == "autosome"

    assert is_haploid_sex_region("chrY", 2_800_000, 3_000_000, "XY")
    assert is_haploid_sex_region("chrX", 10_000_000, 50_000_000, "XY")
    assert is_haploid_sex_region("chrX", 10_000_000, 50_000_000, "X0")
    assert not is_haploid_sex_region("chrX", 10_000_000, 50_000_000, "XX")
    assert not is_haploid_sex_region("chrX", 100_000, 2_500_000, "XY")  # PAR1 diploid
    assert not is_haploid_sex_region(
        "chrX", 155_750_000, 156_000_000, "XY"
    )  # PAR2 diploid
    assert not is_haploid_sex_region("chr1", 1_000_000, 50_000_000, "XY")

    assert format_haploid_state_label("0") == "0"
    assert format_haploid_state_label("0+0") == "0"
    assert format_haploid_state_label("1") == "0"
    assert format_haploid_state_label("2") == "1"
    assert format_haploid_state_label("1+1") == "1"
    assert format_haploid_state_label("3") == "2"
    assert format_haploid_state_label("2+1") == "2"
    assert format_haploid_state_label("6") == "3"


def test_infer_donor_sex_regimes_and_overrides():
    bcs = [f"BC{i:02d}" for i in range(10)]
    auto = np.full((10, 10), 200.0)
    par1 = np.full((10, 4), 20.0)
    xnp = np.full((10, 8), 50.0)
    par2 = np.full((10, 2), 15.0)

    # 1. Female XX with single-barcode noisy Y bleed (30 CPM in 1 barcode)
    yp_xx = np.zeros((10, 2))
    yp_xx[0, 0] = 3.0  # 30 CPM on 100k lib, 1 marker -> must be rejected
    yq_xx = np.zeros((10, 4))
    xist_xx = np.full(10, 10.0)  # 100 CPM
    b_xx = _make_sex_bundle(
        barcodes=bcs,
        autosome_counts=auto,
        par1_counts=par1,
        xnp_counts=xnp,
        par2_counts=par2,
        yp_counts=yp_xx,
        yq_counts=yq_xx,
        xist_counts=xist_xx,
    )
    sex_xx = infer_donor_sex(b_xx)
    assert sex_xx.karyotype == "XX"
    assert not sex_xx.y_present
    assert sex_xx.xist_present
    assert sex_xx.yp_intact_barcodes == ()
    assert sex_xx.yq_intact_barcodes == ()

    # 2. Male X0 (100% clonal LOY, XIST measured and zero)
    b_x0 = _make_sex_bundle(
        barcodes=bcs,
        autosome_counts=auto,
        par1_counts=par1,
        xnp_counts=xnp,
        par2_counts=par2,
        yp_counts=np.zeros((10, 2)),
        yq_counts=np.zeros((10, 4)),
        xist_counts=np.zeros(10),
    )
    sex_x0 = infer_donor_sex(b_x0)
    assert sex_x0.karyotype == "X0"
    assert not sex_x0.y_present
    assert not sex_x0.xist_present

    # 3. Protein-coding-only (no XIST gene in matrix, no chrY) -> unknown (not X0)
    b_unk = _make_sex_bundle(
        barcodes=bcs,
        autosome_counts=auto,
        par1_counts=par1,
        xnp_counts=xnp,
        par2_counts=par2,
        yp_counts=np.zeros((10, 2)),
        yq_counts=np.zeros((10, 4)),
        xist_counts=None,
    )
    sex_unk = infer_donor_sex(b_unk)
    assert sex_unk.karyotype == "unknown"
    assert not sex_unk.y_present

    # 4. Male XY with 2 intact Y+ barcodes, 6 Yp+PAR1-del barcodes, 2 complete LOY
    yp_xy = np.zeros((10, 2))
    yp_xy[:2] = [60.0, 10.0]  # 700 CPM on Yp in BC00, BC01
    yq_xy = np.zeros((10, 4))
    yq_xy[:8] = [10.0, 10.0, 15.0, 20.0]  # 550 CPM on Yq in BC00..BC07
    b_xy = _make_sex_bundle(
        barcodes=bcs,
        autosome_counts=auto,
        par1_counts=par1,
        xnp_counts=xnp,
        par2_counts=par2,
        yp_counts=yp_xy,
        yq_counts=yq_xy,
        xist_counts=np.zeros(10),
    )
    sex_xy = infer_donor_sex(b_xy)
    assert sex_xy.karyotype == "XY"
    assert sex_xy.y_present
    assert sex_xy.yp_intact_barcodes == ("BC00", "BC01")
    assert sex_xy.yq_intact_barcodes == tuple(bcs[:8])

    # Explicit female override suppresses Y
    sex_override = infer_donor_sex(b_xy, sex="female")
    assert sex_override.karyotype == "XX"
    assert not sex_override.y_present


def test_xx_xci_nonpar_alleles_masked_while_par1_preserved():
    """Polyclonal XX XCI (100:0 flipping on chrX_nonPAR) must not split clones."""
    rng = np.random.default_rng(7)
    bcs = [f"F{i:02d}" for i in range(8)]
    auto = rng.poisson(200.0, size=(8, 12)).astype(float)
    par1 = rng.poisson(40.0, size=(8, 5)).astype(float)
    xnp = rng.poisson(60.0, size=(8, 12)).astype(float)
    par2 = rng.poisson(30.0, size=(8, 2)).astype(float)
    yp = np.zeros((8, 2))
    yq = np.zeros((8, 4))
    xist = rng.poisson(15.0, size=8).astype(float) + 5.0

    # Add strongly monoallelic XCI SNPs on chrX_nonPAR: F00..F03 = 50:0, F04..F07 = 0:50
    # plus balanced 25:25 SNPs on chrX_PAR1 and chr1 (placed between gene spans).
    snps = []
    for k in range(6):
        snps.append(("chr1", 1_080_000 + k * 200_000, np.full(8, 20), np.full(8, 20)))
    for k in range(4):
        snps.append(("chrX", 280_000 + k * 200_000, np.full(8, 20), np.full(8, 20)))
    for k in range(12):
        h1 = np.array([45, 45, 45, 45, 0, 0, 0, 0])
        h2 = np.array([0, 0, 0, 0, 45, 45, 45, 45])
        snps.append(("chrX", 10_200_000 + k * 1_000_000, h1, h2))

    bundle = _make_sex_bundle(
        barcodes=bcs,
        autosome_counts=auto,
        par1_counts=par1,
        xnp_counts=xnp,
        par2_counts=par2,
        yp_counts=yp,
        yq_counts=yq,
        xist_counts=xist,
        snp_specs=snps,
    )
    # Mask helper zeros chrX_nonPAR het while keeping chr1 and chrX_PAR1 het=1
    masked_het = mask_sex_nonpar_het(bundle.het, bundle.grid.chrom, bundle.loci)
    snp_chroms = np.asarray(bundle.grid.chrom)[bundle.loci.marker]
    snp_pos = bundle.loci.position
    assert np.all(masked_het[snp_chroms == "chr1"] == 1.0)
    assert np.all(
        masked_het[(snp_chroms == "chrX") & (snp_pos <= HG38_PAR1_END)] == 1.0
    )
    assert np.all(
        masked_het[
            (snp_chroms == "chrX")
            & (snp_pos > HG38_PAR1_END)
            & (snp_pos < HG38_PAR2_START)
        ]
        == 0.0
    )

    # PreparedData automatically carries masked het=0 on chrX_nonPAR
    data = bundle.prepared()
    al_chroms = np.asarray(data.grid.chrom)[data.loci.marker[data.alleles.locus]]
    al_pos = data.loci.position[data.alleles.locus]
    nonpar_al = (
        (al_chroms == "chrX") & (al_pos > HG38_PAR1_END) & (al_pos < HG38_PAR2_START)
    )
    assert np.any(nonpar_al)
    assert np.all(data.alleles.het[nonpar_al] == 0.0)

    # Full dual inference must omit chrY, split PAR1/nonPAR/PAR2, and stay K=1 (no XCI split!)
    prep = prepared_from_bundle(bundle, kind="dual")
    res = infer(
        prep,
        reference="self",
        options=InferenceOptions(search_threads=1, likelihood_threads=1),
    )
    assert "chrY" not in set(res.calls.segments["chromosome"])
    x_segs = res.calls.segments[res.calls.segments["chromosome"] == "chrX"]
    # PAR1 and nonPAR must not be merged into a single segment
    assert any(row.end <= HG38_PAR1_END for row in x_segs.itertuples())
    assert any(row.start >= HG38_PAR1_END for row in x_segs.itertuples())
    # No XCI-induced clone split
    assert len(set(res.groups) - {0}) == 1


def test_xy_majority_loy_and_yp_par1_deletion_anchored_on_tree():
    """Majority Yp+PAR1 del + complete LOY must NOT invert into fake chrX gain."""
    rng = np.random.default_rng(123)
    # 16 XY barcodes:
    #   BC00..BC02 (3): intact Y+  (PAR1=2, Yp=1, Yq=1)
    #   BC03..BC12 (10): Yp+PAR1 del (PAR1=1, Yp=0, Yq=1) [majority, like RBL2 G6!]
    #   BC13..BC15 (3): complete LOY (PAR1=1, Yp=0, Yq=0) [like RBL2 G2-LOY!]
    bcs = [f"M{i:02d}" for i in range(16)]
    auto = rng.poisson(300.0, size=(16, 20)).astype(float)
    xnp = rng.poisson(120.0, size=(16, 12)).astype(float)
    par2 = rng.poisson(40.0, size=(16, 2)).astype(float)

    par1 = np.zeros((16, 6))
    par1[:3] = rng.poisson(120.0, size=(3, 6))  # 2 copies (X+Y)
    par1[3:] = rng.poisson(60.0, size=(13, 6))  # 1 copy (X only)

    yp = np.zeros((16, 2))
    yp[:3] = rng.poisson([500.0, 80.0], size=(3, 2))  # intact Yp
    yp[3:] = rng.poisson(1.0, size=(13, 2))  # deleted Yp

    yq = np.zeros((16, 4))
    yq[:13] = rng.poisson([60.0, 50.0, 90.0, 120.0], size=(13, 4))  # intact Yq
    yq[13:] = rng.poisson(1.0, size=(3, 4))  # complete LOY

    bundle = _make_sex_bundle(
        barcodes=bcs,
        autosome_counts=auto,
        par1_counts=par1,
        xnp_counts=xnp,
        par2_counts=par2,
        yp_counts=yp,
        yq_counts=yq,
        xist_counts=np.zeros(16),
        library_size=200_000.0,
    )
    prep = prepared_from_bundle(bundle, kind="counts")

    # Self-reference must anchor Yp+PAR1 to the 3 intact barcodes (NOT the 10 deleted ones!)
    self_ref = cohort_self_reference(prep)
    # RPS4Y1 (~500 / 200k = 2.5e-3) should be close to intact level, not dragged to 0.5e-3
    assert self_ref["ENSG00000129824"] > 1.5e-3
    # PAR1 gene (~120 / 200k = 6e-4) should be anchored to 2-copy intact level (> 4.5e-4)
    assert self_ref["ENSG00000200000"] > 4.5e-4

    res = infer(
        prep,
        reference="self",
        options=InferenceOptions(search_threads=1, likelihood_threads=1),
    )
    # chrY must stay IN segments and on the clone tree
    segs = res.calls.segments
    assert "chrY" in set(segs["chromosome"])
    y_segs = segs[segs["chromosome"] == "chrY"]
    # Yp and Yq must be partitioned at chrY centromere
    assert any(row.end < 10_300_000 for row in y_segs.itertuples())
    assert any(row.start >= 10_300_000 for row in y_segs.itertuples())

    # All three clones (Y+, Yp+PAR1 del, LOY) must be separated
    g = res.groups
    assert len(set(g[:3])) == 1 and g[0] > 0
    assert len(set(g[3:13])) == 1 and g[3] > 0
    assert len(set(g[13:])) == 1 and g[13] > 0
    assert len({int(g[0]), int(g[3]), int(g[13])}) == 3

    cs = call_clone_states(res)
    tbl = cs.table()
    g_yplus, g_ypdel, g_loy = int(g[0]), int(g[3]), int(g[13])

    def _state_for(group_id: int, chrom: str, region_kind: str) -> str:
        sub = tbl[tbl["group"] == group_id]
        matches = [
            str(row.state)
            for row in sub.itertuples()
            if row.chromosome == chrom
            and sex_region_kind(row.chromosome, row.start, row.end) == region_kind
        ]
        assert len(matches) >= 1 and len(set(matches)) == 1
        return matches[0]

    # PAR1 is diploid: intact = "2" (NOT "3" fake gain!), Yp+PAR1 del & LOY = "1" (loss!)
    assert _state_for(g_yplus, "chrX", "chrX_PAR1") == "2"
    assert _state_for(g_ypdel, "chrX", "chrX_PAR1") == "1"
    assert _state_for(g_loy, "chrX", "chrX_PAR1") == "1"

    # Yp & Yq are haploid 1N: intact = "1", deleted = "0"
    assert _state_for(g_yplus, "chrY", "chrYp") == "1"
    assert _state_for(g_ypdel, "chrY", "chrYp") == "0"
    assert _state_for(g_loy, "chrY", "chrYp") == "0"

    assert _state_for(g_yplus, "chrY", "chrYq") == "1"
    assert _state_for(g_ypdel, "chrY", "chrYq") == "1"
    assert _state_for(g_loy, "chrY", "chrYq") == "0"

    # Exported events_table() must also use physical haploid CN (0, not diploid 1)
    events = res.calls.events_table()
    yq_ev = events[(events["chromosome"] == "chrY") & (events["start"] >= 10_300_000)]
    assert len(yq_ev) == 1
    assert int(yq_ev["copy_number"].iloc[0]) == 0
    assert str(yq_ev["state_label"].iloc[0]) == "0"
    assert yq_ev["major_copy_number"].iloc[0] is None or np.isnan(
        yq_ev["major_copy_number"].iloc[0]
    )
    assert set(yq_ev["carriers"].iloc[0]) == {"M13", "M14", "M15"}

    yp_ev = events[(events["chromosome"] == "chrY") & (events["end"] < 10_300_000)]
    assert len(yp_ev) == 1
    assert int(yp_ev["copy_number"].iloc[0]) == 0
    assert str(yp_ev["state_label"].iloc[0]) == "0"
    yp_asg = res.calls.assignments_table()
    yp_asg = yp_asg[yp_asg["event_id"] == yp_ev["event_id"].iloc[0]]
    assert set(yp_asg[yp_asg["status"] == "absent"]["barcode"]) == {"M00", "M01", "M02"}
    assert (
        yp_asg[yp_asg["barcode"].isin({f"M{i:02d}" for i in range(3, 16)})][
            "local_log_bf_vs_best_other"
        ]
        > 0
    ).all()

    par1_ev = events[
        (events["chromosome"] == "chrX") & (events["end"] <= HG38_PAR1_END)
    ]
    assert len(par1_ev) == 1
    assert int(par1_ev["copy_number"].iloc[0]) == 1
    assert str(par1_ev["state_label"].iloc[0]) == "1"
    assert set(par1_ev["carriers"].iloc[0]) == {f"M{i:02d}" for i in range(3, 16)}

    # Plotting must succeed with haploid tiles
    fig = plot_clone_states(cs, layout="regions")
    assert fig is not None
    matplotlib.pyplot.close(fig)


def test_external_female_reference_anchors_chry_only():
    """Male XY cohort against a female (zero-chrY) external ref anchors chrY only."""
    bcs = [f"M{i:02d}" for i in range(6)]
    auto = np.full((6, 10), 200.0)
    par1 = np.full((6, 4), 50.0)
    xnp = np.full((6, 6), 80.0)
    par2 = np.full((6, 2), 30.0)
    yp = np.zeros((6, 2))
    yp[:3] = [300.0, 40.0]
    yq = np.zeros((6, 4))
    yq[:3] = [40.0, 40.0, 60.0, 80.0]

    # Female external reference: matches autosomes + PAR1/PAR2, zero on chrY
    n_tot = 10 + 4 + 6 + 1 + 2 + 2 + 4
    ext_ref = np.full(n_tot, 1.0 / (2 * n_tot))
    # Zero out last 6 genes (Yp + Yq) before sorting inside _make_sex_bundle
    ext_ref[-6:] = 0.0

    bundle = _make_sex_bundle(
        barcodes=bcs,
        autosome_counts=auto,
        par1_counts=par1,
        xnp_counts=xnp,
        par2_counts=par2,
        yp_counts=yp,
        yq_counts=yq,
        xist_counts=np.zeros(6),
        ref_fractions=ext_ref,
        library_size=100_000.0,
    )
    prep = prepared_from_bundle(bundle, kind="counts")
    sex_info = infer_donor_sex(prep)
    assert sex_info.karyotype == "XY"

    # Before anchoring, chrY reference fractions are 0
    chroms = np.asarray(prep.bundle.grid.chrom)[prep.bundle.gene_markers]
    par1_orig = prep.bundle.reference_fractions[
        (chroms == "chrX") & (prep.bundle.gene_starts < HG38_PAR1_END)
    ].copy()
    assert prep.bundle.reference_fractions[chroms == "chrY"].sum() == 0.0

    patched, did_patch = anchor_external_chry_reference(prep, sex_info)
    assert did_patch
    # chrY is now anchored to Y-intact barcodes
    assert patched.bundle.reference_fractions[chroms == "chrY"].sum() > 1e-3
    # PAR1 was NOT overwritten (already diploid in female external reference)
    par1_after = patched.bundle.reference_fractions[
        (chroms == "chrX") & (patched.bundle.gene_starts < HG38_PAR1_END)
    ]
    assert np.allclose(par1_after, par1_orig, rtol=1e-2)


def test_xy_dual_par1_alleles_active_while_xnonpar_masked_and_chry_on_tree():
    """Dual XY: PAR1 keeps 1+1 vs 1+0 alleles, chrX_nonPAR SNPs masked, chrY 1N on tree."""
    rng = np.random.default_rng(321)
    # 12 XY barcodes:
    #   M00..M03 (4): Y+ intact    (PAR1=1+1, Yp=1, Yq=1)
    #   M04..M07 (4): Yp+PAR1 del  (PAR1=1+0, Yp=0, Yq=1)
    #   M08..M11 (4): complete LOY (PAR1=1+0, Yp=0, Yq=0)
    bcs = [f"M{i:02d}" for i in range(12)]
    auto = rng.poisson(250.0, size=(12, 16)).astype(float)
    xnp = rng.poisson(100.0, size=(12, 10)).astype(float)
    par2 = rng.poisson(40.0, size=(12, 2)).astype(float)

    par1 = np.zeros((12, 6))
    par1[:4] = rng.poisson(100.0, size=(4, 6))
    par1[4:] = rng.poisson(50.0, size=(8, 6))

    yp = np.zeros((12, 2))
    yp[:4] = rng.poisson([450.0, 70.0], size=(4, 2))
    yp[4:] = rng.poisson(1.0, size=(8, 2))

    yq = np.zeros((12, 4))
    yq[:8] = rng.poisson([60.0, 50.0, 90.0, 120.0], size=(8, 4))
    yq[8:] = rng.poisson(1.0, size=(4, 4))

    snps = []
    # Balanced chr1 SNPs
    for k in range(6):
        snps.append(("chr1", 1_080_000 + k * 200_000, np.full(12, 20), np.full(12, 20)))
    # PAR1 SNPs: Y+ is 20:20 (1+1), Yp+PAR1-del & LOY are 30:0 (1+0, lost Y copy!)
    for k in range(5):
        h1 = np.array([20, 20, 20, 20, 30, 30, 30, 30, 30, 30, 30, 30])
        h2 = np.array([20, 20, 20, 20, 0, 0, 0, 0, 0, 0, 0, 0])
        snps.append(("chrX", 280_000 + k * 200_000, h1, h2))
    # Adversarial noisy SNPs on chrX_nonPAR alternating within every clone (must be masked!)
    for k in range(8):
        h1 = np.array([40, 0, 40, 0, 40, 0, 40, 0, 40, 0, 40, 0])
        h2 = np.array([0, 40, 0, 40, 0, 40, 0, 40, 0, 40, 0, 40])
        snps.append(("chrX", 10_200_000 + k * 1_000_000, h1, h2))

    bundle = _make_sex_bundle(
        barcodes=bcs,
        autosome_counts=auto,
        par1_counts=par1,
        xnp_counts=xnp,
        par2_counts=par2,
        yp_counts=yp,
        yq_counts=yq,
        xist_counts=np.zeros(12),
        snp_specs=snps,
        library_size=200_000.0,
    )
    from barcodecnv.grouping.subclonal_mixture import (
        SegmentNuisanceOptions,
        SubclonalMixtureOptions,
    )

    prep = prepared_from_bundle(bundle, kind="dual")
    # Pin reference_bias_bound=0.45: with 8/12 barcodes deleted on PAR1 under
    # self-reference, a wider/unbounded N(0, 0.20^2) offset shifts the
    # unidentifiable PAR1 baseline from 1+1/1+0 to 2+1/2+0.
    res = infer(
        prep,
        reference="self",
        options=InferenceOptions(
            search_threads=1,
            likelihood_threads=1,
            grouping_options=SubclonalMixtureOptions(
                threads=1,
                nuisance=SegmentNuisanceOptions(reference_bias_bound=0.45),
            ),
        ),
    )
    g = res.groups
    assert len(set(g[:4])) == 1 and g[0] > 0
    assert len(set(g[4:8])) == 1 and g[4] > 0
    assert len(set(g[8:])) == 1 and g[8] > 0
    assert len({int(g[0]), int(g[4]), int(g[8])}) == 3

    cs = call_clone_states(res)
    tbl = cs.table()
    g_yplus, g_ypdel, g_loy = int(g[0]), int(g[4]), int(g[8])

    def _state_for(group_id: int, chrom: str, region_kind: str) -> str:
        sub = tbl[tbl["group"] == group_id]
        matches = [
            str(row.state)
            for row in sub.itertuples()
            if row.chromosome == chrom
            and sex_region_kind(row.chromosome, row.start, row.end) == region_kind
        ]
        assert len(matches) >= 1 and len(set(matches)) == 1
        return matches[0]

    # PAR1 carries full dual haplotype calls (1+1 vs 1+0)
    assert _state_for(g_yplus, "chrX", "chrX_PAR1") == "1+1"
    assert _state_for(g_ypdel, "chrX", "chrX_PAR1") == "1+0"
    assert _state_for(g_loy, "chrX", "chrX_PAR1") == "1+0"
    # chrY carries haploid 1N calls (1 vs 0) even in dual mode!
    assert _state_for(g_yplus, "chrY", "chrYp") == "1"
    assert _state_for(g_ypdel, "chrY", "chrYp") == "0"
    assert _state_for(g_loy, "chrY", "chrYp") == "0"
    assert _state_for(g_yplus, "chrY", "chrYq") == "1"
    assert _state_for(g_ypdel, "chrY", "chrYq") == "1"
    assert _state_for(g_loy, "chrY", "chrYq") == "0"


def test_sex_female_override_suppresses_chry_and_anchoring():
    """Explicit sex='female' override omits chrY and disables Yp/PAR1 anchoring."""
    rng = np.random.default_rng(77)
    bcs = [f"M{i:02d}" for i in range(10)]
    auto = rng.poisson(250.0, size=(10, 12)).astype(float)
    par1 = np.zeros((10, 5))
    par1[:2] = rng.poisson(120.0, size=(2, 5))
    par1[2:] = rng.poisson(60.0, size=(8, 5))
    xnp = rng.poisson(100.0, size=(10, 8)).astype(float)
    par2 = rng.poisson(30.0, size=(10, 2)).astype(float)
    yp = np.zeros((10, 2))
    yp[:2] = rng.poisson([500.0, 80.0], size=(2, 2))
    yq = np.zeros((10, 4))
    yq[:8] = rng.poisson([60.0, 50.0, 90.0, 120.0], size=(8, 4))

    bundle = _make_sex_bundle(
        barcodes=bcs,
        autosome_counts=auto,
        par1_counts=par1,
        xnp_counts=xnp,
        par2_counts=par2,
        yp_counts=yp,
        yq_counts=yq,
        xist_counts=np.zeros(10),
        library_size=200_000.0,
    )
    prep = prepared_from_bundle(bundle, kind="counts")
    res = infer(
        prep,
        reference="self",
        options=InferenceOptions(sex="female", search_threads=1, likelihood_threads=1),
    )
    assert res.calls.metadata["sex"]["karyotype"] == "XX"
    assert res.calls.metadata["sex"]["y_present"] is False
    assert "chrY" not in set(res.calls.segments["chromosome"])
    # Without Yp anchoring, PAR1 self-ref is whole-cohort mean (~72/200k = 3.6e-4), not 120/200k
    gids = list(res.calls.prepared.bundle.gene_ids)
    par1_ref = res.calls.prepared.bundle.reference_fractions[
        gids.index("ENSG00000200000")
    ]
    assert par1_ref < 4.5e-4


def test_clonal_yp_deletion_with_subclonal_yq_loss_graceful_fallback():
    """100% clonal Yp deletion + subclonal Yq loss must anchor Yq cleanly without errors."""
    rng = np.random.default_rng(55)
    bcs = [f"C{i:02d}" for i in range(12)]
    auto = rng.poisson(250.0, size=(12, 16)).astype(float)
    par1 = rng.poisson(60.0, size=(12, 5)).astype(float)
    xnp = rng.poisson(100.0, size=(12, 8)).astype(float)
    par2 = rng.poisson(30.0, size=(12, 2)).astype(float)
    yp = np.zeros((12, 2))  # 100% clonal Yp deletion
    yq = np.zeros((12, 4))
    yq[:6] = rng.poisson([70.0, 60.0, 100.0, 140.0], size=(6, 4))
    yq[6:] = rng.poisson(1.0, size=(6, 4))

    bundle = _make_sex_bundle(
        barcodes=bcs,
        autosome_counts=auto,
        par1_counts=par1,
        xnp_counts=xnp,
        par2_counts=par2,
        yp_counts=yp,
        yq_counts=yq,
        xist_counts=np.zeros(12),
        library_size=200_000.0,
    )
    prep = prepared_from_bundle(bundle, kind="counts")
    sex = infer_donor_sex(prep)
    assert sex.karyotype == "XY"
    assert sex.y_present is True
    assert sex.yp_intact_barcodes == ()
    assert len(sex.yq_intact_barcodes) == 6

    res = infer(
        prep,
        reference="self",
        options=InferenceOptions(search_threads=1, likelihood_threads=1),
    )
    g = res.groups
    assert len(set(g[:6])) == 1 and g[0] > 0
    assert len(set(g[6:])) == 1 and g[6] > 0
    assert int(g[0]) != int(g[6])

    cs = call_clone_states(res)
    tbl = cs.table()
    yq_pos = tbl[
        (tbl["group"] == int(g[0]))
        & (tbl["chromosome"] == "chrY")
        & (tbl["start"] >= 10_300_000)
    ]
    yq_neg = tbl[
        (tbl["group"] == int(g[6]))
        & (tbl["chromosome"] == "chrY")
        & (tbl["start"] >= 10_300_000)
    ]
    assert (yq_pos["state"] == "1").all()
    assert (yq_neg["state"] == "0").all()


def test_compose_snapshot_round_trip_and_cli_sex_flag(tmp_path):
    """Snapshot save/load preserves sex metadata, haploid labels, and clonal_bound_sensitive."""
    from barcodecnv import compose_clone_states, infer_clonal_profile, load_result
    from barcodecnv.cli import parser as cli_parser

    # CLI flag validation
    p = cli_parser()
    for val in ("auto", "male", "female"):
        ns = p.parse_args(
            ["infer", "dummy.h5", "--out", str(tmp_path / f"cli_{val}"), "--sex", val]
        )
        assert ns.sex == val

    rng = np.random.default_rng(19)
    bcs = [f"S{i:02d}" for i in range(10)]
    auto = rng.poisson(250.0, size=(10, 16)).astype(float)
    par1 = np.zeros((10, 5))
    par1[:4] = rng.poisson(110.0, size=(4, 5))
    par1[4:] = rng.poisson(55.0, size=(6, 5))
    xnp = rng.poisson(100.0, size=(10, 8)).astype(float)
    par2 = rng.poisson(35.0, size=(10, 2)).astype(float)
    yp = np.zeros((10, 2))
    yp[:4] = rng.poisson([450.0, 70.0], size=(4, 2))
    yp[4:] = rng.poisson(1.0, size=(6, 2))
    yq = rng.poisson([60.0, 50.0, 90.0, 120.0], size=(10, 4)).astype(float)

    bundle = _make_sex_bundle(
        barcodes=bcs,
        autosome_counts=auto,
        par1_counts=par1,
        xnp_counts=xnp,
        par2_counts=par2,
        yp_counts=yp,
        yq_counts=yq,
        xist_counts=np.zeros(10),
        library_size=200_000.0,
    )
    prep = prepared_from_bundle(bundle, kind="counts")
    res = infer(
        prep,
        reference="self",
        options=InferenceOptions(search_threads=1, likelihood_threads=1),
    )
    cp = infer_clonal_profile(prep, reference="none")
    comp = compose_clone_states(res, clonal_profile=cp)

    assert "clonal_bound_sensitive" in comp.table().columns
    out_dir = tmp_path / "composed_out"
    comp.save(out_dir)
    loaded = load_result(out_dir)
    assert loaded.clone_states.metadata["sex_karyotype"] == "XY"
    assert (
        loaded.clonal_profile.metadata["trunc_norm_active_bounds"]
        == cp.metadata["trunc_norm_active_bounds"]
    )
    assert "clonal_bound_sensitive" in loaded.table().columns
    assert loaded.table().equals(comp.table())


def test_masked_chrx_nonpar_reads_invariant_for_calibration_and_clonal_hmm():
    """Blocker 2: flipping chrX_nonPAR reads must not move allele_logit_bias or clonal chrX."""
    from barcodecnv import infer_clonal_profile
    from barcodecnv.calling.model import estimate_parameters
    from barcodecnv.prep.measured_alleles import MeasuredAlleles

    rng = np.random.default_rng(2026)
    bcs = [f"F{i:02d}" for i in range(6)]
    auto = rng.poisson(200.0, size=(6, 16)).astype(float)
    par1 = rng.poisson(60.0, size=(6, 4)).astype(float)
    xnp = rng.poisson(120.0, size=(6, 14)).astype(float)
    par2 = rng.poisson(40.0, size=(6, 2)).astype(float)
    yp = np.zeros((6, 2))
    yq = np.zeros((6, 4))
    xist = np.full(6, 20.0)

    def _build(monoallelic_x: bool):
        snps = []
        # Balanced autosome SNPs
        for k in range(10):
            snps.append(
                ("chr1", 1_080_000 + k * 200_000, np.full(6, 20), np.full(6, 20))
            )
        # Balanced PAR1 SNPs
        for k in range(3):
            snps.append(("chrX", 280_000 + k * 200_000, np.full(6, 20), np.full(6, 20)))
        # chrX_nonPAR SNPs: either balanced 25:25 or strongly monoallelic 50:0
        for k in range(12):
            h1 = np.full(6, 50 if monoallelic_x else 25)
            h2 = np.full(6, 0 if monoallelic_x else 25)
            snps.append(("chrX", 10_200_000 + k * 1_000_000, h1, h2))

        bundle = _make_sex_bundle(
            barcodes=bcs,
            autosome_counts=auto,
            par1_counts=par1,
            xnp_counts=xnp,
            par2_counts=par2,
            yp_counts=yp,
            yq_counts=yq,
            xist_counts=xist,
            snp_specs=snps,
        )
        # Attach MeasuredAlleles containing both chr1 and chrX_nonPAR sites (8-field VCF tuples)
        recs = [
            ("chr1", str(1_080_000 + k * 200_000), ".", "A", "G", ".", "PASS", ".")
            for k in range(10)
        ] + [
            ("chrX", str(10_200_000 + k * 1_000_000), ".", "C", "T", ".", "PASS", ".")
            for k in range(12)
        ]
        ref_m = np.vstack(
            [np.full((10, 6), 20), np.full((12, 6), 50 if monoallelic_x else 25)]
        )
        alt_m = np.vstack(
            [np.full((10, 6), 20), np.full((12, 6), 0 if monoallelic_x else 25)]
        )
        ma = MeasuredAlleles(
            cell_ids=bundle.cell_ids,
            records=tuple(recs),
            ref=csc_matrix(ref_m),
            alt=csc_matrix(alt_m),
        )
        prep = prepared_from_bundle(bundle, kind="dual")
        prep.measured_alleles = ma
        return prep

    p_bal = _build(False)
    p_mono = _build(True)

    # 1. Global allele calibration must be bit-for-bit identical (bias == 0.0)
    par_bal = estimate_parameters(p_bal.bundle.prepared())
    par_mono = estimate_parameters(p_mono.bundle.prepared())
    assert par_bal.allele_logit_bias == 0.0
    assert par_mono.allele_logit_bias == 0.0

    # 2. Clonal HMM chrX calls & allelic_status must be identical
    cp_bal = infer_clonal_profile(p_bal, reference="none")
    cp_mono = infer_clonal_profile(p_mono, reference="none")
    x_bal = cp_bal.segments[cp_bal.segments["chromosome"] == "chrX"]
    x_mono = cp_mono.segments[cp_mono.segments["chromosome"] == "chrX"]
    assert list(x_bal["state"]) == list(x_mono["state"])
    assert list(x_bal["allelic_status"]) == list(x_mono["allelic_status"])


def test_haploid_dosage_support_summing_plot_colours_and_chry_gap():
    """Blocker 3 + plot colour/label parity + chrY max_gap_bp preservation."""
    from barcodecnv import SharedBoundaryOptions, TotalCNModel3States
    from barcodecnv.calling.model import Parameters, depth_emissions
    from barcodecnv.calling.shared_boundaries import _blocks
    from barcodecnv.core.haploid import aggregate_haploid_posterior

    # 1. Posterior mass summing across internal states sharing a haploid label
    probs = np.array([0.35, 0.45, 0.10, 0.05, 0.03, 0.02])
    raw_labels = ("0+0", "1+0", "1+1", "2+0", "2+1", "5+1")
    lbl, sup, grouped = aggregate_haploid_posterior(probs, raw_labels)
    assert lbl == "0"
    assert np.isclose(sup, 0.80)
    assert np.isclose(grouped["1"], 0.15)

    # 2. Haploid chrX_nonPAR uses 1N folds (0.05, 1.0, 2.0) in XY/X0, 2N folds in XX
    bcs = ["B0", "B1"]
    bundle = _make_sex_bundle(
        barcodes=bcs,
        autosome_counts=np.full((2, 6), 200.0),
        par1_counts=np.full((2, 4), 100.0),
        xnp_counts=np.array([[200.0] * 6, [10.0] * 6]),  # B1 = 0.05x (haploid loss)
        par2_counts=np.full((2, 2), 50.0),
        yp_counts=np.array([[400.0, 60.0], [400.0, 60.0]]),
        yq_counts=np.full((2, 4), 80.0),
        xist_counts=np.zeros(2),
        ref_fractions=np.full(6 + 4 + 6 + 1 + 2 + 2 + 4, 200.0 / 200_000.0),
        library_size=200_000.0,
    )
    model3 = TotalCNModel3States()
    params = Parameters(alpha=0.05, mu=0.0)
    em_xy = depth_emissions(bundle.prepared(sex_karyotype="XY"), params, model3)
    em_xx = depth_emissions(bundle.prepared(sex_karyotype="XX"), params, model3)
    # Locate chrX_nonPAR markers
    chroms = np.asarray(bundle.grid.chrom)
    starts = np.asarray(bundle.grid.start)
    xnp_m = np.flatnonzero(
        (chroms == "chrX") & (starts >= 10_000_000) & (starts < 70_000_000)
    )
    # For B1 (count=10, expected=200 -> 0.05x), XY haploid fold 0.05 scores MUCH higher than XX diploid fold 0.50!
    assert em_xy[1, xnp_m, 0].sum() > em_xx[1, xnp_m, 0].sum() + 50.0

    # 3. chrY respects explicit chry_max_gap_bp alongside centromere arm split
    data_xy = bundle.prepared(sex_karyotype="XY")
    blocks_10m = [
        ix
        for ix in _blocks(
            data_xy, None, SharedBoundaryOptions(chry_max_gap_bp=10_000_000)
        )
        if data_xy.grid.chrom[ix[0]] == "chrY"
    ]
    blocks_5m = [
        ix
        for ix in _blocks(
            data_xy, None, SharedBoundaryOptions(chry_max_gap_bp=5_000_000)
        )
        if data_xy.grid.chrom[ix[0]] == "chrY"
    ]
    # 10 Mb keeps Yp (1) + Yq (1) = 2 blocks; 5 Mb splits Yq across the 7.1 Mb UTY->EIF1AY gap = 3 blocks!
    assert len(blocks_10m) == 2
    assert len(blocks_5m) == 3

    # 4. Plot colours match physical haploid copy number (CN 1 -> CN1 colour, CN 0 -> CN0 colour)
    rng = np.random.default_rng(101)
    bcs12 = [f"P{i:02d}" for i in range(12)]
    yp12 = np.zeros((12, 2))
    yp12[:6] = rng.poisson([450.0, 70.0], size=(6, 2))
    yp12[6:] = rng.poisson(1.0, size=(6, 2))
    b_plot = _make_sex_bundle(
        barcodes=bcs12,
        autosome_counts=rng.poisson(250.0, size=(12, 16)).astype(float),
        par1_counts=np.vstack([rng.poisson(120.0, (6, 5)), rng.poisson(60.0, (6, 5))]),
        xnp_counts=rng.poisson(100.0, size=(12, 8)).astype(float),
        par2_counts=rng.poisson(30.0, size=(12, 2)).astype(float),
        yp_counts=yp12,
        yq_counts=rng.poisson([60.0, 50.0, 90.0, 120.0], size=(12, 4)).astype(float),
        xist_counts=np.zeros(12),
        library_size=200_000.0,
    )
    res_p = infer(
        prepared_from_bundle(b_plot, kind="counts"),
        reference="self",
        options=InferenceOptions(search_threads=1, likelihood_threads=1),
    )
    cs_p = call_clone_states(res_p)
    fig = plot_clone_states(cs_p, layout="regions")
    mesh = fig.axes[0].collections[0]
    arr = np.asarray(mesh.get_array()).reshape(len(cs_p.groups), -1)
    # Every text tile on axes[0] must numerically equal the plotted CN array value!
    texts = [t.get_text() for t in fig.axes[0].texts]
    assert len(texts) == arr.size
    for txt, val in zip(texts, arr.ravel()):
        assert int(txt) == int(round(val))
    matplotlib.pyplot.close(fig)


def test_haploid_exports_clone_composition_and_upper_catalogues():
    """Astra Review 3: physical haploid CN consistency across exports, composition, and CN0-6 catalogues."""
    from barcodecnv.calling.clonal_hmm import ClonalProfileResult
    from barcodecnv.calling.model import HaplotypeCNModelLarge
    from barcodecnv.calling.total_cn import TotalCNModel6States
    from barcodecnv.core.haploid import (
        aggregate_haploid_posterior,
        format_haploid_state_label,
        haploid_depth_folds,
        haploid_physical_cn,
        haploid_state_physical_cns,
    )
    from barcodecnv.grouping.compose import compose_clone_states

    # 1. Single source of truth across TotalCNModel6States (CN0-5) & HaplotypeCNModelLarge (CN0-6)
    for model in (TotalCNModel6States(), HaplotypeCNModelLarge()):
        phys = haploid_state_physical_cns(model.states, baseline_ploidy=2)
        folds = haploid_depth_folds(model.depth_folds, baseline_ploidy=2)
        for st, cn_p, f_h in zip(model.states, phys, folds):
            raw = int(st.total_cn)
            assert int(cn_p) == haploid_physical_cn(raw, baseline_ploidy=2)
            lbl = format_haploid_state_label(
                f"{st.h1}+{st.h2}" if hasattr(st, "h1") else str(raw)
            )
            assert int(lbl) == int(cn_p)
            expected_fold = 0.05 if cn_p == 0 else float(cn_p)
            assert np.isclose(f_h, expected_fold)
            if raw == 3:
                assert cn_p == 2 and lbl == "2" and np.isclose(f_h, 2.0)
            if raw >= 4:
                assert cn_p == 3 and lbl == "3" and np.isclose(f_h, 3.0)

    # Posterior mass on CN4 + CN5 aggregates cleanly under physical CN "3"
    lbl_hi, sup_hi, grp_hi = aggregate_haploid_posterior(
        np.array([0.05, 0.05, 0.10, 0.15, 0.35, 0.30]),
        ("0", "1", "2", "3", "4", "5"),
    )
    assert lbl_hi == "3"
    assert np.isclose(sup_hi, 0.65)
    assert np.isclose(grp_hi["2"], 0.15)

    # 2. Barcode, gene, and split-piece clone composition on intact haploid chrY (RPS4Y1)
    rng = np.random.default_rng(77)
    bcs = [f"M{i:02d}" for i in range(12)]
    yp = np.zeros((12, 2))
    yp[:6] = rng.poisson([500.0, 80.0], size=(6, 2))  # intact Yp
    yp[6:] = rng.poisson(1.0, size=(6, 2))  # deleted Yp
    bundle = _make_sex_bundle(
        barcodes=bcs,
        autosome_counts=rng.poisson(250.0, size=(12, 16)).astype(float),
        par1_counts=np.vstack([rng.poisson(120.0, (6, 5)), rng.poisson(60.0, (6, 5))]),
        xnp_counts=rng.poisson(100.0, size=(12, 8)).astype(float),
        par2_counts=rng.poisson(30.0, size=(12, 2)).astype(float),
        yp_counts=yp,
        yq_counts=rng.poisson([60.0, 50.0, 90.0, 120.0], size=(12, 4)).astype(float),
        xist_counts=np.zeros(12),
        library_size=200_000.0,
    )
    res = infer(
        prepared_from_bundle(bundle, kind="counts"),
        reference="self",
        options=InferenceOptions(search_threads=1, likelihood_threads=1),
    )

    # Barcode export: intact M00 RPS4Y1 must report expected_total_cn ~ 1.0 (not ~ 2.0!)
    bc_tbl = res.calls.barcode_cn_table()
    m00_rps = bc_tbl[
        (bc_tbl["barcode"] == "M00") & (bc_tbl["gene"] == "ENSG00000129824")
    ]
    assert len(m00_rps) == 1
    assert 0.85 <= float(m00_rps["expected_total_cn"].iloc[0]) <= 1.15
    m11_rps = bc_tbl[
        (bc_tbl["barcode"] == "M11") & (bc_tbl["gene"] == "ENSG00000129824")
    ]
    assert (
        float(m11_rps["expected_total_cn"].iloc[0])
        < float(m00_rps["expected_total_cn"].iloc[0]) - 0.20
    )

    # Gene export: intact M00 RPS4Y1 must report regional_expected_total_cn ~ 1.0 and state "1"
    import pandas as pd

    genes_df = pd.DataFrame(
        {
            "gene_id": list(bundle.gene_ids),
            "gene_name": list(bundle.gene_ids),
            "chromosome": [bundle.grid.chrom[m] for m in bundle.gene_markers],
            "start": bundle.gene_starts,
            "end": bundle.gene_ends,
        }
    )
    gene_tbl = res.calls.gene_cn_table(genes_df)
    m00_gene = gene_tbl[
        (gene_tbl["barcode"] == "M00") & (gene_tbl["gene"] == "ENSG00000129824")
    ]
    assert len(m00_gene) == 1
    assert str(m00_gene["posterior_state"].iloc[0]) == "1"
    assert 0.85 <= float(m00_gene["regional_expected_total_cn"].iloc[0]) <= 1.15

    # Clone composition: splitting a haploid chrY segment across a clonal HMM breakpoint
    # must carry resolved karyotype and emit haploid physical labels ("0"/"1"), never "2".
    yp_seg = res.calls.segments[
        (res.calls.segments["chromosome"] == "chrY")
        & (res.calls.segments["end"] < 10_300_000)
    ].iloc[0]
    mid = (int(yp_seg["start"]) + int(yp_seg["end"])) // 2
    clonal_df = pd.DataFrame(
        [
            {
                "chromosome": "chrY",
                "start": int(yp_seg["start"]),
                "end": mid,
                "state": "neutral",
                "expected_fold": 1.0,
                "posterior_support": 0.99,
                "caveat": "",
                "ancestral_supported": True,
                "allelic_status": "unavailable",
                "bound_sensitive": False,
            },
            {
                "chromosome": "chrY",
                "start": mid,
                "end": int(yp_seg["end"]),
                "state": "neutral",
                "expected_fold": 1.0,
                "posterior_support": 0.99,
                "caveat": "",
                "ancestral_supported": True,
                "allelic_status": "unavailable",
                "bound_sensitive": False,
            },
        ]
    )
    cp = ClonalProfileResult(
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        kind="counts",
        segments=clonal_df,
        metadata={"sex": res.calls.metadata.get("sex", {})},
    )
    composed = compose_clone_states(
        res, clonal_profile=cp, anchor_subclonal_to_clonal=False
    )
    yp_rows = composed.composed[
        (composed.composed["chromosome"] == "chrY")
        & (composed.composed["end"] <= int(yp_seg["end"]))
    ]
    assert len(yp_rows) >= 2 * len(
        set(res.groups) - {0}
    )  # actually split into 2 pieces
    assessed_states = set(yp_rows["state"].dropna().astype(str))
    assert assessed_states == {"0", "1"}, (
        f"expected haploid labels {{'0', '1'}}, got {assessed_states}"
    )


def test_haploid_events_table_pools_multiple_internal_states_for_dual_and_6state():
    """Astra Final Review #1: haploid events pool internal states (CN0/CN1 or 0+0/1+0 -> physical CN 0)."""
    from barcodecnv.calling.total_cn import TotalCNModel6States

    rng = np.random.default_rng(404)
    bcs = [f"M{i:02d}" for i in range(12)]
    auto = rng.poisson(250.0, size=(12, 16)).astype(float)
    xnp = rng.poisson(100.0, size=(12, 8)).astype(float)
    par1 = np.vstack([rng.poisson(120.0, (4, 5)), rng.poisson(60.0, (8, 5))])
    par2 = rng.poisson(40.0, size=(12, 2)).astype(float)
    yp = np.zeros((12, 2))
    yp[:4] = rng.poisson([450.0, 70.0], size=(4, 2))
    yp[4:] = rng.poisson(1.0, size=(8, 2))
    yq = np.zeros((12, 4))
    yq[:8] = rng.poisson([60.0, 50.0, 90.0, 120.0], size=(8, 4))
    yq[8:] = rng.poisson(1.0, size=(4, 4))

    snps = [
        ("chr1", 1_080_000 + k * 200_000, np.full(12, 20), np.full(12, 20))
        for k in range(4)
    ]
    for k in range(4):
        h1 = np.array([20] * 4 + [30] * 8)
        h2 = np.array([20] * 4 + [0] * 8)
        snps.append(("chrX", 280_000 + k * 200_000, h1, h2))

    bundle_counts = _make_sex_bundle(
        barcodes=bcs,
        autosome_counts=auto,
        par1_counts=par1,
        xnp_counts=xnp,
        par2_counts=par2,
        yp_counts=yp,
        yq_counts=yq,
        xist_counts=np.zeros(12),
        library_size=200_000.0,
    )
    bundle_dual = _make_sex_bundle(
        barcodes=bcs,
        autosome_counts=auto,
        par1_counts=par1,
        xnp_counts=xnp,
        par2_counts=par2,
        yp_counts=yp,
        yq_counts=yq,
        xist_counts=np.zeros(12),
        snp_specs=snps,
        library_size=200_000.0,
    )

    # 1. TotalCNModel6States (CN0 and CN1 both map to physical haploid CN 0)
    res_6 = infer(
        prepared_from_bundle(bundle_counts, kind="counts"),
        reference="self",
        model=TotalCNModel6States(),
        options=InferenceOptions(
            search_threads=1,
            likelihood_threads=1,
        ),
    )
    ev6 = res_6.calls.events_table()
    yq6 = ev6[(ev6["chromosome"] == "chrY") & (ev6["start"] >= 10_300_000)]
    assert len(yq6) == 1
    assert int(yq6["copy_number"].iloc[0]) == 0
    assert str(yq6["state_label"].iloc[0]) == "0"
    assert set(yq6["carriers"].iloc[0]) == {"M08", "M09", "M10", "M11"}

    # 2. Dual HaplotypeCNModel1 (0+0, 1+0, 0+1 all map to physical haploid CN 0)
    res_d = infer(
        prepared_from_bundle(bundle_dual, kind="dual"),
        reference="self",
        options=InferenceOptions(search_threads=1, likelihood_threads=1),
    )
    evd = res_d.calls.events_table()
    yqd = evd[(evd["chromosome"] == "chrY") & (evd["start"] >= 10_300_000)]
    assert len(yqd) == 1
    assert int(yqd["copy_number"].iloc[0]) == 0
    assert str(yqd["state_label"].iloc[0]) == "0"
    assert yqd["major_copy_number"].iloc[0] is None or np.isnan(
        yqd["major_copy_number"].iloc[0]
    )
    assert yqd["minor_copy_number"].iloc[0] is None or np.isnan(
        yqd["minor_copy_number"].iloc[0]
    )
    assert set(yqd["carriers"].iloc[0]) == {"M08", "M09", "M10", "M11"}


def test_cell_assignment_excludes_chrx_nonpar_and_chry_snps_even_when_min_het_zero():
    """Astra Final Review #2: cell assignment excludes non-PAR chrX & chrY SNPs even at min_het=0."""
    from dataclasses import replace

    import pandas as pd

    from barcodecnv.calling.model import HaplotypeCNModel1, Parameters
    from barcodecnv.calling.shared_boundary_result import SharedBoundaryResult
    from barcodecnv.cells.cell_assignment import (
        CellAssignmentOptions,
        prepare_cell_assignment,
    )
    from barcodecnv.cells.cell_evidence import PreparedCellEvidence
    from barcodecnv.grouping.grouping_result import DualCloneGroupingResult
    from barcodecnv.io.expression import ExpressionInput
    from barcodecnv.prep.measured_alleles import DerivedAlleles, MeasuredAlleles

    # 1 retained PAR1 SNP (1 Mb) + 6 non-PAR chrX SNPs (3..18 Mb) + 1 chrY SNP
    snp_specs = [
        ("chrX", 1_000_000),  # PAR1 -> MUST be retained
        ("chrX", 3_000_000),  # non-PAR -> MUST be excluded
        ("chrX", 6_000_000),
        ("chrX", 9_000_000),
        ("chrX", 12_000_000),
        ("chrX", 15_000_000),
        ("chrX", 18_000_000),
        ("chrY", 14_000_000),  # chrY -> MUST be excluded
    ]
    n_snps = len(snp_specs)
    # 3 genes: chrX PAR1, chrX non-PAR, chrY
    grid_chrom = np.array(
        ["chrX", "chrX", "chrX"] + [c for c, _ in snp_specs[1:7]] + ["chrY", "chrY"]
    )
    grid_start = np.array(
        [
            500_000,
            1_000_000,
            5_000_000,
            3_000_000,
            6_000_000,
            9_000_000,
            12_000_000,
            15_000_000,
            18_000_000,
            13_500_000,
            14_000_000,
        ],
        dtype=np.int64,
    )
    # Sort markers in genomic coordinate order
    chrom_ord = {"chrX": 0, "chrY": 1}
    raw_items = [
        ("chrX", 500_000, 510_000, "gene", 0),
        ("chrX", 5_000_000, 5_010_000, "gene", 1),
        ("chrY", 13_500_000, 13_510_000, "gene", 2),
    ] + [(c, p, p, "snp", i) for i, (c, p) in enumerate(snp_specs)]
    raw_items.sort(key=lambda t: (chrom_ord[t[0]], t[1], 0 if t[3] == "gene" else 1))
    grid_chrom = np.array([t[0] for t in raw_items])
    grid_start = np.array([t[1] for t in raw_items], dtype=np.int64)
    grid_end = np.array([t[2] for t in raw_items], dtype=np.int64)
    gene_markers = np.empty(3, dtype=np.int64)
    snp_markers = np.empty(n_snps, dtype=np.int64)
    for mi, (_, _, _, kind, idx) in enumerate(raw_items):
        if kind == "gene":
            gene_markers[idx] = mi
        else:
            snp_markers[idx] = mi

    grid = Grid(grid_chrom, grid_start, grid_end)
    loci = Loci(
        marker=snp_markers,
        position=np.array([p for _, p in snp_specs], dtype=np.int64),
        genetic_cm=np.array([p / 1e6 for _, p in snp_specs], dtype=float),
    )
    records = tuple((c, str(p), ".", "A", "G", ".", ".", ".") for c, p in snp_specs)
    cell_ids = ("C1", "C2", "C3", "C4")
    par1_ref = np.array([25, 25, 4, 4], dtype=np.int64)
    par1_alt = np.array([4, 4, 25, 25], dtype=np.int64)

    def _run(excluded_ref: list[int], excluded_alt: list[int], *, min_het: float):
        ref_mat = np.vstack(
            [par1_ref] + [np.array(excluded_ref, dtype=np.int64)] * (n_snps - 1)
        )
        alt_mat = np.vstack(
            [par1_alt] + [np.array(excluded_alt, dtype=np.int64)] * (n_snps - 1)
        )
        # On disk, cb.het and derivation.het both carry original het=1.0 (sex masking
        # zeros non-PAR chrX & chrY het in prepared() at calling time, so cell assignment
        # must enforce the same sex-chromosome exclusion even at min_het=0).
        het_arr = np.ones(n_snps, dtype=float)
        cb = CellBundle(
            grid=grid,
            gene_ids=("G_PAR1", "G_XNP", "G_Y"),
            gene_markers=gene_markers,
            cell_ids=cell_ids,
            barcode_labels=("B1", "B1", "B2", "B2"),
            libraries=np.array([1000.0, 1000.0, 1000.0, 1000.0]),
            reference_fractions=np.array([0.01, 0.01, 0.01]),
            expression=csc_matrix(np.full((3, 4), 10, dtype=np.int64)),
            loci=loci,
            h1=csc_matrix(ref_mat),
            h2=csc_matrix(alt_mat),
            het=het_arr,
            gene_starts=np.array([500_000, 5_000_000, 13_500_000], dtype=np.int64),
            gene_ends=np.array([510_000, 5_010_000, 13_510_000], dtype=np.int64),
        )
        measured = MeasuredAlleles(
            cell_ids=cell_ids,
            records=records,
            ref=csc_matrix(ref_mat),
            alt=csc_matrix(alt_mat),
        )
        derivation = DerivedAlleles(
            source_rows=np.arange(n_snps, dtype=np.int64),
            h1_is_alt=np.zeros(n_snps, dtype=bool),
            het=np.ones(n_snps, dtype=float),
            het_source=tuple(["phased"] * n_snps),
        )
        prep = replace(
            prepared_from_bundle(cb, kind="dual", genome="hg38"),
            measured_alleles=measured,
            allele_derivation=derivation,
        )
        model = HaplotypeCNModel1()
        probs = np.zeros((2, len(grid), len(model.states)))
        probs[:, :, 0] = 1.0
        chrx_ix = tuple(int(i) for i in np.flatnonzero(grid_chrom == "chrX"))
        chry_ix = tuple(int(i) for i in np.flatnonzero(grid_chrom == "chrY"))
        boundaries = pd.DataFrame(
            [
                dict(
                    boundary_id="D001.B000",
                    block="D001",
                    chromosome="chrX",
                    coordinate=400_000,
                    kind="assessment_limit",
                    gap_start=400_000,
                    gap_end=400_000,
                    support_intervals=(),
                    removal_gain=np.nan,
                    barcode_removal_log_bf=(),
                ),
                dict(
                    boundary_id="D001.B001",
                    block="D001",
                    chromosome="chrX",
                    coordinate=20_000_000,
                    kind="assessment_limit",
                    gap_start=20_000_000,
                    gap_end=20_000_000,
                    support_intervals=(),
                    removal_gain=np.nan,
                    barcode_removal_log_bf=(),
                ),
                dict(
                    boundary_id="D002.B000",
                    block="D002",
                    chromosome="chrY",
                    coordinate=13_000_000,
                    kind="assessment_limit",
                    gap_start=13_000_000,
                    gap_end=13_000_000,
                    support_intervals=(),
                    removal_gain=np.nan,
                    barcode_removal_log_bf=(),
                ),
                dict(
                    boundary_id="D002.B001",
                    block="D002",
                    chromosome="chrY",
                    coordinate=15_000_000,
                    kind="assessment_limit",
                    gap_start=15_000_000,
                    gap_end=15_000_000,
                    support_intervals=(),
                    removal_gain=np.nan,
                    barcode_removal_log_bf=(),
                ),
            ]
        )
        segments = pd.DataFrame(
            [
                dict(
                    segment_id="D001.S001",
                    block="D001",
                    chromosome="chrX",
                    start=400_000,
                    end=20_000_000,
                    left_boundary="D001.B000",
                    right_boundary="D001.B001",
                    marker_indices=chrx_ix,
                ),
                dict(
                    segment_id="D002.S001",
                    block="D002",
                    chromosome="chrY",
                    start=13_000_000,
                    end=15_000_000,
                    left_boundary="D002.B000",
                    right_boundary="D002.B001",
                    marker_indices=chry_ix,
                ),
            ]
        )
        calls = SharedBoundaryResult(
            prepared=prep,
            model=model,
            parameters=Parameters(alpha=0.05),
            probabilities=probs,
            assessed=np.ones(len(grid), dtype=bool),
            boundaries=boundaries,
            profiles=pd.DataFrame(
                columns=[
                    "boundary_id",
                    "cut_index",
                    "gap_start",
                    "gap_end",
                    "score_drop",
                    "in_support",
                ]
            ),
            segments=segments,
            events=pd.DataFrame(
                columns=[
                    "event_id",
                    "block",
                    "chromosome",
                    "start",
                    "end",
                    "copy_number",
                    "left_boundary",
                    "right_boundary",
                    "left_censored",
                    "right_censored",
                    "carriers",
                    "carrier_count",
                    "sharing",
                ]
            ),
            assignments=pd.DataFrame(
                columns=[
                    "event_id",
                    "barcode",
                    "event_probability",
                    "local_log_bf_vs_best_other",
                    "status",
                ]
            ),
            search=pd.DataFrame(
                columns=[
                    "block",
                    "iteration",
                    "move",
                    "score",
                    "cuts",
                    "converged",
                    "boundary_limit_reached",
                    "configurations_scored",
                    "paired_search_exhaustive",
                ]
            ),
            shared_phase=np.full(n_snps, 0.99, dtype=float),
        )
        grouping = DualCloneGroupingResult(
            calls=calls,
            groups=np.array([1, 2]),
            method="subclonal_mixture",
            support=np.array([1.0, 1.0]),
            metadata={"region_filter": "all"},
        )
        design = prepare_cell_assignment(
            grouping,
            options=CellAssignmentOptions(
                channel="joint",
                min_het=min_het,
                min_genes=1,
                min_source_alleles=1,
            ),
        )
        u_ref = np.array([[15]] + [[excluded_ref[0]]] * (n_snps - 1), dtype=np.int64)
        u_alt = np.array([[5]] + [[excluded_alt[0]]] * (n_snps - 1), dtype=np.int64)
        target = PreparedCellEvidence(
            expression=ExpressionInput(
                cells=("U1",),
                genes=("G_PAR1", "G_XNP", "G_Y"),
                counts=csc_matrix(np.array([[10], [10], [10]], dtype=np.int64)),
                libraries=np.array([1000.0]),
            ),
            measured_alleles=MeasuredAlleles(
                cell_ids=("U1",),
                records=records,
                ref=csc_matrix(u_ref),
                alt=csc_matrix(u_alt),
            ),
            genome="hg38",
        )
        proj = design.schema.project(target)
        return design, proj

    for min_het in (0.9, 0.0):
        d1, p1 = _run([500, 500, 0, 0], [0, 0, 500, 500], min_het=min_het)
        d2, p2 = _run([0, 0, 999, 999], [999, 999, 0, 0], min_het=min_het)

        # Only the PAR1 SNP enters schema.variants; all non-PAR chrX & chrY SNPs are excluded
        assert len(d1.schema.variants) == 1
        assert d1.schema.variants[0][:2] == ("chrX", 1_000_000)
        assert d1.schema.identity == d2.schema.identity
        # Both training and projected observations are bit-for-bit invariant to excluded SNPs
        assert np.array_equal(d1.observations.haplotype, d2.observations.haplotype)
        assert np.array_equal(
            d1.observations.allele_total, d2.observations.allele_total
        )
        assert np.array_equal(p1.haplotype, p2.haplotype)
        assert np.array_equal(p1.allele_total, p2.allele_total)
        # Positive control: retained PAR1 SNP remains informative (29 in training, 20 in U1)
        assert np.all(d1.observations.allele_total[:, 0] == 29.0)
        assert float(p1.allele_total[0, 0]) == 20.0


def test_auto_karyotype_returns_unknown_when_chry_markers_absent():
    """Astra Final Review #4: absent chrY panel must return 'unknown' (not 'X0') when XIST=0."""
    from barcodecnv.prep.sex_chromosomes import SexInference

    bcs = [f"B{i:02d}" for i in range(8)]
    auto = np.full((8, 12), 200.0)
    par1 = np.full((8, 4), 80.0)
    xnp = np.full((8, 8), 80.0)
    par2 = np.full((8, 2), 40.0)

    # Panel has chrX + annotated XIST (zero counts), but NO chrY features at all
    bundle_no_y = _make_sex_bundle(
        barcodes=bcs,
        autosome_counts=auto,
        par1_counts=par1,
        xnp_counts=xnp,
        par2_counts=par2,
        yp_counts=np.zeros((8, 0)),
        yq_counts=np.zeros((8, 0)),
        xist_counts=np.zeros(8),
    )
    info_no_y = infer_donor_sex(
        prepared_from_bundle(bundle_no_y, kind="counts"), sex="auto"
    )
    assert info_no_y.karyotype == "unknown"
    assert info_no_y.xist_gene_present is True
    assert info_no_y.xist_present is False
    assert info_no_y.y_genes_present is False
    assert info_no_y.y_present is False
    assert not is_haploid_sex_region(
        "chrX", 10_000_000, 50_000_000, info_no_y.karyotype
    )
    # Round-trip serialization preserves marker availability flags
    rt = SexInference.from_dict(info_no_y.to_dict())
    assert rt.y_genes_present is False
    assert rt.xist_gene_present is True
    assert rt.karyotype == "unknown"

    # Contrast: when chrY genes ARE assayed in the panel with 0 counts alongside XIST=0 -> X0
    bundle_with_y = _make_sex_bundle(
        barcodes=bcs,
        autosome_counts=auto,
        par1_counts=par1,
        xnp_counts=xnp,
        par2_counts=par2,
        yp_counts=np.zeros((8, 2)),
        yq_counts=np.zeros((8, 4)),
        xist_counts=np.zeros(8),
    )
    info_x0 = infer_donor_sex(
        prepared_from_bundle(bundle_with_y, kind="counts"), sex="auto"
    )
    assert info_x0.karyotype == "X0"
    assert info_x0.xist_gene_present is True
    assert info_x0.xist_present is False
    assert info_x0.y_genes_present is True
    assert info_x0.y_present is False
    assert is_haploid_sex_region("chrX", 10_000_000, 50_000_000, info_x0.karyotype)


def test_split_par_false_keeps_par1_diploid_in_xy_and_allows_merge_in_xx():
    """Mixed-ploidy chrX keeps PAR1 & non-PAR separate in XY even with split_par=False."""
    from dataclasses import replace

    from barcodecnv.calling.shared_boundaries import (
        SharedBoundaryOptions,
        _blocks,
    )

    rng = np.random.default_rng(123)
    bcs = [f"M{i:02d}" for i in range(16)]
    auto = rng.poisson(300.0, size=(16, 20)).astype(float)
    xnp = rng.poisson(120.0, size=(16, 12)).astype(float)
    par2 = rng.poisson(40.0, size=(16, 2)).astype(float)
    par1 = np.zeros((16, 6))
    par1[:3] = rng.poisson(120.0, size=(3, 6))
    par1[3:] = rng.poisson(60.0, size=(13, 6))
    yp = np.zeros((16, 2))
    yp[:3] = rng.poisson([500.0, 80.0], size=(3, 2))
    yp[3:] = rng.poisson(1.0, size=(13, 2))
    yq = np.zeros((16, 4))
    yq[:13] = rng.poisson([60.0, 50.0, 90.0, 120.0], size=(13, 4))
    yq[13:] = rng.poisson(1.0, size=(3, 4))

    bundle = _make_sex_bundle(
        barcodes=bcs,
        autosome_counts=auto,
        par1_counts=par1,
        xnp_counts=xnp,
        par2_counts=par2,
        yp_counts=yp,
        yq_counts=yq,
        xist_counts=np.zeros(16),
        library_size=200_000.0,
    )
    # Shift non-PAR chrX markers by -7 Mb so the first non-PAR gene sits at 3 Mb,
    # within default max_gap_bp (5 Mb) of the last PAR1 gene at 1.25 Mb.
    shift = 7_000_000
    g_chrom = np.asarray(bundle.grid.chrom)
    g_start = np.asarray(bundle.grid.start, dtype=np.int64).copy()
    g_end = np.asarray(bundle.grid.end, dtype=np.int64).copy()
    is_shifted_xnp = (
        (g_chrom == "chrX") & (g_start >= 10_000_000) & (g_start < 70_000_000)
    )
    g_start[is_shifted_xnp] -= shift
    g_end[is_shifted_xnp] -= shift
    gene_starts = np.asarray(bundle.gene_starts, dtype=np.int64).copy()
    gene_ends = np.asarray(bundle.gene_ends, dtype=np.int64).copy()
    gene_starts = g_start[bundle.gene_markers]
    gene_ends = g_end[bundle.gene_markers]
    bundle_close = replace(
        bundle,
        grid=Grid(bundle.grid.chrom, g_start, g_end),
        gene_starts=gene_starts,
        gene_ends=gene_ends,
    )
    prep = prepared_from_bundle(bundle_close, kind="counts")

    # Both split_par=True and split_par=False must keep diploid PAR1 separate from
    # haploid non-PAR chrX in XY and export copy_number=1 for M03..M15.
    expected_par1_carriers = {f"M{i:02d}" for i in range(3, 16)}
    for split_par in (True, False):
        res = infer(
            prep,
            reference="self",
            options=InferenceOptions(
                boundary_options=SharedBoundaryOptions(
                    split_par=split_par,
                    search_threads=1,
                ),
                search_threads=1,
                likelihood_threads=1,
            ),
        )
        events = res.calls.events_table()
        par1_ev = events[
            (events["chromosome"] == "chrX") & (events["end"] <= HG38_PAR1_END)
        ]
        assert len(par1_ev) == 1
        assert int(par1_ev["copy_number"].iloc[0]) == 1
        assert str(par1_ev["state_label"].iloc[0]) == "1"
        assert set(par1_ev["carriers"].iloc[0]) == expected_par1_carriers

        yq_ev = events[
            (events["chromosome"] == "chrY") & (events["start"] >= 10_300_000)
        ]
        assert len(yq_ev) == 1
        assert int(yq_ev["copy_number"].iloc[0]) == 0
        assert str(yq_ev["state_label"].iloc[0]) == "0"
        assert set(yq_ev["carriers"].iloc[0]) == {"M13", "M14", "M15"}

    # Positive control: with attached self-reference, XY keeps PAR1 & non-PAR
    # separate even when split_par=False, whereas XX (uniform 2N) merges them.
    ref_bundle = res.calls.prepared.bundle
    data_xy = ref_bundle.prepared(sex_karyotype="XY")
    x_blocks_xy = [
        ix
        for ix in _blocks(data_xy, None, SharedBoundaryOptions(split_par=False))
        if data_xy.grid.chrom[ix[0]] == "chrX"
    ]
    assert not any(
        int(data_xy.grid.start[ix[0]]) < HG38_PAR1_END
        and int(data_xy.grid.end[ix[-1]]) > HG38_PAR1_END
        for ix in x_blocks_xy
    )

    data_xx = ref_bundle.prepared(sex_karyotype="XX")
    x_blocks_xx_merged = [
        ix
        for ix in _blocks(data_xx, None, SharedBoundaryOptions(split_par=False))
        if data_xx.grid.chrom[ix[0]] == "chrX"
    ]
    assert any(
        int(data_xx.grid.start[ix[0]]) < HG38_PAR1_END
        and int(data_xx.grid.end[ix[-1]]) > HG38_PAR1_END
        for ix in x_blocks_xx_merged
    )


def test_chry_arm_without_canonical_markers_cannot_be_called_intact():
    """Canonical markers on one arm cannot establish integrity of the other."""
    from dataclasses import replace

    bcs = [f"M{i:02d}" for i in range(6)]
    bundle = _make_sex_bundle(
        barcodes=bcs,
        autosome_counts=np.full((6, 10), 200.0),
        par1_counts=np.full((6, 2), 60.0),
        xnp_counts=np.full((6, 4), 80.0),
        par2_counts=np.full((6, 2), 40.0),
        yp_counts=np.array(
            [
                [150.0, 120.0],
                [160.0, 110.0],
                [140.0, 130.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ]
        ),
        yq_counts=np.full((6, 4), 80.0),
        xist_counts=np.zeros(6),
        library_size=200_000.0,
    )
    # Replace canonical chrYp markers (RPS4Y1/ZFY) with a non-canonical chrYp gene + a _PAR_Y gene,
    # while keeping canonical chrYq markers intact.
    new_ids = list(bundle.gene_ids)
    yp_positions = [
        i
        for i, (c, m) in enumerate(
            zip(
                np.asarray(bundle.grid.chrom)[bundle.gene_markers],
                bundle.gene_spans(dtype=float)[0],
            )
        )
        if c == "chrY" and m < 10_300_000
    ]
    assert len(yp_positions) == 2
    new_ids[yp_positions[0]] = "ENSG00000099725"  # PRKY (non-canonical chrYp)
    new_ids[yp_positions[1]] = "ENSG00000182378_PAR_Y"  # _PAR_Y must be excluded
    bundle_no_canon_yp = replace(bundle, gene_ids=tuple(new_ids))

    info = infer_donor_sex(bundle_no_canon_yp, sex="auto")
    assert info.karyotype == "XY"
    assert info.y_present is True
    assert info.yp_intact_barcodes == ()
    assert len(info.yq_intact_barcodes) == 6

    # Symmetrically: keep canonical chrYp markers, replace chrYq markers with non-canonical IDs.
    new_ids_yq = list(bundle.gene_ids)
    yq_positions = [
        i
        for i, (c, m) in enumerate(
            zip(
                np.asarray(bundle.grid.chrom)[bundle.gene_markers],
                bundle.gene_spans(dtype=float)[0],
            )
        )
        if c == "chrY" and m >= 10_300_000
    ]
    for j, pos in enumerate(yq_positions):
        new_ids_yq[pos] = f"CUSTOM_YQ_{j}"
    bundle_no_canon_yq = replace(bundle, gene_ids=tuple(new_ids_yq))
    info_yq = infer_donor_sex(bundle_no_canon_yq, sex="auto")
    assert info_yq.karyotype == "XY"
    assert info_yq.yq_intact_barcodes == ()
    assert set(info_yq.yp_intact_barcodes) == {"M00", "M01", "M02"}


def test_anchor_external_chry_reference_excludes_par_y_genes():
    """anchor_external_chry_reference must not patch _PAR_Y gene fractions on chrY."""
    from dataclasses import replace

    from barcodecnv.prep.sex_chromosomes import anchor_external_chry_reference

    bcs = [f"M{i:02d}" for i in range(6)]
    bundle = _make_sex_bundle(
        barcodes=bcs,
        autosome_counts=np.full((6, 10), 200.0),
        par1_counts=np.full((6, 2), 60.0),
        xnp_counts=np.full((6, 4), 80.0),
        par2_counts=np.full((6, 2), 40.0),
        yp_counts=np.full((6, 2), 200.0),
        yq_counts=np.full((6, 4), 100.0),
        xist_counts=np.zeros(6),
        library_size=200_000.0,
    )
    chroms = np.asarray(bundle.grid.chrom)[bundle.gene_markers]
    starts = bundle.gene_spans(dtype=float)[0]
    yp_positions = [
        i
        for i, (c, s) in enumerate(zip(chroms, starts))
        if c == "chrY" and s < 10_300_000
    ]
    assert len(yp_positions) == 2
    gene_ids = list(bundle.gene_ids)
    par_y_idx = yp_positions[1]
    non_par_yp_idx = yp_positions[0]
    gene_ids[par_y_idx] = "ENSG00000182378.13_PAR_Y"

    # Simulate a female external reference: 0 on non-PAR chrY, diploid positive on _PAR_Y & others.
    ref = np.full(len(gene_ids), 1e-3, dtype=np.float64)
    for i, c in enumerate(chroms):
        if c == "chrY":
            ref[i] = 0.0
    par_y_orig = 5e-4
    ref[par_y_idx] = par_y_orig
    bundle = replace(bundle, gene_ids=tuple(gene_ids), reference_fractions=ref)
    prep = prepared_from_bundle(bundle, kind="counts")
    sex_info = infer_donor_sex(prep, sex="auto")
    assert sex_info.y_present is True

    anchored, patched = anchor_external_chry_reference(prep, sex_info)
    assert patched is True
    # Male-specific chrYp gene was anchored (> 0), while _PAR_Y remained untouched.
    assert anchored.bundle.reference_fractions[non_par_yp_idx] > 0.0
    assert np.isclose(anchored.bundle.reference_fractions[par_y_idx], par_y_orig)


def test_resolve_sex_info_explicit_auto_ignores_cached_manual_override():
    """Explicit sex='auto' must re-infer rather than being shadowed by a cached manual override."""
    from barcodecnv.api import InferenceOptions, _resolve_boundary_inputs
    from barcodecnv.prep.evidence import with_sex_info
    from barcodecnv.prep.sex_chromosomes import resolve_sex_info

    bcs = [f"M{i:02d}" for i in range(6)]
    bundle = _make_sex_bundle(
        barcodes=bcs,
        autosome_counts=np.full((6, 10), 200.0),
        par1_counts=np.full((6, 2), 60.0),
        xnp_counts=np.full((6, 4), 80.0),
        par2_counts=np.full((6, 2), 40.0),
        yp_counts=np.full((6, 2), 200.0),
        yq_counts=np.full((6, 4), 100.0),
        xist_counts=np.zeros(6),
        library_size=200_000.0,
    )
    prep_xy = prepared_from_bundle(bundle, kind="counts")
    manual_female = infer_donor_sex(prep_xy, sex="female")
    assert manual_female.karyotype == "XX"
    assert manual_female.sex_option == "female"
    prep_with_override = with_sex_info(prep_xy, manual_female)

    # Downstream readers (sex=None) honour the cached manual override.
    cached_default = resolve_sex_info(prep_with_override)
    assert cached_default.karyotype == "XX"
    assert cached_default.sex_option == "female"

    # Explicit sex="auto" re-infers XY instead of reusing the manual female override.
    re_inferred = resolve_sex_info(prep_with_override, sex="auto")
    assert re_inferred.karyotype == "XY"
    assert re_inferred.sex_option == "auto"

    # _resolve_boundary_inputs with InferenceOptions(sex="auto") refreshes provenance for downstream stages.
    resolved_prep = _resolve_boundary_inputs(
        prep_with_override,
        reference="self",
        model=None,
        options=InferenceOptions(sex="auto"),
    ).prepared
    assert resolved_prep.provenance["sex"]["karyotype"] == "XY"
    assert resolved_prep.provenance["sex"]["sex_option"] == "auto"
    assert resolve_sex_info(resolved_prep).karyotype == "XY"


def test_composed_events_include_sex_respects_x0_karyotype_without_chry():
    """ComposedCloneStatesResult.events(include_sex=True) must read calls.sex_karyotype for X0."""
    from types import SimpleNamespace

    import pandas as pd

    from barcodecnv.calling.clonal_hmm import ClonalProfileResult
    from barcodecnv.calling.shared_boundary_result import SharedBoundaryResult
    from barcodecnv.calling.total_cn import TotalCNModel3States
    from barcodecnv.calling.workspaces import DepthParameters
    from barcodecnv.grouping.compose import ComposedCloneStatesResult

    b = _make_sex_bundle(
        barcodes=("B1",),
        autosome_counts=np.full((1, 4), 100.0),
        par1_counts=np.full((1, 2), 100.0),
        xnp_counts=np.full((1, 2), 100.0),
        par2_counts=np.full((1, 2), 100.0),
        yp_counts=np.zeros((1, 2)),
        yq_counts=np.zeros((1, 2)),
        xist_counts=np.zeros(1),
        library_size=10_000.0,
    )
    prep = prepared_from_bundle(b, kind="counts")
    empty_df = pd.DataFrame()
    calls = SharedBoundaryResult(
        prepared=prep,
        model=TotalCNModel3States(),
        parameters=DepthParameters(alpha=1.0, mu=0.0),
        probabilities=np.full((1, len(b.grid), 3), np.nan),
        assessed=np.zeros(len(b.grid), dtype=bool),
        boundaries=empty_df,
        profiles=empty_df,
        segments=empty_df,
        events=empty_df,
        assignments=empty_df,
        search=empty_df,
        metadata={"sex": {"karyotype": "X0", "sex_option": "male"}},
    )
    assert calls.sex_karyotype == "X0"
    clone_states = SimpleNamespace(original=SimpleNamespace(calls=calls))
    cp = ClonalProfileResult(
        segments=pd.DataFrame(),
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        kind="counts",
        metadata={},
    )
    df = pd.DataFrame(
        [
            dict(
                group=1,
                region_id="R001",
                chromosome="chrX",
                start=10_000_000,
                end=20_000_000,
                state="1",  # intact 1N baseline on X0 non-PAR chrX
            ),
            dict(
                group=1,
                region_id="R002",
                chromosome="chrX",
                start=20_000_000,
                end=30_000_000,
                state="0",  # homozygous chrX loss on X0
            ),
            dict(
                group=1,
                region_id="R003",
                chromosome="chrX",
                start=100_000,
                end=1_000_000,
                state="2",  # diploid PAR1 baseline
            ),
        ]
    )
    res = ComposedCloneStatesResult(
        composed=df, clonal_profile=cp, clone_states=clone_states, metadata={}
    )
    ev = res.events(include_sex=True)
    assert list(ev["region_id"]) == ["R002"]


def test_composed_events_excludes_chry_and_handles_male_haploid_baseline():
    """events(include_sex=False) excludes chrY; include_sex=True treats male chrY '1' as baseline."""
    from barcodecnv.calling.clonal_hmm import ClonalProfileResult
    from barcodecnv.grouping.compose import ComposedCloneStatesResult

    cp = ClonalProfileResult(
        segments=pd.DataFrame(),
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        kind="dual",
        metadata={},
    )
    df = pd.DataFrame(
        [
            dict(
                group=1,
                region_id="R001",
                chromosome="chr1",
                start=0,
                end=1_000_000,
                state="2+1",
            ),
            dict(
                group=1,
                region_id="R002",
                chromosome="chrY",
                start=0,
                end=1_000_000,
                state="1",
            ),
            dict(
                group=1,
                region_id="R003",
                chromosome="chrY",
                start=1_000_000,
                end=2_000_000,
                state="0",
            ),
            dict(
                group=1,
                region_id="R004",
                chromosome="chrX",
                start=10_000_000,
                end=20_000_000,
                state="1",
            ),
        ]
    )
    res = ComposedCloneStatesResult(
        composed=df, clonal_profile=cp, clone_states=None, metadata={}
    )
    # include_sex=False excludes both chrX and chrY
    ev_auto = res.events(include_sex=False)
    assert list(ev_auto["chromosome"]) == ["chr1"]

    # include_sex=True recognizes intact male haploid "1" on chrY and chrX non-PAR as baseline,
    # flagging only chr1 "2+1" and chrY loss "0"!
    ev_sex = res.events(include_sex=True)
    assert list(ev_sex["region_id"]) == ["R001", "R003"]
