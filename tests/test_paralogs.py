"""Tests for tandem-paralog count collapsing and high-identity SNP masking."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from _helpers import _synthetic_clonal_hmm_bundle
from scipy.sparse import csc_matrix

import barcodecnv as bcnv
from barcodecnv.io.bundle import CellBundle
from barcodecnv.io.data import Grid, Loci
from barcodecnv.prep.evidence import (
    AlleleObservations,
    PreparedCountsEvidence,
    PreparedDualEvidence,
    load_prepared,
    prepared_from_bundle,
    with_reference,
)
from barcodecnv.prep.paralogs import (
    ParalogOptions,
    ParalogResource,
    _genome_matches_resource,
    _parse_high_id_table,
    collapse_paralogs,
    load_bundled_paralogs,
    tandem_paralog_clusters,
)


def _synthetic_dual_prepared():
    # Five sequential paralogs P0..P4 on chr12 (gaps 20kb each) with an
    # intervening non-paralog gene INT1 between P1 and P2, plus a distant
    # paralog P_FAR 5 Mb away and an unrelated gene G_OTHER on chr1.
    gene_ids = ("G_OTHER", "P0", "P1", "INT1", "P2", "P3", "P4", "P_FAR")
    chroms = ("chr1", "chr12", "chr12", "chr12", "chr12", "chr12", "chr12", "chr12")
    starts = np.array(
        [
            100_000,
            1_000_000,
            1_030_000,
            1_060_000,
            1_090_000,
            1_120_000,
            1_150_000,
            6_500_000,
        ],
        dtype=np.int64,
    )
    ends = starts + 10_000
    grid = Grid(chroms, starts, ends)
    expr = csc_matrix(
        np.array(
            [
                [10, 12],  # G_OTHER
                [5, 1],  # P0
                [6, 2],  # P1
                [20, 22],  # INT1 (non-paralog inside the tandem span)
                [7, 3],  # P2 (central member of P0..P4)
                [8, 4],  # P3
                [9, 5],  # P4
                [4, 6],  # P_FAR (> 5 Mb away, should NOT merge)
            ],
            dtype=np.int64,
        )
    )
    refs = np.array([0.10, 0.02, 0.03, 0.20, 0.04, 0.05, 0.06, 0.07], dtype=float)
    cb = CellBundle(
        grid=grid,
        loci=Loci([], [], []),
        gene_ids=gene_ids,
        gene_markers=np.arange(len(gene_ids), dtype=np.int64),
        reference_fractions=refs,
        cell_ids=("c1", "c2"),
        barcode_labels=("B1", "B2"),
        libraries=np.array([500.0, 500.0]),
        expression=expr,
        h1=csc_matrix((0, 2), dtype=np.int64),
        h2=csc_matrix((0, 2), dtype=np.int64),
        het=np.array([], dtype=float),
        gene_starts=starts,
        gene_ends=ends,
    )
    counts_ev = PreparedCountsEvidence(bundle=cb, genome="hg38")
    # Three SNPs: one inside G_OTHER (keep), one inside collapsed sibling P0
    # (high-id paralog -> mask), one inside INT1 (keep).
    alleles = AlleleObservations(
        cell_ids=("c1", "c2"),
        chromosomes=("chr1", "chr12", "chr12"),
        positions=np.array([105_000, 1_005_000, 1_065_000], dtype=np.int64),
        genetic_cm=np.array([0.1, 1.0, 1.06], dtype=float),
        h1=csc_matrix(np.array([[3, 2], [4, 5], [2, 1]], dtype=np.int64)),
        h2=csc_matrix(np.array([[1, 3], [2, 1], [3, 2]], dtype=np.int64)),
        het=np.array([0.99, 0.99, 0.99], dtype=float),
    )
    dual_ev = PreparedDualEvidence(counts=counts_ev, alleles=alleles)

    pairs = pd.DataFrame(
        [
            ("P0", "P1", "12", 20_000, 95.0),
            ("P1", "P2", "12", 50_000, 92.0),
            ("P2", "P3", "12", 20_000, 88.0),
            ("P3", "P4", "12", 20_000, 60.0),
            ("P4", "P_FAR", "12", 5_340_000, 99.0),
        ],
        columns=["gene_a", "gene_b", "chrom", "gap_bp", "max_perc_id"],
    )
    resource = ParalogResource(
        genome="hg38",
        tandem_pairs=pairs,
        high_id_genes={"P0": 95.0, "P1": 95.0, "P_FAR": 99.0},
        source="synthetic-test",
    )
    return dual_ev, resource


def test_bundled_hg38_paralogs_cover_known_tandem_families():
    res = load_bundled_paralogs("hg38")
    assert len(res.tandem_pairs) > 10_000
    assert len(res.high_id_genes) > 2_500
    # TUBA1A / TUBA1B / TUBA1C on chr12
    tuba_ids = ("ENSG00000167552", "ENSG00000123416", "ENSG00000167553")
    clusters = tandem_paralog_clusters(
        tuba_ids,
        ("chr12", "chr12", "chr12"),
        np.array([49_184_795, 49_127_782, 49_266_978]),
        np.array([49_189_079, 49_131_635, 49_274_567]),
        res,
        max_gap_bp=200_000,
    )
    assert len(clusters) == 1
    rep, members = clusters[0]
    assert members == (0, 1, 2)
    assert (
        rep == 0
    )  # central member by genomic midpoint (49.18 Mb between 49.13 & 49.27)


def test_collapse_paralogs_chain_preserves_intervening_and_masks_snps(tmp_path):
    dual_ev, res = _synthetic_dual_prepared()
    collapsed = collapse_paralogs(dual_ev, resource=res)

    # P0..P4 collapsed onto central member P2; INT1, G_OTHER, P_FAR remain untouched.
    assert collapsed.counts.bundle.gene_ids == ("G_OTHER", "INT1", "P2", "P_FAR")
    expr = collapsed.counts.bundle.expression.toarray()
    np.testing.assert_array_equal(expr[0], [10, 12])  # G_OTHER
    np.testing.assert_array_equal(expr[1], [20, 22])  # INT1 untouched
    np.testing.assert_array_equal(
        expr[2], [5 + 6 + 7 + 8 + 9, 1 + 2 + 3 + 4 + 5]
    )  # P0..P4 sum
    np.testing.assert_array_equal(expr[3], [4, 6])  # P_FAR untouched

    # Reference fractions summed exactly across P0..P4.
    refs = collapsed.counts.bundle.reference_fractions
    assert refs[2] == pytest.approx(0.02 + 0.03 + 0.04 + 0.05 + 0.06)

    # SNP inside collapsed sibling P0 masked to zero; G_OTHER and INT1 SNPs preserved.
    h1 = collapsed.alleles.h1.toarray()
    h2 = collapsed.alleles.h2.toarray()
    np.testing.assert_array_equal(h1[1], [0, 0])
    np.testing.assert_array_equal(h2[1], [0, 0])
    np.testing.assert_array_equal(h1[0], [3, 2])
    np.testing.assert_array_equal(h1[2], [2, 1])

    # Idempotent: second call is a no-op.
    again = collapse_paralogs(collapsed, resource=res)
    assert again is collapsed

    # External reference attachment sums across collapsed cluster members automatically.
    ext_profile = {
        "G_OTHER": 0.15,
        "INT1": 0.25,
        "P0": 0.01,
        "P1": 0.02,
        "P2": 0.03,
        "P3": 0.04,
        "P4": 0.05,
        "P_FAR": 0.08,
    }
    re_ref = with_reference(collapsed, ext_profile)
    assert re_ref.counts.bundle.reference_fractions[2] == pytest.approx(0.15)
    assert re_ref.counts.bundle.reference_fractions[1] == pytest.approx(0.25)

    # Save / load HDF5 roundtrip preserves collapsed counts and provenance.
    out_dir = tmp_path / "collapsed_prep"
    collapsed.save(out_dir)
    reloaded = load_prepared(out_dir)
    assert reloaded.counts.bundle.gene_ids == ("G_OTHER", "INT1", "P2", "P_FAR")
    assert reloaded.counts.provenance["paralogs"]["applied"] is True
    assert reloaded.counts.provenance["paralogs"]["clusters"]["P2"] == [
        "P0",
        "P1",
        "P2",
        "P3",
        "P4",
    ]


def test_collapse_paralogs_respects_options_disable():
    dual_ev, res = _synthetic_dual_prepared()
    unchanged = collapse_paralogs(
        dual_ev,
        resource=res,
        options=ParalogOptions(collapse_tandem=False, mask_paralog_snps=False),
    )
    assert unchanged is dual_ev


def test_bundled_hg38_matches_gene_symbols_and_high_id_spans():
    res = load_bundled_paralogs("hg38")
    assert len(res.high_id_spans) > 1_000
    clusters = tandem_paralog_clusters(
        ("TUBA1A", "TUBA1B", "TUBA1C"),
        ("chr12", "chr12", "chr12"),
        np.array([49_184_795, 49_127_782, 49_266_978]),
        np.array([49_189_079, 49_131_635, 49_274_567]),
        res,
        max_gap_bp=200_000,
    )
    assert clusters == [(0, (0, 1, 2))]


def test_counts_to_dual_reuse_upgrade_masks_snps_without_double_collapsing():
    dual_ev, res = _synthetic_dual_prepared()
    res_with_spans = ParalogResource(
        genome=res.genome,
        tandem_pairs=res.tandem_pairs,
        high_id_genes=res.high_id_genes,
        source=res.source,
        high_id_spans=(("12", 1_000_000, 1_010_000, 95.0),),
    )
    collapsed_counts = collapse_paralogs(dual_ev.counts, resource=res_with_spans)
    assert collapsed_counts.bundle.gene_ids == ("G_OTHER", "INT1", "P2", "P_FAR")
    assert collapsed_counts.provenance["paralogs"]["counts_collapsed"] is True
    assert collapsed_counts.provenance["paralogs"]["snps_masked_applied"] is False

    upgraded_dual = PreparedDualEvidence(
        counts=collapsed_counts,
        alleles=dual_ev.alleles,
        provenance={"counts": collapsed_counts.provenance},
    )
    final_dual = collapse_paralogs(upgraded_dual, resource=res_with_spans)
    assert final_dual.counts.bundle.gene_ids == ("G_OTHER", "INT1", "P2", "P_FAR")
    # Counts were NOT double-collapsed; SNP on collapsed sibling P0 WAS masked.
    np.testing.assert_array_equal(
        final_dual.counts.bundle.expression.toarray()[2],
        [5 + 6 + 7 + 8 + 9, 1 + 2 + 3 + 4 + 5],
    )
    assert final_dual.alleles.h1.dtype == np.int64
    assert final_dual.alleles.h2.dtype == np.int64
    np.testing.assert_array_equal(final_dual.alleles.h1.toarray()[1], [0, 0])
    np.testing.assert_array_equal(final_dual.alleles.h2.toarray()[1], [0, 0])
    np.testing.assert_array_equal(final_dual.alleles.h1.toarray()[0], [3, 2])
    assert final_dual.provenance["paralogs"]["snps_masked"] == 1
    assert final_dual.provenance["paralogs"]["snps_masked_applied"] is True
    # Subsequent call is a strict no-op.
    assert collapse_paralogs(final_dual, resource=res_with_spans) is final_dual


def test_preprocess_wires_paralogs_and_cli_flags():
    import anndata

    from barcodecnv import PreprocessingOptions, cli, from_anndata, preprocess

    genes = pd.DataFrame(
        [
            ("ENSG00000123416", "chr12", 49_127_782, 49_131_635),  # TUBA1B
            ("ENSG00000167552", "chr12", 49_184_795, 49_189_079),  # TUBA1A
            ("ENSG00000167553", "chr12", 49_266_978, 49_274_567),  # TUBA1C
            ("ENSG00000111640", "chr12", 6_534_517, 6_538_371),  # GAPDH
        ],
        columns=["gene", "chromosome", "start", "end"],
    )
    adata = anndata.AnnData(
        X=np.array([[4, 5, 6, 30], [2, 3, 4, 25]], dtype=np.int64),
        obs=pd.DataFrame(
            {"barcode": ["B1", "B2"], "total": [200, 200]}, index=["c1", "c2"]
        ),
        var=pd.DataFrame(index=genes["gene"].tolist()),
    )
    expr = from_anndata(adata, lineage_barcodes="barcode", library_size_key="total")
    prep = preprocess(expr, genes=genes)
    assert prep.bundle.gene_ids == ("ENSG00000111640", "ENSG00000167552")
    assert prep.provenance["paralogs"]["clusters_collapsed"] == 1
    np.testing.assert_array_equal(prep.bundle.expression.toarray()[1], [15, 9])

    prep_raw = preprocess(
        expr,
        genes=genes,
        options=PreprocessingOptions(collapse_paralogs=False, mask_paralog_snps=False),
    )
    assert len(prep_raw.bundle.gene_ids) == 4

    parsed = cli.parser().parse_args(
        [
            "preprocess",
            "--anndata",
            "dummy.h5ad",
            "--lineage-barcodes",
            "barcode",
            "--out",
            "dummy_out",
            "--no-collapse-paralogs",
            "--paralog-max-gap-bp",
            "150000",
        ]
    )
    assert parsed.collapse_paralogs is False
    assert parsed.paralog_max_gap_bp == 150_000

    parsed_default = cli.parser().parse_args(
        [
            "preprocess",
            "--anndata",
            "dummy.h5ad",
            "--lineage-barcodes",
            "barcode",
            "--out",
            "dummy_out",
        ]
    )
    assert parsed_default.collapse_paralogs is True
    assert parsed_default.collapse_coregulated is None
    assert parsed_default.paralog_max_gap_bp == 1_000_000


def test_id_only_snp_mask_is_order_invariant_between_direct_and_preprocess_order(
    tmp_path,
):
    dual_ev, res = _synthetic_dual_prepared()
    assert res.high_id_spans == ()  # strictly ID-only SNP mask

    direct = collapse_paralogs(dual_ev, resource=res)

    # Preprocessing order: collapse counts -> save/reload -> attach alleles -> mask SNPs
    collapsed_counts = collapse_paralogs(dual_ev.counts, resource=res)
    counts_dir = tmp_path / "counts_prep"
    collapsed_counts.save(counts_dir)
    reloaded_counts = load_prepared(counts_dir)

    upgraded_dual = PreparedDualEvidence(
        counts=reloaded_counts,
        alleles=dual_ev.alleles,
        provenance={"counts": reloaded_counts.provenance},
    )
    two_step = collapse_paralogs(upgraded_dual, resource=res)

    np.testing.assert_array_equal(
        two_step.alleles.h1.toarray(), direct.alleles.h1.toarray()
    )
    np.testing.assert_array_equal(
        two_step.alleles.h2.toarray(), direct.alleles.h2.toarray()
    )
    np.testing.assert_array_equal(two_step.alleles.h1.toarray()[1], [0, 0])
    assert (
        two_step.provenance["paralogs"]["snp_mask_spans"]
        == direct.provenance["paralogs"]["snp_mask_spans"]
    )


def test_collapse_paralogs_and_reuse_reject_conflicting_paralog_policy():
    import anndata

    from barcodecnv import PreprocessingOptions, from_anndata, preprocess

    dual_ev, res = _synthetic_dual_prepared()
    collapsed_dual = collapse_paralogs(dual_ev, resource=res)

    # Conflicting counts policy on already-collapsed counts must fail loudly
    with pytest.raises(ValueError, match="original uncollapsed counts"):
        collapse_paralogs(
            collapsed_dual.counts,
            resource=res,
            options=ParalogOptions(tandem_max_gap_bp=0),
        )
    with pytest.raises(ValueError, match="original uncollapsed counts"):
        collapse_paralogs(
            collapsed_dual.counts,
            resource=res,
            options=ParalogOptions(collapse_tandem=False, mask_paralog_snps=False),
        )

    # Conflicting SNP policy on already-masked dual must fail loudly
    alt_snp_res = ParalogResource(
        genome=res.genome,
        tandem_pairs=res.tandem_pairs,
        high_id_genes={"G_OTHER": 99.0},
        source=res.source,
    )
    assert alt_snp_res.snp_fingerprint() != res.snp_fingerprint()
    assert alt_snp_res.counts_fingerprint() == res.counts_fingerprint()
    with pytest.raises(ValueError, match="original unmasked dual"):
        collapse_paralogs(collapsed_dual, resource=alt_snp_res)
    with pytest.raises(ValueError, match="original unmasked dual"):
        collapse_paralogs(
            collapsed_dual,
            resource=res,
            options=ParalogOptions(snp_pad_bp=10_000),
        )

    # preprocess(..., reuse=...) must reject a different counts paralog policy
    genes = pd.DataFrame(
        [
            ("ENSG00000123416", "chr12", 49_127_782, 49_131_635),  # TUBA1B
            ("ENSG00000167552", "chr12", 49_184_795, 49_189_079),  # TUBA1A
            ("ENSG00000167553", "chr12", 49_266_978, 49_274_567),  # TUBA1C
            ("ENSG00000111640", "chr12", 6_534_517, 6_538_371),  # GAPDH
        ],
        columns=["gene", "chromosome", "start", "end"],
    )
    adata = anndata.AnnData(
        X=np.array([[4, 5, 6, 30], [2, 3, 4, 25]], dtype=np.int64),
        obs=pd.DataFrame(
            {"barcode": ["B1", "B2"], "total": [200, 200]}, index=["c1", "c2"]
        ),
        var=pd.DataFrame(index=genes["gene"].tolist()),
    )
    expr = from_anndata(adata, lineage_barcodes="barcode", library_size_key="total")
    prep_collapsed = preprocess(expr, genes=genes)
    with pytest.raises(ValueError, match="original uncollapsed counts"):
        preprocess(
            expr,
            genes=genes,
            reuse=prep_collapsed,
            options=PreprocessingOptions(paralog_max_gap_bp=0),
        )
    with pytest.raises(ValueError, match="original uncollapsed counts"):
        preprocess(
            expr,
            genes=genes,
            reuse=prep_collapsed,
            options=PreprocessingOptions(collapse_paralogs=False),
        )


def test_bam_resume_rejects_changed_custom_paralog_resource(tmp_path, monkeypatch):
    import anndata

    from barcodecnv import (
        BamSource,
        CountsEvidence,
        DualEvidence,
        PreprocessingOptions,
        Resources,
        from_anndata,
        preprocess,
    )
    from barcodecnv.prep import pipeline as prep_mod
    from barcodecnv.prep.pipeline import BamPreparation
    from barcodecnv.prep.preprocessing_checkpoints import Checkpoints

    dual_ev, res_a = _synthetic_dual_prepared()
    res_b = ParalogResource(
        genome=res_a.genome,
        tandem_pairs=res_a.tandem_pairs,
        high_id_genes={"G_OTHER": 99.0},
        source=res_a.source,
    )
    genes = pd.DataFrame(
        {
            "gene": list(dual_ev.counts.bundle.gene_ids),
            "chromosome": [
                dual_ev.counts.bundle.grid.chrom[i]
                for i in dual_ev.counts.bundle.gene_markers
            ],
            "start": dual_ev.counts.bundle.gene_starts.tolist(),
            "end": dual_ev.counts.bundle.gene_ends.tolist(),
        }
    )
    adata = anndata.AnnData(
        X=dual_ev.counts.bundle.expression.toarray().T,
        obs=pd.DataFrame(
            {
                "barcode": list(dual_ev.counts.bundle.barcode_labels),
                "total": dual_ev.counts.bundle.libraries.tolist(),
            },
            index=list(dual_ev.counts.bundle.cell_ids),
        ),
        var=pd.DataFrame(index=genes["gene"].tolist()),
    )
    expr = from_anndata(adata, lineage_barcodes="barcode", library_size_key="total")
    bam_path = tmp_path / "dummy.bam"
    bam_path.write_bytes(b"bam")
    (tmp_path / "dummy.bam.bai").write_bytes(b"bai")
    out_dir = tmp_path / "bam_ws"

    def _fake_preprocess_bam(*args, out, _preparation_context, resume, **kwargs):
        out = out.resolve()
        out.mkdir(parents=True, exist_ok=resume)
        cp = Checkpoints(out, resume=resume)
        cp.begin({"preparation_context": _preparation_context})
        return BamPreparation(
            dual_ev.bundle,
            None,
            {"command": "preprocess", "status": "complete"},
            out,
            None,
            None,
        )

    monkeypatch.setattr(prep_mod, "preprocess_bam", _fake_preprocess_bam)

    ev = DualEvidence(CountsEvidence(expr), BamSource(bam_path))
    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()
    genes_tsv = tmp_path / "genes.tsv"
    genes.to_csv(genes_tsv, sep="\t", index=False)
    res_paths = Resources.from_paths(genes=genes_tsv, genetic_map=maps_dir)
    opts = PreprocessingOptions()
    first = preprocess(
        ev,
        genes=genes,
        resources=res_paths,
        out=out_dir,
        options=opts,
        paralog_resource=res_a,
    )
    assert (out_dir / "prepared.h5").exists()
    assert first.provenance["paralogs"]["snps_masked"] == 1

    # Resuming with identical custom paralog resource succeeds
    resumed = preprocess(
        ev,
        genes=genes,
        resources=res_paths,
        out=out_dir,
        options=opts,
        paralog_resource=res_a,
        resume=True,
    )
    assert resumed.provenance["paralogs"]["snps_masked"] == 1

    # Resuming with a different custom SNP mask resource must fail cleanly
    with pytest.raises(ValueError):
        preprocess(
            ev,
            genes=genes,
            resources=res_paths,
            out=out_dir,
            options=opts,
            paralog_resource=res_b,
            resume=True,
        )


def test_collapse_paralogs_clears_stale_ploidy_when_snps_masked():
    from dataclasses import replace

    from barcodecnv.prep.ploidy import estimate_ploidy

    dual_ev, res = _synthetic_dual_prepared()
    dummy_ploidy = estimate_ploidy(dual_ev, bootstraps=4)
    dual_with_ploidy = replace(dual_ev, ploidy=dummy_ploidy)

    # Masking hits 1 SNP -> stale ploidy must be cleared
    masked = collapse_paralogs(dual_with_ploidy, resource=res)
    assert masked.provenance["paralogs"]["snps_masked"] == 1
    assert masked.ploidy is None

    # Masking hits 0 SNPs -> existing ploidy remains valid
    no_hit_res = ParalogResource(
        genome=res.genome,
        tandem_pairs=res.tandem_pairs,
        high_id_genes={"P_FAR": 99.0},
        source="no-hit",
    )
    unmodified_alleles = collapse_paralogs(dual_with_ploidy, resource=no_hit_res)
    assert unmodified_alleles.provenance["paralogs"]["snps_masked"] == 0
    assert unmodified_alleles.ploidy is dummy_ploidy


def test_bundled_hg38_collapses_hist1_klk_hla_and_vcx_without_touching_intervening():
    res = load_bundled_paralogs("hg38")
    assert res.coregulated_clusters is not None
    assert {"HIST1", "HIST2", "HLA_CLASS_I", "HLA_CLASS_II", "IGH", "KLK"}.issubset(
        set(res.coregulated_clusters["cluster_id"])
    )

    # 1. HIST1 across 5 non-homologous histone families + intervening HFE untouched
    hist_genes = (
        "ENSG00000287080",  # H3C3
        "ENSG00000010704",  # HFE (intervening non-histone -> must stay separate!)
        "ENSG00000180573",  # H2AC6
        "ENSG00000168298",  # H1-4
        "ENSG00000274290",  # H2BC6
        "ENSG00000277157",  # H4C4
        "ENSG00000275221",  # H2AC15 (1.7 Mb away inside HIST1)
    )
    hist_starts = np.array(
        [
            26_046_000,
            26_093_000,
            26_132_000,
            26_157_000,
            26_178_000,
            26_189_000,
            27_838_000,
        ],
        dtype=np.int64,
    )
    clusters = tandem_paralog_clusters(
        hist_genes,
        ["chr6"] * len(hist_genes),
        hist_starts,
        hist_starts + 2_000,
        res,
    )
    assert len(clusters) == 1
    assert clusters[0][1] == (0, 2, 3, 4, 5, 6)  # index 1 (HFE) untouched!

    # Disabling coregulated clusters keeps non-paralogous histone families unmerged
    clusters_no_coreg = tandem_paralog_clusters(
        hist_genes,
        ["chr6"] * len(hist_genes),
        hist_starts,
        hist_starts + 2_000,
        res,
        include_coregulated=False,
    )
    assert all(len(members) < 6 for _, members in clusters_no_coreg)

    # 2. KLK5 / KLK6 / KLK10 (previously split across 3 Ensembl sub-trees) -> 1 cluster
    klk_genes = ("KLK5", "KLK6", "KLK10")
    klk_starts = np.array([50_940_000, 50_960_000, 51_010_000], dtype=np.int64)
    klk_clusters = tandem_paralog_clusters(
        klk_genes, ["chr19"] * 3, klk_starts, klk_starts + 5_000, res
    )
    assert len(klk_clusters) == 1 and klk_clusters[0][1] == (0, 1, 2)

    # 3. VCX / VCX3A / VCX3B (~621 kb gap on chrX) -> 1 cluster under default 1 Mb gap
    vcx_genes = ("VCX3A", "VCX", "VCX3B")
    vcx_starts = np.array([6_500_000, 7_150_000, 7_800_000], dtype=np.int64)
    vcx_clusters = tandem_paralog_clusters(
        vcx_genes, ["chrX"] * 3, vcx_starts, vcx_starts + 5_000, res
    )
    assert len(vcx_clusters) == 1 and vcx_clusters[0][1] == (0, 1, 2)

    # 4. HLA Class II + TAP2 + PSMB8 -> 1 cluster
    hla_genes = ("HLA-DRA", "HLA-DQB1", "TAP2", "PSMB8")
    hla_starts = np.array(
        [32_440_000, 32_660_000, 32_820_000, 32_840_000], dtype=np.int64
    )
    hla_clusters = tandem_paralog_clusters(
        hla_genes, ["chr6"] * 4, hla_starts, hla_starts + 5_000, res
    )
    assert len(hla_clusters) == 1 and hla_clusters[0][1] == (0, 1, 2, 3)


def test_legacy_v040_collapsed_counts_policy_normalizes_and_cli_matches_python():
    from dataclasses import replace

    from barcodecnv import PreprocessingOptions, cli

    # 1. CLI preprocess defaults must resolve to the exact same ParalogOptions as Python
    parsed = cli.parser().parse_args(
        [
            "preprocess",
            "--anndata",
            "dummy.h5ad",
            "--lineage-barcodes",
            "barcode",
            "--out",
            "dummy_out",
        ]
    )
    cli_opts = PreprocessingOptions(
        collapse_paralogs=parsed.collapse_paralogs,
        collapse_coregulated=parsed.collapse_coregulated,
        paralog_max_gap_bp=parsed.paralog_max_gap_bp,
        paralog_min_perc_id=parsed.paralog_min_perc_id,
        mask_paralog_snps=parsed.mask_paralog_snps,
        paralog_snp_min_perc_id=parsed.paralog_snp_min_perc_id,
        paralog_snp_pad_bp=parsed.paralog_snp_pad_bp,
    )
    assert cli_opts.paralog_options() == PreprocessingOptions().paralog_options()

    # 2. Legacy 0.4.0 counts_policy (no collapse_tandem / collapse_coregulated keys,
    #    tandem-only resource SHA) must succeed idempotently when matching 0.4.0 options
    #    are selected, even when resource carries co-regulated clusters.
    res = load_bundled_paralogs("hg38")
    tandem_only_sha = res.counts_fingerprint(
        include_tandem=True, include_coregulated=False
    )
    full_sha = res.counts_fingerprint(include_tandem=True, include_coregulated=True)
    assert tandem_only_sha != full_sha

    dual_ev, _ = _synthetic_dual_prepared()
    counts_ev = dual_ev.counts
    legacy_par = {
        "applied": True,
        "counts_collapsed": True,
        "snps_masked_applied": False,
        "source": res.source,
        "genome": "hg38",
        "counts_policy": {
            "enabled": True,
            "tandem_max_gap_bp": 200_000,
            "tandem_min_perc_id": 25.0,
            "resource_sha256": tandem_only_sha,
        },
        "clusters": {},
        "removed_gene_spans": {},
    }
    legacy_counts = replace(
        counts_ev, provenance={**counts_ev.provenance, "paralogs": legacy_par}
    )
    same = collapse_paralogs(
        legacy_counts,
        resource=res,
        options=ParalogOptions(
            collapse_tandem=True,
            tandem_max_gap_bp=200_000,
            tandem_min_perc_id=25.0,
            collapse_coregulated=False,
        ),
    )
    assert same is legacy_counts


def test_immune_locus_snps_masked_while_nonimmune_coregulated_snps_retained():
    """HLA/IG/TCR SNPs are masked under mask_paralog_snps while HIST1/KLK SNPs stay active."""
    from barcodecnv.prep.paralogs import positions_in_paralog_mask

    res = load_bundled_paralogs("hg38")
    imm = res.immune_snp_spans()
    imm_chroms = {ch for ch, _, _ in imm}
    assert {"chr2", "chr6", "chr7", "chr14", "chr22"} <= imm_chroms
    # 6 dense whole-locus envelopes (HLA_CLASS_II, IGH, IGK, IGL, TRA_TRD, TRB)
    # + 9 per-gene spans for dispersed HLA_CLASS_I = 15 intervals
    assert len(imm) == 15

    merged: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ch, st, en in imm:
        if ch in merged:
            s0, e0 = merged[ch]
            merged[ch] = (np.append(s0, st), np.append(e0, en))
        else:
            merged[ch] = (
                np.array([st], dtype=np.int64),
                np.array([en], dtype=np.int64),
            )

    # SNPs inside HLA-A (29.945 Mb), HLA-DQ (32.65 Mb), TRB (142.5 Mb), IGH (106.2 Mb) -> masked
    # Intervening non-HLA MHC class-I interior (chr6:30.9 Mb, DDR1/TUBB region), HIST1 (26.5 Mb), KLK -> retained!
    test_chroms = ["chr6", "chr6", "chr7", "chr14", "chr6", "chr6", "chr19"]
    test_pos = np.array(
        [
            29_945_000,
            32_650_000,
            142_500_000,
            106_200_000,
            30_900_000,
            26_500_000,
            50_950_000,
        ],
        dtype=np.int64,
    )
    masked = positions_in_paralog_mask(test_chroms, test_pos, merged)
    assert masked.tolist() == [True, True, True, True, False, False, False]


def test_symbol_only_hg38_input_still_applies_bundled_immune_and_paralog_snp_mask():
    """Astra Review 3: bundled hg38 coordinate mask depends on genome build, not gene IDs."""
    from barcodecnv.io.data import Loci
    from barcodecnv.prep.evidence import prepared_from_bundle

    # Expression matrix contains only TP53 (HGNC symbol not in bundled tandem/high-id tables)
    # alongside a chr6:32,650,000 HLA SNP and a flanking chr6:10,000,000 SNP.
    gene_ids = ("TP53",)
    starts = np.array([7_668_421], dtype=np.int64)
    ends = np.array([7_687_490], dtype=np.int64)
    grid = Grid(
        np.array(["chr17", "chr6", "chr6"]),
        np.array([7_668_421, 10_000_000, 32_650_000], dtype=np.int64),
        np.array([7_687_490, 10_000_000, 32_650_000], dtype=np.int64),
    )
    loci = Loci(
        marker=np.array([1, 2], dtype=np.int64),
        position=np.array([10_000_000, 32_650_000], dtype=np.int64),
        genetic_cm=np.array([10.0, 32.65], dtype=float),
    )
    cb_sym = CellBundle(
        grid=grid,
        gene_ids=gene_ids,
        gene_markers=np.array([0], dtype=np.int64),
        cell_ids=("C1", "C2"),
        barcode_labels=("B1", "B2"),
        libraries=np.array([1000.0, 1000.0]),
        reference_fractions=np.array([0.01]),
        expression=csc_matrix(np.array([[10, 10]], dtype=np.int64)),
        loci=loci,
        h1=csc_matrix(np.array([[5, 5], [10, 0]], dtype=np.int64)),
        h2=csc_matrix(np.array([[5, 5], [0, 10]], dtype=np.int64)),
        het=np.array([1.0, 1.0]),
        gene_starts=starts,
        gene_ends=ends,
    )
    prep_sym = prepared_from_bundle(cb_sym, kind="dual", genome="hg38")
    masked_sym = collapse_paralogs(
        prep_sym,
        options=ParalogOptions(collapse_tandem=False, mask_paralog_snps=True),
    )
    # Flanking chr6:10 Mb SNP retained; HLA chr6:32.65 Mb SNP masked even with TP53 symbol only!
    assert int(masked_sym.alleles.h1[0].sum() + masked_sym.alleles.h2[0].sum()) == 20
    assert int(masked_sym.alleles.h1[1].sum() + masked_sym.alleles.h2[1].sum()) == 0
    assert masked_sym.provenance["paralogs"]["snps_masked"] == 1


def _encode_read_patterns(records, cells, entries) -> bytes:
    import gzip
    import io
    import json

    from barcodecnv.prep.read_patterns import SCHEMA, catalogue_digest, cell_digest

    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        header = {
            "schema": SCHEMA,
            "catalogue_sha256": catalogue_digest(records),
            "cells_sha256": cell_digest(cells),
        }
        gz.write((json.dumps(header) + "\n").encode())
        for entry in entries:
            gz.write((json.dumps(entry) + "\n").encode())
    return buf.getvalue()


def test_molecule_reanchoring_and_direct_physical_phase_across_masked_snps():
    """Astra Review 3: masked SNPs excluded before molecule anchoring and physical phasing."""
    from dataclasses import replace

    from barcodecnv.io.data import Loci
    from barcodecnv.prep.evidence import prepared_from_bundle
    from barcodecnv.prep.measured_alleles import DerivedAlleles, MeasuredAlleles
    from barcodecnv.prep.molecule_counting import apply_molecule_counting

    # Order loci by position on chr6:
    #   0: 31,800,000 (retained left)
    #   1: 32,650,000 (excluded HLA_CLASS_II)
    #   2: 33,500,000 (retained right)
    grid = Grid(
        np.array(["chr6", "chr6", "chr6", "chr6"]),
        np.array([10_000_000, 31_800_000, 32_650_000, 33_500_000], dtype=np.int64),
        np.array([10_010_000, 31_800_000, 32_650_000, 33_500_000], dtype=np.int64),
    )
    loci = Loci(
        marker=np.array([1, 2, 3], dtype=np.int64),
        position=np.array([31_800_000, 32_650_000, 33_500_000], dtype=np.int64),
        genetic_cm=np.array([31.8, 32.65, 33.5], dtype=float),
    )
    records = (
        ("chr6", "31800000", ".", "A", "G", ".", ".", "."),
        ("chr6", "32650000", ".", "C", "T", ".", ".", "."),
        ("chr6", "33500000", ".", "A", "C", ".", ".", "."),
    )
    cell_ids = ("C1", "C2")
    # 5 molecules in C1 covering [1 (excluded), 2 (retained_right)] -> pre-mask anchor on 1, post-mask re-anchor on 2!
    # 5 molecules in C2 covering [0 (retained_left), 1 (excluded), 2 (retained_right)] with opposite parity (0->0, 2->1)
    # -> post-mask directly links 0 <-> 2 without relying on excluded locus 1!
    entries = [
        ["chr6", "C1", f"UMI_A{k}", "G1", [[[1, 1], [2, 1]]]] for k in range(5)
    ] + [
        ["chr6", "C2", f"UMI_B{k}", "G1", [[[0, 0], [1, 1], [2, 1]]]] for k in range(5)
    ]
    measured = MeasuredAlleles(
        cell_ids=cell_ids,
        records=records,
        ref=csc_matrix(np.array([[0, 5], [0, 0], [0, 0]], dtype=np.int64)),
        alt=csc_matrix(np.array([[0, 0], [5, 5], [5, 5]], dtype=np.int64)),
        read_patterns=_encode_read_patterns(records, cell_ids, entries),
    )
    derivation = DerivedAlleles(
        source_rows=np.array([0, 1, 2], dtype=np.int64),
        h1_is_alt=np.array([False, False, False], dtype=bool),
        het=np.array([1.0, 1.0, 1.0], dtype=float),
        het_source=("phased", "phased", "phased"),
    )
    cb_raw = CellBundle(
        grid=grid,
        gene_ids=("G1",),
        gene_markers=np.array([0], dtype=np.int64),
        cell_ids=cell_ids,
        barcode_labels=("B1", "B2"),
        libraries=np.array([1000.0, 1000.0]),
        reference_fractions=np.array([0.01]),
        expression=csc_matrix(np.array([[10, 10]], dtype=np.int64)),
        loci=loci,
        h1=csc_matrix((3, 2), dtype=np.int64),
        h2=csc_matrix((3, 2), dtype=np.int64),
        het=np.array([1.0, 1.0, 1.0]),
        gene_starts=np.array([10_000_000], dtype=np.int64),
        gene_ends=np.array([10_010_000], dtype=np.int64),
    )
    cb_mol, _ = apply_molecule_counting(cb_raw, measured, derivation)
    # Before masking, C1's 5 molecules anchored on excluded locus 1, leaving locus 2 with 0 votes
    assert int(cb_mol.h2[1, 0]) == 5
    assert int(cb_mol.h2[2, 0]) == 0

    prep = replace(
        prepared_from_bundle(cb_mol, kind="dual", genome="hg38"),
        measured_alleles=measured,
        allele_derivation=derivation,
    )
    masked = collapse_paralogs(
        prep,
        options=ParalogOptions(collapse_tandem=False, mask_paralog_snps=True),
    )
    # After masking, excluded locus 1 has 0 counts AND all 5 C1 votes are recovered on retained locus 2!
    assert int(masked.alleles.h1[1].sum() + masked.alleles.h2[1].sum()) == 0
    assert int(masked.alleles.h2[2, 0]) == 5
    # C2's 5 molecules anchored on retained locus 0 and directly linked 0 <-> 2 (opposite parity -> switch)
    assert int(masked.alleles.h1[0, 1]) == 5
    assert masked.provenance["molecule_counting"]["physical_phase"]["molecules"] == 5
    # Astra Review 4: audit denominators must preserve raw (25) and retained (15) site votes,
    # never overwriting with the 10 molecule-collapsed votes!
    tot_audit = masked.provenance["molecule_counting"]["counting"]["totals"]
    assert tot_audit["molecules"] == 10
    assert tot_audit["site_votes_before_collapse"] == 25
    assert tot_audit["retained_site_votes_before_collapse"] == 15

    # Astra Review 4: effective flanking phase transition across the masked middle SNP (0 -> 2)
    # must equal the direct two-locus conditioned transition (~0.999999996 switch, NOT 0.500!).
    from scipy.special import logsumexp

    from barcodecnv.prep.molecule_counting import condition_phase_transitions

    tr_full = masked.alleles.physical_transitions
    assert tr_full.shape == (2, 2, 2)
    eff_0_to_2 = logsumexp(tr_full[0][:, :, None] + tr_full[1][None, :, :], axis=1)
    tr_two_locus, _ = condition_phase_transitions(
        ("chr6", "chr6"),
        np.array([31.8, 33.5], dtype=float),
        {((0, 0), (1, 1)): 5},
    )
    assert np.allclose(eff_0_to_2, tr_two_locus[0], atol=1e-12)
    assert float(np.exp(eff_0_to_2[0, 1])) > 0.999999

    # Flipping excluded locus 1's base in read_patterns must give IDENTICAL counts & transitions!
    entries_flip = [
        ["chr6", "C1", f"UMI_A{k}", "G1", [[[1, 0], [2, 1]]]] for k in range(5)
    ] + [
        ["chr6", "C2", f"UMI_B{k}", "G1", [[[0, 0], [1, 0], [2, 1]]]] for k in range(5)
    ]
    prep_flip = replace(
        prep,
        measured_alleles=replace(
            measured,
            read_patterns=_encode_read_patterns(records, cell_ids, entries_flip),
        ),
    )
    masked_flip = collapse_paralogs(
        prep_flip,
        options=ParalogOptions(collapse_tandem=False, mask_paralog_snps=True),
    )
    assert np.allclose(
        masked.alleles.physical_transitions, masked_flip.alleles.physical_transitions
    )
    assert np.array_equal(masked.alleles.h1.toarray(), masked_flip.alleles.h1.toarray())
    assert np.array_equal(masked.alleles.h2.toarray(), masked_flip.alleles.h2.toarray())


def test_cell_assignment_excludes_persisted_paralog_and_immune_snp_mask():
    """Astra Review 3: unbarcoded-cell assignment must ignore masked SNPs in training & projection."""
    from dataclasses import replace

    from barcodecnv.calling.model import HaplotypeCNModel1, Parameters
    from barcodecnv.calling.shared_boundary_result import SharedBoundaryResult
    from barcodecnv.cells.cell_assignment import (
        CellAssignmentOptions,
        prepare_cell_assignment,
    )
    from barcodecnv.cells.cell_evidence import PreparedCellEvidence
    from barcodecnv.grouping.grouping_result import DualCloneGroupingResult
    from barcodecnv.io.data import Loci
    from barcodecnv.io.expression import ExpressionInput
    from barcodecnv.prep.evidence import prepared_from_bundle
    from barcodecnv.prep.measured_alleles import DerivedAlleles, MeasuredAlleles

    grid = Grid(
        np.array(["chr6", "chr6", "chr6", "chr6", "chr6"]),
        np.array(
            [30_100_000, 30_500_000, 32_650_000, 34_000_000, 34_200_000], dtype=np.int64
        ),
        np.array(
            [30_110_000, 30_510_000, 32_650_000, 34_010_000, 34_200_000], dtype=np.int64
        ),
    )
    loci = Loci(
        marker=np.array([2, 4], dtype=np.int64),
        position=np.array([32_650_000, 34_200_000], dtype=np.int64),
        genetic_cm=np.array([32.65, 34.2], dtype=float),
    )
    records = (
        ("chr6", "32650000", ".", "C", "T", ".", ".", "."),
        ("chr6", "34200000", ".", "A", "G", ".", ".", "."),
    )
    cell_ids = ("C1", "C2", "C3", "C4")
    cb = CellBundle(
        grid=grid,
        gene_ids=("G1", "G2", "G3"),
        gene_markers=np.array([0, 1, 3], dtype=np.int64),
        cell_ids=cell_ids,
        barcode_labels=("B1", "B1", "B2", "B2"),
        libraries=np.array([1000.0, 1000.0, 1000.0, 1000.0]),
        reference_fractions=np.array([0.01, 0.01, 0.01]),
        expression=csc_matrix(np.full((3, 4), 10, dtype=np.int64)),
        loci=loci,
        h1=csc_matrix(np.array([[50, 50, 0, 0], [20, 20, 5, 5]], dtype=np.int64)),
        h2=csc_matrix(np.array([[0, 0, 50, 50], [5, 5, 20, 20]], dtype=np.int64)),
        het=np.array([1.0, 1.0]),
        gene_starts=np.array([30_100_000, 30_500_000, 34_000_000], dtype=np.int64),
        gene_ends=np.array([30_110_000, 30_510_000, 34_010_000], dtype=np.int64),
    )

    def _build_design(masked_ref, masked_alt):
        cb_i = replace(
            cb,
            h1=csc_matrix(np.array([masked_ref, [20, 20, 5, 5]], dtype=np.int64)),
            h2=csc_matrix(np.array([masked_alt, [5, 5, 20, 20]], dtype=np.int64)),
        )
        measured = MeasuredAlleles(
            cell_ids=cell_ids,
            records=records,
            ref=csc_matrix(np.array([masked_ref, [20, 20, 5, 5]], dtype=np.int64)),
            alt=csc_matrix(np.array([masked_alt, [5, 5, 20, 20]], dtype=np.int64)),
        )
        derivation = DerivedAlleles(
            source_rows=np.array([0, 1], dtype=np.int64),
            h1_is_alt=np.array([False, False], dtype=bool),
            het=np.array([1.0, 1.0], dtype=float),
            het_source=("phased", "phased"),
        )
        prep_raw = replace(
            prepared_from_bundle(cb_i, kind="dual", genome="hg38"),
            measured_alleles=measured,
            allele_derivation=derivation,
        )
        prep_masked = collapse_paralogs(
            prep_raw,
            options=ParalogOptions(collapse_tandem=False, mask_paralog_snps=True),
        )
        model = HaplotypeCNModel1()
        probs = np.zeros((2, len(grid), len(model.states)))
        probs[:, :, 0] = 1.0
        boundaries = pd.DataFrame(
            [
                dict(
                    boundary_id="D001.B000",
                    block="D001",
                    chromosome="chr6",
                    coordinate=30_000_000,
                    kind="assessment_limit",
                    gap_start=30_000_000,
                    gap_end=30_000_000,
                    support_intervals=(),
                    removal_gain=np.nan,
                    barcode_removal_log_bf=(),
                ),
                dict(
                    boundary_id="D001.B001",
                    block="D001",
                    chromosome="chr6",
                    coordinate=34_500_000,
                    kind="assessment_limit",
                    gap_start=34_500_000,
                    gap_end=34_500_000,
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
                    chromosome="chr6",
                    start=30_000_000,
                    end=34_500_000,
                    left_boundary="D001.B000",
                    right_boundary="D001.B001",
                    marker_indices=(0, 1, 2, 3, 4),
                ),
            ]
        )
        calls = SharedBoundaryResult(
            prepared=prep_masked,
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
            shared_phase=np.array([0.99, 0.99]),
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
                channel="joint", min_genes=1, min_source_alleles=1
            ),
        )
        target = PreparedCellEvidence(
            expression=ExpressionInput(
                cells=("U1",),
                genes=("G1", "G2", "G3"),
                counts=csc_matrix(np.array([[10], [10], [10]], dtype=np.int64)),
                libraries=np.array([1000.0]),
            ),
            measured_alleles=MeasuredAlleles(
                cell_ids=("U1",),
                records=records,
                ref=csc_matrix(np.array([[masked_ref[0]], [12]], dtype=np.int64)),
                alt=csc_matrix(np.array([[masked_alt[0]], [3]], dtype=np.int64)),
            ),
            genome="hg38",
        )
        proj = design.schema.project(target)
        return design, proj

    d1, p1 = _build_design([500, 500, 0, 0], [0, 0, 500, 500])
    d2, p2 = _build_design([0, 0, 999, 999], [999, 999, 0, 0])

    # Only the flanking unmasked SNP enters schema.variants; the HLA SNP is excluded
    assert len(d1.schema.variants) == 1
    assert d1.schema.variants[0][1] == 34_200_000
    assert d1.schema.identity == d2.schema.identity
    # Both training and projected allele observations are completely invariant to masked SNP counts,
    # while the flanking SNP remains informative (total=25 per training cell, 15 in U1)
    assert np.array_equal(d1.observations.haplotype, d2.observations.haplotype)
    assert np.array_equal(d1.observations.allele_total, d2.observations.allele_total)
    assert np.all(d1.observations.allele_total[:, 0] == 25.0)
    assert np.array_equal(p1.haplotype, p2.haplotype)
    assert np.array_equal(p1.allele_total, p2.allele_total)
    assert float(p1.allele_total[0, 0]) == 15.0


def test_cell_assignment_project_and_fit_reference_respect_collapsed_paralogs(tmp_path):
    """CellAssignmentSchema.project() and fit_reference() stay unbiased after paralog collapse."""
    import barcodecnv as bc
    from barcodecnv.calling.shared_boundaries import (
        SharedBoundaryOptions,
        fit_shared_boundaries,
    )
    from barcodecnv.cells.cell_assignment import (
        CellAssignmentOptions,
        prepare_cell_assignment,
    )
    from barcodecnv.cells.cell_evidence import PreparedCellEvidence
    from barcodecnv.grouping.grouping_result import CountsCloneGroupingResult
    from barcodecnv.io.expression import ExpressionInput
    from barcodecnv.prep.reference import ReferencePanel

    # 1. Build a 4-gene uncollapsed cohort where G1 & G2 are tandem paralogs (collapsed to G1).
    genes = ("G1", "G2", "G3", "G4")
    genes_df = pd.DataFrame(
        [
            ("G1", "chr1", 10_000, 15_000),
            ("G2", "chr1", 30_000, 35_000),
            ("G3", "chr1", 200_000, 205_000),
            ("G4", "chr2", 10_000, 15_000),
        ],
        columns=["gene", "chromosome", "start", "end"],
    )
    # Two profiles in panel:
    # P0 has strong expression in G1+G2 (0.20 + 0.30 = 0.50), G3=0.40, G4=0.10
    # P1 has weak expression in G1+G2 (0.05 + 0.05 = 0.10), G3=0.30, G4=0.60
    panel = ReferencePanel(
        id="paralog-test",
        genome="hg38",
        annotation="test",
        genes=genes,
        profiles=("P0", "P1"),
        expression=np.array(
            [
                [0.20, 0.05],
                [0.30, 0.05],
                [0.40, 0.30],
                [0.10, 0.60],
            ],
            dtype=float,
        ),
        metadata=pd.DataFrame(
            [
                dict(
                    id="P0",
                    study="s",
                    donor="d",
                    tissue="t",
                    cell_type="A",
                    cell_state="A",
                    capture="3p",
                    platform="10x",
                    processing="raw",
                    n_cells=100,
                ),
                dict(
                    id="P1",
                    study="s",
                    donor="d",
                    tissue="t",
                    cell_type="B",
                    cell_state="B",
                    capture="3p",
                    platform="10x",
                    processing="raw",
                    n_cells=100,
                ),
            ]
        ),
        provenance={},
    )
    # Counts generated strictly from pure P0 (total 10,000 UMIs per cell across 4 cells)
    raw_counts = np.array(
        [
            [2000, 2000, 2000, 2000],  # G1
            [3000, 3000, 3000, 3000],  # G2
            [4000, 4000, 4000, 4000],  # G3
            [1000, 1000, 1000, 1000],  # G4
        ],
        dtype=np.int64,
    )
    expr = ExpressionInput(
        csc_matrix(raw_counts),
        genes,
        ("c1", "c2", "c3", "c4"),
        np.full(4, 10_000.0),
        ("B1", "B1", "B2", "B2"),
    )
    res = ParalogResource(
        genome="hg38",
        tandem_pairs=pd.DataFrame(
            [dict(gene_a="G1", gene_b="G2", gap_bp=15_000, max_perc_id=80.0)]
        ),
        high_id_genes={},
        source="test",
    )
    collapsed = bc.preprocess(
        expr,
        genes=genes_df,
        reference={"G1": 0.20, "G2": 0.30, "G3": 0.40, "G4": 0.10},
        paralog_resource=res,
    )
    assert collapsed.bundle.gene_ids == ("G1", "G3", "G4")
    assert collapsed.provenance["paralogs"]["clusters"] == {"G1": ["G1", "G2"]}

    # 2. fit_reference(collapsed, reference_panel=panel) must collapse panel clusters and recover P0!
    fitted = bc.fit_reference(
        collapsed, reference_panel=panel, reference_method="global", reference_min_cpm=0
    )
    assert fitted.weights["P0"] > 0.99
    assert fitted.profile["G1"] == pytest.approx(0.50, abs=0.01)

    # 3. CellAssignmentSchema.project() must sum G1 + G2 on uncollapsed target AND stay idempotent on collapsed target.
    calls = fit_shared_boundaries(
        collapsed,
        regions=(("chr1", 0, 500_000), ("chr2", 0, 500_000)),
        model=bc.TotalCNModel3States(depth_family="nb"),
        options=SharedBoundaryOptions(centromeres=()),
    )
    grouping = CountsCloneGroupingResult(
        calls=calls,
        groups=np.array([1, 2]),
        method="subclonal_mixture",
        support=np.array([1.0, 1.0]),
        metadata={"region_filter": "all"},
    )
    design = prepare_cell_assignment(
        grouping,
        options=CellAssignmentOptions(channel="expression", min_genes=1),
    )
    assert design.schema.paralog_clusters == (("G1", ("G1", "G2")),)

    uncollapsed_target = PreparedCellEvidence(
        expression=ExpressionInput(
            counts=csc_matrix(np.array([[20], [30], [40], [10]], dtype=np.int64)),
            genes=("G1", "G2", "G3", "G4"),
            cells=("U1",),
            libraries=np.array([100.0]),
        ),
        genome="hg38",
    )
    collapsed_target = PreparedCellEvidence(
        expression=ExpressionInput(
            counts=csc_matrix(np.array([[50], [40], [10]], dtype=np.int64)),
            genes=("G1", "G3", "G4"),
            cells=("U1",),
            libraries=np.array([100.0]),
            metadata={"paralogs_collapsed": True},
        ),
        genome="hg38",
    )
    proj_uncollapsed = design.schema.project(uncollapsed_target)
    proj_collapsed = design.schema.project(collapsed_target)
    # chr1 bin sums G1(20) + G2(30) + G3(40) = 90; chr2 bin has G4(10) = 10
    np.testing.assert_array_equal(proj_uncollapsed.expression, [[90.0, 10.0]])
    np.testing.assert_array_equal(
        proj_uncollapsed.expression, proj_collapsed.expression
    )
    assert list(proj_uncollapsed.expression_available) == [True, True]
    assert list(proj_collapsed.expression_available) == [True, True]
    # Round-trip save/load preserves paralog_clusters and schema identity
    model = design.fit()
    pred = model.predict(uncollapsed_target)
    pred_collapsed = model.predict(collapsed_target)
    np.testing.assert_allclose(pred_collapsed.scores, pred.scores)
    np.testing.assert_allclose(pred_collapsed.table()["margin"], pred.table()["margin"])
    pred.save(tmp_path / "assign")
    reloaded = type(pred).load(tmp_path / "assign")
    assert reloaded.model.schema.paralog_clusters == design.schema.paralog_clusters
    assert reloaded.model.schema.identity == design.schema.identity


def test_cell_assignment_project_distinguishes_collapsed_vs_partial_uncollapsed_paralogs():
    """Already-collapsed targets stay complete while partial uncollapsed clusters fail availability."""
    import barcodecnv as bc
    from barcodecnv.calling.shared_boundaries import (
        SharedBoundaryOptions,
        fit_shared_boundaries,
    )
    from barcodecnv.cells.cell_assignment import (
        CellAssignmentCalibration,
        CellAssignmentOptions,
        prepare_cell_assignment,
    )
    from barcodecnv.cells.cell_evidence import PreparedCellEvidence
    from barcodecnv.grouping.grouping_result import CountsCloneGroupingResult
    from barcodecnv.io.expression import ExpressionInput

    genes = ("G1", "G2", "G3", "H1", "H2", "H3")
    genes_df = pd.DataFrame(
        [
            ("G1", "chr1", 10_000, 15_000),
            ("G2", "chr1", 30_000, 35_000),
            ("G3", "chr1", 200_000, 205_000),
            ("H1", "chr2", 10_000, 15_000),
            ("H2", "chr2", 30_000, 35_000),
            ("H3", "chr2", 200_000, 205_000),
        ],
        columns=["gene", "chromosome", "start", "end"],
    )
    res = ParalogResource(
        genome="hg38",
        tandem_pairs=pd.DataFrame(
            [
                dict(gene_a="G1", gene_b="G2", gap_bp=15_000, max_perc_id=80.0),
                dict(gene_a="H1", gene_b="H2", gap_bp=15_000, max_perc_id=80.0),
            ]
        ),
        high_id_genes={},
        source="test",
    )
    # B1 has high chr1 / low chr2; B2 has low chr1 / high chr2 so both bins discriminate.
    raw_counts = np.array(
        [
            [200, 200, 50, 50],  # G1
            [300, 300, 75, 75],  # G2
            [400, 400, 100, 100],  # G3
            [50, 50, 200, 200],  # H1
            [75, 75, 300, 300],  # H2
            [100, 100, 400, 400],  # H3
        ],
        dtype=np.int64,
    )
    expr = ExpressionInput(
        csc_matrix(raw_counts),
        genes,
        ("c1", "c2", "c3", "c4"),
        np.full(4, 2000.0),
        ("B1", "B1", "B2", "B2"),
    )
    collapsed = bc.preprocess(
        expr,
        genes=genes_df,
        reference={g: 1.0 / 6.0 for g in genes},
        paralog_resource=res,
    )
    assert collapsed.provenance["paralogs"]["clusters"] == {
        "G1": ["G1", "G2"],
        "H1": ["H1", "H2"],
    }
    calls = fit_shared_boundaries(
        collapsed,
        regions=(("chr1", 0, 500_000), ("chr2", 0, 500_000)),
        model=bc.TotalCNModel3States(depth_family="nb"),
        options=SharedBoundaryOptions(centromeres=()),
    )
    grouping = CountsCloneGroupingResult(
        calls=calls,
        groups=np.array([1, 2]),
        method="subclonal_mixture",
        support=np.array([1.0, 1.0]),
        metadata={"region_filter": "all"},
    )
    design = prepare_cell_assignment(
        grouping,
        options=CellAssignmentOptions(
            channel="expression", method="logistic", min_genes=1
        ),
    )
    model = design.fit()
    cal = CellAssignmentCalibration(
        model.signature,
        thresholds={1: 0.1, 2: 0.1},
        metadata={},
    )

    uncollapsed_target = PreparedCellEvidence(
        expression=ExpressionInput(
            counts=csc_matrix(np.array([[200], [300], [400], [50], [75], [100]])),
            genes=("G1", "G2", "G3", "H1", "H2", "H3"),
            cells=("U1",),
            libraries=np.array([2000.0]),
        ),
        genome="hg38",
    )
    collapsed_target = PreparedCellEvidence(
        expression=ExpressionInput(
            counts=csc_matrix(np.array([[500], [400], [125], [100]])),
            genes=("G1", "G3", "H1", "H3"),
            cells=("U1",),
            libraries=np.array([2000.0]),
            metadata={"paralogs_collapsed": True},
        ),
        genome="hg38",
    )
    partial_target = PreparedCellEvidence(
        expression=ExpressionInput(
            counts=csc_matrix(np.array([[200], [400], [50], [75], [100]])),
            genes=("G1", "G3", "H1", "H2", "H3"),
            cells=("U1",),
            libraries=np.array([2000.0]),
        ),
        genome="hg38",
    )

    proj_uncol = design.schema.project(uncollapsed_target)
    proj_col = design.schema.project(collapsed_target)
    proj_part = design.schema.project(partial_target)

    np.testing.assert_array_equal(proj_uncol.expression, [[900.0, 225.0]])
    np.testing.assert_array_equal(proj_col.expression, [[900.0, 225.0]])
    assert list(proj_uncol.expression_available) == [True, True]
    assert list(proj_col.expression_available) == [True, True]
    assert list(proj_part.expression_available) == [False, True]

    res_uncol = model.predict(uncollapsed_target, calibration=cal, decision="selective")
    res_col = model.predict(collapsed_target, calibration=cal, decision="selective")
    res_part = model.predict(partial_target, calibration=cal, decision="selective")

    np.testing.assert_allclose(res_col.scores, res_uncol.scores)
    assert res_uncol.table().loc[0, "group"] == 1
    assert res_col.table().loc[0, "group"] == 1
    assert res_col.table().loc[0, "reason"] == "accepted"
    assert res_part.table().loc[0, "group"] == 0
    assert res_part.table().loc[0, "reason"] == "incomplete_features"


def test_preprocessing_options_embedded_paralog_options():
    """PreprocessingOptions(paralogs=ParalogOptions(...)) merges and validates conflicts."""
    from barcodecnv.api import PreprocessingOptions

    opts = PreprocessingOptions(
        paralogs=ParalogOptions(collapse_tandem=False, snp_pad_bp=10_000)
    )
    resolved = opts.paralog_options()
    assert resolved == ParalogOptions(collapse_tandem=False, snp_pad_bp=10_000)

    merged = PreprocessingOptions(
        paralogs=ParalogOptions(collapse_tandem=False),
        paralog_snp_pad_bp=10_000,
    ).paralog_options()
    assert merged.collapse_tandem is False
    assert merged.snp_pad_bp == 10_000

    with pytest.raises(ValueError, match="Conflicting"):
        PreprocessingOptions(
            paralogs=ParalogOptions(snp_pad_bp=10_000),
            paralog_snp_pad_bp=2_000,
        )


def test_prepared_reference_paralog_grouping_and_legacy_mask_guard():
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


def test_paralogs_genome_alias_empty_tsv_and_stale_transitions():
    res = load_bundled_paralogs("GRCh38")
    assert _genome_matches_resource("GRCh38", res)
    empty_pairs = pd.DataFrame(columns=["gene_a", "gene_b", "gap_bp", "max_perc_id"])
    custom_hg38 = ParalogResource(
        genome="hg38",
        source="custom:test",
        tandem_pairs=empty_pairs,
        high_id_genes={},
    )
    assert _genome_matches_resource("GRCh38", custom_hg38)
    assert not _genome_matches_resource("mm10", custom_hg38)

    df = pd.DataFrame(
        {
            "gene_id": ["ENSG000001"],
            "gene_name": ["G1"],
            "max_perc_id": [95.0],
            "chrom": ["chr1"],
            "start": [""],
            "end": [""],
        }
    )
    hi_map, spans = _parse_high_id_table(df)
    assert hi_map["ENSG000001"] == 95.0
    assert spans == ()

    from _helpers import _synthetic_subclonal_dual_calls

    base_prep = _synthetic_subclonal_dual_calls().prepared
    cb = base_prep.bundle
    n_loci = len(cb.loci)
    tr = np.full((max(0, n_loci - 1), 2, 2), np.log(0.5), dtype=float)
    cb_tr = replace(cb, loci=replace(cb.loci, physical_transitions=tr))
    prep = prepared_from_bundle(cb_tr, kind="dual", genome="hg38")
    assert prep.alleles.physical_transitions is not None
    # Mask the first SNP via a custom high-id span covering it, with read_patterns=None.
    ch0 = cb.grid.chrom[int(cb.loci.marker[0])]
    pos0 = int(cb.loci.position[0])
    mask_res = ParalogResource(
        genome="hg38",
        source="custom:mask",
        tandem_pairs=empty_pairs,
        high_id_genes={},
        high_id_spans=((ch0, max(0, pos0 - 5), pos0 + 5, 99.0),),
    )
    masked = collapse_paralogs(
        prep,
        resource=mask_res,
        options=ParalogOptions(collapse_tandem=False, mask_paralog_snps=True),
    )
    assert masked.alleles.physical_transitions is None


def test_cell_assignment_project_requires_explicit_collapse_metadata_and_from_prepared():
    """Incomplete raw matrices missing paralog siblings stay unavailable without collapse metadata."""
    import barcodecnv as bc
    from barcodecnv.calling.shared_boundaries import (
        SharedBoundaryOptions,
        fit_shared_boundaries,
    )
    from barcodecnv.cells.cell_assignment import (
        CellAssignmentOptions,
        prepare_cell_assignment,
    )
    from barcodecnv.cells.cell_evidence import PreparedCellEvidence
    from barcodecnv.grouping.grouping_result import CountsCloneGroupingResult
    from barcodecnv.io.expression import ExpressionInput

    genes = ("G1", "G2", "G3", "G4")
    genes_df = pd.DataFrame(
        [
            ("G1", "chr1", 10_000, 15_000),
            ("G2", "chr1", 30_000, 35_000),
            ("G3", "chr1", 200_000, 205_000),
            ("G4", "chr2", 10_000, 15_000),
        ],
        columns=["gene", "chromosome", "start", "end"],
    )
    res = ParalogResource(
        genome="hg38",
        tandem_pairs=pd.DataFrame(
            [dict(gene_a="G1", gene_b="G2", gap_bp=15_000, max_perc_id=80.0)]
        ),
        high_id_genes={},
        source="test",
    )
    expr = ExpressionInput(
        csc_matrix(
            np.array(
                [
                    [20, 20, 5, 5],
                    [30, 30, 15, 15],
                    [40, 40, 10, 10],
                    [10, 10, 40, 40],
                ],
                dtype=np.int64,
            )
        ),
        genes,
        ("c1", "c2", "c3", "c4"),
        np.full(4, 200.0),
        ("B1", "B1", "B2", "B2"),
    )
    collapsed = bc.preprocess(
        expr,
        genes=genes_df,
        reference={g: 0.25 for g in genes},
        paralog_resource=res,
    )
    calls = fit_shared_boundaries(
        collapsed,
        regions=(("chr1", 0, 500_000), ("chr2", 0, 500_000)),
        model=bc.TotalCNModel3States(depth_family="nb"),
        options=SharedBoundaryOptions(centromeres=()),
    )
    grouping = CountsCloneGroupingResult(
        calls=calls,
        groups=np.array([1, 2]),
        method="subclonal_mixture",
        support=np.array([1.0, 1.0]),
        metadata={"region_filter": "all"},
    )
    design = prepare_cell_assignment(
        grouping,
        options=CellAssignmentOptions(channel="expression", min_genes=1),
    )

    # 1. Incomplete raw matrix (sibling G2 dropped) with no metadata OR explicit False
    # must mark chr1 unavailable instead of silently projecting partial UMIs (2 instead of 10).
    # Omitted metadata emits an actionable UserWarning; explicit False stays silent.
    import warnings as _warnings

    for meta in ({}, {"paralogs_collapsed": False}):
        raw_incomplete = PreparedCellEvidence(
            expression=ExpressionInput(
                counts=csc_matrix(np.array([[2], [40], [10]], dtype=np.int64)),
                genes=("G1", "G3", "G4"),
                cells=("U1",),
                libraries=np.array([100.0]),
                metadata=meta,
            ),
            genome="hg38",
        )
        with _warnings.catch_warnings(record=True) as caught:
            _warnings.simplefilter("always")
            proj = design.schema.project(raw_incomplete)
        assert list(proj.expression_available) == [False, True]
        if not meta:
            assert any(
                "PreparedCellEvidence.from_prepared" in str(w.message) for w in caught
            )
        else:
            assert not caught

    # 2. PreparedCellEvidence.from_prepared preserves collapse provenance and subsets cells
    from_prep = PreparedCellEvidence.from_prepared(collapsed, cells=("c1", "c3"))
    assert from_prep.cell_ids == ("c1", "c3")
    assert from_prep.expression.metadata["paralogs_collapsed"] is True
    assert from_prep.expression.metadata["paralog_clusters"] == {"G1": ["G1", "G2"]}
    with _warnings.catch_warnings(record=True) as caught_prep:
        _warnings.simplefilter("always")
        proj_prep = design.schema.project(from_prep)
    assert not caught_prep
    assert list(proj_prep.expression_available) == [True, True]
    np.testing.assert_array_equal(proj_prep.expression, [[90.0, 10.0], [30.0, 40.0]])

    # 3. Mismatched paralog cluster grouping metadata marks the affected bin unavailable
    mismatched_target = PreparedCellEvidence(
        expression=ExpressionInput(
            counts=csc_matrix(np.array([[50], [40], [10]], dtype=np.int64)),
            genes=("G1", "G3", "G4"),
            cells=("U1",),
            libraries=np.array([100.0]),
            metadata={
                "paralogs_collapsed": True,
                "paralog_clusters": {"G1": ["G1", "G2", "G99"]},
            },
        ),
        genome="hg38",
    )
    proj_mismatch = design.schema.project(mismatched_target)
    assert list(proj_mismatch.expression_available) == [False, True]


@pytest.mark.parametrize("mask_hits_snp", [True, False])
def test_bam_dual_preprocess_runs_molecule_counting_once(
    tmp_path, monkeypatch, mask_hits_snp
):
    import gzip
    from pathlib import Path

    from barcodecnv import api
    from barcodecnv.io.expression import ExpressionInput
    from barcodecnv.prep import molecule_counting as mc_mod
    from barcodecnv.prep import pipeline as prep_mod
    from barcodecnv.prep.bam_pipeline import (
        BamPreparation,
        _orient_and_assemble_bam_bundle,
    )
    from barcodecnv.prep.measured_alleles import MeasuredAlleles
    from barcodecnv.prep.preprocessing_checkpoints import Checkpoints

    snp_pos = 12_000 if mask_hits_snp else 42_000
    genes_df = pd.DataFrame(
        [("G1", "chr1", 10_000, 15_000), ("G2", "chr1", 30_000, 35_000)],
        columns=["gene", "chromosome", "start", "end"],
    )
    res = ParalogResource(
        genome="hg38",
        tandem_pairs=pd.DataFrame(
            [dict(gene_a="G1", gene_b="G2", gap_bp=15_000, max_perc_id=95.0)]
        ),
        high_id_genes={"G1": 96.0},
        source="test",
    )
    expr = ExpressionInput(
        csc_matrix(np.array([[20, 22], [30, 34]], dtype=np.int64)),
        ("G1", "G2"),
        ("c1", "c2"),
        np.array([50.0, 56.0]),
        ("B1", "B2"),
    )
    cellsnp_dir = tmp_path / "cellsnp"
    records = (
        ("chr1", str(snp_pos), ".", "A", "G", ".", "PASS", "AD=4;DP=8;OTH=0"),
        ("chr1", "45000", ".", "C", "T", ".", "PASS", "AD=4;DP=8;OTH=0"),
    )
    ref_mat = csc_matrix(np.array([[2, 2], [2, 2]], dtype=np.int64))
    alt_mat = csc_matrix(np.array([[2, 2], [2, 2]], dtype=np.int64))
    entries = [
        ["chr1", "c1", "U1", "G1", [[[0, 0], [1, 1]]]],
        ["chr1", "c2", "U2", "G2", [[[0, 1], [1, 0]]]],
    ]
    pattern_bytes = _encode_read_patterns(records, ("c1", "c2"), entries)
    measured = MeasuredAlleles(
        cell_ids=("c1", "c2"),
        records=records,
        ref=ref_mat,
        alt=alt_mat,
        read_patterns=pattern_bytes,
    )
    measured.write_cellsnp(cellsnp_dir)
    phased_vcf = tmp_path / "phased.vcf.gz"
    with gzip.open(phased_vcf, "wt") as f:
        f.write(
            "##fileformat=VCFv4.2\n"
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS\n"
            f"chr1\t{snp_pos}\t.\tA\tG\t.\tPASS\t.\tGT\t0|1\n"
            "chr1\t45000\t.\tC\tT\t.\tPASS\t.\tGT\t0|1\n"
        )
    map_dir = tmp_path / "maps"
    map_dir.mkdir()
    (map_dir / "chr1.map").write_text("1 . 0.0 1\n1 . 1.0 100000\n")
    bam = tmp_path / "dummy.bam"
    bam.write_bytes(b"bam")
    (tmp_path / "dummy.bam.bai").write_bytes(b"bai")

    mc_calls = 0
    orig_apply_mc = mc_mod.apply_molecule_counting

    def spy_apply_mc(*args, **kwargs):
        nonlocal mc_calls
        mc_calls += 1
        return orig_apply_mc(*args, **kwargs)

    monkeypatch.setattr(mc_mod, "apply_molecule_counting", spy_apply_mc)

    def _fake_preprocess_bam(
        input,
        *,
        out,
        genes,
        prepared_counts,
        _preparation_context,
        _defer_molecule_counting=False,
        resume=False,
        **kwargs,
    ):
        from barcodecnv.prep.preprocessing_settings import AllelePreparationOptions

        out = Path(out).resolve()
        out.mkdir(parents=True, exist_ok=True)
        (out / "cells.tsv").write_text("cell\tbarcode\nc1\tB1\nc2\tB2\n")
        cp = Checkpoints(out, resume=resume)
        cp.begin({"preparation_context": _preparation_context})
        status = {
            "command": "preprocess",
            "status": "running",
            "allele_preparation": {},
            "preparation_context": _preparation_context,
        }
        data, m_out, d_out = _orient_and_assemble_bam_bundle(
            out=out,
            cellsnp=cellsnp_dir,
            phased=phased_vcf,
            labels=pd.DataFrame(
                [("c1", "B1"), ("c2", "B2")], columns=["cell", "barcode"]
            ),
            chroms=["chr1"],
            bam=bam,
            backfill_patterns=False,
            allele_settings=AllelePreparationOptions(),
            tools={},
            threads=1,
            checkpoints=cp,
            matrix=input,
            genes=genes,
            reference_profile=None,
            prepared_counts=prepared_counts,
            genetic_map=map_dir,
            fitted_reference=prepared_counts.reference_fit,
            genome="hg38",
            inference_out=None,
            defer_publication=True,
            status=status,
            measured=measured,
            defer_molecule_counting=_defer_molecule_counting,
        )
        return BamPreparation(
            data,
            prepared_counts.reference_fit,
            status,
            out,
            m_out,
            d_out,
        )

    monkeypatch.setattr(
        api.ResourceStore,
        "ensure",
        lambda *a, **k: pytest.fail("must not provision resources"),
    )
    monkeypatch.setattr(prep_mod, "preprocess_bam", _fake_preprocess_bam)
    out_dir = tmp_path / f"ws_{mask_hits_snp}"
    prepared = api.preprocess(
        api.DualEvidence(api.CountsEvidence(expr), api.BamSource(bam)),
        genes=genes_df,
        resources=api.Resources.from_paths(genes=genes_df, genetic_map=map_dir),
        reference={"G1": 0.4, "G2": 0.6},
        paralog_resource=res,
        out=out_dir,
    )
    assert mc_calls == 1
    assert "molecule_counting" in prepared.provenance

    expected_keep = np.array([False, True]) if mask_hits_snp else None
    exp_bundle, exp_audit = orig_apply_mc(
        prepared.bundle, measured, prepared.allele_derivation, keep_loci=expected_keep
    )
    np.testing.assert_array_equal(
        prepared.alleles.h1.toarray(), exp_bundle.h1.toarray()
    )
    np.testing.assert_array_equal(
        prepared.alleles.h2.toarray(), exp_bundle.h2.toarray()
    )
    np.testing.assert_allclose(
        prepared.alleles.physical_transitions, exp_bundle.loci.physical_transitions
    )
    assert prepared.provenance["molecule_counting"] == exp_audit
