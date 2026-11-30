"""Tests for tandem-paralog count collapsing and high-identity SNP masking."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_matrix

from barcodecnv.io.bundle import CellBundle
from barcodecnv.io.data import Grid, Loci
from barcodecnv.io.evidence import (
    AlleleObservations,
    PreparedCountsEvidence,
    PreparedDualEvidence,
    load_prepared,
    with_reference,
)
from barcodecnv.prep.paralogs import (
    ParalogOptions,
    ParalogResource,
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
    from barcodecnv.prep import preprocessing as prep_mod
    from barcodecnv.prep.preprocessing import BamPreparation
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
