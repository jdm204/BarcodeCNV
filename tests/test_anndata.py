"""Adapter checks with explicit count/exposure expectations and real AnnData views."""

import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from _helpers import fixture_anndata, write_panel
from scipy.io import mmwrite
from scipy.sparse import csc_matrix, csr_matrix

import barcodecnv as bc
from barcodecnv import api
from barcodecnv.api import from_anndata
from barcodecnv.io.bundle import read_bundle


@pytest.fixture
def annotated():
    return ad.AnnData(
        csr_matrix([[2, 3, 7], [11, 13, 17], [19, 23, 29]]),
        obs=pd.DataFrame({"total_counts": [12, 41, 71]}, index=["c0", "c1", "c2"]),
        var=pd.DataFrame({"gene_ids": ["g0", "g1", "g2"]}, index=["A", "B", "C"]),
    )


def test_filtered_view_aligns_cells_genes_and_whole_library_totals(annotated):
    annotated.layers["counts"] = annotated.X.copy()
    annotated.X = np.log1p(annotated.X.toarray())
    # Gene filtering and cell reordering must not redefine library sizes or align by row number.
    view = annotated[[2, 0], [1, 0]]
    labels = pd.DataFrame(
        {"cell": ["c0", "filtered-out", "c2"], "barcode": ["01", "02", "03"]}
    )
    expression = from_anndata(
        view,
        lineage_barcodes=labels,
        layer="counts",
        gene_id_key="gene_ids",
        library_size_key="total_counts",
    )
    assert expression.cells == ("c2", "c0")
    assert expression.genes == ("g1", "g0")
    np.testing.assert_array_equal(expression.counts.toarray(), [[23, 3], [19, 2]])
    np.testing.assert_array_equal(expression.libraries, [71, 12])
    assert expression.barcode_labels == ("03", "01")
    assert expression.metadata["excluded_table_cells"] == 1
    with pytest.raises(ValueError, match="read-only"):
        expression.counts.data[:] = 0
    np.testing.assert_array_equal(view.layers["counts"].toarray(), [[23, 19], [3, 2]])
    assert view.is_view


def test_raw_preserves_its_gene_axis_after_filtering(annotated):
    annotated.raw = annotated.copy()
    annotated.X = np.log1p(annotated.X.toarray())
    view = annotated[[2, 0], [1]]
    labels = pd.DataFrame({"cell": ["c0", "c2"], "barcode": ["b", "a"]})
    counts = from_anndata(
        view, lineage_barcodes=labels, use_raw=True, gene_id_key="gene_ids"
    )
    assert counts.genes == ("g0", "g1", "g2")
    np.testing.assert_array_equal(counts.counts.toarray(), [[19, 2], [23, 3], [29, 7]])
    np.testing.assert_array_equal(counts.libraries, [71, 12])
    with pytest.raises(ValueError, match="raw nonnegative integer"):
        from_anndata(view, lineage_barcodes=labels)
    with pytest.raises(ValueError, match="either layer or use_raw"):
        from_anndata(view, lineage_barcodes=labels, layer="counts", use_raw=True)


def test_obs_barcode_column_preserves_filtered_view_order_and_owns_labels(annotated):
    annotated.obs["LB"] = pd.Categorical(["001", "002", "003"])
    annotated.layers["counts"] = annotated.X.copy()
    annotated.X = np.log1p(annotated.X.toarray())
    original_obs = annotated.obs.copy(deep=True)
    view = annotated[[2, 0], [1, 0]]
    expression = from_anndata(
        view,
        lineage_barcodes="LB",
        layer="counts",
        gene_id_key="gene_ids",
        library_size_key="total_counts",
    )
    assert expression.cells == ("c2", "c0")
    assert expression.barcode_labels == ("003", "001")
    np.testing.assert_array_equal(expression.counts.toarray(), [[23, 3], [19, 2]])
    np.testing.assert_array_equal(expression.libraries, [71, 12])
    assert expression.metadata["barcode_key"] == "LB"
    assert view.is_view
    pd.testing.assert_frame_equal(annotated.obs, original_obs)
    annotated.obs.loc["c2", "LB"] = "002"
    assert expression.barcode_labels == ("003", "001")


@pytest.mark.parametrize("missing", [None, "", np.nan, pd.NA])
def test_obs_barcode_column_excludes_unlabelled_cells_and_guards_literal_na(
    annotated, missing
):
    annotated.obs["LB"] = pd.Series(
        ["001", missing, "NA"], index=annotated.obs_names, dtype=object
    )
    with pytest.raises(ValueError, match="--na-barcodes NA"):
        from_anndata(annotated, lineage_barcodes="LB", gene_id_key="gene_ids")

    skipped = from_anndata(
        annotated,
        lineage_barcodes="LB",
        gene_id_key="gene_ids",
        na_barcodes=["NA"],
    )
    assert skipped.cells == ("c0",)
    assert skipped.barcode_labels == ("001",)
    assert skipped.metadata["skipped_na_barcode_cells"] == 1

    preserved = from_anndata(
        annotated,
        lineage_barcodes="LB",
        gene_id_key="gene_ids",
        na_barcodes=(),
    )
    assert preserved.cells == ("c0", "c2")
    assert preserved.barcode_labels == ("001", "NA")
    assert preserved.metadata["unmapped_observations"] == 1


def test_obs_barcode_column_coerces_integers_and_rejects_all_unbarcoded(annotated):
    annotated.obs["int_clone"] = pd.Series(
        [1, 2, 1], index=annotated.obs_names, dtype="int64"
    )
    expr_i64 = from_anndata(
        annotated, lineage_barcodes="int_clone", gene_id_key="gene_ids"
    )
    assert expr_i64.barcode_labels == ("1", "2", "1")

    annotated.obs["nullable_clone"] = pd.Series(
        [10, pd.NA, 20], index=annotated.obs_names, dtype="Int64"
    )
    expr_int = from_anndata(
        annotated, lineage_barcodes="nullable_clone", gene_id_key="gene_ids"
    )
    assert expr_int.cells == ("c0", "c2")
    assert expr_int.barcode_labels == ("10", "20")

    annotated.obs["all_missing"] = [None, "", np.nan]
    with pytest.raises(ValueError, match="no barcoded cells"):
        from_anndata(annotated, lineage_barcodes="all_missing", gene_id_key="gene_ids")


def test_duplicate_alias_columns_and_read_10x_literal_na_barcodes(annotated, tmp_path):
    from barcodecnv.io.loading import load_cells, read_10x

    # Conflicting cell/barcode aliases must raise ValueError instead of creating duplicate columns.
    dup_df = pd.DataFrame(
        {
            "cell": ["c0", "c1"],
            "barcode": ["drop0", "drop1"],
            "lineage_barcode": ["B1", "B2"],
        }
    )
    with pytest.raises(ValueError, match="conflicting alias columns"):
        from_anndata(annotated, lineage_barcodes=dup_df, gene_id_key="gene_ids")

    # Same protection for allele column aliases (CHROM + chrom).
    genes_df = pd.DataFrame(
        {
            "gene": ["g0", "g1", "g2"],
            "chromosome": ["chr1", "chr1", "chr1"],
            "position": [10, 20, 30],
        }
    )
    expr = from_anndata(
        annotated,
        lineage_barcodes=pd.DataFrame({"cell": ["c0", "c1"], "barcode": ["B1", "B2"]}),
        gene_id_key="gene_ids",
    )
    dup_alleles = pd.DataFrame(
        {
            "cell": ["c0"],
            "CHROM": ["chr1"],
            "chrom": ["chr1"],
            "position": [15],
            "h1": [5],
            "h2": [5],
        }
    )
    with pytest.raises(ValueError, match="conflicting alias columns"):
        load_cells(expr, expr.cell_table(), genes_df, alleles=dup_alleles)

    # read_10x must preserve literal "NA" / "NULL" strings in barcodes.tsv.
    tenx = tmp_path / "tenx_na"
    tenx.mkdir()
    (tenx / "features.tsv").write_text("g0\tG0\tGene Expression\n")
    (tenx / "barcodes.tsv").write_text("NA\nNULL\nc2\n")
    mmwrite(tenx / "matrix.mtx", csc_matrix([[5, 6, 7]]))
    _, _, barcodes = read_10x(tenx)
    assert barcodes == ["NA", "NULL", "c2"]


def test_anndata_string_is_always_column_and_path_reads_table(annotated, tmp_path):
    path = tmp_path / "cells.tsv"
    path.write_text("cell\tbarcode\nc2\t003\nc0\t001\n")
    with pytest.raises(ValueError, match="no lineage-barcode column"):
        from_anndata(annotated, lineage_barcodes=str(path), gene_id_key="gene_ids")
    expression = from_anndata(annotated, lineage_barcodes=path, gene_id_key="gene_ids")
    assert expression.cells == ("c0", "c2")
    assert expression.barcode_labels == ("001", "003")


def test_rejects_invalid_exposures_and_ambiguous_ids(annotated):
    labels = pd.DataFrame({"cell": ["c0"], "barcode": ["a"]})
    annotated.obs["bad_totals"] = [11, 41, 71]
    with pytest.raises(ValueError, match="whole-assay totals"):
        from_anndata(annotated, lineage_barcodes=labels, library_size_key="bad_totals")
    with pytest.raises(ValueError, match="unique cells"):
        from_anndata(annotated, lineage_barcodes=pd.concat([labels, labels]))
    with pytest.raises(ValueError, match="nonempty"):
        from_anndata(annotated, lineage_barcodes=labels.assign(barcode=None))
    with pytest.raises(ValueError, match="no shared cells"):
        from_anndata(annotated, lineage_barcodes=labels.assign(cell="absent"))
    annotated.var["gene_ids"] = ["ENSG0001.1", "ENSG0001.2", "g2"]
    with pytest.raises(ValueError, match="ambiguous"):
        from_anndata(annotated, lineage_barcodes=labels, gene_id_key="gene_ids")


def test_preprocess_uses_selected_cells_and_supplied_bam(
    tmp_path, preprocessing_inputs, monkeypatch
):
    from barcodecnv.prep import bam_pipeline

    adata = fixture_anndata()[[42, 2, 87], [4, 1, 50]]
    original = adata.X.toarray().copy()
    bam = tmp_path / "custom.bam"
    bam.touch()
    bam.with_suffix(".bam.bai").touch()
    sites = tmp_path / "sites.vcf.gz"
    sites.touch()
    commands = []
    selected_names = ["cell42", "cell2", "cell87"]

    import shutil

    from _helpers import count_fixture

    output = count_fixture(tmp_path, selected_names, "chr1,chr2,chr3")

    def fake_native(self, tool, *args):
        commands.append((tool, args))
        assert tool == "bcnv-allele-counter"
        alignment, cells, panel, target, jobs, selection, *settings = args
        assert (alignment, panel, jobs, selection) == (bam, sites, 8, "chr1,chr2,chr3")
        assert settings == ["CB", "UB", 20, 30, 2]
        assert cells.read_text().splitlines() == selected_names
        assert not target.exists()
        shutil.copytree(output, target)

    monkeypatch.setattr(bam_pipeline.Commands, "__call__", fake_native)
    monkeypatch.setattr(shutil, "which", lambda name: "/bin/true")
    labels = pd.read_csv(tmp_path / "cells.tsv", sep="\t", dtype=str).iloc[::-1]
    prepared = api.preprocess(
        api.DualEvidence(
            api.CountsEvidence(
                api.from_anndata(
                    adata, lineage_barcodes=labels, library_size_key="total_counts"
                )
            ),
            api.BamSource(bam),
        ),
        out=tmp_path / "prepared",
        reference=tmp_path / "reference.tsv",
        phased_vcf=tmp_path / "phased.vcf.gz",
        resources=api.Resources.from_paths(
            genes=tmp_path / "genes.tsv",
            genetic_map=tmp_path / "maps",
            snp_vcf=sites,
            tools={"bcnv-allele-counter": "/bin/true"},
        ),
        options=api.PreprocessingOptions(chromosomes="1,2,3", mask_paralog_snps=False),
    )
    bundle = prepared.bundle
    saved = read_bundle(tmp_path / "prepared/prepared.h5")
    np.testing.assert_array_equal(
        saved.expression.toarray(), bundle.expression.toarray()
    )
    assert bundle.cell_ids == tuple(selected_names)
    assert bundle.barcode_labels == ("02", "00", "04")
    assert bundle.gene_ids == ("g1", "g4", "g50")
    np.testing.assert_array_equal(bundle.expression.toarray(), original[:, [1, 0, 2]].T)
    np.testing.assert_array_equal(bundle.libraries, [10000, 10000, 10000])
    np.testing.assert_array_equal(bundle.h1.toarray(), np.full((3, 3), 5))
    np.testing.assert_array_equal(adata.X.toarray(), original)
    metadata = json.loads((tmp_path / "prepared/preprocessing.json").read_text())
    assert metadata["inputs"]["matrix"]["selected_cells"] == 3
    assert metadata["inputs"]["matrix"]["excluded_table_cells"] == 157
    assert metadata["inputs"]["bam"]["path"] == str(bam)
    assert [tool for tool, _ in commands] == ["bcnv-allele-counter"]
    assert metadata["allele_preparation"]["counting_source"] == "bcnv-allele-counter"


def test_anndata_run_with_fitted_reference(tmp_path, preprocessing_inputs):
    adata = fixture_anndata()
    # Simulate user filtering observations; keep all genes, and fit the reference from these cells.
    adata = adata[:80]
    values = np.r_[np.full(60, 0.002), 0.88]
    panel = tmp_path / "panel"
    write_panel(
        panel, [*[f"g{i}" for i in range(60)], "outside"], np.c_[values, values]
    )
    result = api.run_pipeline(
        api.DualEvidence(
            api.CountsEvidence(
                api.from_anndata(
                    adata,
                    lineage_barcodes=tmp_path / "cells.tsv",
                    library_size_key="total_counts",
                )
            ),
            api.BamSource(tmp_path / "cached.bam"),
        ),
        reference_panel=panel,
        phased_vcf=tmp_path / "phased.vcf.gz",
        out=tmp_path / "run",
        resources=api.Resources.from_paths(
            genes=tmp_path / "genes.tsv",
            genetic_map=tmp_path / "maps",
            snp_vcf=tmp_path / "panel.vcf.gz",
        ),
        preprocessing=api.PreprocessingOptions(chromosomes="1,2,3"),
        inference=api.InferenceOptions(),
    )
    assert result.calls.prepared.bundle.cell_ids == tuple(adata.obs_names)
    assert result.calls.classes.shape[0] == 4
    audit = json.loads(
        (tmp_path / "run/preprocessing/reference_fit/fit.json").read_text()
    )
    assert audit["assay_inputs"]["selected_cells"] == 80
    assert audit["assay_inputs"]["matrix"]["kind"] == "anndata"
    assert (
        json.loads((tmp_path / "run/pipeline.json").read_text())["status"] == "complete"
    )


def test_load_cells_falls_back_to_unambiguous_gene_name_and_maps_to_ensg(
    tmp_path, caplog
):
    import logging

    gtf = tmp_path / "genes.gtf"
    gtf.write_text(
        "\n".join(
            [
                'chr1\tGENCODE\tgene\t1000\t2000\t.\t+\t.\tgene_id "ENSG00000000001.1"; gene_name "ALPHA";',
                'chr1\tGENCODE\tgene\t3000\t4000\t.\t+\t.\tgene_id "ENSG00000000002.1"; gene_name "BETA";',
                'chr2\tGENCODE\tgene\t5000\t6000\t.\t+\t.\tgene_id "ENSG00000000003.1"; gene_name "AMBIG";',
                'chr2\tGENCODE\tgene\t7000\t8000\t.\t+\t.\tgene_id "ENSG00000000004.1"; gene_name "AMBIG";',
                'chr3\tGENCODE\tgene\t9000\t10000\t.\t+\t.\tgene_id "ENSG00000000005.1"; gene_name "GAMMA";',
            ]
        )
        + "\n"
    )
    rng = np.random.default_rng(7)
    counts = rng.integers(1, 10, size=(6, 4))
    adata = ad.AnnData(
        X=counts,
        obs=pd.DataFrame(
            {"clone": ["B1", "B1", "B1", "B2", "B2", "B2"]},
            index=[f"c{i}" for i in range(6)],
        ),
        var=pd.DataFrame(index=["ALPHA", "BETA", "AMBIG", "GAMMA"]),
    )
    expr = api.from_anndata(adata, lineage_barcodes="clone")
    # Ensembl-keyed reference must still work seamlessly with symbol-keyed AnnData.
    ext_ref = {
        "ENSG00000000001": 0.4,
        "ENSG00000000002": 0.3,
        "ENSG00000000005": 0.3,
    }
    with caplog.at_level(logging.INFO, logger="barcodecnv.io.loading"):
        prep = api.preprocess(expr, genes=gtf, reference=ext_ref)
    assert prep.bundle.gene_ids == (
        "ENSG00000000001",
        "ENSG00000000002",
        "ENSG00000000005",
    )
    assert np.allclose(prep.bundle.reference_fractions, [0.4, 0.3, 0.3])
    assert any("gene_name -> gene_id" in r.message for r in caplog.records)


def test_load_cells_warns_on_low_gene_overlap(tmp_path, caplog):
    import logging

    gtf = tmp_path / "genes.gtf"
    gtf.write_text(
        'chr1\tGENCODE\tgene\t1000\t2000\t.\t+\t.\tgene_id "ENSG00000000001.1"; gene_name "MATCH1";\n'
    )
    n_genes = 600
    var_names = ["MATCH1"] + [f"UNMATCHED_{i}" for i in range(n_genes - 1)]
    counts = np.ones((4, n_genes), dtype=np.int64)
    adata = ad.AnnData(
        X=counts,
        obs=pd.DataFrame(
            {"clone": ["B1", "B1", "B2", "B2"]},
            index=[f"c{i}" for i in range(4)],
        ),
        var=pd.DataFrame(index=var_names),
    )
    expr = api.from_anndata(adata, lineage_barcodes="clone")
    with caplog.at_level(logging.WARNING, logger="barcodecnv.io.loading"):
        prep = api.preprocess(expr, genes=gtf)
    assert prep.bundle.gene_ids == ("ENSG00000000001",)
    assert any("Low gene annotation overlap" in r.message for r in caplog.records)


def test_mixed_gene_ids_and_symbol_keyed_reference_in_public_preprocess(tmp_path):
    """Per-feature matching retains mixed Ensembl+symbol matrices and symbol references."""
    gtf = tmp_path / "genes.gtf"
    gtf.write_text(
        "\n".join(
            [
                'chr1\tGENCODE\tgene\t1000\t2000\t.\t+\t.\tgene_id "ENSG00000000001.1"; gene_name "ALPHA";',
                'chr1\tGENCODE\tgene\t3000\t4000\t.\t+\t.\tgene_id "ENSG00000000002.1"; gene_name "BETA";',
                'chr2\tGENCODE\tgene\t5000\t6000\t.\t+\t.\tgene_id "ENSG00000000003.1"; gene_name "GAMMA";',
            ]
        )
        + "\n"
    )
    counts = np.full((6, 3), 5, dtype=np.int64)
    obs = pd.DataFrame(
        {"clone": ["B1", "B1", "B1", "B2", "B2", "B2"]},
        index=[f"c{i}" for i in range(6)],
    )
    # 1. Mixed matrix: 1 exact Ensembl ID + 2 unambiguous HGNC symbols -> keep all 3!
    adata_mixed = ad.AnnData(
        X=counts, obs=obs, var=pd.DataFrame(index=["ENSG00000000001", "BETA", "GAMMA"])
    )
    prep_mixed = api.preprocess(
        api.from_anndata(adata_mixed, lineage_barcodes="clone"), genes=gtf
    )
    assert prep_mixed.bundle.gene_ids == (
        "ENSG00000000001",
        "ENSG00000000002",
        "ENSG00000000003",
    )

    # 2. Fully symbol-keyed matrix + matching symbol-keyed reference in public preprocess()
    adata_sym = ad.AnnData(
        X=counts, obs=obs, var=pd.DataFrame(index=["ALPHA", "BETA", "GAMMA"])
    )
    sym_ref = {"ALPHA": 0.5, "BETA": 0.3, "GAMMA": 0.2}
    prep_sym = api.preprocess(
        api.from_anndata(adata_sym, lineage_barcodes="clone"),
        genes=gtf,
        reference=sym_ref,
    )
    assert prep_sym.bundle.gene_ids == (
        "ENSG00000000001",
        "ENSG00000000002",
        "ENSG00000000003",
    )
    assert np.allclose(prep_sym.bundle.reference_fractions, [0.5, 0.3, 0.2])

    # And swapping in a symbol-keyed reference later via with_reference() also works
    swapped = api.with_reference(prep_sym, {"ALPHA": 0.2, "BETA": 0.6, "GAMMA": 0.2})
    assert np.allclose(swapped.bundle.reference_fractions, [0.2, 0.6, 0.2])


def test_anndata_duplicate_gene_id_and_library_size_keys():
    x = csc_matrix(np.array([[1.0, 2.0], [3.0, 4.0]]))
    obs = pd.DataFrame(
        [["bc1", 10, 10], ["bc2", 10, 10]],
        index=["c1", "c2"],
        columns=["bc", "lib", "lib"],
    )
    var = pd.DataFrame(
        [["G1", "G1"], ["G2", "G2"]],
        index=["v1", "v2"],
        columns=["gid", "gid"],
    )
    adata_dup_var = ad.AnnData(
        X=x, obs=pd.DataFrame({"bc": ["bc1", "bc2"]}, index=["c1", "c2"]), var=var
    )
    with pytest.raises(ValueError, match="duplicated"):
        bc.from_anndata(adata_dup_var, lineage_barcodes="bc", gene_id_key="gid")

    adata_dup_obs = ad.AnnData(X=x, obs=obs, var=pd.DataFrame(index=["G1", "G2"]))
    with pytest.raises(ValueError, match="duplicated"):
        bc.from_anndata(adata_dup_obs, lineage_barcodes="bc", library_size_key="lib")


def test_anndata_filter_obs_gene_prefix_and_min_barcode_cells(tmp_path):
    counts = np.array(
        [
            [5, 6, 100],  # c0: GRCh38, confident, B1
            [7, 8, 100],  # c1: GRCh38, confident, B1
            [3, 4, 100],  # c2: GRCh38, confident, B2 (singleton)
            [2, 3, 100],  # c3: GRCh38, confident, unassigned
            [9, 9, 100],  # c4: GRCh38, multiplet, NA
            [1, 1, 200],  # c5: GRCm39, confident, B1 (mouse cell)
            [4, 4, 100],  # c6: NaN gem_call, should never match "nan"
        ],
        dtype=np.float32,
    )
    obs = pd.DataFrame(
        {
            "clone_id": ["B1", "B1", "B2", "unassigned", "NA", "B1", "B1"],
            "gem_call": [
                "GRCh38",
                "GRCh38",
                "GRCh38",
                "GRCh38",
                "GRCh38",
                "GRCm39",
                np.nan,
            ],
            "assignment_class": [
                "confident",
                "confident",
                "confident",
                "confident",
                "multiplet",
                "confident",
                "confident",
            ],
            "orig_total": [200] * 7,
        },
        index=[f"c{i}" for i in range(7)],
    )
    var = pd.DataFrame(index=["GRCh38-ENSG1", "GRCh38-ENSG2", "GRCm39-ENSMUSG1"])
    adata = ad.AnnData(
        X=None,
        obs=obs,
        var=var,
        layers={"counts": csc_matrix(counts)},
    )

    # Without filtering out c4, literal "NA" fails loudly with actionable guidance.
    with pytest.raises(ValueError, match="--na-barcodes NA"):
        from_anndata(adata, lineage_barcodes="clone_id", layer="counts")

    # Filtering to confident human cells removes c4 ("NA"), while na_barcodes skips "unassigned".
    filtered = from_anndata(
        adata,
        lineage_barcodes="clone_id",
        layer="counts",
        filter_obs={"gem_call": "GRCh38", "assignment_class": "confident"},
        gene_prefix="GRCh38-",
        na_barcodes="unassigned",
        min_barcode_cells=2,
    )
    assert filtered.cells == ("c0", "c1")
    assert filtered.barcode_labels == ("B1", "B1")
    assert filtered.genes == ("ENSG1", "ENSG2")
    # Library sizes recomputed from retained human genes only (not GRCm39 UMI counts).
    np.testing.assert_array_equal(filtered.libraries, [11.0, 15.0])
    assert filtered.metadata["dropped_small_barcodes"] == 1
    assert filtered.metadata["dropped_small_barcode_cells"] == 1
    assert filtered.metadata["skipped_na_barcode_cells"] == 1
    assert filtered.metadata["unfiltered_genes"] == 3

    # NaN in obs must not match filter value "nan".
    with pytest.raises(ValueError, match="matched filter_obs"):
        from_anndata(
            adata,
            lineage_barcodes="clone_id",
            layer="counts",
            filter_obs={"gem_call": "nan"},
        )

    # Empty gene_prefix match raises.
    with pytest.raises(ValueError, match="gene_prefix"):
        from_anndata(
            adata,
            lineage_barcodes="clone_id",
            layer="counts",
            na_barcodes=("NA", "unassigned"),
            gene_prefix="NOPE-",
        )

    # Impossible min_barcode_cells raises clearly.
    with pytest.raises(ValueError, match="min_barcode_cells=10"):
        from_anndata(
            adata,
            lineage_barcodes="clone_id",
            layer="counts",
            filter_obs={"gem_call": "GRCh38", "assignment_class": "confident"},
            na_barcodes="unassigned",
            min_barcode_cells=10,
        )

    # Boolean mask filter works without mutating caller array and supports library_size_key.
    mask = np.array([True, True, False, False, False, False, False])
    by_mask = from_anndata(
        adata,
        lineage_barcodes="clone_id",
        layer="counts",
        filter_obs=mask,
        gene_prefix="GRCh38-",
        library_size_key="orig_total",
    )
    assert by_mask.cells == ("c0", "c1")
    np.testing.assert_array_equal(by_mask.libraries, [200.0, 200.0])

    # from_10x also honors na_barcodes and min_barcode_cells.
    from scipy.io import mmwrite

    tenx = tmp_path / "tenx_bc"
    tenx.mkdir()
    mmwrite(tenx / "matrix.mtx", csc_matrix(np.array([[2, 3, 4, 5], [1, 1, 1, 1]])))
    (tenx / "features.tsv").write_text(
        "G1\tG1\tGene Expression\nG2\tG2\tGene Expression\n"
    )
    (tenx / "barcodes.tsv").write_text("c0\nc1\nc2\nc3\n")
    bc_tsv = tmp_path / "labels.tsv"
    bc_tsv.write_text("cell\tbarcode\nc1\tB1\nc2\tB2\nc0\tB1\nc3\tNA\n")
    expr_10x = bc.from_10x(
        tenx,
        lineage_barcodes=bc_tsv,
        na_barcodes="NA",
        min_barcode_cells=2,
    )
    assert expr_10x.cells == ("c1", "c0")
    np.testing.assert_array_equal(expr_10x.counts.toarray(), [[3, 2], [1, 1]])
    assert expr_10x.metadata["skipped_na_barcode_cells"] == 1
    assert expr_10x.metadata["dropped_small_barcodes"] == 1
    assert expr_10x.metadata["dropped_small_barcode_cells"] == 1
    assert expr_10x.barcode_labels == ("B1", "B1")


def test_filter_obs_series_validates_index_and_preprocess_bam_serializes_filters(
    tmp_path, preprocessing_inputs
):

    adata = fixture_anndata()[:4, [0, 1, 2]].copy()
    adata.obs["clone_id"] = ["B1", "B1", "B2", "NA"]
    adata.obs["gem_call"] = ["GRCh38", "GRCh38", "GRCm39", "GRCh38"]

    # Matching Series index works cleanly.
    aligned = pd.Series([True, True, False, False], index=adata.obs_names, dtype=bool)
    expr_series = from_anndata(
        adata,
        lineage_barcodes="clone_id",
        filter_obs=aligned,
        library_size_key="total_counts",
    )
    assert expr_series.cells == ("cell0", "cell1")

    # Reordered Series index must raise instead of applying positionally.
    reordered = aligned.iloc[::-1]
    with pytest.raises(ValueError, match="Series index"):
        from_anndata(
            adata,
            lineage_barcodes="clone_id",
            filter_obs=reordered,
            library_size_key="total_counts",
        )

    # BAM preparation must write
    # valid JSON manifests for both boolean NumPy masks and set-valued dict filters.
    full_adata = fixture_anndata()
    cell_order = list(full_adata.obs_names)
    full_adata.obs["clone_id"] = [
        "NA" if i == len(cell_order) - 1 else "B1" for i in range(len(cell_order))
    ]
    full_adata.obs["gem_call"] = [
        "GRCm39" if i == 0 else "GRCh38" for i in range(len(cell_order))
    ]

    mask_keep = np.array(
        [i != 0 and i != len(cell_order) - 1 for i in range(len(cell_order))],
        dtype=bool,
    )

    out_mask = tmp_path / "bam_mask"
    expression = from_anndata(
        full_adata,
        lineage_barcodes="clone_id",
        library_size_key="total_counts",
        filter_obs=mask_keep,
        na_barcodes={"NA"},
    )
    api.preprocess(
        api.DualEvidence(
            api.CountsEvidence(expression), api.BamSource(tmp_path / "cached.bam")
        ),
        resources=api.Resources.from_paths(
            genes=tmp_path / "genes.tsv",
            genetic_map=tmp_path / "maps",
            snp_vcf=tmp_path / "panel.vcf.gz",
        ),
        reference=tmp_path / "reference.tsv",
        phased_vcf=tmp_path / "phased.vcf.gz",
        options=api.PreprocessingOptions(chromosomes="1,2,3"),
        out=out_mask,
    )
    manifest_mask = json.loads((out_mask / "preprocessing.json").read_text())
    assert manifest_mask["arguments"]["filter_obs"] == "<boolean-mask>"
    assert manifest_mask["arguments"]["na_barcodes"] == ["NA"]

    out_set = tmp_path / "bam_set"
    expression = from_anndata(
        full_adata,
        lineage_barcodes="clone_id",
        library_size_key="total_counts",
        filter_obs={"gem_call": {"GRCh38"}},
        na_barcodes={"NA"},
    )
    api.preprocess(
        api.DualEvidence(
            api.CountsEvidence(expression), api.BamSource(tmp_path / "cached.bam")
        ),
        resources=api.Resources.from_paths(
            genes=tmp_path / "genes.tsv",
            genetic_map=tmp_path / "maps",
            snp_vcf=tmp_path / "panel.vcf.gz",
        ),
        reference=tmp_path / "reference.tsv",
        phased_vcf=tmp_path / "phased.vcf.gz",
        options=api.PreprocessingOptions(chromosomes="1,2,3"),
        out=out_set,
    )
    manifest_set = json.loads((out_set / "preprocessing.json").read_text())
    assert manifest_set["arguments"]["filter_obs"] == {"gem_call": ["GRCh38"]}
    assert manifest_set["arguments"]["na_barcodes"] == ["NA"]
