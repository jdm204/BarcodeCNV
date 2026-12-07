"""Tests for schema-1 ReferencePanel serialization and AnnData/table builders."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.io import mmwrite
from scipy.sparse import coo_matrix, csr_matrix

import barcodecnv as bc
from barcodecnv import api
from barcodecnv.cli import main
from barcodecnv.prep.panel_builder import _apply_filter_obs, _resolve_gene_mapping
from barcodecnv.prep.reference import ReferencePanel, read_panel, write_panel


def _sample_gtf_df():
    return pd.DataFrame(
        {
            "gene": ["ENSG00000001", "ENSG00000002", "ENSG00000003", "ENSG00000004"],
            "gene_name": ["GENE1", "GENE2", "GENE3", "GENE4"],
            "chromosome": ["chr1", "chr1", "chr1", "chr2"],
            "start": [100, 200, 300, 400],
            "end": [150, 250, 350, 450],
        }
    )


def _sample_anndata():
    # 6 cells across two donors (normal/tumor) and two cell types; log X + raw counts
    counts = np.array(
        [
            [10, 0, 2, 0],  # c0: d1, B cell, normal
            [12, 2, 4, 0],  # c1: d1, B cell, normal
            [8, 2, 4, 0],  # c2: d1, B cell, normal
            [0, 10, 5, 5],  # c3: d2, T cell, normal
            [0, 14, 7, 7],  # c4: d2, T cell, normal
            [99, 1, 0, 0],  # c5: d2, B cell, tumor (filtered out)
        ],
        dtype=np.float32,
    )
    obs = pd.DataFrame(
        {
            "donor_id": ["d1", "d1", "d1", "d2", "d2", "d2"],
            "cell_type": ["B cell", "B cell", "B cell", "T cell", "T cell", "B cell"],
            "disease": ["normal", "normal", "normal", "normal", "normal", "tumor"],
            "assay": ["10x 3' v4"] * 6,
            "tissue": ["bone_marrow"] * 6,
        },
        index=[f"c{i}" for i in range(6)],
    )
    var = pd.DataFrame(
        {
            "gene_ids": [
                "ENSG00000001.2",
                "ENSG00000002.1",
                "ENSG00000003.4",
                "ENSG00000004.1",
            ]
        },
        index=["GENE1", "GENE2", "GENE3", "GENE4"],
    )
    adata = ad.AnnData(X=csr_matrix(np.log1p(counts)), obs=obs, var=var)
    adata.layers["counts"] = csr_matrix(counts)
    raw_ad = ad.AnnData(X=csr_matrix(counts), obs=obs.copy(), var=var.copy())
    adata.raw = raw_ad
    return adata


def test_write_panel_and_save_roundtrip(tmp_path):
    mat = np.array([[0.7, 0.1], [0.2, 0.7], [0.1, 0.2], [0.0, 0.0]])
    meta = pd.DataFrame(
        {"id": ["p1", "p2"], "study": "test_study", "n_cells": [12, 24.0]}
    )
    panel = ReferencePanel(
        id="my-panel",
        genome="hg38",
        annotation="GENCODE v44",
        genes=("ENSG1.2", "ENSG2", "ENSG3", "ENSG4"),
        profiles=("p1", "p2"),
        expression=mat,
        metadata=meta,
        provenance={
            "recipe": "unit_test",
            "nested": {"k": 1},
            "gene_symbols": ["G1", "G2", "G3", "G4"],
        },
    )

    out = panel.save(tmp_path / "saved_panel")
    reloaded = read_panel(out)
    assert reloaded.id == "my-panel"
    assert reloaded.genome == "hg38"
    assert reloaded.annotation == "GENCODE v44"
    assert reloaded.genes == ("ENSG1", "ENSG2", "ENSG3", "ENSG4")
    assert reloaded.profiles == ("p1", "p2")
    np.testing.assert_allclose(reloaded.expression, mat)
    assert list(reloaded.metadata["n_cells"]) == ["12", "24"]
    assert list(reloaded.metadata["study"]) == ["test_study", "test_study"]
    assert reloaded.provenance["source_provenance"]["nested"] == {"k": 1}

    with pytest.raises(FileExistsError):
        write_panel(out, panel)

    # Corrupting profiles.tsv breaks SHA-256 verification in read_panel
    with (out / "profiles.tsv").open("a") as fh:
        fh.write("corrupt\n")
    with pytest.raises(ValueError, match="checksum"):
        read_panel(out)


def test_panel_from_anndata_in_memory_and_backed_chunks(tmp_path):
    adata = _sample_anndata()
    h5ad_path = tmp_path / "sample.h5ad"
    adata.write_h5ad(h5ad_path)

    # Reject log-normalized X by default
    with pytest.raises(ValueError, match="raw nonnegative integer counts"):
        bc.panel_from_anndata(adata, groupby="cell_type", min_cells=1)

    # In-memory with layer="counts", gene_id_key, filter_obs, min_cells=2, include_pooled=True
    p_mem = bc.panel_from_anndata(
        adata,
        groupby=["donor_id", "cell_type"],
        min_cells=2,
        layer="counts",
        gene_id_key="gene_ids",
        filter_obs={"disease": "normal"},
        include_pooled=True,
        id="bm-test",
    )
    assert set(p_mem.profiles) == {
        "d1_B_cell",
        "d2_T_cell",
    }
    assert p_mem.genes == (
        "ENSG00000001",
        "ENSG00000002",
        "ENSG00000003",
        "ENSG00000004",
    )
    # d1 B cell counts: [30, 4, 10, 0] -> sum=44
    idx_b = p_mem.profiles.index("d1_B_cell")
    np.testing.assert_allclose(
        p_mem.expression[:, idx_b], np.array([30, 4, 10, 0]) / 44.0
    )
    # Metadata auto-populated from obs
    row_b = p_mem.metadata.set_index("id").loc["d1_B_cell"]
    assert row_b["donor"] == "d1"
    assert row_b["capture"] == "10x 3' v4"
    assert row_b["tissue"] == "bone_marrow"
    assert row_b["n_cells"] == "3"

    # Backed .h5ad chunked (chunk_size=2) with use_raw=True and symbol->Ensembl mapping via genes=
    out_dir = tmp_path / "backed_panel"
    p_backed = bc.panel_from_anndata(
        h5ad_path,
        groupby=["donor_id", "cell_type"],
        min_cells=2,
        use_raw=True,
        genes=_sample_gtf_df(),
        filter_obs={"disease": ["normal"]},
        include_pooled=True,
        id="bm-test",
        chunk_size=2,
        out=out_dir,
    )
    np.testing.assert_allclose(p_backed.expression, p_mem.expression)
    reloaded = api.read_panel(out_dir)
    assert reloaded.profiles == p_backed.profiles

    # Boolean mask filter_obs
    bool_mask = np.array([True, True, True, False, False, False])
    p_mask = bc.panel_from_anndata(
        adata, groupby="cell_type", min_cells=2, layer="counts", filter_obs=bool_mask
    )
    assert p_mask.profiles == ("B_cell",)


def test_reference_from_anndata_and_with_reference(tmp_path):
    adata = _sample_anndata()
    h5ad_path = tmp_path / "ref.h5ad"
    adata.write_h5ad(h5ad_path)

    ref_tsv = tmp_path / "nested/reference.tsv"
    prof = api.reference_from_anndata(
        h5ad_path,
        use_raw=True,
        genes=_sample_gtf_df(),
        filter_obs={"disease": "normal"},
        chunk_size=2,
        out=ref_tsv,
    )
    # Normal pooled counts: [30, 28, 22, 12] -> total=92
    assert prof["ENSG00000001"] == pytest.approx(30.0 / 92.0)
    assert prof["ENSG00000004"] == pytest.approx(12.0 / 92.0)
    assert ref_tsv.is_file()
    tsv_df = pd.read_csv(ref_tsv, sep="\t")
    assert list(tsv_df.columns) == ["gene", "fraction"]
    assert tsv_df["fraction"].sum() == pytest.approx(1.0)

    # Refuses overwriting existing reference.tsv
    with pytest.raises(FileExistsError):
        api.reference_from_anndata(adata, layer="counts", out=ref_tsv)


def test_panel_from_table_and_merge_panels(tmp_path):
    tbl_path = tmp_path / "sym_panel.csv"
    pd.DataFrame(
        {
            "gene": ["GENE1", "GENE2", "GENE3", "GENE4"],
            "type_a": [30.0, 10.0, 5.0, 5.0],
            "type_b": [5.0, 25.0, 15.0, 5.0],
        }
    ).to_csv(tbl_path, index=False)

    p1 = bc.panel_from_table(tbl_path, id="panel1", genes=_sample_gtf_df())
    assert p1.genes == ("ENSG00000001", "ENSG00000002", "ENSG00000003", "ENSG00000004")
    assert p1.profiles == ("type_a", "type_b")
    np.testing.assert_allclose(p1.expression[:, 0], np.array([30, 10, 5, 5]) / 50.0)

    p2 = ReferencePanel(
        id="panel2",
        genome="hg38",
        annotation="GENCODE v44",
        genes=("ENSG00000002", "ENSG00000003", "ENSG00000004", "ENSG00000999"),
        profiles=("type_a", "type_c"),
        expression=np.array([[0.2, 0.1], [0.4, 0.2], [0.2, 0.2], [0.2, 0.5]]),
        metadata=pd.DataFrame({"id": ["type_a", "type_c"]}),
        provenance={},
    )

    merged = bc.merge_panels([p1, p2], id="merged", out=tmp_path / "merged_panel")
    # Intersecting genes: ENSG00000002, 0003, 0004; colliding profile IDs prefixed with panel id
    assert merged.genes == ("ENSG00000002", "ENSG00000003", "ENSG00000004")
    assert merged.profiles == (
        "panel1:type_a",
        "panel1:type_b",
        "panel2:type_a",
        "panel2:type_c",
    )
    np.testing.assert_allclose(merged.expression.sum(axis=0), np.ones(4))
    reloaded = read_panel(tmp_path / "merged_panel")
    assert reloaded.profiles == merged.profiles

    p_hg19 = ReferencePanel(
        id="hg19_p",
        genome="hg19",
        annotation="test",
        genes=p1.genes,
        profiles=("x",),
        expression=p1.expression[:, [0]],
        metadata=pd.DataFrame({"id": ["x"]}),
        provenance={},
    )
    with pytest.raises(ValueError, match="differing genomes"):
        bc.merge_panels([p1, p_hg19])


def test_build_panel_cli_and_downstream_fit_reference(tmp_path):
    adata = _sample_anndata()
    h5ad_path = tmp_path / "atlas.h5ad"
    adata.write_h5ad(h5ad_path)

    panel_dir = tmp_path / "cli_panel"
    rc = main(
        [
            "build-panel",
            "--anndata",
            str(h5ad_path),
            "--groupby",
            "donor_id,cell_type",
            "--min-cells",
            "2",
            "--include-pooled",
            "--use-raw",
            "--gene-id-key",
            "gene_ids",
            "--filter",
            "disease=normal",
            "--id",
            "cli-bm",
            "--out",
            str(panel_dir),
        ]
    )
    assert rc == 0
    panel = read_panel(panel_dir)
    assert panel.profiles == ("d1_B_cell", "d2_T_cell")

    # Build a small 10x query matching the panel and verify both fit_reference API and CLI
    matrix = tmp_path / "query_matrix"
    matrix.mkdir()
    (matrix / "features.tsv").write_text(
        "ENSG00000001\tGENE1\tGene Expression\n"
        "ENSG00000002\tGENE2\tGene Expression\n"
        "ENSG00000003\tGENE3\tGene Expression\n"
        "ENSG00000004\tGENE4\tGene Expression\n"
    )
    (matrix / "barcodes.tsv").write_text("c1\tc2\n".replace("\t", "\n"))
    mmwrite(matrix / "matrix.mtx", coo_matrix([[60, 0], [8, 20], [20, 10], [0, 10]]))
    (tmp_path / "cells.tsv").write_text("cell\tbarcode\nc1\tbc1\nc2\tbc1\n")
    genes_tsv = tmp_path / "genes.tsv"
    genes_tsv.write_text(
        "gene\tchromosome\tposition\n"
        "ENSG00000001\t1\t100\n"
        "ENSG00000002\t1\t200\n"
        "ENSG00000003\t1\t300\n"
        "ENSG00000004\t2\t400\n"
    )

    expr = api.from_10x(matrix, lineage_barcodes=tmp_path / "cells.tsv")
    fitted = api.fit_reference(expr, genes=genes_tsv, reference_panel=panel_dir)
    assert fitted.weights["d1_B_cell"] == pytest.approx(0.6875, abs=0.02)

    rc_fit = main(
        [
            "fit-reference",
            "--matrix",
            str(matrix),
            "--lineage-barcodes",
            str(tmp_path / "cells.tsv"),
            "--genes",
            str(genes_tsv),
            "--reference-panel",
            str(panel_dir),
            "--out",
            str(tmp_path / "cli_fit"),
        ]
    )
    assert rc_fit == 0
    assert (tmp_path / "cli_fit/reference.tsv").is_file()
    api.CountsEvidence(expr)  # smoke check compatibility

    # Also test build-panel --table mode
    tbl_path = tmp_path / "tbl.tsv"
    pd.DataFrame(
        {
            "gene": ["ENSG00000001", "ENSG00000002", "ENSG00000003"],
            "pA": [10, 20, 30],
            "pB": [30, 20, 10],
        }
    ).to_csv(tbl_path, sep="\t", index=False)
    rc_tbl = main(
        [
            "build-panel",
            "--table",
            str(tbl_path),
            "--out",
            str(tmp_path / "tbl_panel"),
        ]
    )
    assert rc_tbl == 0
    assert read_panel(tmp_path / "tbl_panel").profiles == ("pA", "pB")


def test_panel_builder_mixed_gene_ids_and_collision_rejection(caplog):
    """Astra Blocker #4a: resolve Ensembl + symbols per row, warn on unmatched, reject collisions."""
    # Two Ensembl IDs + one uniquely mappable symbol carrying counts 1, 1, 98
    df_mixed = pd.DataFrame(
        {
            "gene": ["ENSG00000001", "ENSG00000002", "GENE3", "UNKNOWN_GENE"],
            "pA": [1.0, 1.0, 98.0, 5.0],
        }
    )
    with caplog.at_level("WARNING"):
        panel = bc.panel_from_table(df_mixed, id="mixed", genes=_sample_gtf_df())
    assert panel.genes == ("ENSG00000001", "ENSG00000002", "ENSG00000003")
    np.testing.assert_allclose(panel.expression[:, 0], [0.01, 0.01, 0.98])
    assert "unmatched" in caplog.text

    # Collision: both Ensembl ID and its symbol present -> must raise ValueError
    df_dup = pd.DataFrame(
        {
            "gene": ["ENSG00000001", "GENE1", "ENSG00000002"],
            "pA": [10.0, 20.0, 30.0],
        }
    )
    with pytest.raises(ValueError, match="collision"):
        bc.panel_from_table(df_dup, id="dup", genes=_sample_gtf_df())


def test_panel_metadata_aligned_by_id_in_constructor_and_merge(tmp_path):
    """Astra Blocker #4b: metadata is aligned by profile ID on construction and through merge."""
    mat = np.array([[0.8, 0.2], [0.2, 0.8]])
    # Metadata supplied in reversed B, A order vs expression columns A, B
    meta_rev = pd.DataFrame(
        {
            "id": ["B", "A"],
            "cell_type": ["T cell", "B cell"],
        }
    )
    p1 = ReferencePanel(
        id="p1",
        genome="hg38",
        annotation="GENCODE v44",
        genes=("ENSG00000001", "ENSG00000002"),
        profiles=("A", "B"),
        expression=mat,
        metadata=meta_rev,
        provenance={},
    )
    # Constructor immediately aligns metadata to profile order A, B
    assert list(p1.metadata["id"]) == ["A", "B"]
    assert list(p1.metadata["cell_type"]) == ["B cell", "T cell"]

    p2 = ReferencePanel(
        id="p2",
        genome="hg38",
        annotation="GENCODE v44",
        genes=("ENSG00000001", "ENSG00000002"),
        profiles=("C",),
        expression=np.array([[0.5], [0.5]]),
        metadata=pd.DataFrame({"id": ["C"], "cell_type": ["Myeloid"]}),
        provenance={},
    )
    m_mem = bc.merge_panels([p1, p2], id="m_mem")
    p1_dir = p1.save(tmp_path / "p1_saved")
    m_disk = bc.merge_panels([read_panel(p1_dir), p2], id="m_disk")
    assert list(m_mem.metadata["id"]) == list(m_disk.metadata["id"]) == ["A", "B", "C"]
    assert (
        list(m_mem.metadata["cell_type"])
        == list(m_disk.metadata["cell_type"])
        == ["B cell", "T cell", "Myeloid"]
    )


def test_backed_h5ad_layer_stays_disk_backed(tmp_path, monkeypatch):
    """Astra re-review Finding #3: H5AD layer read directly from HDF5 without eager reads."""
    import h5py
    from scipy.sparse import issparse

    from barcodecnv.prep import panel_builder as pb

    adata = _sample_anndata()
    adata.layers["unused"] = csr_matrix(np.ones(adata.shape, dtype=np.int32) * 7)
    h5ad_path = tmp_path / "backed_layer.h5ad"
    adata.write_h5ad(h5ad_path)

    # 1. anndata.read_h5ad must NEVER be called for path inputs (avoids eager layer loading)
    def _forbid_read_h5ad(*args, **kwargs):
        raise AssertionError("anndata.read_h5ad must not be called for H5AD paths")

    monkeypatch.setattr(ad, "read_h5ad", _forbid_read_h5ad)

    # 2. Track HDF5 keys accessed and capture the X object handed to _chunked_group_sum
    accessed_keys: list[str] = []
    orig_getitem = h5py.Group.__getitem__

    def _spy_getitem(self, name):
        accessed_keys.append(str(name))
        return orig_getitem(self, name)

    monkeypatch.setattr(h5py.Group, "__getitem__", _spy_getitem)

    captured_x: list[object] = []
    orig_chunked = pb._chunked_group_sum

    def _spy_chunked(X, *args, **kwargs):
        captured_x.append(X)
        return orig_chunked(X, *args, **kwargs)

    monkeypatch.setattr(pb, "_chunked_group_sum", _spy_chunked)

    p_mem = bc.panel_from_anndata(
        adata,
        groupby="cell_type",
        min_cells=2,
        layer="counts",
        gene_id_key="gene_ids",
        filter_obs={"disease": "normal"},
    )
    captured_x.clear()
    accessed_keys.clear()
    p_backed = bc.panel_from_anndata(
        h5ad_path,
        groupby="cell_type",
        min_cells=2,
        layer="counts",
        gene_id_key="gene_ids",
        filter_obs={"disease": "normal"},
        chunk_size=1,
    )
    assert len(captured_x) == 1
    assert not issparse(captured_x[0])
    assert not isinstance(captured_x[0], np.ndarray)
    assert "unused" not in accessed_keys
    assert "X" not in accessed_keys
    np.testing.assert_allclose(p_backed.expression, p_mem.expression)

    # Same guarantee for reference_from_anndata
    captured_x.clear()
    accessed_keys.clear()
    prof_backed = api.reference_from_anndata(
        h5ad_path,
        layer="counts",
        gene_id_key="gene_ids",
        filter_obs={"disease": "normal"},
        chunk_size=1,
    )
    assert len(captured_x) == 1
    assert not issparse(captured_x[0])
    assert not isinstance(captured_x[0], np.ndarray)
    assert "unused" not in accessed_keys
    assert "X" not in accessed_keys
    assert sum(prof_backed.values()) == pytest.approx(1.0)


def test_read_panel_save_retains_gene_symbols(tmp_path):
    """Astra finding: read_panel().save() must preserve gene_symbols instead of Ensembl IDs."""
    import h5py

    df = pd.DataFrame(
        {
            "gene": ["GENE1", "GENE2", "GENE3"],
            "pA": [10.0, 20.0, 30.0],
        }
    )
    p1_dir = tmp_path / "panel_first"
    bc.panel_from_table(df, id="sym", genes=_sample_gtf_df(), out=p1_dir)
    reloaded = read_panel(p1_dir)
    assert reloaded.provenance["gene_symbols"] == ["GENE1", "GENE2", "GENE3"]

    p2_dir = tmp_path / "panel_second"
    reloaded.save(p2_dir)
    with h5py.File(p2_dir / "expression.h5", "r") as fh:
        syms = list(fh["gene_symbols"].asstr()[:])
    assert syms == ["GENE1", "GENE2", "GENE3"]


def test_pln_warns_on_shallow_pooled_depth(caplog):
    """Astra finding: shallow pooled depth (< 10,000 UMIs) emits an explicit PLN warning."""
    from barcodecnv.prep.reference import fit_reference

    p = ReferencePanel(
        id="shallow",
        genome="hg38",
        annotation="GENCODE v44",
        genes=("G1", "G2", "G3", "G4"),
        profiles=("A", "B"),
        expression=np.array([[0.4, 0.1], [0.3, 0.2], [0.2, 0.3], [0.1, 0.4]]),
        metadata=pd.DataFrame({"id": ["A", "B"]}),
        provenance={},
    )
    genes = pd.DataFrame(
        {
            "gene": ["G1", "G2", "G3", "G4"],
            "chromosome": "chr1",
            "position": [1, 2, 3, 4],
        }
    )
    with caplog.at_level("WARNING"):
        fit = fit_reference(
            p,
            ("G1", "G2", "G3", "G4"),
            np.array([250.0, 250.0, 250.0, 250.0]),
            genes,
            genome="hg38",
            method="pln",
        )
    assert "shallow pooled depth" in caplog.text
    assert fit.audit["pooled_umi_total"] == pytest.approx(1000.0)


def test_panel_from_anndata_include_pooled_deduplicates_identical_groups():
    """Skip pooled_<val> when its exact cell set already equals an emitted fine group."""
    counts = np.array(
        [
            [10, 2, 1, 0],  # c0: d1, B cell (pooled != fine: 4 vs 2 cells)
            [12, 2, 2, 0],  # c1: d1, B cell
            [8, 4, 2, 0],  # c2: d2, B cell
            [9, 3, 2, 0],  # c3: d2, B cell
            [0, 10, 4, 2],  # c4: d1, T cell (only donor d1 -> pooled == d1_T_cell)
            [0, 12, 5, 3],  # c5: d1, T cell
            [1, 1, 10, 8],  # c6: d1, NK cell (1 cell < min_cells)
            [1, 2, 12, 9],  # c7: d2, NK cell (1 cell < min_cells -> pooled_NK_cell = 2)
        ],
        dtype=np.float32,
    )
    obs = pd.DataFrame(
        {
            "donor_id": ["d1", "d1", "d2", "d2", "d1", "d1", "d1", "d2"],
            "cell_type": [
                "B cell",
                "B cell",
                "B cell",
                "B cell",
                "T cell",
                "T cell",
                "NK cell",
                "NK cell",
            ],
        },
        index=[f"c{i}" for i in range(8)],
    )
    adata = ad.AnnData(
        X=csr_matrix(counts),
        obs=obs,
        var=pd.DataFrame(
            index=["ENSG00000001", "ENSG00000002", "ENSG00000003", "ENSG00000004"]
        ),
    )
    panel = bc.panel_from_anndata(
        adata,
        groupby=["donor_id", "cell_type"],
        min_cells=2,
        include_pooled=True,
        id="dedup-pooled",
    )
    assert set(panel.profiles) == {
        "d1_B_cell",
        "d2_B_cell",
        "pooled_B_cell",
        "d1_T_cell",
        "pooled_NK_cell",
    }
    assert "pooled_T_cell" not in panel.profiles
    meta_idx = panel.metadata.set_index("id")
    assert meta_idx.loc["pooled_B_cell", "n_cells"] == "4"
    assert meta_idx.loc["pooled_NK_cell", "n_cells"] == "2"


def test_in_memory_panel_without_id_column_saves_fit(tmp_path):
    """Astra re-review Finding #5: positional metadata without 'id' normalizes on construction and exports fit cleanly."""
    tbl = pd.DataFrame(
        {
            "gene": ["ENSG00000001", "ENSG00000002", "ENSG00000003", "ENSG00000004"],
            "pA": [40.0, 30.0, 20.0, 10.0],
            "pB": [10.0, 20.0, 30.0, 40.0],
        }
    )
    panel = bc.panel_from_table(
        tbl,
        id="pos-meta",
        metadata=pd.DataFrame({"donor": ["d1", "d2"]}),
    )
    assert list(panel.metadata["id"]) == ["pA", "pB"]
    assert list(panel.metadata["donor"]) == ["d1", "d2"]

    expr = api.ExpressionInput(
        csr_matrix(np.array([[2500], [2500], [2500], [2500]], dtype=np.int64)).tocsc(),
        ("ENSG00000001", "ENSG00000002", "ENSG00000003", "ENSG00000004"),
        ("c1",),
        np.array([10000.0]),
        barcode_labels=("B1",),
    )
    genes = pd.DataFrame(
        {
            "gene": ["ENSG00000001", "ENSG00000002", "ENSG00000003", "ENSG00000004"],
            "chromosome": ["chr1", "chr1", "chr1", "chr2"],
            "position": [100, 200, 300, 400],
        }
    )
    fit_dir = tmp_path / "direct_fit"
    fitted = api.fit_reference(expr, genes=genes, reference_panel=panel, out=fit_dir)
    assert (fit_dir / "reference.tsv").is_file()
    assert (fit_dir / "weights.tsv").is_file()
    assert (fit_dir / "fit.json").is_file()
    w_df = pd.read_csv(fit_dir / "weights.tsv", sep="\t")
    assert list(w_df["id"]) == ["pA", "pB"]
    assert list(w_df["donor"]) == ["d1", "d2"]
    assert fitted.weights["pA"] == pytest.approx(0.5, abs=0.05)


def test_panel_from_anndata_does_not_mutate_caller_filter_obs():
    """Astra re-review Finding #6: caller-supplied Boolean filter_obs mask is never mutated."""
    counts = np.array([[10, 5], [12, 6], [8, 4]], dtype=np.float32)
    obs = pd.DataFrame(
        {"cell_type": ["B_cell", "B_cell", np.nan]},
        index=["c0", "c1", "c2"],
    )
    var = pd.DataFrame(index=["ENSG00000001", "ENSG00000002"])
    adata = ad.AnnData(X=csr_matrix(counts), obs=obs, var=var)

    caller_mask = np.array([True, True, True], dtype=bool)
    panel = bc.panel_from_anndata(
        adata, groupby="cell_type", min_cells=2, filter_obs=caller_mask
    )
    assert panel.profiles == ("B_cell",)
    np.testing.assert_array_equal(caller_mask, np.array([True, True, True], dtype=bool))


def test_backed_csc_anndata_reads_each_stored_count_once(tmp_path, monkeypatch):
    """Astra 9ba27ce Finding #2: backed CSC aggregation uses column blocks so each count is read once."""
    import h5py
    from scipy.sparse import csc_matrix

    rng = np.random.default_rng(7)
    counts = rng.poisson(0.5, size=(60, 12)).astype(np.int32)
    counts[0, 0] = max(counts[0, 0], 1)
    obs = pd.DataFrame(
        {"cell_type": ["A"] * 30 + ["B"] * 30},
        index=[f"c{i}" for i in range(60)],
    )
    var = pd.DataFrame(index=[f"ENSG{i:08d}" for i in range(12)])

    csr_path = tmp_path / "counts_csr.h5ad"
    csc_path = tmp_path / "counts_csc.h5ad"
    ad.AnnData(X=csr_matrix(counts), obs=obs, var=var).write_h5ad(csr_path)
    ad.AnnData(X=csc_matrix(counts), obs=obs, var=var).write_h5ad(csc_path)
    expected_nnz = int(csr_matrix(counts).nnz)

    reads: list[int] = []
    orig_getitem = h5py.Dataset.__getitem__

    def _spy_ds_getitem(self, key):
        res = orig_getitem(self, key)
        if self.name.endswith("/data"):
            reads.append(int(np.size(res)))
        return res

    monkeypatch.setattr(h5py.Dataset, "__getitem__", _spy_ds_getitem)

    reads.clear()
    p_csr = bc.panel_from_anndata(
        csr_path, groupby="cell_type", min_cells=5, chunk_size=5
    )
    csr_reads = sum(reads)

    reads.clear()
    p_csc = bc.panel_from_anndata(
        csc_path, groupby="cell_type", min_cells=5, chunk_size=5
    )
    csc_reads = sum(reads)

    np.testing.assert_allclose(p_csc.expression, p_csr.expression)
    assert csr_reads == expected_nnz
    assert csc_reads == expected_nnz


def test_saved_custom_panel_provenance_records_source_selection_and_cell_digest(
    tmp_path,
):
    """Astra 9ba27ce Finding #3: saved custom panel records source, filter_obs, gene mapping, and cell digest."""
    import hashlib
    import tomllib

    counts = np.array(
        [
            [99, 1],  # c0 normal
            [99, 1],  # c1 normal
            [1, 99],  # c2 tumor
            [1, 99],  # c3 tumor
        ],
        dtype=np.float32,
    )
    obs = pd.DataFrame(
        {
            "cell_type": ["B_cell"] * 4,
            "disease": ["normal", "normal", "tumor", "tumor"],
        },
        index=["c0", "c1", "c2", "c3"],
    )
    var = pd.DataFrame(
        {"ens": ["ENSG00000001", "ENSG00000002"]}, index=["GENE1", "GENE2"]
    )
    h5ad_path = tmp_path / "cohort.h5ad"
    ad.AnnData(X=csr_matrix(counts), obs=obs, var=var).write_h5ad(h5ad_path)

    out_norm = tmp_path / "panel_normal"
    out_tum = tmp_path / "panel_tumor"
    out_mask = tmp_path / "panel_mask"

    bc.panel_from_anndata(
        h5ad_path,
        groupby="cell_type",
        min_cells=2,
        gene_id_key="ens",
        filter_obs={"disease": "normal"},
        out=out_norm,
    )
    bc.panel_from_anndata(
        h5ad_path,
        groupby="cell_type",
        min_cells=2,
        gene_id_key="ens",
        filter_obs={"disease": "tumor"},
        out=out_tum,
    )
    bc.panel_from_anndata(
        h5ad_path,
        groupby="cell_type",
        min_cells=2,
        gene_id_key="ens",
        filter_obs=np.array([True, True, False, False]),
        out=out_mask,
    )

    toml_norm = (out_norm / "panel.toml").read_text()
    toml_tum = (out_tum / "panel.toml").read_text()
    assert toml_norm != toml_tum

    spec_norm = tomllib.loads(toml_norm)["provenance"]
    spec_tum = tomllib.loads(toml_tum)["provenance"]
    spec_mask = tomllib.loads((out_mask / "panel.toml").read_text())["provenance"]

    assert spec_norm["input_source"] == str(h5ad_path)
    assert spec_norm["gene_id_key"] == "ens"
    assert spec_norm["filter_obs"] == {"disease": "normal"}
    assert spec_tum["filter_obs"] == {"disease": "tumor"}
    assert spec_norm["selected_cells_sha256"] != spec_tum["selected_cells_sha256"]
    expected_norm_sha = hashlib.sha256(b"c0\nc1").hexdigest()
    assert spec_norm["selected_cells_sha256"] == expected_norm_sha
    assert spec_mask["filter_obs"] == "boolean_mask"
    assert spec_mask["selected_cells_sha256"] == expected_norm_sha
    assert spec_mask["selected_cells_count"] == 2


def test_duplicate_profile_names_rejected_in_tsv_and_anndata_collision_suffix_safe(
    tmp_path,
):
    """Astra 9ba27ce Finding #4: duplicate TSV headers raise ValueError; AnnData suffixes reserve genuine IDs."""
    dup_tsv = tmp_path / "dup.tsv"
    dup_tsv.write_text("gene\tB\tB\nENSG00000001\t10\t20\nENSG00000002\t30\t40\n")
    with pytest.raises(ValueError, match="unique"):
        bc.panel_from_table(dup_tsv)

    # Literal string headers and gene IDs (001, 002, 1, NA) must be preserved identically across CSV and DataFrame
    lit_csv = tmp_path / "literal_headers.csv"
    lit_csv.write_text("gene,001,1,NA\n001,10,20,30\n002,30,20,10\nNA,5,5,5\n")
    p_csv = bc.panel_from_table(lit_csv)
    assert p_csv.genes == ("001", "002", "NA")
    assert p_csv.profiles == ("001", "1", "NA")
    p_df = bc.panel_from_table(
        pd.DataFrame(
            {
                "gene": ["001", "002", "NA"],
                "001": [10.0, 30.0, 5.0],
                "1": [20.0, 20.0, 5.0],
                "NA": [30.0, 10.0, 5.0],
            }
        )
    )
    assert p_df.genes == p_csv.genes
    assert p_df.profiles == p_csv.profiles
    np.testing.assert_allclose(p_csv.expression, p_df.expression)

    # Distinct group labels A, A!, A_2 sanitize to A, A, A_2; collision suffix must skip A_2 -> A_3
    counts = np.array(
        [[10, 2], [10, 2], [2, 10], [2, 10], [5, 5], [5, 5]], dtype=np.float32
    )
    obs = pd.DataFrame(
        {"grp": ["A", "A", "A!", "A!", "A_2", "A_2"]},
        index=[f"c{i}" for i in range(6)],
    )
    var = pd.DataFrame(index=["ENSG00000001", "ENSG00000002"])
    adata = ad.AnnData(X=csr_matrix(counts), obs=obs, var=var)
    panel = bc.panel_from_anndata(adata, groupby="grp", min_cells=2)
    assert len(panel.profiles) == 3
    assert len(set(panel.profiles)) == 3
    assert "A" in panel.profiles and "A_2" in panel.profiles and "A_3" in panel.profiles


def test_panel_builder_null_gene_name_and_nonbool_filter_obs():
    coords = pd.DataFrame(
        {
            "gene": ["ENSG000001", "ENSG000002", "ENSG000003"],
            "gene_name": [None, np.nan, "ACTB"],
        }
    )
    keep, mapped_ids, mapped_syms = _resolve_gene_mapping(
        ["None", "nan", "ENSG000001", "ACTB"], coords
    )
    assert list(keep) == [2, 3]
    assert mapped_ids == ("ENSG000001", "ENSG000003")
    assert mapped_syms == ("ENSG000001", "ACTB")

    obs = pd.DataFrame({"cell": ["c1", "c2"]})
    with pytest.raises(ValueError, match="boolean"):
        _apply_filter_obs(obs, [0, 1])
    with pytest.raises(ValueError, match="boolean"):
        _apply_filter_obs(obs, ["yes", "no"])


def test_write_panel_toml_nested_array_tables_and_zero_prediction_fit(tmp_path):
    """write_panel round-trips nested dicts in provenance.sources, and global/regional survive zero rows."""
    from barcodecnv.prep.reference import (
        ReferencePanel,
        fit_reference,
        read_panel,
        write_panel,
    )

    panel = ReferencePanel(
        id="nested-toml-test",
        genome="hg38",
        annotation="test",
        genes=("G1", "G2", "G3", "G4"),
        profiles=("P0", "P1"),
        expression=np.array(
            [
                [0.0, 0.4],  # P0 is strictly zero on G1
                [0.5, 0.3],
                [0.3, 0.2],
                [0.2, 0.1],
            ],
            dtype=float,
        ),
        metadata=pd.DataFrame({"id": ["P0", "P1"]}),
        provenance={
            "sources": [
                {"name": "studyA", "filters": {"min_umi": 500, "tissue": "lung"}},
                {"name": "studyB", "filters": {"min_umi": 1000, "tissue": "blood"}},
            ]
        },
    )
    out_dir = write_panel(tmp_path / "panel", panel)
    reloaded = read_panel(out_dir)
    assert reloaded.id == panel.id
    sources = reloaded.provenance["source_provenance"]["sources"]
    assert len(sources) == 2
    assert sources[0]["filters"]["tissue"] == "lung"
    assert sources[1]["filters"]["min_umi"] == 1000

    # Counts strictly matching P0 (except tiny count on G1 where P0=0): neither global nor regional crashes!
    genes_df = pd.DataFrame(
        {
            "gene": ["G1", "G2", "G3", "G4"],
            "chromosome": ["chr1", "chr1", "chr1", "chr1"],
            "position": [100, 200, 300, 400],
        }
    )
    counts = np.array([1.0, 5000.0, 3000.0, 2000.0])
    for method in ("global", "regional_consensus"):
        fit = fit_reference(
            panel,
            ["G1", "G2", "G3", "G4"],
            counts,
            genes_df,
            genome="hg38",
            method=method,
            min_cpm=0,
        )
        assert np.isfinite(fit.audit["mean_squared_log_error"])
