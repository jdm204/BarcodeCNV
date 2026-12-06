"""Regression tests for Tier 3 correctness, validation, IO, CLI, and plotting fixes."""

from __future__ import annotations

import importlib.util
import io
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_matrix

import barcodecnv as bc
from barcodecnv.calling.fitting import FitOptions
from barcodecnv.calling.focal_proposals import _relocation_scores
from barcodecnv.calling.shared_boundaries import (
    SharedBoundaryOptions,
    _BoundarySearch,
    fit_shared_boundaries,
)
from barcodecnv.cells.cell_assignment_anndata import _json_default
from barcodecnv.cells.cell_discriminant import features as discriminant_features
from barcodecnv.genome import (
    HG38_CHRX_NONPAR_REGION,
    HG38_PAR1_END,
    HG38_PAR2_START,
    chromosome_key,
    is_chrx,
    is_chrx_nonpar_position,
    is_chry,
    is_mitochondrial,
    locus_unit_spans,
    normalize_chromosome,
)
from barcodecnv.io.bundle import sparse_counts
from barcodecnv.io.data import owned
from barcodecnv.io.evidence import (
    prepared_from_bundle,
    project_reference_fractions,
    with_sex_info,
)
from barcodecnv.io.stage_io import load_result, write_snapshot
from barcodecnv.plotting.informativeness_plotting import plot_informativeness
from barcodecnv.plotting.style import styled
from barcodecnv.prep.molecule_counting import condition_phase_transitions
from barcodecnv.prep.panel_builder import _apply_filter_obs, _resolve_gene_mapping
from barcodecnv.prep.paralogs import (
    ParalogOptions,
    ParalogResource,
    _genome_matches_resource,
    _parse_high_id_table,
    collapse_paralogs,
    load_bundled_paralogs,
)
from barcodecnv.prep.resources import cache_root, ensure_panel


def test_genome_case_insensitive_and_empty_locus_unit_spans():
    assert normalize_chromosome("CHR1") == "chr1"
    assert normalize_chromosome("CHRM") == "chrMT"
    assert normalize_chromosome("chrx") == "chrX"
    assert normalize_chromosome("chry") == "chrY"
    assert chromosome_key("CHR1") == (1, "1")
    assert chromosome_key("CHRM") == (25, "MT")
    assert is_chrx("chrx")
    assert is_chry("CHRY")
    assert is_mitochondrial("CHRM")

    # 1-based closed non-PAR region matches open bounds (HG38_PAR1_END, HG38_PAR2_START).
    assert HG38_CHRX_NONPAR_REGION == f"chrX:{HG38_PAR1_END + 1}-{HG38_PAR2_START - 1}"
    assert is_chrx_nonpar_position("chrX", HG38_PAR2_START - 1)
    assert not is_chrx_nonpar_position("chrX", HG38_PAR2_START)

    starts, ends = locus_unit_spans(
        np.array([], dtype=np.int64),
        "chr1",
        {"chr1": (np.array([100], dtype=np.int64), np.array([200], dtype=np.int64))},
    )
    assert len(starts) == 0 and len(ends) == 0


def test_molecule_counting_zero_cm_interval_allows_phase_switch():
    tr, stats = condition_phase_transitions(
        ("chr1", "chr1"),
        np.array([1.0, 1.0], dtype=float),
        {((0, 0), (1, 1)): 10},
    )
    assert np.all(np.isfinite(tr))
    assert float(np.exp(tr[0, 0, 1])) > 0.99
    assert stats["molecules"] == 10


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

    from test_v04_prototypes import _synthetic_subclonal_dual_calls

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


def test_tree_contraction_guards():
    from test_v04_prototypes import _synthetic_subclonal_dual_calls

    calls = _synthetic_subclonal_dual_calls()
    grp = bc.group_clones(calls, options=bc.SubclonalMixtureOptions(restarts=1))
    with pytest.raises(ValueError, match="finite"):
        grp.collapse_unsupported_edges(min_allele_log_bf=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        grp.collapse_unsupported_edges(min_allele_log_bf=True)


def test_focal_proposals_boundary_reset_rates():
    prefix = np.zeros((2, 5, 3), dtype=float)
    prefix[:, 1:, :] = np.arange(1, 5)[None, :, None] * 0.1
    log_q = np.full((3, 3), np.log(1.0 / 3.0))
    cuts = np.array([0, 2, 4], dtype=np.int64)
    for resets in (np.array([0.0, 0.5]), np.array([1.0, 0.5]), np.array([0.0, 1.0])):
        scores = _relocation_scores(prefix, cuts, 1, log_q, resets)
        assert np.all(np.isfinite(scores))


def test_shared_boundaries_concurrent_cache_lock():
    rng = np.random.default_rng(7)
    emission = rng.normal(size=(3, 12, 3))
    prior = np.array([0.2, 0.6, 0.2])
    opts = SharedBoundaryOptions(search_threads=4, learn_reset_probabilities=False)
    search = _BoundarySearch(emission, prior, opts, use_focal=False)
    candidates = [(0, i, 12) for i in range(1, 12)] * 3
    with ThreadPoolExecutor(max_workers=4) as pool:
        vals = list(pool.map(search.score, candidates))
    assert all(np.isfinite(v) for v in vals)
    assert len(search.cache) == 11


def test_cell_discriminant_features_zeroes_unused_bins_and_anndata_numpy_json():
    obs = SimpleNamespace(
        expression=np.array([[0.0, 50.0], [10.0, 50.0]]),
        libraries=np.array([100.0, 100.0]),
        haplotype=np.zeros((2, 2)),
        allele_total=np.zeros((2, 2)),
        expression_available=np.array([True, True]),
        allele_available=np.array([False, False]),
    )
    params = {
        "expression_use": np.array([True, False]),
        "allele_use": np.array([False, False]),
        "classifier_expression_mean": np.array([2.0, 2.0]),
        "classifier_expression_scale": np.array([1.0, 1.0]),
        "classifier_allele_background": np.array([0.5, 0.5]),
        "classifier_allele_scale": np.array([0.1, 0.1]),
    }
    x, _ = discriminant_features(obs, params)
    # Row 0 has 0 counts in the only used bin (bin 0), so its feature vector must be zeroed.
    np.testing.assert_array_equal(x[0], np.zeros(2))
    assert x[1, 0] != 0.0
    assert x[1, 1] == 0.0

    encoded = json.dumps(
        {
            "i": np.int64(3),
            "f": np.float64(1.5),
            "b": np.bool_(True),
            "a": np.array([1, 2]),
        },
        default=_json_default,
    )
    assert json.loads(encoded) == {"i": 3, "f": 1.5, "b": True, "a": [1, 2]}


def test_resources_empty_xdg_and_atomic_panel_stamp(tmp_path, monkeypatch):
    monkeypatch.delenv("BARCODECNV_RESOURCE_DIR", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", "")
    assert cache_root() == (Path.home() / ".local/share/barcodecnv").resolve()

    from barcodecnv.prep import resources as res_mod

    payload = b"atomic-bref3-test"
    monkeypatch.setitem(
        res_mod.PANEL_BREF3_SHA256,
        "22",
        "0" * 64,
    )

    def fake_download(url, dest, *, sha256=None, md5=None, **kwargs):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)
        return dest

    def fail_stamp(*args, **kwargs):
        raise OSError("disk full while writing stamp")

    monkeypatch.setattr(res_mod, "download", fake_download)
    monkeypatch.setattr(res_mod, "write_json", fail_stamp)
    root = tmp_path / "hg38"
    root.mkdir()
    with pytest.raises(OSError, match="disk full"):
        ensure_panel(root, "22", panel_source="zenodo")
    target = root / "1kGP_HC/1kGP_HC_chr22.bref3"
    assert not target.exists()
    assert not target.with_name(target.name + ".staging").exists()


def test_fitting_calibration_checkpoint_accepts_path(tmp_path):
    p = tmp_path / "checkpoint.json"
    opts = FitOptions(calibration_checkpoint=p)
    assert opts.calibration_checkpoint == str(p)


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


def test_evidence_with_sex_info_clears_output_dir_and_project_fractions_rejects_nan_neg(
    tmp_path,
):
    from test_cli import example_bundle

    prep = prepared_from_bundle(example_bundle(), kind="counts")
    prep = replace(prep, output_directory=tmp_path)
    updated = with_sex_info(prep, {"sex": "XX", "karyotype": "XX"})
    assert updated.output_directory is None

    with pytest.raises(ValueError, match="finite and nonnegative"):
        project_reference_fractions({"G1": float("nan")}, ["G1"])
    with pytest.raises(ValueError, match="finite and nonnegative"):
        project_reference_fractions({"G1": -0.05}, ["G1"])


def test_data_owned_and_sparse_counts_reject_bool_and_overflow():
    with pytest.raises(ValueError, match="booleans"):
        owned([True, False], np.int64)
    with pytest.raises(ValueError, match="overflow"):
        owned([1e30], np.int64)
    with pytest.raises(ValueError, match="booleans"):
        sparse_counts(csc_matrix(np.array([[True]])), (1, 1))
    with pytest.raises(ValueError, match="overflow"):
        sparse_counts(csc_matrix(np.array([[1e30]])), (1, 1))


def test_stage_io_preserves_empty_chrom_gene_islands(tmp_path):
    from test_cli import example_bundle

    cb = example_bundle()
    calls = fit_shared_boundaries(
        prepared_from_bundle(cb, kind="counts"),
        regions=(("chr1", 0, 10_000_001), ("chr2", 0, 10_000_001)),
        model=bc.TotalCNModel3States(depth_family="nb"),
        options=SharedBoundaryOptions(centromeres=()),
    )
    grp = bc.group_clones(calls, options=bc.SubclonalMixtureOptions(restarts=1))
    gi = {
        "chr1": (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)),
        "chr2": (np.array([100], dtype=np.int64), np.array([200], dtype=np.int64)),
    }
    grp_gi = replace(grp, gene_islands=gi)
    out_dir = tmp_path / "grp_snap"
    write_snapshot(grp_gi, out_dir, "grouping")
    loaded = load_result(out_dir)
    assert loaded.gene_islands is not None
    assert "chr1" in loaded.gene_islands
    assert len(loaded.gene_islands["chr1"][0]) == 0
    assert list(loaded.gene_islands["chr2"][0]) == [100]


def test_cli_build_panel_repeated_filter_combines_values(tmp_path, monkeypatch):
    from barcodecnv import cli

    captured = {}

    def fake_panel_from_anndata(*args, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            id="p", profiles=("a",), genes=("G1",), metadata=pd.DataFrame()
        )

    monkeypatch.setattr(cli.api, "panel_from_anndata", fake_panel_from_anndata)
    h5ad = tmp_path / "ref.h5ad"
    h5ad.write_bytes(b"")
    out = tmp_path / "panel"
    cli.main(
        [
            "build-panel",
            "--anndata",
            str(h5ad),
            "--groupby",
            "cell_type",
            "--filter",
            "tissue=lung",
            "--filter",
            "tissue=blood,kidney",
            "--id",
            "test-panel",
            "--out",
            str(out),
        ]
    )
    assert captured["filter_obs"] == {"tissue": ["lung", "blood", "kidney"]}


def test_run_pipeline_resume_counts_does_not_create_output_dir(tmp_path):
    x = csc_matrix(np.array([[10.0, 20.0], [15.0, 25.0]]))
    adata = ad.AnnData(
        X=x,
        obs=pd.DataFrame({"bc": ["B1", "B2"]}, index=["c1", "c2"]),
        var=pd.DataFrame(index=["G1", "G2"]),
    )
    expr = bc.from_anndata(adata, lineage_barcodes="bc")
    out_dir = tmp_path / "should_not_exist"
    with pytest.raises(ValueError, match="BAM dual evidence"):
        bc.run_pipeline(bc.CountsEvidence(expr), out=out_dir, resume=True)
    assert not out_dir.exists()


def test_plotting_styled_closes_figures_on_error_and_informativeness_alignment():
    @styled(grid=False)
    def _failing_plot():
        plt.subplots()
        raise RuntimeError("boom")

    before = set(plt.get_fignums())
    with pytest.raises(RuntimeError, match="boom"):
        _failing_plot()
    assert set(plt.get_fignums()) == before

    ev = SimpleNamespace(
        barcodes=("B1", "B2"),
        chromosomes=("chr1",),
        starts=np.array([0]),
        ends=np.array([100]),
        informativeness=np.ones((2, 1)),
    )
    bad_calls = SimpleNamespace(
        barcodes=("B2", "B1"),
        barcode_ids=("B2", "B1"),
        barcode_cell_counts=np.array([5, 5]),
        assessed=np.array([True]),
    )
    with pytest.raises(ValueError, match="barcodes disagree"):
        plot_informativeness(ev, calls=bad_calls)


def test_common_download_rejects_truncated_content_length(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "ref_panel_common",
        Path(__file__).resolve().parents[1] / "scripts/reference_panels/common.py",
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    class _TruncatedResponse(io.BytesIO):
        def __init__(self):
            super().__init__(b"short")
            self.headers = {"Content-Length": "100"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _TruncatedResponse())
    dest = tmp_path / "file.h5ad"
    with pytest.raises(ValueError, match="truncated"):
        mod.download_file("https://example.invalid/file.h5ad", dest)
    assert not dest.exists()
    assert not dest.with_name(dest.name + ".part").exists()
