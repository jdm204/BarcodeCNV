import gzip
import json

import numpy as np
import pandas as pd
import pytest
from scipy.io import mmwrite
from scipy.sparse import coo_matrix, csc_matrix

import barcodecnv as bcnv
from barcodecnv import api
from barcodecnv.io.bundle import read_bundle
from barcodecnv.prep.preprocessing import main, resolve_resource
from barcodecnv.prep.preprocessing_io import export_alleles, pooled_vcf


def write_vcf(path, records, samples=False):
    with gzip.open(path, "wt") as f:
        f.write(
            "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO"
            + ("\tFORMAT\tDONOR" if samples else "")
            + "\n"
        )
        f.write("\n".join(records) + "\n")


def fixtures(root):
    cs = root / "cellsnp"
    cs.mkdir()
    # Matrix columns deliberately differ from the cell map order.
    (cs / "cellSNP.samples.tsv").write_text("c2\nc1\n")
    write_vcf(
        cs / "cellSNP.base.vcf.gz",
        [
            "1\t100\t.\tA\tG\t.\tPASS\tAD=4;DP=10;OTH=0",
            "1\t200\t.\tC\tT\t.\tPASS\tAD=7;DP=10;OTH=0",
            "1\t300\t.\tG\tA\t.\tPASS\tAD=4;DP=10;OTH=0",
        ],
    )
    mmwrite(cs / "cellSNP.tag.AD.mtx", coo_matrix([[1, 3], [5, 2], [2, 2]]))
    mmwrite(cs / "cellSNP.tag.DP.mtx", coo_matrix([[4, 6], [7, 3], [4, 6]]))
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


def test_pooled_genotypes_preserve_julia_filters(tmp_path):
    source = tmp_path / "base.vcf.gz"
    destination = tmp_path / "pooled.vcf"
    cases = [
        (100, 1, 10, 0),
        (200, 9, 10, 0),
        (300, 10, 10, 0),
        (400, 9, 9, 0),
        (500, 1, 11, 0),
        (600, 5, 10, 1),
        (700, 0, 0, 0),
    ]
    write_vcf(
        source,
        [f"1\t{p}\t.\tA\tG\t.\tPASS\tAD={a};DP={d};OTH={o}" for p, a, d, o in cases],
    )
    assert pooled_vcf(source, destination, {"chr1"}) == (["chr1"], 3)
    records = [
        line.split("\t")
        for line in destination.read_text().splitlines()
        if not line.startswith("#")
    ]
    assert [(int(r[1]), r[-1]) for r in records] == [
        (100, "0/1:9,1:10"),
        (200, "0/1:1,9:10"),
        (300, "1/1:0,10:10"),
    ]


def test_export_preserves_cells_and_haplotype_orientation(tmp_path):
    cs, phased = fixtures(tmp_path)
    out = tmp_path / "alleles.tsv.gz"
    audit = export_alleles(cs, phased, out, ["c1", "c2"], {"chr1"})
    assert audit["phased_count_loci"] == 2
    assert audit["nonzero_cell_locus_pairs"] == 4
    t = pd.read_csv(out, sep="\t").set_index(["position", "cell"])
    assert t.loc[(100, "c2"), ["h1", "h2"]].tolist() == [3, 1]
    assert t.loc[(100, "c1"), ["h1", "h2"]].tolist() == [3, 3]
    assert t.loc[(200, "c2"), ["h1", "h2"]].tolist() == [5, 2]
    assert t.loc[(200, "c1"), ["h1", "h2"]].tolist() == [2, 1]
    # GQ must not be mistaken for phase quality.
    assert "phase_prob" not in t.columns
    assert t.loc[(200, "c2"), "het"] == 0.8
    with pytest.raises(ValueError, match="sample IDs"):
        export_alleles(cs, phased, out, ["c1", "c3"], {"chr1"})
    mmwrite(cs / "cellSNP.tag.AD.mtx", coo_matrix([[5, 3], [5, 2], [2, 2]]))
    with pytest.raises(ValueError, match="AD exceeds DP"):
        export_alleles(cs, phased, out, ["c1", "c2"], {"chr1"})


def duplicate_fixtures(root, reverse=False):
    cs, phased = fixtures(root)
    records = [
        "1\t100\trs1\tA\tG\t.\tPASS\tAD=4;DP=10;OTH=0",
        "1\t200\trs2\tC\tT\t.\tPASS\tAD=7;DP=10;OTH=0",
        "1\t300\trs3\tG\tA\t.\tPASS\tAD=4;DP=10;OTH=0",
        # Non-adjacent duplicate, different rsID and chromosome spelling.
        "chr1\t100\trs4\tA\tG\t.\tPASS\tAD=4;DP=10;OTH=0",
        # A competing allele excludes position 200 even though this record
        # itself fails the pooled homozygote depth filter.
        "1\t200\trs5\tC\tA\t.\tPASS\tAD=2;DP=2;OTH=0",
        "1\t400\trs6\tT\tC\t.\tPASS\tAD=6;DP=10;OTH=0",
    ]
    ad = [[1, 3], [5, 2], [2, 2], [1, 3], [1, 1], [6, 0]]
    dp = [[4, 6], [7, 3], [4, 6], [4, 6], [1, 1], [8, 2]]
    if reverse:
        records.reverse()
        ad.reverse()
        dp.reverse()
    write_vcf(cs / "cellSNP.base.vcf.gz", records)
    mmwrite(cs / "cellSNP.tag.AD.mtx", coo_matrix(ad))
    mmwrite(cs / "cellSNP.tag.DP.mtx", coo_matrix(dp))
    write_vcf(
        phased,
        [
            "chr1\t100\t.\tA\tG\t.\tPASS\t.\tGT\t0|1",
            "chr1\t200\t.\tC\tT\t.\tPASS\t.\tGT\t1|0",
            "chr1\t400\t.\tT\tC\t.\tPASS\t.\tGT\t0|1",
        ],
        True,
    )
    return cs, phased, records, ad


@pytest.mark.parametrize("reverse", [False, True])
def test_duplicate_catalogue_preserves_original_count_rows(tmp_path, reverse, caplog):
    cs, phased, _, _ = duplicate_fixtures(tmp_path, reverse)
    pooled = tmp_path / "pooled.vcf"
    with caplog.at_level("INFO"):
        assert pooled_vcf(cs / "cellSNP.base.vcf.gz", pooled, {"chr1"}) == (["chr1"], 3)
    rows = [
        line.split("\t")
        for line in pooled.read_text().splitlines()
        if not line.startswith("#")
    ]
    assert [(int(row[1]), row[-1]) for row in rows] == [
        (100, "0/1:6,4:10"),
        (300, "0/1:6,4:10"),
        (400, "0/1:4,6:10"),
    ]
    out = tmp_path / "alleles.tsv.gz"
    audit = export_alleles(cs, phased, out, ["c1", "c2"], {"chr1"})
    assert audit["snp_selection"] == dict(
        retained_snp_rows=3,
        duplicate_rows_removed=1,
        ambiguous_positions_removed=1,
        ambiguous_rows_removed=2,
    )
    table = pd.read_csv(out, sep="\t").set_index(["position", "cell"])
    assert table[["h1", "h2"]].sort_index().values.tolist() == [
        [3, 3],
        [3, 1],
        [2, 0],
        [2, 6],
    ]
    assert table.index.tolist().count((100, "c1")) == 1
    assert "removed 1 duplicate records and 2 records at 1 positions" in caplog.text


def test_duplicate_variants_with_conflicting_counts_still_fail(tmp_path):
    cs, phased, records, ad = duplicate_fixtures(tmp_path)
    records[3] = records[3].replace("AD=4", "AD=5")
    write_vcf(cs / "cellSNP.base.vcf.gz", records)
    with pytest.raises(ValueError, match="conflicting pooled counts"):
        pooled_vcf(cs / "cellSNP.base.vcf.gz", tmp_path / "pooled.vcf", {"chr1"})
    # Equal pooled AD totals do not prove equal per-cell observations.
    records[3] = records[3].replace("AD=5", "AD=4")
    write_vcf(cs / "cellSNP.base.vcf.gz", records)
    ad[3] = [3, 1]
    mmwrite(cs / "cellSNP.tag.AD.mtx", coo_matrix(ad))
    with pytest.raises(ValueError, match="conflicting per-cell counts"):
        export_alleles(cs, phased, tmp_path / "alleles.tsv.gz", ["c1", "c2"], {"chr1"})


def test_resource_resolution_does_not_match_chr10_for_chr1(tmp_path):
    (tmp_path / "1kGP_HC_chr10.bref3").touch()
    with pytest.raises(FileNotFoundError):
        resolve_resource(tmp_path, "chr1", "panel")


def prepared_args(root, cs, phased):
    outs = root / "outs"
    matrix = outs / "filtered_feature_bc_matrix"
    matrix.mkdir(parents=True)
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
        "--cellsnp-dir",
        str(cs),
        "--phased-vcf",
        str(phased),
        "--chromosomes",
        "1",
        "--out",
        str(root / "output"),
    ]


@pytest.mark.parametrize("duplicate", [False, True])
def test_preprocessed_counts_to_production_bundle(tmp_path, duplicate):
    cs, phased = fixtures(tmp_path)
    if duplicate:
        base = cs / "cellSNP.base.vcf.gz"
        with gzip.open(base, "rt") as handle:
            records = [line.rstrip() for line in handle if not line.startswith("#")]
        write_vcf(base, records + [records[0]])
        mmwrite(cs / "cellSNP.tag.AD.mtx", coo_matrix([[1, 3], [5, 2], [2, 2], [1, 3]]))
        mmwrite(cs / "cellSNP.tag.DP.mtx", coo_matrix([[4, 6], [7, 3], [4, 6], [4, 6]]))
    args = prepared_args(tmp_path, cs, phased)
    assert main(args) == 0
    data = read_bundle(tmp_path / "output/prepared.h5")
    assert data.cell_ids == ("c1", "c2") and data.barcode_labels == ("001", "002")
    np.testing.assert_array_equal(data.h1.toarray(), [[3, 3], [2, 5]])
    np.testing.assert_array_equal(data.h2.toarray(), [[3, 1], [1, 2]])
    np.testing.assert_array_equal(data.libraries, [40, 60])
    np.testing.assert_allclose(data.loci.genetic_cm, [0.099, 0.199])
    manifest = tmp_path / "output/preprocessing.json"
    previous = manifest.read_bytes()
    assert json.loads(previous)["status"] == "complete"
    assert json.loads(previous)["snp_selection"]["duplicate_rows_removed"] == int(
        duplicate
    )
    assert main(args) == 1
    assert manifest.read_bytes() == previous


def test_failed_conversion_cannot_publish_complete_bundle(tmp_path):
    cs, phased = fixtures(tmp_path)
    args = prepared_args(tmp_path, cs, phased)
    mmwrite(cs / "cellSNP.tag.DP.mtx", coo_matrix([[0, 0], [0, 0], [0, 0]]))
    assert main(args) == 1
    assert (
        json.loads((tmp_path / "output/preprocessing.json").read_text())["status"]
        == "failed"
    )
    assert not (tmp_path / "output/prepared.h5").exists()


def test_cli_preprocess_config_discovery_and_precedence(tmp_path, monkeypatch):
    from barcodecnv.cli import main as cli_main
    from barcodecnv.prep.preprocessing import discover_config

    cs, phased = fixtures(tmp_path)
    args = prepared_args(tmp_path, cs, phased)
    resources = {}
    for option, key in [("--genes", "genes"), ("--genetic-map", "genetic_map")]:
        i = args.index(option)
        resources[key] = args[i + 1]
        del args[i : i + 2]
    local = tmp_path / ".preprocessing"
    local.mkdir()
    config = local / "config.json"
    config.write_text(json.dumps(dict(genome="hg38", resources=resources)))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BARCODECNV_PREPROCESS_CONFIG", raising=False)
    assert discover_config() == config
    assert cli_main(["preprocess", "--evidence", "dual", *args]) == 0
    metadata = json.loads((tmp_path / "output/preprocessing.json").read_text())
    assert metadata["arguments"]["config"] == str(config)
    assert metadata["run_command"][1] == "infer"
    override = tmp_path / "override.json"
    monkeypatch.setenv("BARCODECNV_PREPROCESS_CONFIG", str(override))
    assert discover_config() == override
    assert discover_config(config) == config


@pytest.mark.parametrize("exit_status", [0, 7])
def test_native_commands_and_output_stay_in_logs(tmp_path, capfd, caplog, exit_status):
    import logging
    import shlex
    import sys

    from barcodecnv.prep.preprocessing import Commands

    run = Commands({"helper": sys.executable}, tmp_path)
    script = "import sys; print('native stdout'); print('native stderr', file=sys.stderr); sys.exit(int(sys.argv[1]))"
    with caplog.at_level(logging.INFO):
        if exit_status:
            with pytest.raises(
                RuntimeError, match="helper failed .*exit status 7.*see"
            ) as error:
                run("helper", "-c", script, exit_status)
            assert str(tmp_path / "00-helper.log") in str(error.value)
            assert "native stderr" not in str(error.value)
        else:
            run("helper", "-c", script, exit_status)
    console = capfd.readouterr()
    assert not console.out and not console.err
    assert script not in caplog.text
    log = (tmp_path / "00-helper.log").read_text()
    assert log.startswith("$ " + shlex.join(run.history[0]["argv"]) + "\n")
    assert "native stdout\n" in log and "native stderr\n" in log
    if exit_status:
        assert "Exit status: 7" in log
    # Even a mistakenly reused command runner cannot truncate an earlier log.
    with pytest.raises(FileExistsError):
        Commands({"helper": sys.executable}, tmp_path)("helper", "-c", script, 0)
    assert (tmp_path / "00-helper.log").read_text() == log


@pytest.mark.parametrize(
    "mode, windows",
    [
        ("success", [40]),
        ("empty", [40, 80]),
        ("always_empty", [40, 80, 500]),
        ("single_position", [40, 80]),
        ("single_position_80", [40, 80, 500]),
        ("always_single_position", [40, 80, 500]),
        ("other_error", [40]),
    ],
)
def test_phasing_retry_is_specific_bounded_and_preserves_inputs(
    tmp_path, mode, windows
):
    import sys

    from barcodecnv.prep.preprocessing import Commands, phase_chromosome

    script = """import sys
mode = sys.argv[1]
if mode == 'other_error':
    print('java.lang.OutOfMemoryError: Java heap space')
    sys.exit(1)
if mode == 'always_empty' or (mode == 'empty' and sys.argv[-1] == 'window=40'):
    print('The window ending at chr15:25890161 contains no reference markers')
    sys.exit(1)
if mode == 'always_single_position' or (mode == 'single_position' and sys.argv[-1] == 'window=40') or (mode == 'single_position_80' and sys.argv[-1] in ('window=40', 'window=80')):
    print('java.lang.IllegalArgumentException: Window has only one position: CHROM=chr15 POS=23597474')
    sys.exit(1)
"""
    run = Commands({"java": sys.executable}, tmp_path)
    arguments = ["-c", script, mode, "-Xmx12g", "gt=target.vcf.gz", "ref=panel.bref3"]
    if mode in ("always_empty", "always_single_position", "other_error"):
        with pytest.raises(RuntimeError, match="java failed"):
            phase_chromosome(run, arguments, "chr15")
    else:
        assert phase_chromosome(run, arguments, "chr15") == windows[-1]
    assert [entry["argv"][-1] for entry in run.history] == [
        f"window={w}" for w in windows
    ]
    for entry in run.history:
        assert entry["argv"][1:-1] == arguments


def test_phase_chromosome_concurrent_workers_inspect_own_command_log(tmp_path):
    """Concurrent Beagle workers sharing Commands must never read another worker's log."""
    import sys
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from barcodecnv.prep.preprocessing import Commands, phase_chromosome

    # Thread A (fatal OOM) fails first and waits briefly; Thread B (sparse window)
    # appends a sparse-window log to run.history[-1] before Thread A inspects its error.
    # Without per-call CommandError, Thread A would read Thread B's sparse log and wrongly retry!
    script = """import sys
mode = sys.argv[1]
win = sys.argv[-1]
if mode == 'fatal':
    print('java.lang.OutOfMemoryError: Java heap space')
    sys.exit(1)
if mode == 'sparse' and win == 'window=40':
    print('The window ending at chr15:25890161 contains no reference markers')
    sys.exit(1)
"""
    base_run = Commands({"java": sys.executable}, tmp_path)
    barrier = threading.Barrier(2, timeout=10.0)

    def synced_run(name, *args):
        try:
            return base_run(name, *args)
        except RuntimeError:
            if args[-1] == "window=40":
                barrier.wait()
            raise

    synced_run.history = base_run.history
    synced_run._lock = base_run._lock

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_fatal = pool.submit(
            phase_chromosome, synced_run, ["-c", script, "fatal"], "chr1"
        )
        fut_sparse = pool.submit(
            phase_chromosome, synced_run, ["-c", script, "sparse"], "chr2"
        )
        with pytest.raises(RuntimeError, match="java failed"):
            fut_fatal.result()
        assert fut_sparse.result() == 80

    fatal_calls = [e for e in base_run.history if "fatal" in e["argv"]]
    sparse_calls = [e for e in base_run.history if "sparse" in e["argv"]]
    assert [e["argv"][-1] for e in fatal_calls] == ["window=40"]
    assert [e["argv"][-1] for e in sparse_calls] == ["window=40", "window=80"]


def test_preprocess_partial_cm_fallback_and_clear_error(tmp_path):
    """Regression: partial/blank cM values fall back to resources.genetic_map or fail clearly."""
    from barcodecnv.io.loading import load_cells

    genes = pd.DataFrame(
        {"gene": ["G1"], "chromosome": ["chr12"], "start": [100_000], "end": [120_000]}
    )
    cells_df = pd.DataFrame({"cell": ["C1", "C2"], "barcode": ["B1", "B1"]})
    expr_in = api.ExpressionInput(
        csc_matrix(np.array([[10, 12]], dtype=np.int64)),
        ("G1",),
        ("C1", "C2"),
        np.array([10.0, 12.0], dtype=np.float64),
        barcode_labels=("B1", "B1"),
    )
    alleles_partial = pd.DataFrame(
        {
            "cell": ["C1", "C2"],
            "CHROM": ["chr12", "chr12"],
            "POS": [105_000, 133_204_265],
            "h1": [5, 4],
            "h2": [5, 6],
            "cM": [0.12, np.nan],
        }
    )
    genes_path = tmp_path / "genes.tsv"
    cells_path = tmp_path / "cells.tsv"
    alleles_path = tmp_path / "alleles.tsv"
    genes.to_csv(genes_path, sep="\t", index=False)
    cells_df.to_csv(cells_path, sep="\t", index=False)
    alleles_partial.to_csv(alleles_path, sep="\t", index=False)

    # Without genetic_map: clear ValueError mentioning missing/non-numeric and --genetic-map
    with pytest.raises(ValueError, match="missing/non-numeric.*--genetic-map"):
        load_cells(expr_in, cells_path, genes_path, alleles=alleles_path)

    ref_path = tmp_path / "ref.tsv"
    pd.DataFrame({"gene": ["G1"], "fraction": [1.0]}).to_csv(
        ref_path, sep="\t", index=False
    )
    with pytest.raises(ValueError, match="missing/non-numeric.*--genetic-map"):
        bcnv.preprocess(
            expr_in,
            alleles=alleles_path,
            genes=genes_path,
            reference=ref_path,
            resources=bcnv.Resources.from_paths(genes=genes_path),
        )

    # Via preprocess() with a Resources genetic_map: falls back cleanly instead of crashing
    gmap_dir = tmp_path / "maps"
    gmap_dir.mkdir()
    (gmap_dir / "plink.chr12.GRCh38.map").write_text(
        "12 p0 0.0 1\n12 p1 170.0 140000000\n"
    )
    res_set = bcnv.Resources.from_paths(genes=genes_path, genetic_map=gmap_dir)
    prep = bcnv.preprocess(
        expr_in,
        alleles=alleles_path,
        genes=genes_path,
        reference=ref_path,
        resources=res_set,
    )
    assert prep.kind == "dual"
    assert len(prep.bundle.loci) == 2
    assert np.isfinite(prep.bundle.loci.genetic_cm).all()


def test_preprocess_partial_cm_ignores_excluded_cells(tmp_path):
    """Astra finding: blank cM rows on excluded cells must not crash or override map."""
    genes = pd.DataFrame(
        {"gene": ["G1"], "chromosome": ["chr12"], "start": [100_000], "end": [120_000]}
    )
    expr_in = api.ExpressionInput(
        csc_matrix(np.array([[10, 12]], dtype=np.int64)),
        ("G1",),
        ("C1", "C2"),
        np.array([10.0, 12.0], dtype=np.float64),
        barcode_labels=("B1", "B1"),
    )
    # Participating cells C1, C2 have complete cM (0.12, 1.45); excluded C_OUT has blank cM
    alleles_df = pd.DataFrame(
        {
            "cell": ["C1", "C2", "C_OUT"],
            "CHROM": ["chr12", "chr12", "chr12"],
            "POS": [105_000, 115_000, 133_204_265],
            "h1": [5, 4, 3],
            "h2": [5, 6, 3],
            "cM": [0.12, 1.45, np.nan],
        }
    )
    genes_path = tmp_path / "genes.tsv"
    alleles_path = tmp_path / "alleles.tsv"
    ref_path = tmp_path / "ref.tsv"
    genes.to_csv(genes_path, sep="\t", index=False)
    alleles_df.to_csv(alleles_path, sep="\t", index=False)
    pd.DataFrame({"gene": ["G1"], "fraction": [1.0]}).to_csv(
        ref_path, sep="\t", index=False
    )

    # Without fallback map: succeeds using participating cells' cM values
    prep_no_map = bcnv.preprocess(
        expr_in,
        alleles=alleles_path,
        genes=genes_path,
        reference=ref_path,
        resources=bcnv.Resources.from_paths(genes=genes_path),
    )
    np.testing.assert_allclose(prep_no_map.bundle.loci.genetic_cm, [0.12, 1.45])

    # With a very different fallback map configured: participating cells' cM values are kept!
    gmap_dir = tmp_path / "maps"
    gmap_dir.mkdir()
    (gmap_dir / "plink.chr12.GRCh38.map").write_text(
        "12 p0 50.0 1\n12 p1 170.0 140000000\n"
    )
    prep_with_map = bcnv.preprocess(
        expr_in,
        alleles=alleles_path,
        genes=genes_path,
        reference=ref_path,
        resources=bcnv.Resources.from_paths(genes=genes_path, genetic_map=gmap_dir),
    )
    np.testing.assert_allclose(prep_with_map.bundle.loci.genetic_cm, [0.12, 1.45])
