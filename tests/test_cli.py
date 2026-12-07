import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_matrix

from barcodecnv.calling.signal import barcode_signal_test
from barcodecnv.cli import main
from barcodecnv.io.bundle import CellBundle, read_bundle, write_bundle
from barcodecnv.io.data import Grid, Loci
from barcodecnv.io.loading import load_cells
from barcodecnv.plotting.smoothing import infercnv_smoothing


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


@pytest.mark.parametrize("mode", ["external", "self", "none"])
@pytest.mark.parametrize("width", [1, 3, 7, 101])
def test_infercnv_matches_r_reference(mode, width):
    root = Path(__file__).parent / "fixtures/infercnv"
    df = pd.read_csv(root / "counts.tsv", sep="\t")
    counts = df.iloc[:, 3:].to_numpy()
    ref = None
    if mode == "external":
        ref = df.reference.to_numpy()
    if mode == "self":
        ref = np.median(counts / counts.sum(axis=0), axis=1)
        ref *= np.median(counts.sum(axis=0)) / ref.sum()
    expected = (
        pd.read_csv(root / f"{mode}_{width}.tsv", sep="\t").iloc[:, 1:].to_numpy()
    )
    np.testing.assert_allclose(
        infercnv_smoothing(counts, df.chrom, reference=ref, window_length=width),
        expected,
        atol=1e-12,
        rtol=1e-12,
        equal_nan=True,
    )


def test_permutation_signal_and_single_barcode():
    data = example_bundle()
    result = barcode_signal_test(data, permutations=39, seed=20)
    assert result.pvalue == 1 / 40
    restricted = replace(data, barcode_labels=("only",) * len(data.cell_ids))
    result = barcode_signal_test(restricted, permutations=39)
    assert result.status == "unassessable" and result.pvalue is None
    # Identical cells have exactly the same score under every permutation.
    same = replace(data, expression=csc_matrix(np.full(data.expression.shape, 20)))
    assert barcode_signal_test(same, permutations=19).pvalue == 1.0


def test_bundle_v1_roundtrip_preserves_gene_spans_and_compression(tmp_path):
    base = example_bundle()
    data = replace(
        base,
        gene_starts=base.grid.start[base.gene_markers],
        gene_ends=base.grid.end[base.gene_markers] + 500,
    )
    path = tmp_path / "cells.h5"
    write_bundle(path, data)
    with h5py.File(path, "r") as f:
        assert f.attrs["bundle_schema"] == "barcodecnv-bundle-v1"
        assert set(f["cells"]) == {"id", "barcode", "library"}
        assert f["counts/expression/data"].compression == "gzip"
        assert "start" in f["genes"] and "end" in f["genes"]
    loaded = read_bundle(path)
    np.testing.assert_array_equal(loaded.libraries, data.libraries)
    np.testing.assert_array_equal(loaded.gene_starts, data.gene_starts)
    np.testing.assert_array_equal(loaded.gene_ends, data.gene_ends)
    np.testing.assert_array_equal(
        loaded.expression.toarray(), data.expression.toarray()
    )
    np.testing.assert_array_equal(
        barcode_signal_test(loaded, permutations=19).null_scores,
        barcode_signal_test(data, permutations=19).null_scores,
    )


def test_gene_identity_preserved_when_multiple_genes_share_marker():
    data = example_bundle()
    markers = data.gene_markers.copy()
    markers[1] = 0
    data = replace(data, gene_markers=markers)
    pooled = data.prepared(np.ones(8, dtype=int))
    # Gene terms must remain separate; summing different genes changes NB noise.
    assert len(pooled.genes.count) == 60
    np.testing.assert_array_equal(
        pooled.genes.count, np.asarray(data.expression.sum(axis=1)).ravel()
    )
    assert np.sum(pooled.genes.marker == 0) == 2


@pytest.mark.parametrize("family", ["nb", "pln"])
def test_cli_signal_and_full_pipeline(tmp_path, family):
    data = example_bundle()
    input = tmp_path / "cells.h5"
    from barcodecnv.prep.evidence import prepared_from_bundle

    prepared_from_bundle(data, kind="dual").write(input)
    read = read_bundle(input)
    assert read.barcodes == data.barcodes
    np.testing.assert_array_equal(
        read.prepared().genes.count, data.prepared().genes.count
    )
    out = tmp_path / "signal"
    assert main(["signal", str(input), "--out", str(out), "--permutations", "19"]) == 0
    assert json.loads((out / "signal.json").read_text())["pvalue"] == 0.05
    sentinel = (out / "run.json").read_bytes()
    assert main(["signal", str(input), "--out", str(out)]) == 1
    assert (out / "run.json").read_bytes() == sentinel
    out = tmp_path / "full"
    assert (
        main(
            [
                "infer",
                str(input),
                "--out",
                str(out),
                "--depth-family",
                family,
            ]
        )
        == 0
    )
    groups = pd.read_csv(out / "groups.tsv", sep="\t", dtype={"barcode": str})
    assert groups.barcode.tolist() == list(data.barcodes)
    stage_meta = json.loads((out / "snapshot/calls/stage.json").read_text())
    assert stage_meta["stage"] == "shared_boundaries"
    assert not (out / "segmentation").exists()
    from barcodecnv import api

    loaded = api.load_result(out)
    assert loaded.calls.assessed.any()
    assert np.isnan(loaded.calls.probabilities[:, ~loaded.calls.assessed]).all()
    np.testing.assert_allclose(
        loaded.calls.probabilities[:, loaded.calls.assessed].sum(-1), 1
    )
    assert (out / "plots/signals.png").is_file()
    assert (out / "plots/calls_genome_unpooled.png").is_file()


@pytest.mark.parametrize("hdf5", [False, True])
def test_10x_loading_preserves_library_universe_and_phased_alleles(tmp_path, hdf5):
    from scipy.io import mmwrite

    raw = csc_matrix(np.array([[10, 20], [30, 40], [50, 60], [1000, 2000]]))
    features = ["ENSG2.1", "ENSG1.2", "unused.1", "antibody"]
    cell_ids = ["c2", "c1"]
    if hdf5:
        source = tmp_path / "matrix.h5"
        with h5py.File(source, "w") as f:
            for key, values in (
                ("data", raw.data),
                ("indices", raw.indices),
                ("indptr", raw.indptr),
                ("shape", raw.shape),
            ):
                f["matrix/" + key] = values
            for key, values in (
                ("barcodes", cell_ids),
                ("features/id", features),
                (
                    "features/feature_type",
                    ["Gene Expression"] * 3 + ["Antibody Capture"],
                ),
            ):
                f.create_dataset(
                    "matrix/" + key, data=np.array(values, dtype=h5py.string_dtype())
                )
    else:
        source = tmp_path / "matrix"
        source.mkdir()
        mmwrite(source / "matrix.mtx", raw)
        pd.DataFrame(
            {
                0: features,
                1: features,
                2: ["Gene Expression"] * 3 + ["Antibody Capture"],
            }
        ).to_csv(source / "features.tsv", sep="\t", header=False, index=False)
        (source / "barcodes.tsv").write_text("c2\nc1\n")
    (tmp_path / "cells.tsv").write_text("cell\tbarcode\nc1\t01\nc2\t02\n")
    (tmp_path / "genes.tsv").write_text(
        "gene\tchromosome\tposition\nENSG1\t1\t10\nENSG2\t1\t20\n"
    )
    (tmp_path / "ref.tsv").write_text("gene\tfraction\nENSG1\t0.2\nENSG2\t0.1\n")
    (tmp_path / "alleles.tsv").write_text(
        "cell\tCHROM\tPOS\tAD\tDP\tGT\tcM\nc1\t1\t15\t7\t10\t1|0\t0.1\nc2\t1\t15\t2\t8\t0|1\t0.1\n"
    )
    bundle = load_cells(
        source,
        tmp_path / "cells.tsv",
        tmp_path / "genes.tsv",
        reference=tmp_path / "ref.tsv",
        alleles=tmp_path / "alleles.tsv",
    )
    assert bundle.cell_ids == ("c1", "c2") and bundle.barcodes == ("01", "02")
    np.testing.assert_array_equal(bundle.libraries, [120, 90])
    np.testing.assert_array_equal(bundle.expression.toarray(), [[40, 30], [20, 10]])
    np.testing.assert_array_equal(bundle.h1.toarray(), [[7, 6]])
    np.testing.assert_array_equal(bundle.h2.toarray(), [[3, 2]])
    np.testing.assert_allclose(bundle.prepared().genes.expected, [24, 12, 18, 9])
    assert bundle.grid.start.tolist() == [10, 15, 20]


@pytest.fixture
def raw_inputs(tmp_path):
    """10x counts with unselected RNA, annotations and phased per-cell SNPs."""
    from scipy.io import mmwrite
    from scipy.sparse import vstack

    data = example_bundle()
    source = tmp_path / "10x"
    source.mkdir()
    unused = data.libraries - np.asarray(data.expression.sum(axis=0)).ravel()
    raw = vstack([data.expression, csc_matrix(unused[None, :])], format="csc")
    mmwrite(source / "matrix.mtx", raw)
    genes = [*data.gene_ids, "unannotated"]
    pd.DataFrame({0: genes, 1: genes, 2: ["Gene Expression"] * len(genes)}).to_csv(
        source / "features.tsv", sep="\t", header=False, index=False
    )
    (source / "barcodes.tsv").write_text("\n".join(data.cell_ids) + "\n")
    pd.DataFrame(dict(cell=data.cell_ids, barcode=data.barcode_labels)).to_csv(
        tmp_path / "cells.tsv", sep="\t", index=False
    )
    pd.DataFrame(
        dict(gene=data.gene_ids, chromosome=data.grid.chrom, position=data.grid.start)
    ).to_csv(tmp_path / "genes.tsv", sep="\t", index=False)
    pd.DataFrame(dict(gene=data.gene_ids, fraction=data.reference_fractions)).to_csv(
        tmp_path / "reference.tsv", sep="\t", index=False
    )
    # Explicit per-locus genetic positions exercise allele loading without a map.
    rows = [
        dict(cell=cell, chromosome=c, position=1_500_000, h1=5, h2=5, genetic_cm=0.1)
        for cell in data.cell_ids
        for c in ("chr1", "chr2", "chr3")
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "alleles.tsv", sep="\t", index=False)
    return [
        "--matrix",
        str(source),
        "--lineage-barcodes",
        str(tmp_path / "cells.tsv"),
        "--genes",
        str(tmp_path / "genes.tsv"),
        "--reference",
        str(tmp_path / "reference.tsv"),
        "--alleles",
        str(tmp_path / "alleles.tsv"),
    ]


def test_one_command_matches_prepare_then_run(tmp_path, raw_inputs):

    directory = tmp_path / "prepared"
    prepared = directory / "prepared.h5"
    assert main(["preprocess", *raw_inputs, "--out", str(directory)]) == 0
    assert (directory / "ploidy").is_dir()
    direct = tmp_path / "direct"
    staged = tmp_path / "staged"
    settings = [
        "--depth-outlier-probability",
        "0.01",
    ]
    assert main(["infer", *raw_inputs, "--out", str(direct), *settings]) == 0
    assert main(["infer", str(prepared), "--out", str(staged), *settings]) == 0
    assert not (direct / "segmentation").exists()
    assert not (staged / "segmentation").exists()
    pd.testing.assert_frame_equal(
        pd.read_csv(direct / "groups.tsv", sep="\t"),
        pd.read_csv(staged / "groups.tsv", sep="\t"),
    )
    from barcodecnv import api

    f = api.load_result(direct).calls
    g = api.load_result(staged).calls
    np.testing.assert_allclose(f.probabilities, g.probabilities)

    restored = api.load_result(direct, prepared=prepared)
    assert restored.calls.prepared.provenance["inputs"]["expression"]["path"] == str(
        tmp_path / "10x"
    )
    np.testing.assert_array_equal(
        restored.calls.prepared.bundle.libraries, example_bundle().libraries
    )
    sentinel = (direct / "summary.json").read_bytes()
    assert main(["infer", *raw_inputs, "--out", str(direct), *settings]) == 1
    assert (direct / "summary.json").read_bytes() == sentinel


def test_signal_accepts_raw_counts_without_reference(tmp_path, raw_inputs):
    args = raw_inputs.copy()
    for flag in ("--reference", "--alleles"):
        i = args.index(flag)
        del args[i : i + 2]
    out = tmp_path / "signal_raw"
    assert main(["signal", *args, "--out", str(out), "--permutations", "19"]) == 0
    assert json.loads((out / "signal.json").read_text())["pvalue"] == 0.05
    assert read_bundle(out / "prepared.h5").reference_fractions.sum() == 0


@pytest.mark.parametrize(
    "inputs,message",
    [
        ([], "provide a prepared bundle"),
        (["--matrix", "counts"], "--lineage-barcodes, --genes"),
        (["bundle.h5", "--matrix", "counts"], "not both"),
        (["bundle.h5", "--alleles", "alleles"], "not both"),
    ],
)
def test_cli_rejects_incomplete_or_mixed_input_modes(tmp_path, capsys, inputs, message):
    out = tmp_path / "unused"
    with pytest.raises(SystemExit) as error:
        main(["infer", *inputs, "--out", str(out)])
    assert error.value.code == 2
    assert message in capsys.readouterr().err
    assert not out.exists()


def test_raw_input_snapshot_survives_inference_failure(
    tmp_path, raw_inputs, monkeypatch
):
    from barcodecnv import api

    def fail(*args, **kwargs):
        raise RuntimeError("controlled fitting failure")

    monkeypatch.setattr(api, "fit_shared_boundaries", fail)
    out = tmp_path / "failed"
    assert main(["infer", *raw_inputs, "--out", str(out)]) == 1
    meta = json.loads((out / "run.json").read_text())
    assert meta["status"] == "failed" and meta["error"] == "controlled fitting failure"
    np.testing.assert_array_equal(
        read_bundle(out / "prepared.h5").libraries, example_bundle().libraries
    )


@pytest.fixture
def preprocessing_inputs(tmp_path, raw_inputs):
    """Real adapters with supplied cellSNP/phase outputs; no external tools needed."""
    import gzip

    from scipy.io import mmwrite

    outs = tmp_path / "outs"
    outs.mkdir()
    (outs / "filtered_feature_bc_matrix").symlink_to(
        tmp_path / "10x", target_is_directory=True
    )
    cellsnp = tmp_path / "cellsnp"
    cellsnp.mkdir()
    data = example_bundle()
    (cellsnp / "cellSNP.samples.tsv").write_text("\n".join(data.cell_ids) + "\n")
    mmwrite(
        cellsnp / "cellSNP.tag.AD.mtx", csc_matrix(np.full((3, len(data.cell_ids)), 5))
    )
    mmwrite(
        cellsnp / "cellSNP.tag.DP.mtx", csc_matrix(np.full((3, len(data.cell_ids)), 10))
    )
    phased = tmp_path / "phased.vcf.gz"
    with (
        gzip.open(cellsnp / "cellSNP.base.vcf.gz", "wt") as a,
        gzip.open(phased, "wt") as b,
    ):
        for chrom in ("chr1", "chr2", "chr3"):
            prefix = f"{chrom}\t1500000\t.\tA\tG\t.\tPASS\t"
            a.write(prefix + "AD=800;DP=1600;OTH=0\n")
            b.write(prefix + ".\tGT\t0|1\n")
    maps = tmp_path / "maps"
    maps.mkdir()
    for chrom in ("chr1", "chr2", "chr3"):
        (maps / f"{chrom}.map").write_text(
            f"{chrom} a 0 500000\n{chrom} b 0.2 2500000\n"
        )
    return [
        "--outs",
        str(outs),
        "--lineage-barcodes",
        str(tmp_path / "cells.tsv"),
        "--reference",
        str(tmp_path / "reference.tsv"),
        "--genes",
        str(tmp_path / "genes.tsv"),
        "--genetic-map",
        str(maps),
        "--chromosomes",
        "1,2,3",
        "--cellsnp-dir",
        str(cellsnp),
        "--phased-vcf",
        str(phased),
    ]


def test_end_to_end_matches_separate_stages(tmp_path, preprocessing_inputs, caplog):
    caplog.set_level("INFO")
    settings = [
        "--depth-outlier-probability",
        "0.01",
    ]
    combined = tmp_path / "combined"
    prep = tmp_path / "prep"
    separate = tmp_path / "separate"
    assert (
        main(
            [
                "run",
                "--evidence",
                "dual",
                *preprocessing_inputs,
                "--out",
                str(combined),
                *settings,
            ]
        )
        == 0
    )
    assert (
        json.loads((combined / "preprocessing/preprocessing.json").read_text())[
            "arguments"
        ]["seed"]
        == 42
    )
    messages = caplog.text
    markers = [
        "[run 1/2]",
        "[preprocess 1/5]",
        "[preprocess 2/5]",
        "[preprocess 3/5]",
        "[preprocess 4/5]",
        "[preprocess 5/5]",
        "[run 2/2]",
        "[infer 1/2]",
        "[infer 2/2]",
    ]
    indices = [messages.index(marker) for marker in markers]
    assert indices == sorted(indices)
    assert (
        main(
            [
                "preprocess",
                "--evidence",
                "dual",
                *preprocessing_inputs,
                "--out",
                str(prep),
            ]
        )
        == 0
    )
    assert (
        main(["infer", str(prep / "prepared.h5"), "--out", str(separate), *settings])
        == 0
    )
    for path in (combined / "inference/summary.json", separate / "summary.json"):
        assert json.loads(path.read_text())["metadata"]["region_filter"] == "all"
    from barcodecnv import api

    a = api.load_result(combined / "inference").calls
    b = api.load_result(separate).calls
    np.testing.assert_allclose(a.probabilities, b.probabilities)
    pd.testing.assert_frame_equal(
        pd.read_csv(combined / "inference/groups.tsv", sep="\t"),
        pd.read_csv(separate / "groups.tsv", sep="\t"),
    )
    assert json.loads((combined / "pipeline.json").read_text())["status"] == "complete"
    command = json.loads((combined / "preprocessing/preprocessing.json").read_text())[
        "run_command"
    ]
    # The helper proposes a fresh output directory; the pipeline output already exists.
    assert command[-1] == str(combined / "preprocessing/results")
    sentinel = (combined / "pipeline.json").read_bytes()
    assert (
        main(
            [
                "run",
                "--evidence",
                "dual",
                *preprocessing_inputs,
                "--out",
                str(combined),
                *settings,
            ]
        )
        == 1
    )
    assert (combined / "pipeline.json").read_bytes() == sentinel
    assert "barcodecnv infer" in (prep / "infer.sh").read_text()


@pytest.mark.parametrize("stage", ["preprocessing", "inference"])
def test_end_to_end_stops_at_failed_stage(
    tmp_path, preprocessing_inputs, monkeypatch, stage
):
    from barcodecnv import api

    def fail(*args, **kwargs):
        raise RuntimeError("controlled " + stage + " failure")

    monkeypatch.setattr(
        api,
        "preprocess" if stage == "preprocessing" else "fit_shared_boundaries",
        fail,
    )
    out = tmp_path / "failed_pipeline"
    assert (
        main(
            [
                "run",
                "--evidence",
                "dual",
                *preprocessing_inputs,
                "--out",
                str(out),
            ]
        )
        == 1
    )
    metadata = json.loads((out / "pipeline.json").read_text())
    assert metadata["status"] == "failed" and metadata["stage"] == stage
    assert metadata["error"] == "controlled " + stage + " failure"
    if stage == "preprocessing":
        assert not (out / "inference").exists()
    else:
        data = read_bundle(out / "preprocessing/prepared.h5")
        np.testing.assert_array_equal(data.libraries, example_bundle().libraries)
        assert (
            json.loads((out / "inference/run.json").read_text())["status"] == "failed"
        )


def test_run_validates_inference_settings_before_preprocessing(
    tmp_path, preprocessing_inputs, monkeypatch
):
    from barcodecnv import api

    def unexpected(*args):
        pytest.fail("preprocessing should not start")

    monkeypatch.setattr(api, "preprocess", unexpected)
    out = tmp_path / "invalid"
    assert (
        main(
            [
                "run",
                "--evidence",
                "dual",
                *preprocessing_inputs,
                "--out",
                str(out),
                "--boundary-penalty",
                "-1",
            ]
        )
        == 1
    )
    assert not out.exists()


def test_cli_self_reference_and_grouping_flags(tmp_path, monkeypatch):
    from barcodecnv import api
    from barcodecnv.cli import parser
    from barcodecnv.prep.evidence import prepared_from_bundle

    prep = prepared_from_bundle(example_bundle(), kind="dual")
    prep.save(tmp_path / "prepared")
    captured = []
    monkeypatch.setattr(
        api,
        "infer",
        lambda prepared, **kwargs: captured.append((prepared, kwargs["options"])),
    )
    rc = main(
        [
            "infer",
            str(tmp_path / "prepared/prepared.h5"),
            "--reference",
            "self",
            "--reference-mode",
            "self",
            "--placement-odds",
            "5.0",
            "--grouping-structure",
            "flat",
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert rc == 0
    prepared_arg, opts = captured[0]
    assert (
        prepared_arg.provenance["counts"]["reference"]["kind"]
        == "cohort_self_reference"
    )
    assert opts.reference_mode == "self"
    assert opts.placement_odds == pytest.approx(5.0)
    assert opts.grouping_structure == "flat"
    g_opts = opts.resolved_grouping_options()
    assert g_opts.reference_mode == "self"
    assert g_opts.placement_odds == pytest.approx(5.0)
    assert g_opts.structure == "flat"
    with pytest.raises(SystemExit):
        parser().parse_args(
            ["infer-cohort", "prepared.h5", "--config", "c.json", "--out", "x"]
        )
    with pytest.raises(SystemExit):
        parser().parse_args(["prepare", "--out", "x"])
    with pytest.raises(SystemExit):
        parser().parse_args(
            ["infer", "prepared.h5", "--depth-reference-error-sd", "0.2", "--out", "x"]
        )


def test_invalid_10x_hdf5_raises_actionable_value_error_in_cli(tmp_path, caplog):
    """Passing a non-10x HDF5 (e.g. an AnnData file with 'X') to --matrix fails cleanly."""
    import h5py

    from barcodecnv.io.loading import read_10x

    bad_h5 = tmp_path / "not_10x.h5"
    with h5py.File(bad_h5, "w") as f:
        f.create_dataset("X", data=np.zeros((2, 2)))

    with pytest.raises(ValueError, match="missing required group 'matrix'"):
        read_10x(bad_h5)

    missing_entry = tmp_path / "missing_barcodes.h5"
    with h5py.File(missing_entry, "w") as f:
        g = f.create_group("matrix")
        g.create_dataset("data", data=np.array([1]))
    with pytest.raises(ValueError, match="missing required entry 'matrix/indices'"):
        read_10x(missing_entry)

    labels = tmp_path / "barcodes.tsv"
    labels.write_text("cell\tbarcode\nC1\tB1\n")
    genes = tmp_path / "genes.tsv"
    genes.write_text("gene\tchromosome\tposition\nG1\tchr1\t1000\n")

    with caplog.at_level("ERROR", logger="barcodecnv"):
        rc = main(
            [
                "preprocess",
                "--evidence",
                "counts",
                "--matrix",
                str(bad_h5),
                "--lineage-barcodes",
                str(labels),
                "--genes",
                str(genes),
                "--out",
                str(tmp_path / "out"),
            ]
        )
    assert rc == 1
    assert "missing required group 'matrix'" in caplog.text


def test_cli_signal_rejects_unused_reference_and_alleles_flags(tmp_path):
    for flag, val in (
        ("--reference", "ref.tsv"),
        ("--reference-panel", "panel"),
        ("--alleles", "alleles.tsv"),
    ):
        with pytest.raises(SystemExit) as err:
            main(["signal", "prepared.h5", flag, val, "--out", str(tmp_path / "out")])
        assert err.value.code == 2


def test_cli_fit_reference_without_lineage_barcodes_and_with_config(
    tmp_path, raw_inputs
):
    from test_reference import write_panel

    panel = tmp_path / "panel"
    write_panel(
        panel,
        [*example_bundle().gene_ids, "other"],
        np.tile([*([0.002] * 60), 0.88], (2, 1)).T,
    )
    cfg = tmp_path / "config.json"
    cfg.write_text(
        json.dumps(
            dict(genome="hg38", resources=dict(genes=str(tmp_path / "genes.tsv")))
        )
    )
    out = tmp_path / "ref_fit"
    rc = main(
        [
            "fit-reference",
            "--matrix",
            str(tmp_path / "10x"),
            "--config",
            str(cfg),
            "--reference-panel",
            str(panel),
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    assert (out / "fit.json").exists()


def test_cli_infer_prepared_accepts_genes_and_config_and_signal_accepts_config(
    tmp_path, raw_inputs, monkeypatch
):
    from barcodecnv import api

    cfg = tmp_path / "config.json"
    cfg.write_text(
        json.dumps(
            dict(genome="hg38", resources=dict(genes=str(tmp_path / "genes.tsv")))
        )
    )
    # signal accepts --config instead of --genes in count-input mode
    sig_out = tmp_path / "sig_cfg"
    assert (
        main(
            [
                "signal",
                "--matrix",
                str(tmp_path / "10x"),
                "--lineage-barcodes",
                str(tmp_path / "cells.tsv"),
                "--config",
                str(cfg),
                "--permutations",
                "19",
                "--out",
                str(sig_out),
            ]
        )
        == 0
    )
    assert (sig_out / "signal.json").exists()

    # infer prepared.h5 accepts both --genes and --config and forwards genes= to api.infer
    captured = []
    prep = tmp_path / "prepared.h5"
    prep.write_bytes(b"")
    dummy_prep = type("DummyPrep", (), {"kind": "counts"})()
    monkeypatch.setattr(api, "load_prepared", lambda path: dummy_prep)

    def fake_infer(prepared, *, genes=None, **kwargs):
        captured.append(genes)
        return None

    monkeypatch.setattr(api, "infer", fake_infer)
    assert (
        main(
            [
                "infer",
                str(prep),
                "--genes",
                str(tmp_path / "genes.tsv"),
                "--out",
                str(tmp_path / "inf_genes"),
            ]
        )
        == 0
    )
    assert captured[-1] == tmp_path / "genes.tsv"
    assert (
        main(
            [
                "infer",
                str(prep),
                "--config",
                str(cfg),
                "--out",
                str(tmp_path / "inf_cfg"),
            ]
        )
        == 0
    )
    assert isinstance(captured[-1], api.Resources)


def test_cli_dual_genes_only_without_config_forwards_genes_for_provisioning(
    tmp_path, raw_inputs, monkeypatch
):
    from barcodecnv import api, cli

    bam = tmp_path / "sample.bam"
    bam.write_bytes(b"")
    monkeypatch.setattr(cli, "discover_config", lambda cfg=None: None)
    captured = {}

    def fake_preprocess(evidence, *, resources=None, genes=None, **kwargs):
        captured["resources"] = resources
        captured["genes"] = genes
        return None

    monkeypatch.setattr(api, "preprocess", fake_preprocess)
    rc = main(
        [
            "preprocess",
            "--evidence",
            "dual",
            "--bam",
            str(bam),
            "--matrix",
            str(tmp_path / "10x"),
            "--lineage-barcodes",
            str(tmp_path / "cells.tsv"),
            "--genes",
            str(tmp_path / "genes.tsv"),
            "--out",
            str(tmp_path / "dual_out"),
        ]
    )
    assert rc == 0
    assert captured["resources"] is None
    assert captured["genes"] == tmp_path / "genes.tsv"


def test_numbat_allele_table_non_het_genotypes_gives_actionable_error(tmp_path):
    from barcodecnv.io.expression import ExpressionInput
    from barcodecnv.io.loading import load_cells

    cb = example_bundle()
    expr = ExpressionInput(
        counts=cb.expression,
        genes=cb.gene_ids,
        cells=cb.cell_ids,
        libraries=cb.libraries,
    )
    labels = pd.DataFrame({"cell": cb.cell_ids, "barcode": cb.barcode_labels})
    genes = pd.DataFrame(
        {"gene": cb.gene_ids, "chromosome": cb.grid.chrom, "position": cb.grid.start}
    )
    bad_alleles = pd.DataFrame(
        {
            "cell": [cb.cell_ids[0], cb.cell_ids[0]],
            "chromosome": ["chr1", "chr1"],
            "position": [1_500_000, 1_600_000],
            "AD": [5, 0],
            "DP": [10, 10],
            "GT": ["0|1", "0|0"],
        }
    )
    with pytest.raises(
        ValueError,
        match=r"non-phased-heterozygous genotypes.*0\|0.*filter the Numbat allele table",
    ):
        load_cells(expr, labels, genes, alleles=bad_alleles)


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
