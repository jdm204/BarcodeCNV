"""Resume expensive work only after validating inputs and complete products."""

import gzip
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from _helpers import expression_objects as objects

from barcodecnv import api
from barcodecnv.prep.preprocessing_checkpoints import Checkpoints


def test_checkpoint_reuses_complete_work_and_detects_corruption(tmp_path):
    c = Checkpoints(tmp_path, resume=False)
    c.begin({"seed": 1})
    ran = []

    def build(p):
        ran.append(1)
        (p / "data").write_text("complete")
        return {"x": 1}

    path, _ = c.run("counting", {"k": 1}, build)
    again = Checkpoints(tmp_path, resume=True)
    again.begin({"seed": 1})
    assert again.run("counting", {"k": 1}, build)[0] == path
    assert ran == [1]
    (path / "data").write_text("changed")
    with pytest.raises(ValueError, match="integrity"):
        again.run("counting", {"k": 1}, build)
    with pytest.raises(ValueError, match="changed"):
        again.begin({"seed": 2})


def test_digest_cache_detects_changed_input(tmp_path, monkeypatch):
    from barcodecnv.prep import preprocessing_checkpoints as module

    p = tmp_path / "bam"
    p.write_bytes(b"original")
    c = Checkpoints(tmp_path, resume=False)
    first = c.identity(p)
    original = module.digest
    monkeypatch.setattr(module, "digest", lambda p: pytest.fail("unnecessary rehash"))
    assert c.identity(p) == first
    monkeypatch.setattr(module, "digest", original)
    p.write_bytes(b"changed!")
    assert c.identity(p) != first


def test_resume_after_second_chromosome_failure(
    tmp_path, preprocessing_inputs, monkeypatch
):
    from barcodecnv.prep import (
        bam_pipeline,
        phasing,
        pipeline,
        preprocessing,
        read_patterns,
    )
    from barcodecnv.prep.preprocessing_io import vcf_records

    adata, labels, genes, _ = objects()
    expression = api.from_anndata(
        adata, lineage_barcodes=labels, library_size_key="total"
    )
    bam = tmp_path / "test.bam"
    bam.write_bytes(b"bam")
    Path(str(bam) + ".bai").write_bytes(b"index")
    jar = tmp_path / "beagle.jar"
    jar.write_bytes(b"jar")
    panels = tmp_path / "panels"
    panels.mkdir()
    for c in ["chr1", "chr2", "chr3"]:
        (panels / f"{c}.bref3").write_bytes(b"panel")
    resources = api.Resources.from_paths(
        genes=genes,
        genetic_map=tmp_path / "maps",
        snp_vcf=tmp_path / "cellsnp/cellSNP.base.vcf.gz",
        phasing_panel=panels,
        beagle_jar=jar,
        tools={
            k: sys.executable for k in ["cellsnp-lite", "bcftools", "samtools", "java"]
        },
    )
    evidence = api.DualEvidence(api.CountsEvidence(expression), api.BamSource(bam))
    options = api.PreprocessingOptions(
        chromosomes="1,2,3",
        threads=1,
        cell_tag="XC",
        umi_tag="XM",
        cellsnp_min_count=3,
        cellsnp_min_mapq=25,
        cellsnp_max_depth=500,
        cellsnp_count_orphan=True,
        beagle_iterations=8,
        beagle_error=0.002,
        beagle_em=False,
    )
    counts = []
    phases = []
    fail = [True]

    def command(self, name, *arguments):
        args = list(map(str, arguments))
        if name == "cellsnp-lite":
            assert args[args.index("--cellTAG") + 1] == "XC"
            assert args[args.index("--UMItag") + 1] == "XM"
            assert args[args.index("--minCOUNT") + 1] == "3"
            assert args[args.index("--minMAPQ") + 1] == "25"
            assert args[args.index("--maxDEPTH") + 1] == "500"
            assert "--maxPILEUP" not in args
            assert "--countORPHAN" in args
            counts.append(1)
            shutil.copytree(
                tmp_path / "cellsnp",
                Path(args[args.index("-O") + 1]),
                dirs_exist_ok=True,
            )
        elif name == "java":
            a = dict(v.split("=", 1) for v in args if "=" in v)
            assert a["iterations"] == "8"
            assert a["err"] == "0.002"
            assert a["em"] == "false"
            assert a["burnin"] == "3"
            assert a["phase-states"] == "280"
            assert a["impute"] == "false"
            assert a["nthreads"] == "1"
            c = a["chrom"]
            phases.append(c)
            if c == "chr2" and fail[0]:
                fail[0] = False
                raise RuntimeError("simulated allocation failure")
            with gzip.open(a["out"] + ".vcf.gz", "wt") as f:
                for row in vcf_records(tmp_path / "phased.vcf.gz"):
                    if row[0] == c:
                        f.write("\t".join(row) + "\n")
        elif args[0] == "index":
            Path(args[-1] + ".tbi").write_bytes(b"index")
        elif args[0] == "view":
            destination = Path(args[args.index("-o") + 1])
            source = Path(args[-1])
            if source.suffix == ".gz":
                shutil.copyfile(source, destination)
            else:
                with gzip.open(destination, "wt") as f:
                    f.write(source.read_text())
        elif args[0] == "concat":
            destination = Path(args[args.index("-o") + 1])
            with gzip.open(destination, "wt") as f:
                for source in args[args.index("-o") + 2 :]:
                    with gzip.open(source, "rt") as source_f:
                        f.write(source_f.read())

    monkeypatch.setattr(preprocessing.Commands, "__call__", command)
    monkeypatch.setattr(read_patterns, "collect_counted_patterns", lambda *a, **k: None)

    # Avoid the special Beagle sparse-window retry in this injected failure.
    def phase(run, args, chrom, **kwargs):
        run("java", *args)
        return 40

    monkeypatch.setattr(phasing, "phase_chromosome", phase)
    out = tmp_path / "work"

    def run(**kw):
        return api.preprocess(
            evidence, out=out, resources=resources, options=options, **kw
        )

    with pytest.raises(RuntimeError, match="allocation"):
        run()
    assert not (out / "prepared.h5").exists()
    assert (out / "checkpoints/phase-chr1/checkpoint.json").exists()
    assert not (out / "checkpoints/phase-chr2").exists()
    # A changed map or damaged completed stage must be caught before tool work.
    map_path = tmp_path / "maps/chr1.map"
    original_map = map_path.read_bytes()
    map_path.write_bytes(original_map + b"\n")
    with pytest.raises(ValueError, match="changed"):
        run(resume=True)
    map_path.write_bytes(original_map)
    product = out / "checkpoints/phase-chr1/phased.vcf.gz"
    original_product = product.read_bytes()
    product.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="integrity"):
        run(resume=True)
    product.write_bytes(original_product)
    assert counts == [1] and phases == ["chr1", "chr2"]
    original_options = options
    options = replace(options, pooled_min_het_af=0.2)
    with pytest.raises(ValueError, match="changed"):
        run(resume=True)
    options = replace(original_options, memory_gb=24)
    # A new code revision may resume compatible stages; retain each producer.
    original_software = pipeline.software_identity()
    resumed_software = {**original_software, "source": {"sha256": "comment-edit"}}
    monkeypatch.setattr(pipeline, "software_identity", lambda: resumed_software)
    monkeypatch.setattr(bam_pipeline, "software_identity", lambda: resumed_software)
    result = run(resume=True)
    assert result.provenance["software"] == resumed_software
    producers = result.provenance["checkpoint_software"]
    assert producers["counting"] == original_software
    assert producers["phase-chr1"] == original_software
    assert producers["phase-chr2"] == resumed_software
    assert counts == [1]
    assert phases == ["chr1", "chr2", "chr2", "chr3"]
    assert result.provenance["status"] == "complete"
    assert {"stage": "phase-chr1", "action": "reused"} in result.provenance[
        "checkpoints"
    ]
    assert api.load_prepared(out, require_versioned=True).measured_alleles is not None
    run(resume=True)
    assert counts == [1] and len(phases) == 4
    bam.write_bytes(b"changed bam")
    with pytest.raises(ValueError, match="changed"):
        run(resume=True)
    assert counts == [1] and len(phases) == 4


def test_workspace_lock_excludes_another_writer_and_allows_nested_api(tmp_path):
    import fcntl

    from barcodecnv.prep.preprocessing_checkpoints import workspace_lock

    out = tmp_path / "work"

    @workspace_lock
    def inner(*, out):
        return 42

    @workspace_lock
    def outer(*, out):
        return inner(out=out)

    with (tmp_path / ".work.preprocess.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="already in use"):
            outer(out=out)
    assert outer(out=out) == 42


def test_compatibility_versions_are_stage_specific(tmp_path, monkeypatch):
    from barcodecnv.prep.preprocessing_checkpoints import STAGE_COMPATIBILITY, stage_key

    first = Checkpoints(tmp_path, resume=False)
    first.begin({"input": "same"}, software={"revision": "old"})

    def build(path):
        (path / "data").write_text("output")

    first.run("counting", stage_key("counting"), build)
    first.run("phase-chr1", stage_key("phasing", chromosome="chr1"), build)
    second = Checkpoints(tmp_path, resume=True)
    second.begin({"input": "same"}, software={"revision": "new"})
    monkeypatch.setitem(
        STAGE_COMPATIBILITY, "phasing", STAGE_COMPATIBILITY["phasing"] + 1
    )

    def forbidden(path):
        pytest.fail("completed stages must not be overwritten or rebuilt")

    second.run("counting", stage_key("counting"), forbidden)
    assert second.producers["counting"] == {"revision": "old"}
    with pytest.raises(ValueError, match="checkpoint settings changed: phase-chr1"):
        second.run("phase-chr1", stage_key("phasing", chromosome="chr1"), forbidden)


def test_resume_normalizes_retired_zero_cellsnp_max_pileup(tmp_path):
    """Legacy v0.6.x manifests with cellsnp_max_pileup=0 must resume, while real edits fail."""
    # Preprocessing manifest shape (allele_settings + preparation_context)
    prep_dir = tmp_path / "prep"
    prep_dir.mkdir()
    legacy_prep_identity = {
        "implementation": 2,
        "allele_settings": {"cellsnp_max_depth": 8000, "cellsnp_max_pileup": 0},
        "preparation_context": {"cellsnp_max_depth": 8000, "cellsnp_max_pileup": 0},
        "seed": 42,
    }
    Checkpoints(prep_dir, resume=False).begin(legacy_prep_identity)

    current_prep_identity = {
        "implementation": 2,
        "allele_settings": {"cellsnp_max_depth": 8000},
        "preparation_context": {"cellsnp_max_depth": 8000},
        "seed": 42,
    }
    Checkpoints(prep_dir, resume=True).begin(current_prep_identity)

    # Real change (different max_depth) must still be rejected.
    changed_depth = {
        "implementation": 2,
        "allele_settings": {"cellsnp_max_depth": 4000},
        "preparation_context": {"cellsnp_max_depth": 4000},
        "seed": 42,
    }
    with pytest.raises(ValueError, match="scientific settings changed"):
        Checkpoints(prep_dir, resume=True).begin(changed_depth)

    # Nonzero recorded cellsnp_max_pileup must NOT be silently stripped.
    nonzero_dir = tmp_path / "nonzero"
    nonzero_dir.mkdir()
    Checkpoints(nonzero_dir, resume=False).begin(
        {
            "allele_settings": {"cellsnp_max_depth": 8000, "cellsnp_max_pileup": 50000},
            "preparation_context": {
                "cellsnp_max_depth": 8000,
                "cellsnp_max_pileup": 50000,
            },
        }
    )
    with pytest.raises(ValueError, match="scientific settings changed"):
        Checkpoints(nonzero_dir, resume=True).begin(
            {
                "allele_settings": {"cellsnp_max_depth": 8000},
                "preparation_context": {"cellsnp_max_depth": 8000},
            }
        )

    # Cell-evidence manifest shape (options)
    cells_dir = tmp_path / "cells"
    cells_dir.mkdir()
    Checkpoints(cells_dir, resume=False).begin(
        {"options": {"cellsnp_max_depth": 8000, "cellsnp_max_pileup": 0}}
    )
    Checkpoints(cells_dir, resume=True).begin({"options": {"cellsnp_max_depth": 8000}})


def test_beagle_phasing_pins_nthreads_one_and_parallelises_chromosomes(
    tmp_path, preprocessing_inputs, monkeypatch
):
    """Beagle always receives nthreads=1 and chromosomes concatenate in order."""
    from barcodecnv.prep import preprocessing, read_patterns
    from barcodecnv.prep.preprocessing_io import vcf_records

    adata, labels, genes, _ = objects()
    expression = api.from_anndata(
        adata, lineage_barcodes=labels, library_size_key="total"
    )
    bam = tmp_path / "sample.bam"
    bam.write_bytes(b"bam")
    (tmp_path / "sample.bam.bai").write_bytes(b"bai")
    jar = tmp_path / "beagle.jar"
    jar.write_bytes(b"jar")
    panels = tmp_path / "panels"
    panels.mkdir()
    for c in ["chr1", "chr2", "chr3"]:
        (panels / f"{c}.bref3").write_bytes(b"panel")
    resources = api.Resources.from_paths(
        genes=genes,
        genetic_map=tmp_path / "maps",
        snp_vcf=tmp_path / "cellsnp/cellSNP.base.vcf.gz",
        phasing_panel=panels,
        beagle_jar=jar,
        tools={
            k: sys.executable for k in ["cellsnp-lite", "bcftools", "samtools", "java"]
        },
    )
    evidence = api.DualEvidence(api.CountsEvidence(expression), api.BamSource(bam))
    options = api.PreprocessingOptions(chromosomes="1,2,3", threads=8, memory_gb=12)

    seen_beagle = []
    concat_order = []

    def command(self, name, *arguments):
        args = list(map(str, arguments))
        if name == "cellsnp-lite":
            shutil.copytree(
                tmp_path / "cellsnp",
                Path(args[args.index("-O") + 1]),
                dirs_exist_ok=True,
            )
        elif name == "java":
            a = dict(v.split("=", 1) for v in args if "=" in v)
            xmx = [v for v in args if v.startswith("-Xmx")]
            seen_beagle.append((a["chrom"], a["nthreads"], xmx))
            c = a["chrom"]
            with gzip.open(a["out"] + ".vcf.gz", "wt") as f:
                for row in vcf_records(tmp_path / "phased.vcf.gz"):
                    if row[0] == c:
                        f.write("\t".join(row) + "\n")
        elif args[0] == "index":
            Path(args[-1] + ".tbi").write_bytes(b"index")
        elif args[0] == "view":
            destination = Path(args[args.index("-o") + 1])
            source = Path(args[-1])
            if source.suffix == ".gz":
                shutil.copyfile(source, destination)
            else:
                with gzip.open(destination, "wt") as f:
                    f.write(source.read_text())
        elif args[0] == "concat":
            sources = args[args.index("-o") + 2 :]
            concat_order.extend(Path(s).parent.name for s in sources)
            destination = Path(args[args.index("-o") + 1])
            with gzip.open(destination, "wt") as f:
                for source in sources:
                    with gzip.open(source, "rt") as source_f:
                        f.write(source_f.read())

    monkeypatch.setattr(preprocessing.Commands, "__call__", command)
    monkeypatch.setattr(read_patterns, "collect_counted_patterns", lambda *a, **k: None)
    monkeypatch.setattr(
        preprocessing,
        "phase_chromosome",
        lambda run, args, chrom, **kw: (run("java", *args), 40)[1],
    )

    out = tmp_path / "work"
    res = api.preprocess(evidence, out=out, resources=resources, options=options)
    assert len(seen_beagle) == 3
    assert all(nt == "1" for _, nt, _ in seen_beagle)
    # 12 GB budget / 3 parallel workers = 4 GB heap per JVM
    assert all(xmx == ["-Xmx4g"] for _, _, xmx in seen_beagle)
    assert concat_order == ["phase-chr1", "phase-chr2", "phase-chr3"]
    assert res.provenance["allele_preparation"]["phasing_settings"]["nthreads"] == 1

    # Resuming with a different thread count must succeed and reuse prepared.h5.
    resumed = api.preprocess(
        evidence,
        out=out,
        resources=resources,
        options=replace(options, threads=2),
        resume=True,
    )
    assert resumed.provenance["status"] == "complete"


def test_large_input_uses_sampled_digest_and_detects_changes(tmp_path, monkeypatch):
    import json

    from barcodecnv.io.fs import sampled_file_digest
    from barcodecnv.prep import preprocessing_checkpoints as module

    large = tmp_path / "large.bam"
    payload = bytearray(b"HEADER" + b"x" * 4000 + b"FOOTER")
    large.write_bytes(payload)

    # Direct sampled_file_digest catches head, interior, and tail edits plus size changes.
    base_sig = sampled_file_digest(large, sample_count=8, chunk_bytes=16)
    mid_window = int(round(3 * (len(payload) - 16) / 7))
    for edit_pos in (0, mid_window, len(payload) - 1):
        mutated = bytearray(payload)
        mutated[edit_pos] ^= 0xFF
        large.write_bytes(mutated)
        assert sampled_file_digest(large, sample_count=8, chunk_bytes=16) != base_sig
    large.write_bytes(payload + b"z")
    assert sampled_file_digest(large, sample_count=8, chunk_bytes=16) != base_sig
    large.write_bytes(payload)

    # Checkpoints.identity uses sampled_sha256 above FULL_DIGEST_MAX_BYTES without full digest.
    monkeypatch.setattr(module, "FULL_DIGEST_MAX_BYTES", 64)
    monkeypatch.setattr(
        module, "digest", lambda p: pytest.fail("must not full-hash large input")
    )
    ws = tmp_path / "ws"
    ws.mkdir()
    cp = Checkpoints(ws, resume=False)
    first = cp.identity(large)
    assert set(first) == {"sampled_sha256", "bytes"}
    assert first["bytes"] == len(payload)

    # Cache hit avoids re-sampling while stat matches.
    monkeypatch.setattr(
        module,
        "sampled_file_digest",
        lambda p: pytest.fail("unnecessary resample on cached stat"),
    )
    assert cp.identity(large) == first

    # Legacy input-digests.json entries with full "sha256" resume seamlessly.
    legacy_ws = tmp_path / "legacy_ws"
    st = large.resolve().stat()
    sig = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]
    (legacy_ws / "checkpoints").mkdir(parents=True)
    (legacy_ws / "checkpoints/input-digests.json").write_text(
        json.dumps({str(large.resolve()): {"stat": sig, "sha256": "legacy-abc"}})
    )
    (legacy_ws / "checkpoints/run.json").write_text("{}")
    legacy_cp = Checkpoints(legacy_ws, resume=True)
    assert legacy_cp.identity(large) == {"sha256": "legacy-abc", "bytes": len(payload)}
