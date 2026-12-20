import hashlib
import importlib.util
import io
import json
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_matrix

import barcodecnv as bcnv
from barcodecnv import api
from barcodecnv.cli import main, parser
from barcodecnv.prep import downloads as d
from barcodecnv.prep import resources as r
from barcodecnv.prep.resources import cache_root, ensure_panel


class Response(io.BytesIO):
    def __init__(self, body, status=200, **headers):
        super().__init__(body)
        self.status = status
        self.headers = headers


def test_verified_download_cache_and_corruption(tmp_path, monkeypatch):
    body = b"complete genomic data"
    sha = hashlib.sha256(body).hexdigest()
    monkeypatch.setattr(
        d.urllib.request,
        "urlopen",
        lambda *a, **k: Response(body, **{"Content-Length": str(len(body))}),
    )
    dest = tmp_path / "data"
    d.download("https://example.test/data", dest, sha256=sha)
    monkeypatch.setattr(
        d.urllib.request,
        "urlopen",
        lambda *a, **k: pytest.fail("cache hit attempted network"),
    )
    assert (
        d.download("https://example.test/data", dest, sha256=sha).read_bytes() == body
    )
    dest.write_bytes(b"corrupt genomic data")
    with pytest.raises(ValueError, match="modified cached"):
        d.download("https://example.test/data", dest, sha256=sha)


def test_invalid_checksum_cannot_publish(tmp_path, monkeypatch):
    monkeypatch.setattr(d.urllib.request, "urlopen", lambda *a, **k: Response(b"bad"))
    with pytest.raises(ValueError, match="checksum mismatch"):
        d.download("https://example.test/data", tmp_path / "data", sha256="0" * 64)
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize("honours_range", [False, True])
def test_partial_resume_and_ignored_range(tmp_path, monkeypatch, honours_range):
    (tmp_path / "data.partial").write_bytes(b"abc")
    d.write_json(
        tmp_path / "data.partial.json",
        dict(url="https://example.test/data", validator='"v1"'),
    )

    def response(request, **kwargs):
        assert request.get_header("Range") == "bytes=3-"
        assert request.get_header("If-range") == '"v1"'
        return (
            Response(b"def", 206, **{"Content-Range": "bytes 3-5/6"})
            if honours_range
            else Response(b"abcdef")
        )

    monkeypatch.setattr(d.urllib.request, "urlopen", response)
    assert (
        d.download(
            "https://example.test/data",
            tmp_path / "data",
            sha256=hashlib.sha256(b"abcdef").hexdigest(),
        ).read_bytes()
        == b"abcdef"
    )


def test_truncated_download_not_published_then_resumed(tmp_path, monkeypatch):
    responses = iter(
        [
            Response(b"abc", **{"Content-Length": "6", "ETag": '"v1"'}),
            Response(b"def", 206, **{"Content-Range": "bytes 3-5/6"}),
        ]
    )
    monkeypatch.setattr(d.urllib.request, "urlopen", lambda *a, **k: next(responses))
    with pytest.raises(OSError, match="incomplete"):
        d.download("https://example.test/data", tmp_path / "data", attempts=1)
    assert not (tmp_path / "data").exists()
    assert (
        d.download("https://example.test/data", tmp_path / "data").read_bytes()
        == b"abcdef"
    )


def test_map_preparation_ignores_traversal_and_repairs(tmp_path):
    archive = tmp_path / "maps.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../escaped", b"unsafe")
        for chrom in r.CHROMOSOMES:
            z.writestr(
                f"chr_in_chrom_field/plink.chrchr{chrom}.GRCh38.map",
                f"chr{chrom} p0 0 1\nchr{chrom} p1 1 1001\n",
            )
    maps = r.ensure_maps(archive, tmp_path)
    assert not (tmp_path.parent / "escaped").exists()
    selected = maps / "plink.chrchr22.GRCh38.map"
    selected.write_text("bad")
    r.ensure_maps(archive, tmp_path)
    assert selected.read_text() == "chr22 p0 0 1\nchr22 p1 1 1001\n"


def test_setup_dry_run_defaults_no_side_effects(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        r, "download", lambda *a, **k: pytest.fail("dry run downloaded")
    )
    assert (
        main(
            [
                "setup",
                "--evidence",
                "dual",
                "--resource-dir",
                str(tmp_path / "absent"),
                "--dry-run",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["expression_panel"] is None
    assert report["tools"] == "auto"
    assert (
        main(
            [
                "setup",
                "--evidence",
                "dual",
                "--expression-panel",
                "b-cells-v1",
                "--resource-dir",
                str(tmp_path / "absent"),
                "--dry-run",
            ]
        )
        == 0
    )
    with_panel = json.loads(capsys.readouterr().out)
    assert with_panel["expression_panel"] == list(r.EXPRESSION_PANELS["b-cells-v1"])
    assert set(report["panels"]) == {*map(str, range(1, 23)), "X"}
    assert not (tmp_path / "absent").exists()
    with pytest.raises(SystemExit):
        parser().parse_args(["setup", "--chromosomes", "1,chr1"])
    with pytest.raises(SystemExit):
        parser().parse_args(["setup", "--genome", "hg19"])


def test_config_precedence_and_named_panel(tmp_path, monkeypatch):
    from barcodecnv.prep.preprocessing import discover_config

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BARCODECNV_PREPROCESS_CONFIG", raising=False)
    monkeypatch.setenv("BARCODECNV_RESOURCE_DIR", str(tmp_path / "cache"))
    # Isolate from any source-checkout legacy setup.
    import barcodecnv.prep.tools as tools_mod

    monkeypatch.setattr(
        tools_mod, "__file__", str(tmp_path / "source/src/barcodecnv/prep/tools.py")
    )
    config = r.default_config()
    config.parent.mkdir(parents=True)
    panel = config.parent / "expression_panels/b-cells-v1"
    panel.mkdir(parents=True)
    d.write_json(config, dict(expression_panels={"b-cells-v1": str(panel)}))
    assert discover_config() == config
    assert r.resolve_expression_panel("b-cells-v1") == panel
    local = tmp_path / ".preprocessing/config.json"
    local.parent.mkdir()
    local.write_text("{}")
    assert discover_config() == local
    monkeypatch.setenv("BARCODECNV_PREPROCESS_CONFIG", str(tmp_path / "missing"))
    assert discover_config() == tmp_path / "missing"
    assert discover_config(config) == config


def test_expression_archive_rejects_links(tmp_path, monkeypatch):
    archive = tmp_path / "bad.tar.gz"
    with tarfile.open(archive, "w:gz") as t:
        member = tarfile.TarInfo("expression.h5")
        member.type = tarfile.SYMTYPE
        member.linkname = "/etc/passwd"
        t.addfile(member)
    monkeypatch.setattr(r, "download", lambda *a, **k: archive)
    with pytest.raises(ValueError, match="unsafe"):
        r.ensure_expression_panel(tmp_path, "b-cells-v1")
    assert not (tmp_path / "expression_panels/b-cells-v1").exists()


def test_failed_setup_preserves_previous_config(tmp_path, monkeypatch):
    root = tmp_path / "hg38"
    root.mkdir()
    previous = b'{"genome":"hg38","resources":{"genes":"existing"}}'
    (root / "config.json").write_bytes(previous)
    monkeypatch.setattr(
        r,
        "ensure_tools",
        lambda *a: (_ for _ in ()).throw(RuntimeError("tool install interrupted")),
    )
    with pytest.raises(RuntimeError, match="interrupted"):
        r.setup(resource_dir=tmp_path)
    assert (root / "config.json").read_bytes() == previous
    assert json.loads((root / "setup.json").read_text())["status"] == "failed"


def test_nonpar_conversion_and_filter_failures(tmp_path):
    # Tiny real bcftools/Java tools are exercised in the integration smoke test.
    # Here executable fakes inspect exact filters and emulate both process errors.
    bcftools = tmp_path / "bcftools"
    java = tmp_path / "java"
    bcftools.write_text(
        '#!/bin/sh\nprintf "%s\\n" "$@" > "'
        + str(tmp_path / "args")
        + '"\nprintf "sample genotypes with sufficient length"\n'
    )
    java.write_text("#!/bin/sh\ncat\n")
    bcftools.chmod(0o755)
    java.chmod(0o755)
    tools = {"bcftools": str(bcftools), "java": str(java)}
    dest = tmp_path / "x.bref3"
    r.convert_panel(tmp_path / "x.vcf", dest, "X", tools, tmp_path / "bref3.jar")
    args = (tmp_path / "args").read_text().splitlines()
    assert args[args.index("-t") + 1] == "chrX:2781480-155701382"
    assert args[:8] == ["view", "-v", "snps", "-m2", "-M2", "-c", "1", "-t"]
    bcftools.write_text(
        '#!/bin/sh\nprintf "truncated but nonempty genotypes"\nexit 1\n'
    )
    with pytest.raises(RuntimeError, match="filtering failed"):
        r.convert_panel(
            tmp_path / "x.vcf",
            tmp_path / "failed.bref3",
            "22",
            tools,
            tmp_path / "bref3.jar",
        )
    assert not (tmp_path / "failed.bref3").exists()


def test_relocatable_schema_v1_config_and_no_sticky_default_panel(
    tmp_path, monkeypatch
):
    import shutil

    from barcodecnv import api
    from barcodecnv.prep.evidence import CountsEvidence

    cache = tmp_path / "orig_cache"

    def fake_download(url, dest, **kwargs):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("gene\tchromosome\tposition\ng1\tchr1\t100\n")
        return dest

    def fake_panel(root, name):
        target = root / "expression_panels" / name
        target.mkdir(parents=True, exist_ok=True)
        return target

    monkeypatch.setattr(r, "download", fake_download)
    monkeypatch.setattr(r, "ensure_expression_panel", fake_panel)
    cfg = r.setup(
        resource_dir=cache,
        expression_panel="b-cells-v1",
        requirements=CountsEvidence.requirements(),
    )
    raw = json.loads(cfg.read_text())
    assert raw["schema"] == "barcodecnv-resources"
    assert raw["schema_version"] == 1
    assert "default_reference_panel" not in raw
    assert raw["resource_store"] == ".."
    assert raw["resources"]["genes"] == "gencode.v44.annotation.gtf.gz"
    assert raw["expression_panels"]["b-cells-v1"] == "expression_panels/b-cells-v1"

    # Relocate the entire cache directory and verify all paths resolve cleanly.
    moved = tmp_path / "moved_cache"
    shutil.move(cache, moved)
    loaded = api.load_resources(moved / "hg38/config.json")
    assert loaded.cache_root == moved.resolve()
    assert loaded.genes == (moved / "hg38/gencode.v44.annotation.gtf.gz").resolve()
    assert loaded.reference_panel is None
    assert (
        loaded.expression_panels["b-cells-v1"]
        == (moved / "hg38/expression_panels/b-cells-v1").resolve()
    )
    assert (
        r.resolve_expression_panel("b-cells-v1", config=moved / "hg38/config.json")
        == loaded.expression_panels["b-cells-v1"]
    )

    # Unsupported schema_version is rejected explicitly.
    bad_cfg = moved / "hg38/bad.json"
    bad_cfg.write_text(json.dumps({**raw, "schema_version": 99}))
    with pytest.raises(ValueError, match="schema/version"):
        api.load_resources(bad_cfg)


def test_ensure_tools_auto_prefers_path_when_all_present(tmp_path, monkeypatch):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    banners = {
        "bcftools": "bcftools 1.22",
        "java": 'openjdk version "17.0.14"',
    }
    for name, banner in banners.items():
        exe = fake_bin / name
        exe.write_text(f"#!/bin/sh\necho '{banner}'\n")
        exe.chmod(0o755)
    monkeypatch.setattr(r.shutil, "which", lambda name: str(fake_bin / name))
    monkeypatch.setattr(
        r,
        "download",
        lambda *a, **k: pytest.fail(
            "auto mode must not download micromamba when PATH tools exist"
        ),
    )
    paths, versions = r.ensure_tools(tmp_path / "root", "auto")
    assert set(paths) == {"bcftools", "java"}
    assert all(p.startswith(str(fake_bin)) for p in paths.values())
    for name, banner in banners.items():
        assert banner in versions[name]


def test_zenodo_panel_default_and_ebi_cache_compat(tmp_path, monkeypatch, capsys):
    # Dry-run defaults to Zenodo pre-converted bref3 without bref3_jar.
    assert (
        main(
            [
                "setup",
                "--evidence",
                "dual",
                "--chromosomes",
                "22,X",
                "--resource-dir",
                str(tmp_path / "absent"),
                "--dry-run",
            ]
        )
        == 0
    )
    zen = json.loads(capsys.readouterr().out)
    assert zen["panel_source"] == "zenodo"
    assert "bref3_jar" not in zen["assets"]
    assert (
        zen["panels"]["22"]
        == "https://zenodo.org/records/24837692/files/1kGP_HC_chr22.bref3?download=1"
    )
    assert (
        zen["panels"]["X"]
        == "https://zenodo.org/records/24837692/files/1kGP_HC_chrX_nonPAR.bref3?download=1"
    )
    assert zen["assets"]["snp_vcf"] == [
        "https://zenodo.org/records/25424488/files/1kGP_HC.SNP_MAF1e2.chr1toX.hg38.vcf.gz?download=1",
        "1kGP_HC.SNP_MAF1e2.chr1toX.hg38.vcf.gz",
        "0674b8ea19a2621691150678985890c32820dc30666ab98a029c279b7d257170",
    ]

    # --panel-source ebi selects upstream EBI VCFs and includes bref3_jar.
    assert (
        main(
            [
                "setup",
                "--evidence",
                "dual",
                "--chromosomes",
                "22",
                "--panel-source",
                "ebi",
                "--resource-dir",
                str(tmp_path / "absent"),
                "--dry-run",
            ]
        )
        == 0
    )
    ebi = json.loads(capsys.readouterr().out)
    assert ebi["panel_source"] == "ebi"
    assert "bref3_jar" in ebi["assets"]
    assert ebi["panels"]["22"].startswith(r.PANEL_BASE)

    # Zenodo ensure_panel downloads directly with pinned SHA-256 and reuses cache.
    payload = b"synthetic-bref3-payload"
    payload_sha = hashlib.sha256(payload).hexdigest()
    monkeypatch.setitem(r.PANEL_BREF3_SHA256, "22", payload_sha)
    calls = []

    def fake_download(url, dest, *, sha256=None, md5=None, **kwargs):
        calls.append((url, dest, sha256, md5))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)
        return dest

    monkeypatch.setattr(r, "download", fake_download)
    root = tmp_path / "hg38"
    root.mkdir()
    out = r.ensure_panel(root, "22", panel_source="zenodo")
    assert out == root / "1kGP_HC/1kGP_HC_chr22.bref3"
    assert len(calls) == 1
    assert calls[0][0] == r.panel_url("22", source="zenodo")
    assert calls[0][2] == payload_sha
    assert calls[0][3] is None
    stamp = json.loads(out.with_name(out.name + ".json").read_text())
    assert stamp["source"] == "zenodo"
    assert stamp["zenodo_record"] == r.ZENODO_PANEL_RECORD
    assert stamp["sha256"] == payload_sha

    # Second call hits cache without network.
    monkeypatch.setattr(
        r, "download", lambda *a, **k: pytest.fail("cache hit attempted network")
    )
    assert r.ensure_panel(root, "22", panel_source="zenodo") == out

    # Legacy EBI-built stamp with matching hash is also reused cleanly under Zenodo default.
    d.write_json(
        out.with_name(out.name + ".json"),
        dict(source_url=r.panel_url("22", source="ebi"), sha256=payload_sha),
    )
    assert r.ensure_panel(root, "22", panel_source="zenodo") == out

    # Tampered file fails closed.
    out.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="modified panel"):
        r.ensure_panel(root, "22", panel_source="zenodo")


def test_zenodo_expression_panels_registered_and_dry_run(tmp_path, capsys):
    for name in ("b-cells-v2", "lung-epithelium-v1", "immune-v1"):
        assert name in r.EXPRESSION_PANELS
        url, sha = r.EXPRESSION_PANELS[name]
        assert url == f"https://zenodo.org/records/24891909/files/{name}.tar.gz"
        assert len(sha) == 64
        int(sha, 16)

    assert (
        main(
            [
                "setup",
                "--evidence",
                "counts",
                "--expression-panel",
                "b-cells-v2",
                "--resource-dir",
                str(tmp_path / "absent"),
                "--dry-run",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["expression_panel"] == list(r.EXPRESSION_PANELS["b-cells-v2"])
    assert not (tmp_path / "absent").exists()


def test_readonly_locked_shared_cache_reused_without_setup_or_download(
    tmp_path, monkeypatch
):
    import fcntl
    import os
    import stat

    import barcodecnv as bc
    from barcodecnv import api
    from barcodecnv.prep import pipeline as prep_mod
    from barcodecnv.prep.resource_set import ResourceStore, load_resources

    cache = tmp_path / "shared_cache"
    root = cache / "hg38"
    maps_dir = root / "chr_in_chrom_field"
    panel_dir = root / "1kGP_HC"
    tools_dir = root / "tools" / "env" / "bin"
    for folder in (maps_dir, panel_dir, tools_dir):
        folder.mkdir(parents=True)

    genes_path = root / "genes.tsv"
    genes_path.write_text(
        "gene\tchromosome\tstart\tend\n"
        "ENSG00000000001\tchr22\t10000\t12000\n"
        "ENSG00000000002\tchr22\t20000\t22000\n"
    )
    snp_vcf = root / "snps.vcf.gz"
    snp_vcf.write_bytes(b"placeholder")
    beagle_jar = root / "beagle.jar"
    beagle_jar.write_bytes(b"placeholder")
    (maps_dir / "plink.chrchr22.GRCh38.map").write_text("chr22 p0 0 1\n")
    (panel_dir / "1kGP_HC_chr22.bref3").write_bytes(b"bref3")

    tool_paths = {}
    tool_banners = {
        "bcftools": "bcftools 1.22",
        "java": 'openjdk version "17.0.14"',
    }
    for name, banner in tool_banners.items():
        exe = tools_dir / name
        exe.write_text(f"#!/bin/sh\necho '{banner}'\n")
        exe.chmod(0o755)
        tool_paths[name] = str(exe)

    tool_paths["bcnv-allele-counter"] = str(tools_dir / "bcftools")
    config_path = root / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "schema": r.RESOURCE_SCHEMA,
                "schema_version": r.RESOURCE_SCHEMA_VERSION,
                "genome": "hg38",
                "resource_store": "..",
                "tools": tool_paths,
                "tool_versions": {k: "1.0" for k in tool_paths},
                "resources": {
                    "genes": "genes.tsv",
                    "snp_vcf": "snps.vcf.gz",
                    "genetic_map": "chr_in_chrom_field",
                    "phasing_panel": "1kGP_HC",
                    "beagle_jar": "beagle.jar",
                },
                "chromosomes": ["22"],
                "expression_panels": {},
            }
        )
    )

    # Also test ensure_tools(root, "auto") preserves an existing --tools managed env
    (root / "tools" / "installed.json").write_text(
        json.dumps({"specs": list(r.TOOL_SPECS)})
    )
    managed_paths, _ = r.ensure_tools(root, "auto")
    assert all(str(tools_dir) in p for p in managed_paths.values())

    # Hold exclusive lock on .setup.lock AND chmod cache read-only before running dual reuse.
    lock_file = root / ".setup.lock"
    lock_file.write_text("")
    lock_handle = lock_file.open("a")
    fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    root.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        monkeypatch.setattr(
            r,
            "setup",
            lambda *a, **k: pytest.fail("setup() must not run on ready cache"),
        )
        monkeypatch.setattr(
            r, "download", lambda *a, **k: pytest.fail("download() must not run")
        )
        loaded = load_resources(config_path)
        bam = tmp_path / "reads.bam"
        bam.write_bytes(b"bam")
        (tmp_path / "reads.bam.bai").write_bytes(b"bai")
        from scipy.sparse import csc_matrix

        from barcodecnv.io.expression import ExpressionInput

        expr = ExpressionInput(
            csc_matrix([[10], [20]]),
            ("ENSG00000000001", "ENSG00000000002"),
            ("c1",),
            [100.0],
            ("B1",),
        )
        dual_ev = bc.DualEvidence(bc.CountsEvidence(expr), bc.BamSource(bam))
        assert loaded.satisfies(dual_ev.requirements(), chromosomes=None) is True

        from dataclasses import replace

        stale = replace(
            loaded, tools={**loaded.tools, "bcnv-allele-counter": tmp_path / "missing"}
        )
        with pytest.raises(ValueError, match="configured bcnv-allele-counter"):
            api.preprocess(dual_ev, resources=stale)

        # Both ResourceStore.ensure(readonly_reuse=True) and api.preprocess(..., resources=loaded)
        # must succeed without touching .setup.lock, hashing panels, or writing config.json.
        reused = ResourceStore(cache).ensure(
            dual_ev, chromosomes=None, readonly_reuse=True
        )
        assert reused.chromosomes == ("22",)

        called = {}

        def fake_preprocess_bam(*args, **kwargs):
            called["config"] = kwargs.get("config")
            called["chromosomes"] = kwargs.get("chromosomes")
            raise StopIteration("reached preprocess_bam cleanly")

        monkeypatch.setattr(prep_mod, "preprocess_bam", fake_preprocess_bam)
        with pytest.raises(StopIteration, match="reached preprocess_bam cleanly"):
            api.preprocess(dual_ev, resources=loaded)
        assert called["config"] == loaded
        assert called["chromosomes"] == ("22",)
    finally:
        root.chmod(stat.S_IRWXU)
        fcntl.flock(lock_handle, fcntl.LOCK_UN)
        lock_handle.close()
        assert os.access(root, os.W_OK)


def test_preprocess_fit_reference_and_panel_builder_resources_handle_in_genes(
    tmp_path,
):
    """Astra edc48db release finding: Resources handles in genes= validate genome and hash underlying gene file."""
    import json

    genes_tsv = tmp_path / "genes.tsv"
    genes_tsv.write_text(
        "gene\tgene_name\tchromosome\tstart\tend\n"
        "ENSG00000001\tG1\tchr1\t1000000\t1010000\n"
        "ENSG00000002\tG2\tchr1\t2500000\t2510000\n"
    )
    cfg_hg38 = tmp_path / "resources_hg38.json"
    cfg_hg38.write_text(
        json.dumps({"genome": "hg38", "resources": {"genes": str(genes_tsv)}}, indent=2)
    )
    cfg_hg19 = tmp_path / "resources_hg19.json"
    cfg_hg19.write_text(
        json.dumps({"genome": "hg19", "resources": {"genes": str(genes_tsv)}}, indent=2)
    )
    cfg_grch38 = tmp_path / "resources_grch38.json"
    cfg_grch38.write_text(
        json.dumps(
            {"genome": "GRCh38", "resources": {"genes": str(genes_tsv)}}, indent=2
        )
    )

    res_hg38 = api.load_resources(cfg_hg38)
    res_hg19 = api.load_resources(cfg_hg19)
    res_grch38 = api.load_resources(cfg_grch38)

    expr = api.ExpressionInput(
        csc_matrix(np.array([[10, 12], [20, 18]], dtype=np.int64)),
        ("ENSG00000001", "ENSG00000002"),
        ("c1", "c2"),
        np.array([30.0, 30.0]),
        barcode_labels=("B1", "B1"),
    )
    counts_ev = api.CountsEvidence(expr, genome="hg38")

    # 1. Wrong-build Resources handle rejected in preprocess(), fit_reference(), panel_from_table()
    with pytest.raises(ValueError, match="disagree"):
        bcnv.preprocess(counts_ev, genes=res_hg19)

    panel_hg38 = bcnv.ReferencePanel(
        id="p38",
        genome="hg38",
        annotation="test",
        genes=("ENSG00000001", "ENSG00000002"),
        profiles=("A",),
        expression=np.array([[0.4], [0.6]]),
        metadata=pd.DataFrame({"id": ["A"]}),
        provenance={},
    )
    with pytest.raises(ValueError, match="disagree"):
        api.fit_reference(expr, genes=res_hg19, reference_panel=panel_hg38)

    tbl_df = pd.DataFrame({"gene": ["G1", "G2"], "pA": [10.0, 20.0]})
    with pytest.raises(ValueError, match="disagree"):
        bcnv.panel_from_table(tbl_df, genes=res_hg19, genome="hg38")

    # 2. GRCh38 alias works with hg38 counts in both resources= and genes=
    p_grch_res = bcnv.preprocess(counts_ev, resources=res_grch38)
    p_grch_genes = bcnv.preprocess(counts_ev, genes=res_grch38)
    assert p_grch_res.genome == "hg38"
    assert p_grch_genes.genome == "hg38"

    # 3. Editing underlying genes.tsv while leaving resources.json untouched invalidates reuse=
    prep1 = bcnv.preprocess(counts_ev, genes=res_hg38)
    assert int(prep1.bundle.grid.start[0]) == 1_005_000

    genes_tsv.write_text(
        "gene\tgene_name\tchromosome\tstart\tend\n"
        "ENSG00000001\tG1\tchr1\t2000000\t2010000\n"
        "ENSG00000002\tG2\tchr1\t2500000\t2510000\n"
    )
    prep_fresh = bcnv.preprocess(counts_ev, genes=res_hg38)
    assert int(prep_fresh.bundle.grid.start[0]) == 2_005_000
    with pytest.raises(ValueError, match="differ in annotation"):
        bcnv.preprocess(counts_ev, genes=res_hg38, reuse=prep1)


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


def test_common_download_rejects_truncated_content_length(tmp_path, monkeypatch):
    script_path = (
        Path(__file__).resolve().parents[1] / "scripts/reference_panels/common.py"
    )
    if not script_path.is_file():
        pytest.skip(
            "repository scripts/ not present in installed-package test environment"
        )
    spec = importlib.util.spec_from_file_location("ref_panel_common", script_path)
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


def test_explicit_counter_path_never_falls_back(tmp_path, monkeypatch):
    from barcodecnv.prep.allele_counting import ALLELE_COUNTER, resolve_counter

    fallback = tmp_path / ALLELE_COUNTER
    fallback.touch(mode=0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    explicit = tmp_path / "configured"
    explicit.touch(mode=0o644)
    for invalid in (tmp_path / "missing", explicit, tmp_path, ""):
        with pytest.raises(ValueError, match="configured bcnv-allele-counter"):
            resolve_counter({ALLELE_COUNTER: invalid}, "hg38")
    explicit.chmod(0o755)
    assert resolve_counter({ALLELE_COUNTER: explicit}, "hg38") == str(explicit)


def test_native_counter_discovery_and_readonly_requirements(tmp_path, monkeypatch):
    from barcodecnv.prep.allele_counting import ALLELE_COUNTER, resolve_counter

    panel = tmp_path / "custom.vcf.gz"
    panel.touch()
    binary = tmp_path / ALLELE_COUNTER
    binary.touch(mode=0o755)
    monkeypatch.setattr(
        r.shutil, "which", lambda name: str(binary) if name == ALLELE_COUNTER else None
    )
    assert resolve_counter({}, "GRCh38") == str(binary)
    (tmp_path / "chr19.map").touch()
    cached = api.Resources.from_paths(
        snp_vcf=panel, genetic_map=tmp_path, chromosomes=("19",)
    )
    requirements = api.DualEvidence.requirements()
    args = dict(genes_supplied=True, phased_vcf=tmp_path / "phased.vcf.gz")
    assert cached.satisfies(requirements, **args)
    with pytest.raises(ValueError, match="requires hg38"):
        resolve_counter({}, "mm39")
    monkeypatch.setattr(r.shutil, "which", lambda name: None)
    assert not cached.satisfies(requirements, **args)
    with pytest.raises(ValueError, match="bcnv-allele-counter"):
        resolve_counter({}, "hg38")
