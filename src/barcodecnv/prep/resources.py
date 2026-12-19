"""Explicit genome resource provisioning.

    barcodecnv setup --genome hg38 --expression-panel b-cells-v2

Only this command downloads/installs. Analysis consumes the published config.
Native dependencies are provisioned through Bioconda/conda-forge, not copied
from the developer's machine. Completed files carry hashes and source records.
"""

import argparse
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

from ..core.genome import (
    DEFAULT_GENOME,
    canonical_genome_build,
    get_genome,
    supported_genomes,
)
from ..io.fs import file_lock
from .downloads import digest, download, write_json

LOG = logging.getLogger(__name__)
CHROMOSOMES = get_genome(DEFAULT_GENOME).bare_dual_chromosomes
ZENODO_PANEL_RECORD = "24837692"
ZENODO_PANEL_BASE = f"https://zenodo.org/records/{ZENODO_PANEL_RECORD}/files"
# Pre-converted Beagle 5.5 bref3 panels (Byrska-Bishop et al. 2022 1kGP HC,
# bcftools 1.22 biallelic SNP filter + bref3.27Feb25.75f.jar; Zenodo DOI
# 10.5281/zenodo.24837692).
PANEL_BREF3_SHA256 = {
    "1": "ec887586ba77f5d7ea836b7dd5361990c40d1d6b41a67028dec47018c92c418e",
    "2": "c48a86c7f3885d2ac8bd489b199bf43700f483a675ac2251b3aa229e21322e08",
    "3": "d341d445a7bc3857256fdd34194b8513d3474dc6f86b2d339f4315de13189378",
    "4": "a232afcc838c61d03bcb052bef003d8def76836a646f09b84a194aafa9a2749b",
    "5": "0fc82a773f371b8e82e9464239dc957b1b98c8282e6d50ea0b9c741a6ac5f4b4",
    "6": "6856c57a7b93bfec777e272e290c66f2df50915acf7a737c2fcb6be4a1be4e1a",
    "7": "cfc4617ee3672eb9f4906c49e1e57542842168bc2e35aa2ce166629ba5cb8bd9",
    "8": "f8b0c258a22eacf939e3da3f285b4258cf5833a7d66970b4f1faa45a047e8cbe",
    "9": "3f64bc595516648769586f5a1276910a250b060fb531f7aa0ee79a11a7c0abcd",
    "10": "0e9ace251cdf4d375e922ac4f82a60db5c76ee0301a34140b2e43c2ccfb80dff",
    "11": "37e473d2ef6854d10b5cf1d6c0716bf38e98b0fe1713e7cfe8a3ed7d4bc852be",
    "12": "2c14f436d72929e8499d9932a34931f5403fb6b9b9c5403d10483cf919e8f323",
    "13": "41cc2071859fe544fe11efd4e017d630b42addd268896d9fd70137bf5d6f4b67",
    "14": "d056d3914160fbb13d0689d223868142a870f09e4d0f5e23c244d5e3e54a02dc",
    "15": "71ff5a215a5fb59d81aa8842ba4da39fef21b6ee6fa14b37f0ba647914051f14",
    "16": "f9c333f0abe4de31237a0243e112d96c102faa025f799df91cc97e45d1b3106b",
    "17": "afcb2049be8bf473ca85cf385beb9406a74a916a74cc314bf19db872750a48d5",
    "18": "354612f7fb14c712b50ed210ca2921c1e8c1702f6ef8363cd9b2cb470434e84a",
    "19": "99cd35c7c71cca56086015fc19bf0f579748b61fb4f5fc816d3f925589f6177b",
    "20": "320e450736f62951bc3ba1a6f39da2d0a1eee4c76840ef21a0008c715ec59d25",
    "21": "86d5afc520001b2a308beb6574f00bace88b4ae0c26c7280a8768f3e6e9d85a4",
    "22": "f63dd39d2436c15500dfde3c42d2a70600566113208d9746ef1f0b9b227db715",
    "X": "a02d32f13e55aa7c5b1846feaeb09813e287f89ebcabe3fd3012123ec8530257",
}
PANEL_BASE = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV"
# Published 20220804_manifest.txt checksums (MD5 upstream; SHA-256 also recorded locally).
PANEL_MD5 = {
    "1": "589762a43c412a34ff2dd76b009f06c6",
    "2": "0f00e90423da451798a87c037a440669",
    "3": "e13293cc80e060d731a0f3ce453168a1",
    "4": "637cb88918fb8816cefb893f2422fe6e",
    "5": "662dd03be57e9239eb693917edcce3fe",
    "6": "cc120eac122f422e7022817ba944acea",
    "7": "58a1da5c2cc6b3662f952887a54d187e",
    "8": "9c7359e9bd06a923fa7a2daa55dd2a82",
    "9": "c6832a28e977dafb9613b3d4f9a941df",
    "10": "1f0666ceb4818bc60936013a9e64473c",
    "11": "76e53c142f60f7305cc0c0380f02326a",
    "12": "7609c8f8b1116d51357bbcb3f3c8b194",
    "13": "d6b1dbeaa98f375824172ad28b9d0c34",
    "14": "daac8b8431cd8eb360e86f709361dfa7",
    "15": "b24a888029664f0f7a3b2bf8dffe00d1",
    "16": "4566018235a48c73b449c7d888427fd8",
    "17": "bdebafdef3fbbcf3a60ef114aa9ff362",
    "18": "64440c87109e9d12222300912e71cff2",
    "19": "cf5c060fbcc0fcd2fa089f27fd6ac78e",
    "20": "34a9a5dbfb285e7eb9d1f2881953014b",
    "21": "1eb1f48bf5608d3abacf5047c8889456",
    "22": "a2653cc7a1c8d03a96ca4f14d0fabdd2",
    "X": "d2c80aa7b3bcb8f895f98fd5779fb448",
}
BEAGLE_BASE = "https://faculty.washington.edu/browning/beagle"
ZENODO_SNP_RECORD = "25424488"
ZENODO_SNP_BASE = f"https://zenodo.org/records/{ZENODO_SNP_RECORD}/files"
# URL, local filename, expected SHA-256; versions match the validated Julia inputs,
# except snp_vcf which uses native GRCh38 1kGP HC biallelic SNPs (MAF >= 1%,
# deduplicated, chrX non-PAR; Zenodo DOI 10.5281/zenodo.25424488).
ASSETS = {
    "genes": (
        "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_44/gencode.v44.annotation.gtf.gz",
        "gencode.v44.annotation.gtf.gz",
        "01f817afed65feee863361b4baf30a95e722ee5c5d508ff77b04106ef7ba20d3",
    ),
    "snp_vcf": (
        f"{ZENODO_SNP_BASE}/1kGP_HC.SNP_MAF1e2.chr1toX.hg38.vcf.gz?download=1",
        "1kGP_HC.SNP_MAF1e2.chr1toX.hg38.vcf.gz",
        "0674b8ea19a2621691150678985890c32820dc30666ab98a029c279b7d257170",
    ),
    "maps": (
        "https://bochet.gcc.biostat.washington.edu/beagle/genetic_maps/plink.GRCh38.map.zip",
        "plink.GRCh38.map.zip",
        "521549889b9ce0236142a4fb7db45d3f00035ec645e01465490d55f5b8ef26d6",
    ),
    "beagle_jar": (
        f"{BEAGLE_BASE}/beagle.27Feb25.75f.jar",
        "beagle.27Feb25.75f.jar",
        "7319f4af9638be05c18dcc1bfb8fb41a58a09293507ebf0d54617d0e40df5a70",
    ),
    "bref3_jar": (
        f"{BEAGLE_BASE}/bref3.27Feb25.75f.jar",
        "bref3.27Feb25.75f.jar",
        "6166426f63b2c1cfed9e2cda2f9ba59ef3b3c19fdfc988a9ec6036358457e3f2",
    ),
}
GENOME_ASSETS: dict[str, dict[str, tuple[str, str, str]]] = {
    DEFAULT_GENOME: ASSETS,
    "mm39": {
        "genes": (
            "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M39/gencode.vM39.annotation.gtf.gz",
            "gencode.vM39.annotation.gtf.gz",
            "ef1e939e7cd622fcf9de20049ad42ee54c1adf2bfecfa20b45bf37cdc81c52c8",
        ),
    },
    "mm10": {
        "genes": (
            "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M25/gencode.vM25.annotation.gtf.gz",
            "gencode.vM25.annotation.gtf.gz",
            "e6c9704cb5832b8a1c71431ecac9ea30057377c72cdc9a12dc5d0405ab066d5a",
        ),
    },
}
GENOME_MAP_TEMPLATE: dict[str, str] = {
    DEFAULT_GENOME: "plink.chrchr{chrom}.GRCh38.map",
}
ZENODO_EXPRESSION_PANEL_RECORD = "24891909"
ZENODO_EXPRESSION_PANEL_BASE = (
    f"https://zenodo.org/records/{ZENODO_EXPRESSION_PANEL_RECORD}/files"
)
EXPRESSION_PANELS = {
    "b-cells-v1": (
        "https://gitlab.com/api/v4/projects/84721962/packages/generic/expression-panels/v1/b-cells-v1.tar.gz",
        "1fcbdd2528aac0bb95d129d3946caf33b66bfecf12e3ce4a61fb0046314a15d9",
    ),
    "b-cells-v2": (
        f"{ZENODO_EXPRESSION_PANEL_BASE}/b-cells-v2.tar.gz",
        "5350a1dc5000a7789b40853fe6e30f3f62419e4a420adb2737dd357bf23f3ea8",
    ),
    "lung-epithelium-v1": (
        f"{ZENODO_EXPRESSION_PANEL_BASE}/lung-epithelium-v1.tar.gz",
        "677903aaeac6ebc085bb5da25359c2c800dbf01cd284651a28cba8eb7bc43600",
    ),
    "immune-v1": (
        f"{ZENODO_EXPRESSION_PANEL_BASE}/immune-v1.tar.gz",
        "755490d10feeea6223a7d2d69fa2033956e479ecaaeea499843f133edea94e14",
    ),
}
EXPRESSION_PANEL_GENOMES: dict[str, str] = {
    name: DEFAULT_GENOME for name in EXPRESSION_PANELS
}
MICROMAMBA = (
    "https://github.com/mamba-org/micromamba-releases/releases/download/2.3.2-0/micromamba-linux-64",
    "ffc3cb8d52d4d6b354bdbb979c407719c485392b74e462cbd50811aa88e58f85",
)
TOOL_SPECS = ("cellsnp-lite=1.2.3", "bcftools=1.22", "samtools=1.22", "openjdk=17")
TOOL_MIN_VERSIONS = {
    "cellsnp-lite": (1, 2, 0),
    "bcftools": (1, 12),
    "samtools": (1, 12),
    "java": (11,),
}


def _parse_tool_version(name: str, text: str) -> tuple[int, ...] | None:
    """Parse a comparable version tuple from a native tool's --version/-version output."""
    if name == "java":
        m = re.search(r'version\s+"(\d+)(?:\.(\d+))?(?:\.(\d+))?', text)
        if not m:
            m = re.search(
                r"(?:openjdk|java)\s+(\d+)(?:\.(\d+))?(?:\.(\d+))?", text, re.I
            )
        if not m:
            return None
        major = int(m.group(1))
        minor = int(m.group(2)) if m.group(2) is not None else 0
        # Legacy Java 1.8.x reports feature version in the minor component.
        if major == 1 and minor > 0:
            return (minor,)
        return (major, minor)
    m = re.search(rf"{re.escape(name)}\s+v?(\d+)\.(\d+)(?:\.(\d+))?", text, re.I)
    if not m:
        m = re.search(r"\bv?(\d+)\.(\d+)(?:\.(\d+))?", text)
    if not m:
        return None
    parts = [int(m.group(1)), int(m.group(2))]
    if m.group(3) is not None:
        parts.append(int(m.group(3)))
    return tuple(parts)


def _format_version(ver: tuple[int, ...]) -> str:
    return ".".join(str(x) for x in ver)


def _version_at_least(found: tuple[int, ...], required: tuple[int, ...]) -> bool:
    width = max(len(found), len(required))
    f_pad = found + (0,) * (width - len(found))
    r_pad = required + (0,) * (width - len(required))
    return f_pad >= r_pad


RESOURCE_SCHEMA = "barcodecnv-resources"
RESOURCE_SCHEMA_VERSION = 1


def _stored_path(value, base: Path) -> str:
    """Store cache-internal paths relative to ``base`` so caches can be relocated."""
    resolved = Path(value).resolve()
    base_resolved = base.resolve()
    if resolved.is_relative_to(base_resolved):
        return str(resolved.relative_to(base_resolved))
    if resolved == base_resolved.parent:
        return ".."
    return str(resolved)


def _resolved_path(value, base: Path) -> Path:
    """Resolve a path stored in config.json relative to ``base`` if not absolute."""
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def cache_root():
    if value := os.environ.get("BARCODECNV_RESOURCE_DIR"):
        return Path(value).expanduser().resolve()
    xdg = os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local/share")
    return (Path(xdg).expanduser() / "barcodecnv").resolve()


def default_config(genome: str = DEFAULT_GENOME):
    return cache_root() / canonical_genome_build(genome) / "config.json"


def chromosomes(value, *, genome: str = DEFAULT_GENOME):
    valid = get_genome(genome).bare_dual_chromosomes
    items = [x.strip().removeprefix("chr") for x in value.split(",")]
    if len(set(items)) != len(items) or not set(items) <= set(valid):
        raise argparse.ArgumentTypeError(
            f"chromosomes must be unique and drawn from {','.join(valid)}"
        )
    return tuple(c for c in valid if c in items)


def _parse_raw_chromosomes(value: str) -> tuple[str, ...]:
    items = [x.strip().removeprefix("chr") for x in value.split(",")]
    if not items or any(not x for x in items) or len(set(items)) != len(items):
        raise argparse.ArgumentTypeError("chromosomes must be unique nonempty names")
    return tuple(items)


def add_arguments(parser):
    parser.add_argument(
        "--genome",
        choices=list(supported_genomes()),
        default=DEFAULT_GENOME,
    )
    parser.add_argument(
        "--resource-dir",
        type=Path,
        default=None,
        help="cache root; default BARCODECNV_RESOURCE_DIR or XDG data/barcodecnv",
    )
    parser.add_argument(
        "--chromosomes",
        type=_parse_raw_chromosomes,
        default=None,
        help="allele resources to provision (comma-separated; default depends on genome)",
    )
    parser.add_argument(
        "--tools",
        choices=["auto", "managed", "path"],
        default="auto",
        help="use PATH tools if all are available, else install a private Bioconda environment on Linux x86_64 (default: auto)",
    )
    parser.add_argument(
        "--expression-panel",
        choices=sorted(EXPRESSION_PANELS),
        default=None,
        help="optional normal-expression panel (e.g. b-cells-v2, lung-epithelium-v1, immune-v1); omit to use cohort self-reference",
    )
    parser.add_argument(
        "--panel-source",
        choices=["zenodo", "ebi"],
        default="zenodo",
        help="1000G phasing panel source: pre-converted Zenodo bref3 (default, ~9.4 GB) or raw EBI VCF conversion (~32.4 GB)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print source URLs and plan without network access or filesystem writes",
    )
    return parser


@contextmanager
def cache_lock(root):
    with file_lock(Path(root) / ".setup.lock", f"another setup is using {root}"):
        yield


def checked_tools(paths):
    versions = {}
    for name in ("cellsnp-lite", "bcftools", "samtools", "java"):
        path = paths.get(name)
        if not path or not os.access(path, os.X_OK):
            raise ValueError(
                f"{name} unavailable; use --tools managed or install it on PATH"
            )
        result = subprocess.run(
            [str(path), "-version" if name == "java" else "--version"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        out = (result.stdout + result.stderr).strip()
        min_ver = TOOL_MIN_VERSIONS.get(name)
        if min_ver is not None:
            parsed = _parse_tool_version(name, out)
            if parsed is None:
                raise ValueError(
                    f"could not parse {name} version from {out!r} "
                    f"(requires >={_format_version(min_ver)}); "
                    "use --tools managed or install a compatible version on PATH"
                )
            if not _version_at_least(parsed, min_ver):
                raise ValueError(
                    f"{name} version {_format_version(parsed)} is below required "
                    f">={_format_version(min_ver)}; use --tools managed or "
                    f"upgrade {name} on PATH"
                )
        versions[name] = out
    return versions


def ensure_tools(root, mode):
    tool_names = ("cellsnp-lite", "bcftools", "samtools", "java")
    prefix = root / "tools/env"
    managed_paths = {name: str(prefix / "bin" / name) for name in tool_names}
    stamp = root / "tools/installed.json"
    if mode == "auto" and stamp.exists():
        try:
            if json.loads(stamp.read_text()).get("specs") == list(TOOL_SPECS):
                versions = checked_tools(managed_paths)
                LOG.info("[setup] Reusing existing managed native tools")
                return managed_paths, versions
        except (ValueError, OSError, subprocess.SubprocessError):
            pass
    if mode in ("path", "auto"):
        paths = {name: shutil.which(name) for name in tool_names}
        if mode == "path":
            return paths, checked_tools(paths)
        if all(paths.values()):
            try:
                versions = checked_tools(paths)
            except (ValueError, OSError, subprocess.SubprocessError):
                pass
            else:
                LOG.info("[setup] Using existing native tools from PATH")
                return paths, versions
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        raise ValueError(
            "automatic native tool installation currently supports Linux x86_64; install cellsnp-lite, bcftools, samtools, and java on PATH (or pass --tools path)"
        )
    manager = download(MICROMAMBA[0], root / "tools/micromamba", sha256=MICROMAMBA[1])
    manager.chmod(0o755)
    paths = managed_paths
    if not stamp.exists() or json.loads(stamp.read_text()).get("specs") != list(
        TOOL_SPECS
    ):
        LOG.info(
            "[setup] Installing private cellSNP-lite, bcftools, samtools and Java environment"
        )
        command = "install" if (prefix / "conda-meta/history").exists() else "create"
        subprocess.run(
            [
                str(manager),
                "--no-rc",
                command,
                "--yes",
                "--root-prefix",
                str(root / "tools/mamba"),
                "--prefix",
                str(prefix),
                "--override-channels",
                "-c",
                "conda-forge",
                "-c",
                "bioconda",
                "--strict-channel-priority",
                *TOOL_SPECS,
            ],
            check=True,
        )
        versions = checked_tools(paths)
        packages = [
            json.loads(p.read_text())
            for p in sorted((prefix / "conda-meta").glob("*.json"))
        ]
        write_json(stamp, dict(specs=TOOL_SPECS, versions=versions, packages=packages))
    return paths, checked_tools(paths)


def ensure_maps(archive, root, *, genome: str = DEFAULT_GENOME):
    spec = get_genome(genome)
    template = GENOME_MAP_TEMPLATE[spec.name]
    output = root / "chr_in_chrom_field"
    output.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        for chrom in spec.bare_dual_chromosomes:
            name = template.format(chrom=chrom)
            # Read only explicit regular members; never extract arbitrary archive paths.
            content = source.read("chr_in_chrom_field/" + name)
            rows = content.decode().splitlines()
            if not rows or any(
                len(row.split()) != 4 or row.split()[0] != "chr" + chrom for row in rows
            ):
                raise ValueError(f"invalid genetic map for chr{chrom}")
            temporary = output / (name + ".tmp")
            temporary.write_bytes(content)
            temporary.replace(output / name)
    return output


def panel_filename(chrom):
    return f"1kGP_HC_chr{chrom}{'_nonPAR' if chrom == 'X' else ''}.bref3"


def panel_url(chrom, *, source="zenodo"):
    if source == "zenodo":
        return f"{ZENODO_PANEL_BASE}/{panel_filename(chrom)}?download=1"
    if source == "ebi":
        suffix = ".v2" if chrom == "X" else ""
        return f"{PANEL_BASE}/1kGP_high_coverage_Illumina.chr{chrom}.filtered.SNV_INDEL_SV_phased_panel{suffix}.vcf.gz"
    raise ValueError("panel_source must be zenodo or ebi")


def convert_panel(
    source, destination, chrom, tools, converter, *, genome: str = DEFAULT_GENOME
):
    """Match Julia: biallelic polymorphic SNPs; fixed-ploidy chrX non-PAR."""
    temporary = destination.with_name(destination.name + ".partial")
    log_path = destination.with_name(destination.name + ".log")
    command = [tools["bcftools"], "view", "-v", "snps", "-m2", "-M2", "-c", "1"]
    if chrom == "X":
        command += ["-t", get_genome(genome).chrx_nonpar_region()]
    command += ["-Ov", str(source)]
    java = [tools["java"], "-Xmx4g", "-jar", str(converter)]
    with log_path.open("wb") as log, temporary.open("wb") as output:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log) as filtering:
            try:
                subprocess.run(
                    java, stdin=filtering.stdout, stdout=output, stderr=log, check=True
                )
            except BaseException:
                filtering.terminate()
                raise
            finally:
                filtering.stdout.close()
            if filtering.wait() != 0:
                raise RuntimeError(f"panel SNP filtering failed; see {log_path}")
    if temporary.stat().st_size < 16:
        raise ValueError(f"empty phasing panel; see {log_path}")
    temporary.replace(destination)
    return [command, java]


def ensure_panel(root, chrom, tools=None, converter=None, *, panel_source="zenodo"):
    directory = root / "1kGP_HC"
    directory.mkdir(exist_ok=True)
    target = directory / panel_filename(chrom)
    stamp = target.with_name(target.name + ".json")
    valid_urls = (
        panel_url(chrom, source="zenodo"),
        panel_url(chrom, source="ebi"),
    )
    if target.exists() and stamp.exists():
        saved = json.loads(stamp.read_text())
        actual_sha = digest(target)
        if actual_sha == saved.get("sha256") and (
            actual_sha == PANEL_BREF3_SHA256[chrom]
            or saved.get("source_url") in valid_urls
        ):
            LOG.info("Cached panel: chr%s", chrom)
            return target
        raise ValueError(f"modified panel: {target}; remove it to rebuild")
    if target.exists():
        raise ValueError(f"unverified panel: {target}; remove it to rebuild")
    url = panel_url(chrom, source=panel_source)
    staged = target.with_name(target.name + ".staging")
    staged.unlink(missing_ok=True)
    if panel_source == "zenodo":
        expected_sha = PANEL_BREF3_SHA256[chrom]
        try:
            download(url, staged, sha256=expected_sha)
            write_json(
                stamp,
                dict(
                    source="zenodo",
                    zenodo_record=ZENODO_PANEL_RECORD,
                    source_url=url,
                    sha256=expected_sha,
                ),
            )
            staged.replace(target)
        except BaseException:
            staged.unlink(missing_ok=True)
            raise
        return target
    source = download(
        url,
        root / "downloads" / Path(url).name,
        md5=PANEL_MD5[chrom],
    )
    LOG.info("[setup] Converting chr%s high-coverage panel to Beagle format", chrom)
    try:
        commands = convert_panel(source, staged, chrom, tools, converter)
        write_json(
            stamp,
            dict(
                source="ebi",
                source_url=url,
                source_sha256=digest(source),
                sha256=digest(staged),
                converter_sha256=digest(converter),
                commands=commands,
            ),
        )
        staged.replace(target)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    source.unlink()  # Only our temporary downloaded source; retain source hash record.
    return target


def ensure_expression_panel(root, name, *, genome: str = DEFAULT_GENOME):
    from .reference import read_panel

    expected_genome = canonical_genome_build(genome)
    url, sha = EXPRESSION_PANELS[name]
    target = root / "expression_panels" / name
    if target.exists():
        panel = read_panel(target)
    else:
        archive = download(url, root / "downloads" / f"{name}.tar.gz", sha256=sha)
        target.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            stage = Path(tmp)
            with tarfile.open(archive) as source:
                for member in source.getmembers():
                    path = Path(member.name)
                    if (
                        path.is_absolute()
                        or ".." in path.parts
                        or not (member.isfile() or member.isdir())
                    ):
                        raise ValueError("unsafe expression-panel archive member")
                source.extractall(stage, filter="data")
            panel = read_panel(stage)
            if (
                panel.id != name
                or canonical_genome_build(panel.genome) != expected_genome
            ):
                raise ValueError("expression panel identity/build mismatch")
            stage.rename(target)
    if panel.id != name or canonical_genome_build(panel.genome) != expected_genome:
        raise ValueError("expression panel identity/build mismatch")
    return target


def resolve_expression_panel(value, config=None, *, genome: str = DEFAULT_GENOME):
    value = Path(value)
    if value.is_dir() or str(value) not in EXPRESSION_PANELS:
        return value
    from .preprocessing import discover_config

    configured = discover_config(config, genome=genome)
    settings = json.loads(configured.read_text()) if configured else {}
    raw_entry = settings.get("expression_panels", {}).get(str(value))
    if raw_entry is not None and configured is not None:
        path = _resolved_path(raw_entry, configured.parent)
    else:
        path = (
            cache_root() / canonical_genome_build(genome) / "expression_panels" / value
        )
    if not path.is_dir():
        raise ValueError(
            f"panel {value} is not installed; run barcodecnv setup --evidence counts "
            f"--expression-panel {value} (or --evidence dual for BAM preprocessing)"
        )
    return path


def setup(
    *,
    resource_dir=None,
    genome=DEFAULT_GENOME,
    chromosomes=None,
    tools="auto",
    expression_panel=None,
    panel_source="zenodo",
    dry_run=False,
    requirements=None,
):
    """Provision resources and return the config Path; dry_run only prints a plan.

    Chromosomes may be an iterable of names or a comma-separated string.
    Completed resources are checksum-verified and reused. Failures raise.
    """
    from .evidence import DualEvidence

    requirements = requirements or DualEvidence.requirements()
    spec = get_genome(genome, dual_only=requirements.phasing_panels)
    if tools not in ("auto", "managed", "path"):
        raise ValueError("tools must be auto, managed or path")
    if panel_source not in ("zenodo", "ebi"):
        raise ValueError("panel_source must be zenodo or ebi")
    if expression_panel is not None:
        if expression_panel not in EXPRESSION_PANELS:
            raise ValueError("unknown expression panel")
        panel_genome = EXPRESSION_PANEL_GENOMES.get(expression_panel, DEFAULT_GENOME)
        if canonical_genome_build(panel_genome) != spec.name:
            raise ValueError(
                f"expression panel {expression_panel!r} is built for genome "
                f"{panel_genome!r}, not {spec.name!r}"
            )
    genome_assets = GENOME_ASSETS.get(spec.name, {})
    needed_asset_keys = [
        k for k in requirements.assets if panel_source == "ebi" or k != "bref3_jar"
    ]
    missing_assets = [k for k in needed_asset_keys if k not in genome_assets]
    if missing_assets:
        raise ValueError(
            f"no provisioned {', '.join(missing_assets)} asset(s) configured "
            f"for genome {spec.name!r}"
        )
    requested_assets = {k: genome_assets[k] for k in needed_asset_keys}
    valid_chroms = spec.bare_dual_chromosomes
    if chromosomes is None:
        chromosomes = valid_chroms if requirements.phasing_panels else ()
    if chromosomes:
        chromosome_values = (
            chromosomes.split(",") if isinstance(chromosomes, str) else chromosomes
        )
        chromosome_values = tuple(
            str(c).strip().removeprefix("chr") for c in chromosome_values
        )
        if len(set(chromosome_values)) != len(chromosome_values) or not set(
            chromosome_values
        ) <= set(valid_chroms):
            raise ValueError(
                f"chromosomes must be unique and drawn from {','.join(valid_chroms)}"
            )
        chromosomes = tuple(c for c in valid_chroms if c in chromosome_values)
    elif requirements.phasing_panels:
        raise ValueError(
            f"chromosomes must be unique and drawn from {','.join(valid_chroms)}"
        )
    else:
        chromosomes = ()
    tool_mode = tools
    resource_dir = Path(resource_dir) if resource_dir is not None else None
    root = (resource_dir or cache_root()).expanduser().resolve() / spec.name
    if dry_run:
        print(
            json.dumps(
                dict(
                    genome=spec.name,
                    destination=str(root),
                    tools=tool_mode,
                    tool_packages=TOOL_SPECS if requirements.tools else (),
                    assets=requested_assets,
                    panel_source=panel_source if requirements.phasing_panels else None,
                    panels={c: panel_url(c, source=panel_source) for c in chromosomes}
                    if requirements.phasing_panels
                    else {},
                    expression_panel=None
                    if not expression_panel
                    else EXPRESSION_PANELS[expression_panel],
                ),
                indent=2,
            )
        )
        return root / "config.json"
    with cache_lock(root):
        status = root / "setup.json"
        state = dict(
            genome=spec.name,
            status="running",
            chromosomes=chromosomes,
            tools=tool_mode,
            panel_source=panel_source,
        )
        write_json(status, state)
        try:
            config = root / "config.json"
            previous = json.loads(config.read_text()) if config.exists() else {}
            tools = {
                k: str(_resolved_path(v, root))
                for k, v in previous.get("tools", {}).items()
            }
            versions = previous.get("tool_versions", {})
            if requirements.tools:
                tools, versions = ensure_tools(root, tool_mode)
            LOG.info("[setup] Provisioning %s evidence resources", requirements.kind)
            paths = {
                k: _resolved_path(v, root)
                for k, v in previous.get("resources", {}).items()
            }
            paths.update(
                {
                    key: download(url, root / filename, sha256=sha)
                    for key, (url, filename, sha) in requested_assets.items()
                }
            )
            if "maps" in paths:
                map_kwargs = (
                    {"genome": spec.name} if spec.name != DEFAULT_GENOME else {}
                )
                paths["genetic_map"] = ensure_maps(
                    paths.pop("maps"), root, **map_kwargs
                )
            if requirements.phasing_panels:
                converter = paths.pop("bref3_jar", None)
                for chrom in chromosomes:
                    ensure_panel(
                        root, chrom, tools, converter, panel_source=panel_source
                    )
                paths["phasing_panel"] = root / "1kGP_HC"
            expression = {}
            if expression_panel:
                ep_kwargs = {"genome": spec.name} if spec.name != DEFAULT_GENOME else {}
                expression[expression_panel] = ensure_expression_panel(
                    root, expression_panel, **ep_kwargs
                )
            config = root / "config.json"
            previous = json.loads(config.read_text()) if config.exists() else {}
            prev_expr = {
                k: _resolved_path(v, root)
                for k, v in previous.get("expression_panels", {}).items()
            }
            expression = {**prev_expr, **expression}
            available = set(previous.get("chromosomes", [])) | (
                set(chromosomes) if requirements.phasing_panels else set()
            )
            # Revalidate all advertised chromosome resources, including earlier subsets.
            from .tools import resolve_resource

            for chrom in available:
                resolve_resource(
                    paths["genetic_map"], "chr" + chrom, "map", genome=spec.name
                )
                resolve_resource(
                    paths["phasing_panel"], "chr" + chrom, "panel", genome=spec.name
                )
            write_json(
                config,
                dict(
                    schema=RESOURCE_SCHEMA,
                    schema_version=RESOURCE_SCHEMA_VERSION,
                    genome=spec.name,
                    resource_store=_stored_path(root.parent, root),
                    tools={k: _stored_path(v, root) for k, v in tools.items()},
                    tool_versions=versions,
                    resources={k: _stored_path(v, root) for k, v in paths.items()},
                    chromosomes=[c for c in valid_chroms if c in available],
                    expression_panels={
                        k: _stored_path(v, root) for k, v in expression.items()
                    },
                ),
            )
            state.update(status="complete", config=str(config))
            write_json(status, state)
            LOG.info("[setup] Ready: %s", config)
            if root != default_config(spec.name).parent:
                LOG.info(
                    "Use --config %s with run/preprocess, or set BARCODECNV_PREPROCESS_CONFIG",
                    config,
                )
            return config
        except BaseException as error:
            state.update(status="failed", error=str(error))
            write_json(status, state)
            raise
