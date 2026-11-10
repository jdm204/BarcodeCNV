"""Cell Ranger outputs -> cell-count bundle, using cellSNP-lite and Beagle.

Orchestration and pooled genotype rules are adapted from the Julia BarcodeCNV
GermlineCalling module. No Julia, R, somatic-SNV or mitochondrial stages run.
"""

import argparse
import hashlib
import json
import logging
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .expression import ExpressionInput, resolve_expression
from .loading import chromosome, chromosome_key, load_cells, table
from .preprocessing_io import export_alleles, phased_sites, pooled_vcf, vcf_records
from .reference import (
    FittedReference,
    ReferencePanel,
    add_reference_arguments,
    resolve_reference,
    write_fit,
)


@dataclass
class BamPreparation:
    bundle: object
    reference_fit: object
    provenance: dict
    output_directory: Path | None
    measured_alleles: object = None
    allele_derivation: object = None


LOG = logging.getLogger(__name__)


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def resolve_resource(directory, chrom, kind):
    directory = Path(directory)
    bare = chrom.removeprefix("chr")
    names = (
        [
            f"1kGP_HC_{chrom}.bref3",
            f"1kGP_HC_{bare}.bref3",
            f"{chrom}.bref3",
            f"{bare}.bref3",
        ]
        if kind == "panel"
        else [
            f"plink.chr{chrom}.GRCh38.map",
            f"plink.{chrom}.GRCh38.map",
            f"{chrom}.map",
        ]
    )
    if kind == "panel" and chrom == "chrX":
        names.append("1kGP_HC_chrX_nonPAR.bref3")
    for name in names:
        if (directory / name).is_file():
            return directory / name
    # Deliberately no substring fallback: chr1 must never accidentally select chr10.
    raise FileNotFoundError(f"no {kind} for {chrom} in {directory}")


def provenance(path, *, digest=False):
    if isinstance(path, ExpressionInput):
        return path.provenance()
    if isinstance(path, FittedReference):
        return dict(
            kind="fitted_reference", profile=provenance(path.profile), audit=path.audit
        )
    if isinstance(path, ReferencePanel):
        return dict(
            kind="reference_panel",
            id=path.id,
            genome=path.genome,
            sha256=hashlib.sha256(path.expression.tobytes()).hexdigest(),
        )
    if isinstance(path, Mapping):
        return dict(
            kind="reference_profile",
            sha256=hashlib.sha256(
                json.dumps(dict(path), sort_keys=True).encode()
            ).hexdigest(),
        )
    if isinstance(path, pd.DataFrame):
        return dict(
            kind="table",
            rows=len(path),
            sha256=hashlib.sha256(path.to_csv(index=False).encode()).hexdigest(),
        )
    path = Path(path).resolve()
    stat = path.stat()
    result = dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    if digest and path.is_file():
        with path.open("rb") as handle:
            result["sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
    return result


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


class Commands:
    def __init__(self, tools, out):
        self.tools = tools
        self.out = out
        self.history = []

    def __call__(self, name, *args):
        argv = [self.tools[name], *map(str, args)]
        log = self.out / f"{len(self.history):02d}-{name}.log"
        self.history.append(dict(argv=argv, log=str(log)))
        with log.open("x", encoding="utf-8") as handle:
            handle.write("$ " + shlex.join(argv) + "\n\n")
            handle.flush()
            try:
                subprocess.run(
                    argv, stdout=handle, stderr=subprocess.STDOUT, check=True
                )
            except subprocess.CalledProcessError as exc:
                handle.write(f"\nExit status: {exc.returncode}\n")
                raise RuntimeError(
                    f"{name} failed (exit status {exc.returncode}); see {log}"
                ) from exc
            except OSError as exc:
                handle.write(f"Could not start command: {exc}\n")
                raise RuntimeError(f"Could not start {name}; see {log}") from exc


def phase_chromosome(run, arguments, chrom):
    """Retry a sparse phasing window once; preserve all targets and heap limits."""
    try:
        run("java", *arguments, "window=40")
        return 40
    except RuntimeError:
        command = run.history[-1]
        header = "$ " + shlex.join(command["argv"]) + "\n\n"
        log = Path(command["log"]).read_text().removeprefix(header)
        if not any(
            message in log
            for message in (
                "contains no reference markers",
                "java.lang.IllegalArgumentException: Window has only one position:",
            )
        ):
            raise
    LOG.info(
        "Phasing %s: a 40 cM window has insufficient markers; retrying at 80 cM",
        chrom,
    )
    run("java", *arguments, "window=80")
    return 80


def add_arguments(root, *, expression_inputs=True):
    """Shared options for preprocess, end-to-end run and the legacy entry point."""
    if expression_inputs:
        root.add_argument(
            "--outs",
            type=Path,
            help="Cell Ranger outs directory (one donor)",
        )
        root.add_argument(
            "--lineage-barcodes",
            type=Path,
            required=True,
            help="cell/barcode CSV or TSV; aliases cell_barcode/lineage_barcode",
        )
    add_reference_arguments(root, required=False, genome=False)
    root.add_argument(
        "--out",
        type=Path,
        required=True,
        help="new output directory (never overwritten)",
    )
    root.add_argument(
        "--config",
        type=Path,
        help="tools/resources JSON; default discovered from barcodecnv setup",
    )
    root.add_argument(
        "--genes", type=Path, help="GTF or gene coordinates; overrides config"
    )
    root.add_argument("--snp-vcf", type=Path, help="common SNP sites; overrides config")
    root.add_argument(
        "--genetic-map",
        type=Path,
        help="directory of chromosome PLINK maps; overrides config",
    )
    root.add_argument(
        "--phasing-panel",
        type=Path,
        help="directory of chromosome bref3 files; overrides config",
    )
    root.add_argument("--beagle-jar", type=Path, help="Beagle jar; overrides config")
    root.add_argument(
        "--genome",
        choices=["hg38"],
        default="hg38",
        help="currently provisioned build (must match BAM and resources)",
    )
    root.add_argument(
        "--chromosomes",
        default=None,
        help="comma-separated chromosomes; default configured set or 1..22,X",
    )
    root.add_argument("--threads", type=positive, default=8)
    root.add_argument(
        "--memory-gb",
        type=positive,
        default=12,
        help="Beagle Java heap; chromosomes run sequentially",
    )
    root.add_argument("--seed", type=int, default=42)
    root.add_argument(
        "--cellsnp-dir",
        type=Path,
        help="reuse existing cellSNP counts for EXACTLY these cells and BAM; caller asserts provenance",
    )
    root.add_argument(
        "--phased-vcf",
        type=Path,
        help="reuse a single-donor phased VCF for this donor/build",
    )
    return root


def parser():
    return add_arguments(argparse.ArgumentParser(description=__doc__))


def discover_config(explicit=None):
    """Explicit path, environment, working directory, then source checkout."""
    if explicit is not None:
        return Path(explicit)
    if value := os.environ.get("BARCODECNV_PREPROCESS_CONFIG"):
        return Path(value)
    from .resources import default_config

    checkout = Path(__file__).resolve().parents[2]
    for candidate in (
        Path.cwd() / ".preprocessing/config.json",
        checkout / ".preprocessing/config.json",
        default_config(),
    ):
        if candidate.is_file():
            return candidate
    return None


def preprocess_bam(
    input=None,
    *,
    outs=None,
    adata=None,
    bam=None,
    layer=None,
    use_raw=False,
    gene_id_key=None,
    library_size_key=None,
    lineage_barcodes=None,
    out=None,
    reference=None,
    reference_panel=None,
    config=None,
    genes=None,
    snp_vcf=None,
    genetic_map=None,
    phasing_panel=None,
    beagle_jar=None,
    genome="hg38",
    chromosomes=None,
    threads=8,
    memory_gb=12,
    seed=42,
    cellsnp_dir=None,
    phased_vcf=None,
    reference_method="global",
    reference_min_cpm=2.0,
    reference_iterations=2000,
    reference_bin_genes=200,
    inference_out=None,
    prepared_counts=None,
    _defer_publication=False,
) -> BamPreparation:
    """Preprocess one donor's counts and BAM; return native BAM preparation data.

    Supply an ExpressionInput plus bam, adata plus bam, or outs.
    With out, keep the native-tool work directory, logs and prepared.h5.
    Without out, use temporary files and remove them on return or failure.
    The result retains .bundle, .reference_fit and .provenance in memory after
    temporary-file cleanup. .output_directory is None when out is omitted.
    reference accepts a FittedReference, profile mapping or file.
    genes accepts an annotation DataFrame or file. For AnnData, lineage_barcodes is an obs column name, a pathlib.Path, or
    a DataFrame with cell/barcode columns; the intersection with obs_names is used.
    layer selects raw counts from a layer; use_raw selects raw.X and raw.var.
    Otherwise X is used. gene_id_key selects a var column instead of var_names.
    After gene filtering, library_size_key must name an obs column of original
    whole-assay totals, unless using a full-gene count source in raw. Otherwise
    totals are computed from the selected source. Inputs are not modified.

    Paths accept strings or Path objects. Resources are discovered from config;
    explicit resource arguments take precedence. Reference and reference_panel
    are alternatives. Existing output directories are never overwritten.
    """
    arguments = dict(locals())
    if out is None:
        # Native tools require files. Reuse the persistent workflow in an owned
        # temporary workspace, with identical validation and error propagation.
        with TemporaryDirectory(prefix="barcodecnv-preprocess-") as temporary:
            arguments["out"] = Path(temporary) / "work"
            prepared = preprocess_bam(**arguments)
        prepared.output_directory = None
        prepared.provenance["workspace"]["retained"] = False
        return prepared
    if outs is not None:
        if input is not None or adata is not None or bam is not None:
            raise ValueError("provide outs or expression/adata with bam, not both")
        outs = Path(outs)
        matrix_path = outs / "filtered_feature_bc_matrix.h5"
        if not matrix_path.is_file():
            matrix_path = outs / "filtered_feature_bc_matrix"
        matrix = resolve_expression(
            matrix=matrix_path,
            lineage_barcodes=lineage_barcodes,
            layer=layer,
            use_raw=use_raw,
            gene_id_key=gene_id_key,
            library_size_key=library_size_key,
        )
        bam = outs / "possorted_genome_bam.bam"
    else:
        if bam is None:
            raise ValueError("expression preprocessing requires bam")
        matrix = resolve_expression(
            input,
            adata=adata,
            lineage_barcodes=lineage_barcodes,
            layer=layer,
            use_raw=use_raw,
            gene_id_key=gene_id_key,
            library_size_key=library_size_key,
        )
        bam = Path(bam)
    lineage_barcodes = matrix.cell_table(require_barcodes=True)
    arguments["input"] = matrix.provenance()
    arguments["adata"] = None if adata is None else "<AnnData>"
    arguments["lineage_barcodes"] = provenance(lineage_barcodes)
    LOG.info("Selected %s cells and %s genes", len(matrix.cells), len(matrix.genes))
    if genome != "hg38":
        raise ValueError("preprocessing currently supports hg38 only")
    if reference is not None and reference_panel is not None:
        raise ValueError("use either reference or reference_panel, not both")
    if any(not isinstance(v, int) or v < 1 for v in (threads, memory_gb)):
        raise ValueError("threads and memory_gb must be positive integers")
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    lineage_barcodes = (
        lineage_barcodes
        if isinstance(lineage_barcodes, pd.DataFrame)
        else Path(lineage_barcodes)
    )
    out = Path(out)
    cellsnp_dir = Path(cellsnp_dir) if cellsnp_dir is not None else None
    phased_vcf = Path(phased_vcf) if phased_vcf is not None else None
    LOG.info("[preprocess 1/5] Validating inputs and resolving tools/resources")
    from .resource_set import Resources

    if isinstance(config, Resources):
        config_path = config.config_path
        settings = config.configuration()
    else:
        config_path = discover_config(config)
        settings = json.loads(config_path.read_text()) if config_path else {}
    if settings.get("genome", genome) != genome:
        raise ValueError("configured resource build differs from genome")
    resources = settings.get("resources", {})
    resolved = {}
    for key, value in dict(
        genes=genes,
        snp_vcf=snp_vcf,
        genetic_map=genetic_map,
        phasing_panel=phasing_panel,
        beagle_jar=beagle_jar,
    ).items():
        value = resources.get(key) if value is None else value
        resolved[key] = (
            value.copy()
            if isinstance(value, pd.DataFrame)
            else Path(value).resolve()
            if value is not None
            else None
        )
    genes, snp_vcf, genetic_map, phasing_panel, beagle_jar = resolved.values()
    if reference is None and reference_panel is None and prepared_counts is None:
        reference_panel = settings.get("default_reference_panel", "b-cells-v1")
        LOG.info("Using default B-cell expression panel: %s", reference_panel)
    if chromosomes is None:
        chromosomes = settings.get("chromosomes", [*map(str, range(1, 23)), "X"])
    if isinstance(chromosomes, str):
        chromosomes = chromosomes.split(",")
    chroms = [chromosome(str(x).strip()) for x in chromosomes]
    supported = {f"chr{i}" for i in range(1, 23)} | {"chrX"}
    if not chroms or len(set(chroms)) != len(chroms) or not set(chroms) <= supported:
        raise ValueError("chromosomes must be unique and drawn from 1..22,X")
    chroms.sort(key=chromosome_key)
    LOG.info("Processing allele counts on %s chromosomes", len(chroms))
    required = ["genes", "genetic_map"]
    if not cellsnp_dir:
        required.append("snp_vcf")
    if not phased_vcf:
        required += ["phasing_panel", "beagle_jar"]
    for key in required:
        if resolved[key] is None or (
            not isinstance(resolved[key], pd.DataFrame) and not resolved[key].exists()
        ):
            raise ValueError(f"provide {key} or run barcodecnv setup --genome hg38")
    arguments.pop("prepared_counts", None)
    arguments.update(
        resolved,
        config=config_path,
        reference_panel=reference_panel,
        chromosomes=chroms,
    )
    # Validate every requested chromosome before expensive pileup, even if no sites survive.
    maps = {c: resolve_resource(genetic_map, c, "map") for c in chroms}
    panels = (
        {}
        if phased_vcf
        else {c: resolve_resource(phasing_panel, c, "panel") for c in chroms}
    )
    if not cellsnp_dir:
        if not bam.is_file() or not any(
            p.is_file()
            for p in (
                Path(str(bam) + ".bai"),
                bam.with_suffix(".bai"),
                Path(str(bam) + ".csi"),
            )
        ):
            raise ValueError(
                "provide an indexed BAM (Cell Ranger outs must contain possorted_genome_bam.bam)"
            )
    if phased_vcf:
        phased_sites(phased_vcf)
    labels = table(lineage_barcodes).rename(
        columns={"cell_barcode": "cell", "lineage_barcode": "barcode"}
    )
    # Use the production loader for input validation, including cells in 10x and library sizes.
    if out.exists():
        raise FileExistsError(f"output directory already exists: {out}")
    if prepared_counts is None:
        reference_profile, fitted_reference = resolve_reference(
            matrix,
            genes,
            reference=reference,
            reference_panel=reference_panel,
            config=config_path,
            genome=genome,
            reference_method=reference_method,
            reference_min_cpm=reference_min_cpm,
            reference_iterations=reference_iterations,
            reference_bin_genes=reference_bin_genes,
        )
        initial = load_cells(
            matrix,
            lineage_barcodes,
            genes,
            reference=reference_profile,
        )
        if not len(initial.cell_ids):
            raise ValueError("empty cell map")
        del initial
    else:
        fitted_reference = prepared_counts.reference_fit
        reference_profile = dict(
            zip(
                prepared_counts.bundle.gene_ids,
                prepared_counts.bundle.reference_fractions,
            )
        )
    if labels[["cell", "barcode"]].eq("").any().any():
        raise ValueError("cell and barcode labels must be nonempty")
    tools = {}
    needed = (["cellsnp-lite", "bcftools"] if not cellsnp_dir else []) + (
        [] if phased_vcf else ["bcftools", "java"]
    )
    for name in set(needed):
        executable = settings.get("tools", {}).get(name) or shutil.which(name)
        if not executable or not os.access(executable, os.X_OK):
            raise ValueError(
                f"{name} unavailable; configure preprocessing tools or add to PATH"
            )
        tools[name] = str(Path(executable).absolute())
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    run = Commands(tools, out)
    status = dict(
        status="running",
        workspace=dict(path=str(out), retained=True),
        genome=genome,
        chromosomes=chroms,
        arguments={
            k: provenance(v)
            if isinstance(
                v,
                (
                    ExpressionInput,
                    FittedReference,
                    ReferencePanel,
                    pd.DataFrame,
                ),
            )
            else str(v)
            if isinstance(v, Path)
            else v
            for k, v in arguments.items()
        },
        tools={k: provenance(v, digest=True) for k, v in tools.items()},
        tool_versions={
            k: v for k, v in settings.get("tool_versions", {}).items() if k in tools
        },
        inputs={
            k: provenance(
                v, digest=k in ("lineage_barcodes", "reference", "beagle_jar")
            )
            for k, v in dict(
                lineage_barcodes=lineage_barcodes,
                genes=genes,
                matrix=matrix,
                **(
                    {"reference": reference}
                    if reference is not None
                    else {"reference_panel": fitted_reference.panel}
                ),
                **({"bam": bam} if not cellsnp_dir else {}),
                **({"beagle_jar": beagle_jar} if not phased_vcf else {}),
            ).items()
        },
        commands=run.history,
        confidence="GT-based heterozygosity=1 without GP; phase_prob=0.99 without PQ; these are assumptions, not estimated calibration",
    )
    manifest = out / "preprocessing.json"
    write_json(manifest, status)
    try:
        if fitted_reference:
            write_fit(out / "reference_fit", fitted_reference)
            status["reference_fit"] = str(out / "reference_fit")
        labels[["cell", "barcode"]].to_csv(out / "cells.tsv", sep="\t", index=False)
        (out / "cell_barcodes.txt").write_text("\n".join(labels.cell) + "\n")
        cellsnp = cellsnp_dir.resolve() if cellsnp_dir else out / "cellsnp"
        LOG.info(
            "[preprocess 2/5] %s per-cell allele counts",
            "Reusing" if cellsnp_dir else "Counting",
        )
        if not cellsnp_dir:
            # Restrict the catalogue too, making chromosome-specific smoke tests inexpensive.
            sites = out / "sites.vcf.gz"
            targets = ",".join(chroms + [c.removeprefix("chr") for c in chroms])
            run(
                "bcftools",
                "view",
                "-t",
                targets,
                "-m2",
                "-M2",
                "-v",
                "snps",
                "-Oz",
                "-o",
                sites,
                snp_vcf,
            )
            cellsnp.mkdir()
            run(
                "cellsnp-lite",
                "-s",
                bam,
                "-b",
                out / "cell_barcodes.txt",
                "-O",
                cellsnp,
                "-R",
                sites,
                "-p",
                threads,
                "--minMAF",
                "0",
                "--minCOUNT",
                "2",
                "--gzip",
                "--cellTAG",
                "CB",
                "--UMItag",
                "UB",
            )
            # No --genotype: only the AD/DP matrices are consumed. Donor genotypes are pooled below.
        phased = phased_vcf.resolve() if phased_vcf else out / "phased.vcf.gz"
        LOG.info(
            "[preprocess 3/5] %s donor haplotypes",
            "Reusing" if phased_vcf else "Phasing",
        )
        if not phased_vcf:
            present, n = pooled_vcf(
                cellsnp / "cellSNP.base.vcf.gz", out / "pooled.vcf", set(chroms)
            )
            status.update(
                pooled_genotypes=n,
                skipped_empty_chromosomes=[c for c in chroms if c not in present],
            )
            run(
                "bcftools",
                "view",
                "-Oz",
                "-o",
                out / "pooled.vcf.gz",
                out / "pooled.vcf",
            )
            run("bcftools", "index", "-t", out / "pooled.vcf.gz")
            products = []
            for chrom in present:
                LOG.info("Phasing %s", chrom)
                prefix = out / chrom
                arguments = [
                    f"-Xmx{memory_gb}g",
                    "-jar",
                    beagle_jar,
                    f"gt={out / 'pooled.vcf.gz'}",
                    f"map={maps[chrom]}",
                    f"ref={panels[chrom]}",
                    f"out={prefix}",
                    "impute=false",
                    f"chrom={chrom}",
                    f"nthreads={threads}",
                    f"seed={seed}",
                ]
                window = phase_chromosome(run, arguments, chrom)
                status.setdefault("phasing_window_cm", {})[chrom] = window
                product = Path(str(prefix) + ".vcf.gz")
                seen = {chromosome(row[0]) for row in vcf_records(product)}
                if seen != {chrom}:
                    raise ValueError(
                        f"Beagle output for {chrom} is empty or contains another chromosome"
                    )
                run("bcftools", "index", "-t", product)
                products.append(product)
            run("bcftools", "concat", "-Oz", "-o", phased, *products)
            run("bcftools", "index", "-t", phased)
        LOG.info("[preprocess 4/5] Orienting per-cell counts into phased haplotypes")
        from .measured_alleles import MeasuredAlleles

        measured = MeasuredAlleles.from_cellsnp(cellsnp, cell_ids=labels.cell)
        derivation = measured.derive(phased, chromosomes=chroms)
        allele_file = out / "alleles.tsv.gz"
        status.update(
            export_alleles(
                cellsnp,
                phased,
                allele_file,
                labels.cell,
                set(chroms),
                measured=measured,
                derivation=derivation,
            )
        )
        LOG.info("[preprocess 5/5] Building the reusable cell-count bundle")
        data = load_cells(
            matrix,
            out / "cells.tsv",
            genes,
            reference=reference_profile if prepared_counts is None else None,
            alleles=allele_file,
            genetic_map=genetic_map,
        )
        if prepared_counts is not None:
            from .evidence import AlleleObservations

            data = AlleleObservations.from_bundle(data).combine(prepared_counts.bundle)
        status.update(
            status="native_complete",
            cells=len(data.cell_ids),
            lineage_barcodes=len(set(data.barcode_labels)),
            phased_vcf=provenance(phased, digest=True),
        )
        command = [
            "barcodecnv",
            "infer",
            str(out / "prepared.h5"),
            "--out",
            str(inference_out if inference_out is not None else out / "results"),
        ]
        status["run_command"] = command
        (out / "infer.sh").write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\nexec "
            + shlex.join(command)
            + ' "$@"\n'
        )
        (out / "infer.sh").chmod(0o755)
        if not _defer_publication:
            from dataclasses import replace

            from .evidence import prepared_from_bundle

            status["status"] = "complete"
            prepared = prepared_from_bundle(
                data, provenance=status, reference_fit=fitted_reference, genome=genome
            )
            prepared = replace(
                prepared, measured_alleles=measured, allele_derivation=derivation
            )
            prepared.write(out / "prepared.h5")
        LOG.info(
            "Prepared counts for %s cells and %s lineage barcodes",
            status["cells"],
            status["lineage_barcodes"],
        )
    except Exception as exc:
        status.update(status="failed", error=str(exc))
        raise
    finally:
        write_json(manifest, status)
    return BamPreparation(data, fitted_reference, status, out, measured, derivation)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parser().parse_args(argv)
    try:
        preprocess_bam(**vars(args))
    except (ValueError, OSError, RuntimeError) as exc:
        LOG.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
