"""BAM-backed dual preprocessing pipeline."""

import json
import logging
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ..core.genome import DEFAULT_GENOME, canonical_genome_build, get_genome
from ..io.expression import ExpressionInput, resolve_expression
from ..io.loading import chromosome, chromosome_key, load_cells, table
from ..io.software_identity import software_identity
from .evidence import (
    AlleleObservations,
    load_prepared,
    prepared_from_bundle,
)
from .phasing import run_phasing_stage
from .preprocessing_checkpoints import Checkpoints, stage_key, workspace_lock
from .preprocessing_io import export_alleles, phased_sites_with_source
from .preprocessing_settings import ALLELE_DEFAULTS, AllelePreparationOptions
from .reference import (
    FittedReference,
    ReferencePanel,
    resolve_reference,
    write_fit,
)
from .resource_set import Resources
from .tools import (
    Commands,
    discover_config,
    provenance,
    resolve_outs_paths,
    resolve_resource,
    resolve_tools,
    write_json,
)

LOG = logging.getLogger(__name__)


@dataclass
class BamPreparation:
    bundle: object
    reference_fit: object
    provenance: dict
    output_directory: Path | None
    measured_alleles: object = None
    allele_derivation: object = None


@dataclass(frozen=True)
class _BamContext:
    config_path: Path | None
    settings: dict
    resolved: dict
    genes: object
    snp_vcf: Path | None
    genetic_map: Path | None
    phasing_panel: Path | None
    beagle_jar: Path | None
    chroms: list[str]
    maps: dict[str, Path]
    panels: dict[str, Path]
    bam_index: Path | None
    backfill_patterns: bool
    labels: pd.DataFrame
    tools: dict[str, str]
    phased_sites_cache: dict | None = None


def _resolve_bam_inputs(
    input,
    *,
    outs,
    adata,
    bam,
    layer,
    use_raw,
    gene_id_key,
    library_size_key,
    filter_obs,
    gene_prefix,
    na_barcodes,
    min_barcode_cells,
    lineage_barcodes,
    genome: str,
    reference,
    reference_panel,
    threads: int,
    memory_gb: int,
    seed: int,
):
    if outs is not None:
        if input is not None or adata is not None or bam is not None:
            raise ValueError("provide outs or expression/adata with bam, not both")
        matrix_path, bam = resolve_outs_paths(outs)
        matrix = resolve_expression(
            matrix=matrix_path,
            lineage_barcodes=lineage_barcodes,
            layer=layer,
            use_raw=use_raw,
            gene_id_key=gene_id_key,
            library_size_key=library_size_key,
            filter_obs=filter_obs,
            gene_prefix=gene_prefix,
            na_barcodes=na_barcodes,
            min_barcode_cells=min_barcode_cells,
        )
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
            filter_obs=filter_obs,
            gene_prefix=gene_prefix,
            na_barcodes=na_barcodes,
            min_barcode_cells=min_barcode_cells,
        )
        bam = Path(bam)
    lineage_df = matrix.cell_table(require_barcodes=True)
    LOG.info("Selected %s cells and %s genes", len(matrix.cells), len(matrix.genes))
    get_genome(genome, dual_only=True)
    if reference is not None and reference_panel is not None:
        raise ValueError("use either reference or reference_panel, not both")
    if any(not isinstance(v, int) or v < 1 for v in (threads, memory_gb)):
        raise ValueError("threads and memory_gb must be positive integers")
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    lineage_ref = (
        lineage_df if isinstance(lineage_df, pd.DataFrame) else Path(lineage_df)
    )
    return matrix, bam, lineage_ref


def _resolve_bam_resources_and_tools(
    *,
    config,
    genome: str,
    genes,
    snp_vcf,
    genetic_map,
    phasing_panel,
    beagle_jar,
    chromosomes,
    cellsnp_dir: Path | None,
    phased_vcf: Path | None,
    bam: Path | None,
    lineage_barcodes,
) -> _BamContext:
    if isinstance(config, Resources):
        config_path = config.config_path
        settings = config.configuration()
    else:
        config_path = discover_config(config, genome=genome)
        settings = json.loads(config_path.read_text()) if config_path else {}
    if canonical_genome_build(settings.get("genome", genome)) != canonical_genome_build(
        genome
    ):
        raise ValueError("configured resource build differs from genome")
    config_base = config_path.parent if config_path is not None else Path.cwd()
    resources = settings.get("resources", {})
    resolved = {}
    for key, value in dict(
        genes=genes,
        snp_vcf=snp_vcf,
        genetic_map=genetic_map,
        phasing_panel=phasing_panel,
        beagle_jar=beagle_jar,
    ).items():
        from_config = value is None
        value = resources.get(key) if from_config else value
        if isinstance(value, pd.DataFrame):
            resolved[key] = value.copy()
        elif value is not None:
            p = Path(value)
            resolved[key] = (
                p.resolve()
                if p.is_absolute() or not from_config
                else (config_base / p).resolve()
            )
        else:
            resolved[key] = None
    genes, snp_vcf, genetic_map, phasing_panel, beagle_jar = resolved.values()
    spec = get_genome(genome, dual_only=True)
    if chromosomes is None:
        chromosomes = settings.get("chromosomes", list(spec.bare_dual_chromosomes))
    if isinstance(chromosomes, str):
        chromosomes = chromosomes.split(",")
    chroms = [chromosome(str(x).strip()) for x in chromosomes]
    supported = set(spec.dual_chromosomes)
    if not chroms or len(set(chroms)) != len(chroms) or not set(chroms) <= supported:
        allowed = ",".join(spec.bare_dual_chromosomes)
        raise ValueError(f"chromosomes must be unique and drawn from {allowed}")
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
            raise ValueError(
                f"provide {key} or run barcodecnv setup --genome {spec.name}"
            )

    # Validate every requested chromosome before expensive pileup, even if no sites survive.
    maps = {
        c: resolve_resource(genetic_map, c, "map", genome=spec.name) for c in chroms
    }
    panels = (
        {}
        if phased_vcf
        else {
            c: resolve_resource(phasing_panel, c, "panel", genome=spec.name)
            for c in chroms
        }
    )
    from ..io.fs import find_bam_index
    from .read_patterns import FILENAME as pattern_filename

    bam_index = find_bam_index(bam) if bam is not None and bam.is_file() else None
    if not cellsnp_dir and (bam is None or not bam.is_file() or bam_index is None):
        raise ValueError(
            "provide an indexed BAM (Cell Ranger outs must contain possorted_genome_bam.bam)"
        )
    backfill_patterns = bool(
        cellsnp_dir
        and not (cellsnp_dir / pattern_filename).is_file()
        and bam is not None
        and bam.is_file()
        and bam_index is not None
    )
    phased_cache = phased_sites_with_source(phased_vcf) if phased_vcf else None
    from ..io.loading import rename_columns_safe

    labels = rename_columns_safe(
        table(lineage_barcodes),
        {"cell_barcode": "cell", "lineage_barcode": "barcode"},
        context="cell table",
    )
    if labels[["cell", "barcode"]].eq("").any().any():
        raise ValueError("cell and barcode labels must be nonempty")
    needed = (["cellsnp-lite", "bcftools"] if not cellsnp_dir else []) + (
        [] if phased_vcf else ["bcftools", "java"]
    )
    if not cellsnp_dir or backfill_patterns:
        needed.append("samtools")
    tools = resolve_tools(needed, settings.get("tools", {}))
    return _BamContext(
        config_path=config_path,
        settings=settings,
        resolved=resolved,
        genes=genes,
        snp_vcf=snp_vcf,
        genetic_map=genetic_map,
        phasing_panel=phasing_panel,
        beagle_jar=beagle_jar,
        chroms=chroms,
        maps=maps,
        panels=panels,
        bam_index=bam_index,
        backfill_patterns=backfill_patterns,
        labels=labels,
        tools=tools,
        phased_sites_cache=phased_cache,
    )


def _resolve_bam_reference(
    matrix: ExpressionInput,
    lineage_barcodes,
    genes,
    *,
    prepared_counts,
    reference,
    reference_panel,
    is_self_reference: bool,
    config_path: Path | None,
    genome: str,
    reference_method: str,
    reference_min_cpm: float,
    reference_iterations: int,
    reference_bin_genes: int,
):
    if prepared_counts is not None:
        return (
            dict(
                zip(
                    prepared_counts.bundle.gene_ids,
                    prepared_counts.bundle.reference_fractions,
                )
            ),
            prepared_counts.reference_fit,
        )
    if is_self_reference:
        if reference_panel is not None:
            raise ValueError("use either reference or reference_panel, not both")
        from .reference import cohort_self_reference

        initial = load_cells(matrix, lineage_barcodes, genes, reference=None)
        if not len(initial.cell_ids):
            raise ValueError("empty cell map")
        reference_profile = cohort_self_reference(initial, genome=genome)
        del initial
        return reference_profile, None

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
    initial = load_cells(matrix, lineage_barcodes, genes, reference=reference_profile)
    if not len(initial.cell_ids):
        raise ValueError("empty cell map")
    del initial
    return reference_profile, fitted_reference


def _build_bam_checkpoint_identity(
    *,
    checkpoints: Checkpoints,
    allele_settings: AllelePreparationOptions,
    preparation_context,
    defer_publication: bool,
    matrix: ExpressionInput,
    labels: pd.DataFrame,
    genes,
    reference_profile,
    chroms: list[str],
    genome: str,
    seed: int,
    maps: dict[str, Path],
    panels: dict[str, Path],
    tools: dict[str, str],
    beagle_jar: Path | None,
    phased_vcf: Path | None,
    cellsnp_dir: Path | None,
    bam: Path | None,
    bam_index: Path | None,
    snp_vcf: Path | None,
    cell_tag: str,
    umi_tag: str,
    cellsnp_min_count: int,
    cellsnp_min_maf: float,
    backfill_patterns: bool,
) -> dict:
    identity = {
        "implementation": 2,
        "allele_settings": asdict(allele_settings),
        "preparation_context": preparation_context,
        "mode": "api" if defer_publication else "native",
        "expression": matrix.provenance()["sha256"],
        "cell_map": provenance(labels),
        "genes": provenance(genes)
        if isinstance(genes, pd.DataFrame)
        else checkpoints.identity(genes),
        "reference": (
            None
            if reference_profile is None
            else (
                provenance(reference_profile, digest=True)
                if isinstance(
                    reference_profile,
                    (Mapping, pd.DataFrame, FittedReference, ReferencePanel),
                )
                else checkpoints.identity(reference_profile)
            )
        ),
        "chromosomes": chroms,
        "genome": genome,
        "seed": seed,
        "maps": {c: checkpoints.identity(p) for c, p in maps.items()},
        "panels": {c: checkpoints.identity(p) for c, p in panels.items()},
        "tools": {k: checkpoints.identity(p) for k, p in tools.items()},
        "beagle": checkpoints.identity(beagle_jar) if not phased_vcf else None,
        "imported_phasing": checkpoints.identity(phased_vcf) if phased_vcf else None,
        "counts": checkpoints.directory_identity(cellsnp_dir)
        if cellsnp_dir
        else {
            "bam": checkpoints.identity(bam),
            "index": checkpoints.identity(bam_index),
            "sites": checkpoints.identity(snp_vcf),
            "cell_tag": cell_tag,
            "umi_tag": umi_tag,
            "min_count": cellsnp_min_count,
            "min_maf": cellsnp_min_maf,
        },
    }
    if backfill_patterns:
        identity["physical_source"] = {
            "bam": checkpoints.identity(bam),
            "index": checkpoints.identity(bam_index),
        }
    return identity


def _build_bam_status_manifest(
    *,
    software: dict,
    out: Path,
    genome: str,
    chroms: list[str],
    arguments: dict,
    tools: dict[str, str],
    settings: dict,
    lineage_barcodes,
    genes,
    matrix: ExpressionInput,
    reference,
    is_self_reference: bool,
    fitted_reference,
    bam: Path | None,
    cellsnp_dir: Path | None,
    beagle_jar: Path | None,
    phased_vcf: Path | None,
    allele_settings: AllelePreparationOptions,
    cell_tag: str,
    umi_tag: str,
    cellsnp_min_mapq: int,
    cellsnp_min_length: int,
    cellsnp_include_flags: int,
    cellsnp_exclude_flags: int,
    cellsnp_max_depth: int,
    cellsnp_count_orphan: bool,
    cellsnp_min_count: int,
    cellsnp_min_maf: float,
    beagle_error,
    pooled_min_het_af: float,
    pooled_homo_alt_min_depth: int,
    pooled_max_other: int | None,
    pooled_max_other_fraction: float | None,
    run: Commands,
    checkpoints: Checkpoints,
    preparation_context,
) -> dict:
    return dict(
        status="running",
        software=software,
        workspace=dict(path=str(out), retained=True),
        genome=genome,
        chromosomes=chroms,
        arguments={
            k: v
            if k in ("filter_obs", "na_barcodes")
            else provenance(v)
            if isinstance(
                v,
                (
                    ExpressionInput,
                    FittedReference,
                    ReferencePanel,
                    pd.DataFrame,
                    Mapping,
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
            **{
                k: provenance(
                    v,
                    digest=k
                    in ("lineage_barcodes", "genes", "reference", "beagle_jar"),
                )
                for k, v in dict(
                    lineage_barcodes=lineage_barcodes,
                    genes=genes,
                    matrix=matrix,
                    **(
                        {"reference": reference}
                        if reference is not None and not is_self_reference
                        else (
                            {"reference_panel": fitted_reference.panel}
                            if fitted_reference is not None
                            else {}
                        )
                    ),
                    **({"bam": bam} if not cellsnp_dir else {}),
                    **({"beagle_jar": beagle_jar} if not phased_vcf else {}),
                ).items()
            },
            **({"reference": {"kind": "self_reference"}} if is_self_reference else {}),
        },
        allele_preparation=dict(
            requested=asdict(allele_settings),
            counting_source="imported" if cellsnp_dir else "cellsnp-lite",
            counting_settings=None
            if cellsnp_dir
            else dict(
                cell_tag=cell_tag,
                umi_tag=umi_tag,
                min_mapq=cellsnp_min_mapq,
                min_length=cellsnp_min_length,
                include_flags=cellsnp_include_flags,
                exclude_flags=cellsnp_exclude_flags,
                max_depth=cellsnp_max_depth,
                count_orphan=cellsnp_count_orphan,
                min_count=cellsnp_min_count,
                min_maf=cellsnp_min_maf,
            ),
            phasing_source="imported" if phased_vcf else "beagle",
            phasing_settings=None
            if phased_vcf
            else {
                **{
                    n: getattr(allele_settings, n)
                    for n in allele_settings.__dataclass_fields__
                    if n.startswith("beagle_")
                },
                "error_mode": "automatic" if beagle_error is None else "specified",
                "impute": False,
                "nthreads": 1,
            },
            pooled_filters=None
            if phased_vcf
            else dict(
                min_het_af=pooled_min_het_af,
                homo_alt_min_depth=pooled_homo_alt_min_depth,
                max_other=pooled_max_other,
                max_other_fraction=pooled_max_other_fraction,
            ),
            missing_het_probability=1.0,
            confidence_precedence=dict(
                heterozygosity="GP then assumed heterozygous",
            ),
        ),
        commands=run.history,
        checkpoints=checkpoints.events,
        checkpoint_software=checkpoints.producers,
        preparation_settings=json.loads(json.dumps(preparation_context)),
        input_identity_policy="SHA-256 (<=64 MiB) or 8x1 MiB sampled SHA-256 (>64 MiB) cached against resolved path/device/inode/size/mtime/ctime; completed outputs rehashed on reuse",
    )


def _alleles_from_derived(measured, derivation, *, cell_ids, genetic_map, genome=None):
    from scipy.sparse import csc_matrix

    from ..io.loading import read_map
    from .preprocessing_io import variant_key

    h1, h2 = derivation.haplotype_counts(measured)
    target_cells = tuple(cell_ids)
    if tuple(measured.cell_ids) != target_cells:
        m_index = {c: i for i, c in enumerate(measured.cell_ids)}
        src_cols = []
        dst_cols = []
        for dst, cid in enumerate(target_cells):
            src = m_index.get(cid)
            if src is not None:
                src_cols.append(src)
                dst_cols.append(dst)
        proj = csc_matrix(
            (np.ones(len(src_cols), dtype=np.int64), (src_cols, dst_cols)),
            shape=(len(measured.cell_ids), len(target_cells)),
            dtype=np.int64,
        )
        h1 = (h1 @ proj).tocsc()
        h2 = (h2 @ proj).tocsc()

    row_nnz = np.asarray((h1 + h2).getnnz(axis=1)).ravel() > 0
    if np.all(row_nnz):
        source_rows = derivation.source_rows
        het = derivation.het
    else:
        source_rows = derivation.source_rows[row_nnz]
        het = derivation.het[row_nnz]
        h1 = h1[row_nnz].tocsc()
        h2 = h2[row_nnz].tocsc()

    chroms = []
    positions = []
    for i in source_rows:
        chrom, pos, *_ = variant_key(measured.records[int(i)])
        chroms.append(chrom)
        positions.append(pos)
    pos_arr = np.asarray(positions, dtype=np.int64)
    if len(pos_arr):
        if not genetic_map:
            raise ValueError(
                "supply a genetic map or consistent per-SNP genetic_cm values"
            )
        maps = read_map(genetic_map, genome=genome)
        chrom_arr = np.asarray(chroms, dtype=object)
        cm_arr = np.empty(len(pos_arr), dtype=float)
        for chrom in dict.fromkeys(chroms):
            if chrom not in maps:
                raise ValueError(f"missing map for {chrom}")
            mask = chrom_arr == chrom
            cm_arr[mask] = np.interp(pos_arr[mask], *maps[chrom])
    else:
        cm_arr = np.empty(0, dtype=float)
    return AlleleObservations(
        cell_ids=target_cells,
        chromosomes=tuple(chroms),
        positions=pos_arr,
        genetic_cm=cm_arr,
        h1=h1,
        h2=h2,
        het=het,
    )


def _orient_and_assemble_bam_bundle(
    *,
    out: Path,
    cellsnp: Path,
    phased: Path,
    labels: pd.DataFrame,
    chroms: list[str],
    bam: Path | None,
    backfill_patterns: bool,
    allele_settings: AllelePreparationOptions,
    tools: dict[str, str],
    threads: int,
    checkpoints: Checkpoints,
    matrix: ExpressionInput,
    genes,
    reference_profile,
    prepared_counts,
    genetic_map: Path | None,
    fitted_reference,
    genome: str,
    inference_out,
    defer_publication: bool,
    status: dict,
    measured=None,
    phased_sites_cache: dict | None = None,
    defer_molecule_counting: bool = False,
):
    from collections import Counter

    from .measured_alleles import MeasuredAlleles

    LOG.info("[preprocess 4/5] Orienting per-cell counts into phased haplotypes")
    if measured is None:
        measured = MeasuredAlleles.from_cellsnp(cellsnp, cell_ids=labels.cell)
    if backfill_patterns and measured.read_patterns is None:
        from .read_patterns import FILENAME as pattern_filename
        from .read_patterns import write_patterns

        def collect_physical(work):
            write_patterns(
                work / pattern_filename,
                bam,
                measured.records,
                set(measured.cell_ids),
                chroms,
                allele_settings,
                tools["samtools"],
                threads=threads,
            )

        stage, _ = checkpoints.run(
            "physical-patterns", {"algorithm": 1}, collect_physical
        )
        measured = replace(
            measured, read_patterns=(stage / pattern_filename).read_bytes()
        )
    derivation, snp_audit = measured._derive_with_audit(
        phased, chromosomes=chroms, _phased_sites=phased_sites_cache
    )
    measured.cell_qc(derivation).to_csv(
        out / "allele_cell_qc.tsv", sep="\t", index=False
    )
    status["allele_qc"] = dict(
        measured_variants=len(measured.records),
        derived_variants=len(derivation.source_rows),
        cells=len(measured.cell_ids),
        heterozygosity_confidence_sources=dict(Counter(derivation.het_source)),
    )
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
            _audit=snp_audit,
        )
    )
    LOG.info("[preprocess 5/5] Building the reusable cell-count bundle")
    counts_bundle = (
        prepared_counts.bundle
        if prepared_counts is not None
        else load_cells(
            matrix,
            out / "cells.tsv",
            genes,
            reference=reference_profile,
            alleles=None,
            genetic_map=None,
        )
    )
    data = _alleles_from_derived(
        measured,
        derivation,
        cell_ids=counts_bundle.cell_ids,
        genetic_map=genetic_map,
        genome=genome,
    ).combine(counts_bundle)
    if measured.read_patterns is not None:
        if defer_molecule_counting:
            status["allele_preparation"]["counting_mode"] = "molecule_aware"
        else:
            from .molecule_counting import apply_molecule_counting

            data, molecule_audit = apply_molecule_counting(data, measured, derivation)
            status["allele_preparation"]["counting_mode"] = "molecule_aware"
            status["molecule_counting"] = molecule_audit
    else:
        status["allele_preparation"]["counting_mode"] = "imported_site_counts"
    status.update(
        status="native_complete",
        cells=len(data.cell_ids),
        lineage_barcodes=len(set(data.barcode_labels)),
        phased_vcf=provenance(phased, digest=True),
    )
    import shlex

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
    if not defer_publication:
        status["status"] = "complete"
        prepared = prepared_from_bundle(
            data, provenance=status, reference_fit=fitted_reference, genome=genome
        )
        prepared = replace(
            prepared, measured_alleles=measured, allele_derivation=derivation
        )
        prepared.write(out / "prepared.h5")
    return data, measured, derivation


def _stage_bam_workspace_inputs(
    out: Path,
    ctx: _BamContext,
    fitted_reference,
    *,
    resume: bool,
    status: dict,
) -> None:
    """Write fitted reference (when supplied) and cell barcode tables into the workspace."""
    from uuid import uuid4

    if fitted_reference:
        if resume and (out / "reference_fit").exists():
            (out / "reference_fit").rename(
                out / f"reference_fit-previous-{uuid4().hex}"
            )
        write_fit(out / "reference_fit", fitted_reference)
        status["reference_fit"] = str(out / "reference_fit")
    ctx.labels[["cell", "barcode"]].to_csv(out / "cells.tsv", sep="\t", index=False)
    (out / "cell_barcodes.txt").write_text("\n".join(ctx.labels.cell) + "\n")


def _run_bam_counting_stage(
    run,
    checkpoints,
    *,
    out: Path,
    bam,
    ctx: _BamContext,
    cellsnp_dir: Path | None,
    threads: int,
    allele_settings,
):
    """Validate pre-supplied cellSNP directory or run checkpointed per-cell allele counting."""
    from .measured_alleles import MeasuredAlleles

    LOG.info("[preprocess 2/5] Validating or counting per-cell alleles")
    if cellsnp_dir:
        return cellsnp_dir.resolve(), None

    counted_measured = None

    def count(work):
        nonlocal counted_measured
        from .allele_counting import count_alleles

        count_alleles(
            run,
            work,
            bam=bam,
            cell_file=out / "cell_barcodes.txt",
            snp_vcf=ctx.snp_vcf,
            chromosomes=ctx.chroms,
            threads=threads,
            options=allele_settings,
        )
        counted_measured = MeasuredAlleles.from_cellsnp(
            work / "cellsnp", cell_ids=ctx.labels.cell
        )

    stage, _ = checkpoints.run("counting", stage_key("counting"), count)
    return stage / "cellsnp", counted_measured


def _run_bam_phasing_stage(
    run,
    checkpoints,
    *,
    cellsnp: Path,
    phased_vcf: Path | None,
    ctx: _BamContext,
    allele_settings,
    threads: int,
    memory_gb: int,
    seed: int,
    status: dict,
):
    """Validate pre-phased VCF or run pooled genotyping and per-chromosome Beagle phasing."""
    LOG.info("[preprocess 3/5] Validating or phasing donor haplotypes")
    if phased_vcf:
        return phased_vcf.resolve(), ctx.phased_sites_cache
    return run_phasing_stage(
        run=run,
        checkpoints=checkpoints,
        cellsnp=cellsnp,
        chroms=ctx.chroms,
        maps=ctx.maps,
        panels=ctx.panels,
        beagle_jar=ctx.beagle_jar,
        allele_settings=allele_settings,
        threads=threads,
        memory_gb=memory_gb,
        seed=seed,
        status=status,
    )


@workspace_lock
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
    filter_obs=None,
    gene_prefix=None,
    na_barcodes=None,
    min_barcode_cells=1,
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
    genome=DEFAULT_GENOME,
    chromosomes=None,
    threads=8,
    memory_gb=12,
    seed=42,
    cellsnp_dir=None,
    phased_vcf=None,
    reference_method="pln",
    reference_min_cpm=2.0,
    reference_iterations=2000,
    reference_bin_genes=200,
    inference_out=None,
    prepared_counts=None,
    _defer_publication=False,
    _preparation_context=None,
    _defer_molecule_counting=False,
    resume=False,
    cell_tag=ALLELE_DEFAULTS.cell_tag,
    umi_tag=ALLELE_DEFAULTS.umi_tag,
    cellsnp_min_count=ALLELE_DEFAULTS.cellsnp_min_count,
    cellsnp_min_mapq=ALLELE_DEFAULTS.cellsnp_min_mapq,
    cellsnp_min_length=ALLELE_DEFAULTS.cellsnp_min_length,
    cellsnp_include_flags=ALLELE_DEFAULTS.cellsnp_include_flags,
    cellsnp_exclude_flags=ALLELE_DEFAULTS.cellsnp_exclude_flags,
    cellsnp_min_maf=ALLELE_DEFAULTS.cellsnp_min_maf,
    pooled_min_het_af=ALLELE_DEFAULTS.pooled_min_het_af,
    pooled_homo_alt_min_depth=ALLELE_DEFAULTS.pooled_homo_alt_min_depth,
    pooled_max_other=ALLELE_DEFAULTS.pooled_max_other,
    pooled_max_other_fraction=ALLELE_DEFAULTS.pooled_max_other_fraction,
    cellsnp_max_depth=ALLELE_DEFAULTS.cellsnp_max_depth,
    cellsnp_count_orphan=ALLELE_DEFAULTS.cellsnp_count_orphan,
    beagle_burnin=ALLELE_DEFAULTS.beagle_burnin,
    beagle_iterations=ALLELE_DEFAULTS.beagle_iterations,
    beagle_phase_states=ALLELE_DEFAULTS.beagle_phase_states,
    beagle_window_cm=ALLELE_DEFAULTS.beagle_window_cm,
    beagle_retry_window_cm=ALLELE_DEFAULTS.beagle_retry_window_cm,
    beagle_window_markers=ALLELE_DEFAULTS.beagle_window_markers,
    beagle_overlap_cm=ALLELE_DEFAULTS.beagle_overlap_cm,
    beagle_ne=ALLELE_DEFAULTS.beagle_ne,
    beagle_error=ALLELE_DEFAULTS.beagle_error,
    beagle_em=ALLELE_DEFAULTS.beagle_em,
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
    are alternatives. resume=True validates and reuses completed checkpoints in
    an existing workspace. Completed prepared artifacts are never overwritten.
    Input SHA-256 caching checks file identity, size, mtime and ctime; memory_gb
    may change on retry. Partial stage attempts and logs remain for inspection.
    """
    arguments = dict(locals())
    if resume and out is None:
        raise ValueError("resume requires a persistent output directory")
    if out is None:
        # Native tools require files. Reuse the persistent workflow in an owned
        # temporary workspace, with identical validation and error propagation.
        with TemporaryDirectory(prefix="barcodecnv-preprocess-") as temporary:
            arguments["out"] = Path(temporary) / "work"
            prepared = preprocess_bam(**arguments)
        prepared.output_directory = None
        prepared.provenance["workspace"]["retained"] = False
        return prepared

    allele_settings = AllelePreparationOptions(
        **{f.name: arguments[f.name] for f in fields(AllelePreparationOptions)}
    )
    matrix, bam, lineage_barcodes = _resolve_bam_inputs(
        input,
        outs=outs,
        adata=adata,
        bam=bam,
        layer=layer,
        use_raw=use_raw,
        gene_id_key=gene_id_key,
        library_size_key=library_size_key,
        filter_obs=filter_obs,
        gene_prefix=gene_prefix,
        na_barcodes=na_barcodes,
        min_barcode_cells=min_barcode_cells,
        lineage_barcodes=lineage_barcodes,
        genome=genome,
        reference=reference,
        reference_panel=reference_panel,
        threads=threads,
        memory_gb=memory_gb,
        seed=seed,
    )
    arguments["input"] = matrix.provenance()
    arguments["adata"] = None if adata is None else "<AnnData>"
    arguments["lineage_barcodes"] = provenance(lineage_barcodes)
    arguments["filter_obs"] = matrix.metadata.get("filter_obs")
    arguments["na_barcodes"] = matrix.metadata.get("na_barcodes")
    out = Path(out)
    cellsnp_dir = Path(cellsnp_dir) if cellsnp_dir is not None else None
    phased_vcf = Path(phased_vcf) if phased_vcf is not None else None
    LOG.info("[preprocess 1/5] Validating inputs and resolving tools/resources")
    ctx = _resolve_bam_resources_and_tools(
        config=config,
        genome=genome,
        genes=genes,
        snp_vcf=snp_vcf,
        genetic_map=genetic_map,
        phasing_panel=phasing_panel,
        beagle_jar=beagle_jar,
        chromosomes=chromosomes,
        cellsnp_dir=cellsnp_dir,
        phased_vcf=phased_vcf,
        bam=bam,
        lineage_barcodes=lineage_barcodes,
    )
    arguments.pop("prepared_counts", None)
    arguments.pop("_preparation_context", None)
    arguments.pop("_defer_publication", None)
    arguments.pop("_defer_molecule_counting", None)
    arguments.update(
        ctx.resolved,
        config=ctx.config_path,
        reference_panel=reference_panel,
        chromosomes=ctx.chroms,
    )
    if out.exists() and not resume:
        raise FileExistsError(f"output directory already exists: {out}")

    is_self_reference = (
        isinstance(reference, str) and reference.strip().lower() == "self"
    )
    reference_profile, fitted_reference = _resolve_bam_reference(
        matrix,
        lineage_barcodes,
        ctx.genes,
        prepared_counts=prepared_counts,
        reference=reference,
        reference_panel=reference_panel,
        is_self_reference=is_self_reference,
        config_path=ctx.config_path,
        genome=genome,
        reference_method=reference_method,
        reference_min_cpm=reference_min_cpm,
        reference_iterations=reference_iterations,
        reference_bin_genes=reference_bin_genes,
    )
    out = out.resolve()
    if resume and not out.exists():
        raise ValueError("resume requires an existing preprocessing workspace")
    out.mkdir(parents=True, exist_ok=resume)
    checkpoints = Checkpoints(out, resume=resume)
    software = software_identity()
    identity = _build_bam_checkpoint_identity(
        checkpoints=checkpoints,
        allele_settings=allele_settings,
        preparation_context=_preparation_context,
        defer_publication=_defer_publication,
        matrix=matrix,
        labels=ctx.labels,
        genes=ctx.genes,
        reference_profile=reference_profile,
        chroms=ctx.chroms,
        genome=genome,
        seed=seed,
        maps=ctx.maps,
        panels=ctx.panels,
        tools=ctx.tools,
        beagle_jar=ctx.beagle_jar,
        phased_vcf=phased_vcf,
        cellsnp_dir=cellsnp_dir,
        bam=bam,
        bam_index=ctx.bam_index,
        snp_vcf=ctx.snp_vcf,
        cell_tag=cell_tag,
        umi_tag=umi_tag,
        cellsnp_min_count=cellsnp_min_count,
        cellsnp_min_maf=cellsnp_min_maf,
        backfill_patterns=ctx.backfill_patterns,
    )
    checkpoints.begin(identity, software=software)
    if (out / "prepared.h5").exists():
        existing = load_prepared(out / "prepared.h5", require_versioned=True)
        return BamPreparation(
            existing.bundle,
            existing.reference_fit,
            existing.provenance,
            out,
            existing.measured_alleles,
            existing.allele_derivation,
        )

    from uuid import uuid4

    logs = out / "logs" / uuid4().hex
    logs.mkdir(parents=True)
    run = Commands(ctx.tools, logs)
    status = _build_bam_status_manifest(
        software=software,
        out=out,
        genome=genome,
        chroms=ctx.chroms,
        arguments=arguments,
        tools=ctx.tools,
        settings=ctx.settings,
        lineage_barcodes=lineage_barcodes,
        genes=ctx.genes,
        matrix=matrix,
        reference=reference,
        is_self_reference=is_self_reference,
        fitted_reference=fitted_reference,
        bam=bam,
        cellsnp_dir=cellsnp_dir,
        beagle_jar=ctx.beagle_jar,
        phased_vcf=phased_vcf,
        allele_settings=allele_settings,
        cell_tag=cell_tag,
        umi_tag=umi_tag,
        cellsnp_min_mapq=cellsnp_min_mapq,
        cellsnp_min_length=cellsnp_min_length,
        cellsnp_include_flags=cellsnp_include_flags,
        cellsnp_exclude_flags=cellsnp_exclude_flags,
        cellsnp_max_depth=cellsnp_max_depth,
        cellsnp_count_orphan=cellsnp_count_orphan,
        cellsnp_min_count=cellsnp_min_count,
        cellsnp_min_maf=cellsnp_min_maf,
        beagle_error=beagle_error,
        pooled_min_het_af=pooled_min_het_af,
        pooled_homo_alt_min_depth=pooled_homo_alt_min_depth,
        pooled_max_other=pooled_max_other,
        pooled_max_other_fraction=pooled_max_other_fraction,
        run=run,
        checkpoints=checkpoints,
        preparation_context=_preparation_context,
    )
    manifest = out / "preprocessing.json"
    write_json(manifest, status)
    try:
        _stage_bam_workspace_inputs(
            out, ctx, fitted_reference, resume=resume, status=status
        )
        cellsnp, counted_measured = _run_bam_counting_stage(
            run,
            checkpoints,
            out=out,
            bam=bam,
            ctx=ctx,
            cellsnp_dir=cellsnp_dir,
            threads=threads,
            allele_settings=allele_settings,
        )
        phased, phased_cache = _run_bam_phasing_stage(
            run,
            checkpoints,
            cellsnp=cellsnp,
            phased_vcf=phased_vcf,
            ctx=ctx,
            allele_settings=allele_settings,
            threads=threads,
            memory_gb=memory_gb,
            seed=seed,
            status=status,
        )
        data, measured, derivation = _orient_and_assemble_bam_bundle(
            out=out,
            cellsnp=cellsnp,
            phased=phased,
            labels=ctx.labels,
            chroms=ctx.chroms,
            bam=bam,
            backfill_patterns=ctx.backfill_patterns,
            allele_settings=allele_settings,
            tools=ctx.tools,
            threads=threads,
            checkpoints=checkpoints,
            matrix=matrix,
            genes=ctx.genes,
            reference_profile=reference_profile,
            prepared_counts=prepared_counts,
            genetic_map=ctx.maps,
            fitted_reference=fitted_reference,
            genome=genome,
            inference_out=inference_out,
            defer_publication=_defer_publication,
            status=status,
            measured=counted_measured,
            phased_sites_cache=phased_cache,
            defer_molecule_counting=_defer_molecule_counting,
        )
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
