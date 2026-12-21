"""BAM-backed dual preprocessing pipeline."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, fields
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..core.genome import get_genome
from ..io.loading import chromosome, chromosome_key
from ..io.software_identity import software_identity
from .allele_counting import (
    ALLELE_COUNTER,
    checkpointed_counts,
    panel_identity,
    resolve_counter,
)
from .evidence import (
    AlleleObservations,
)
from .phasing import run_phasing_stage
from .preprocessing_checkpoints import Checkpoints
from .preprocessing_io import export_alleles, phased_sites_with_source
from .preprocessing_settings import AllelePreparationOptions
from .reference import write_fit
from .tools import (
    Commands,
    provenance,
    resolve_resource,
    resolve_tools,
    write_json,
)

if TYPE_CHECKING:
    from ..io.bundle import CellBundle
    from .evidence import PreparedCountsEvidence
    from .measured_alleles import DerivedAlleles, MeasuredAlleles
    from .pipeline import _PreprocessPlan

LOG = logging.getLogger(__name__)


@dataclass
class BamPreparation:
    bundle: CellBundle
    provenance: dict
    output_directory: Path | None
    measured_alleles: MeasuredAlleles | None = None
    allele_derivation: DerivedAlleles | None = None


@dataclass(frozen=True)
class _BamContext:
    config_path: Path | None
    genes: Path | pd.DataFrame
    snp_vcf: Path
    genetic_map: Path | None
    phasing_panel: Path | None
    beagle_jar: Path | None
    chroms: list[str]
    maps: dict[str, Path]
    panels: dict[str, Path]
    bam_index: Path
    labels: pd.DataFrame
    tools: dict[str, str]
    phased_sites_cache: dict | None = None


def _resolve_bam_resources_and_tools(plan: _PreprocessPlan) -> _BamContext:
    config = plan.resources
    assert config is not None  # Dual plans always resolve resources before counting.
    config_path = config.config_path
    genome = plan.counts.genome
    chromosomes = plan.bam_chromosomes
    phased_vcf = plan.phased_vcf
    bam = plan.evidence.alignment.path
    config_base = config_path.parent if config_path is not None else Path.cwd()

    def asset(path):
        return (config_base / path).resolve() if path is not None else None

    genes = (
        plan.genes
        if isinstance(plan.genes, pd.DataFrame)
        else Path(plan.genes).resolve()
    )
    snp_vcf = asset(config.snp_vcf)
    genetic_map = asset(config.genetic_map)
    phasing_panel = asset(config.phasing_panel)
    beagle_jar = asset(config.beagle_jar)
    spec = get_genome(genome, dual_only=True)
    if chromosomes is None:
        chromosomes = config.chromosomes
    chroms = [chromosome(str(x).strip()) for x in chromosomes]
    supported = set(spec.dual_chromosomes)
    if not chroms or len(set(chroms)) != len(chroms) or not set(chroms) <= supported:
        allowed = ",".join(spec.bare_dual_chromosomes)
        raise ValueError(f"chromosomes must be unique and drawn from {allowed}")
    chroms.sort(key=chromosome_key)
    LOG.info("Processing allele counts on %s chromosomes", len(chroms))
    required = dict(genes=genes, genetic_map=genetic_map, snp_vcf=snp_vcf)
    if not phased_vcf:
        required.update(phasing_panel=phasing_panel, beagle_jar=beagle_jar)
    for key, path in required.items():
        if path is None or (not isinstance(path, pd.DataFrame) and not path.exists()):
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

    bam_index = find_bam_index(bam) if bam is not None and bam.is_file() else None
    if bam_index is None:
        raise ValueError(
            "provide an indexed BAM (Cell Ranger outs must contain possorted_genome_bam.bam)"
        )
    phased_cache = phased_sites_with_source(Path(phased_vcf)) if phased_vcf else None
    labels = plan.counts.expression.cell_table(require_barcodes=True)
    configured = config.tools
    if config_path is not None:
        configured = {k: str(config_base / v) for k, v in configured.items()}
    needed = [] if phased_vcf else ["bcftools", "java"]
    tools = resolve_tools(needed, configured)
    tools[ALLELE_COUNTER] = resolve_counter(configured, spec.name)
    return _BamContext(
        config_path=config_path,
        genes=genes,
        snp_vcf=snp_vcf,
        genetic_map=genetic_map,
        phasing_panel=phasing_panel,
        beagle_jar=beagle_jar,
        chroms=chroms,
        maps=maps,
        panels=panels,
        bam_index=bam_index,
        labels=labels,
        tools=tools,
        phased_sites_cache=phased_cache,
    )


def _allele_settings(options: AllelePreparationOptions) -> dict:
    """Limit the serialized allele settings to their own option schema."""
    return {f.name: getattr(options, f.name) for f in fields(AllelePreparationOptions)}


def _build_bam_checkpoint_identity(
    plan: _PreprocessPlan, ctx: _BamContext, checkpoints: Checkpoints, reference_profile
) -> dict:
    phased_vcf = plan.phased_vcf
    genes = ctx.genes
    identity = {
        "implementation": 2,
        "allele_settings": _allele_settings(plan.options),
        "preparation_context": plan.bam_checkpoint_settings(),
        "mode": "api",
        "expression": plan.counts.expression.provenance()["sha256"],
        "cell_map": provenance(ctx.labels),
        "genes": provenance(genes)
        if isinstance(genes, pd.DataFrame)
        else checkpoints.identity(genes),
        "reference": provenance(reference_profile, digest=True),
        "chromosomes": ctx.chroms,
        "genome": plan.counts.genome,
        "seed": plan.options.seed,
        "maps": {c: checkpoints.identity(p) for c, p in ctx.maps.items()},
        "panels": {c: checkpoints.identity(p) for c, p in ctx.panels.items()},
        "tools": {k: checkpoints.identity(p) for k, p in ctx.tools.items()},
        "beagle": checkpoints.identity(ctx.beagle_jar) if not phased_vcf else None,
        "imported_phasing": checkpoints.identity(phased_vcf) if phased_vcf else None,
        "counts": {
            "bam": checkpoints.identity(plan.evidence.alignment.path),
            "index": checkpoints.identity(ctx.bam_index),
            **panel_identity(checkpoints, ctx.snp_vcf),
        },
    }
    return identity


def _build_bam_status_manifest(
    plan: _PreprocessPlan,
    ctx: _BamContext,
    out: Path,
    reference,
    software: dict,
    run: Commands,
    checkpoints: Checkpoints,
) -> dict:
    matrix = plan.counts.expression
    bam = plan.evidence.alignment.path
    phased_vcf = plan.phased_vcf
    options = plan.options
    requested = _allele_settings(options)
    arguments = dict(
        genes=provenance(ctx.genes)
        if isinstance(ctx.genes, pd.DataFrame)
        else ctx.genes,
        snp_vcf=ctx.snp_vcf,
        genetic_map=ctx.genetic_map,
        phasing_panel=ctx.phasing_panel,
        beagle_jar=ctx.beagle_jar,
        **requested,
        config=ctx.config_path,
        genome=plan.counts.genome,
        chromosomes=ctx.chroms,
        threads=options.threads,
        memory_gb=options.memory_gb,
        seed=options.seed,
        out=out,
        resume=plan.resume,
        phased_vcf=phased_vcf,
        input=matrix.provenance(),
        bam=bam,
        reference=provenance(reference),
        lineage_barcodes=provenance(ctx.labels),
        filter_obs=matrix.metadata.get("filter_obs"),
        na_barcodes=matrix.metadata.get("na_barcodes"),
    )
    return dict(
        status="running",
        software=software,
        workspace=dict(path=str(out), retained=True),
        genome=plan.counts.genome,
        chromosomes=ctx.chroms,
        arguments={
            k: str(v) if isinstance(v, Path) else v for k, v in arguments.items()
        },
        tools={k: provenance(v, digest=True) for k, v in ctx.tools.items()},
        tool_versions={},
        inputs=dict(
            lineage_barcodes=provenance(ctx.labels, digest=True),
            genes=provenance(ctx.genes, digest=True),
            matrix=matrix.provenance(),
            reference=provenance(reference, digest=True),
            bam=provenance(bam),
            **(
                {"beagle_jar": provenance(ctx.beagle_jar, digest=True)}
                if not phased_vcf
                else {}
            ),
        ),
        allele_preparation=dict(
            requested=requested,
            counting_source=ALLELE_COUNTER,
            counting_settings=options.counting_settings(),
            phasing_source="imported" if phased_vcf else "beagle",
            phasing_settings=None
            if phased_vcf
            else {
                **{
                    n: value
                    for n, value in requested.items()
                    if n.startswith("beagle_")
                },
                "error_mode": "automatic"
                if options.beagle_error is None
                else "specified",
                "impute": False,
                "nthreads": 1,
            },
            pooled_filters=None
            if phased_vcf
            else dict(
                min_het_af=options.pooled_min_het_af,
                homo_alt_min_depth=options.pooled_homo_alt_min_depth,
                max_other=options.pooled_max_other,
                max_other_fraction=options.pooled_max_other_fraction,
            ),
            missing_het_probability=1.0,
            confidence_precedence=dict(
                heterozygosity="GP then assumed heterozygous",
            ),
        ),
        commands=run.history,
        checkpoints=checkpoints.events,
        checkpoint_software=checkpoints.producers,
        preparation_settings=json.loads(json.dumps(plan.bam_checkpoint_settings())),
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
    measured,
    phased: Path,
    chroms: list[str],
    prepared_counts: PreparedCountsEvidence,
    genetic_map,
    genome: str,
    status: dict,
    phased_sites_cache: dict | None = None,
    defer_molecule_counting: bool = False,
):
    from collections import Counter

    LOG.info("[preprocess 4/5] Orienting per-cell counts into phased haplotypes")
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
    status.update(export_alleles(measured, derivation, allele_file, snp_audit))
    LOG.info("[preprocess 5/5] Building the reusable cell-count bundle")
    counts_bundle = prepared_counts.bundle
    data = _alleles_from_derived(
        measured,
        derivation,
        cell_ids=counts_bundle.cell_ids,
        genetic_map=genetic_map,
        genome=genome,
    ).combine(counts_bundle)
    status["allele_preparation"]["counting_mode"] = "molecule_aware"
    if not defer_molecule_counting:
        from .molecule_counting import apply_molecule_counting

        data, molecule_audit = apply_molecule_counting(data, measured, derivation)
        status["molecule_counting"] = molecule_audit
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
        str(out / "results"),
    ]
    status["run_command"] = command
    (out / "infer.sh").write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\nexec "
        + shlex.join(command)
        + ' "$@"\n'
    )
    (out / "infer.sh").chmod(0o755)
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


def _run_bam_phasing_stage(
    run,
    checkpoints,
    *,
    records,
    phased_vcf: Path | None,
    ctx: _BamContext,
    options,
    status: dict,
):
    """Validate pre-phased VCF or run pooled genotyping and per-chromosome Beagle phasing."""
    LOG.info("[preprocess 3/5] Validating or phasing donor haplotypes")
    if phased_vcf:
        return phased_vcf.resolve(), ctx.phased_sites_cache
    return run_phasing_stage(
        run=run,
        checkpoints=checkpoints,
        records=records,
        chroms=ctx.chroms,
        maps=ctx.maps,
        panels=ctx.panels,
        beagle_jar=ctx.beagle_jar,
        allele_settings=options,
        threads=options.threads,
        memory_gb=options.memory_gb,
        seed=options.seed,
        status=status,
    )


def run_bam_preparation(
    plan: _PreprocessPlan, prepared_counts: PreparedCountsEvidence
) -> BamPreparation | None:
    """Run native stages, returning None for an already published workspace."""
    if plan.out is not None:
        return _run_bam_workspace(plan, prepared_counts, Path(plan.out).resolve())
    with TemporaryDirectory(prefix="barcodecnv-preprocess-") as temporary:
        prepared = _run_bam_workspace(plan, prepared_counts, Path(temporary) / "work")
    assert prepared is not None  # A fresh temporary workspace cannot resume.
    prepared.output_directory = None
    prepared.provenance["workspace"]["retained"] = False
    return prepared


def _run_bam_workspace(
    plan: _PreprocessPlan, prepared_counts: PreparedCountsEvidence, out: Path
) -> BamPreparation | None:
    LOG.info("[preprocess 1/5] Validating inputs and resolving tools/resources")
    ctx = _resolve_bam_resources_and_tools(plan)
    options = plan.options
    resume = plan.resume
    phased_vcf = Path(plan.phased_vcf) if plan.phased_vcf is not None else None
    fitted_reference = prepared_counts.reference_fit
    bundle = prepared_counts.bundle
    reference_profile = dict(zip(bundle.gene_ids, bundle.reference_fractions))
    if resume and not out.exists():
        raise ValueError("resume requires an existing preprocessing workspace")
    out.mkdir(parents=True, exist_ok=resume)
    checkpoints = Checkpoints(out, resume=resume)
    software = software_identity()
    identity = _build_bam_checkpoint_identity(plan, ctx, checkpoints, reference_profile)
    checkpoints.begin(identity, software=software)
    if (out / "prepared.h5").exists():
        # The coordinator validates the saved policies and loads this artifact once.
        return None

    from uuid import uuid4

    logs = out / "logs" / uuid4().hex
    logs.mkdir(parents=True)
    run = Commands(ctx.tools, logs)
    status = _build_bam_status_manifest(
        plan, ctx, out, reference_profile, software, run, checkpoints
    )
    manifest = out / "preprocessing.json"
    write_json(manifest, status)
    try:
        _stage_bam_workspace_inputs(
            out, ctx, fitted_reference, resume=resume, status=status
        )
        LOG.info("[preprocess 2/5] Counting per-cell alleles")
        counted_measured = checkpointed_counts(
            run,
            checkpoints,
            cell_ids=ctx.labels.cell,
            bam=plan.evidence.alignment.path,
            cell_file=out / "cell_barcodes.txt",
            snp_vcf=ctx.snp_vcf,
            chromosomes=ctx.chroms,
            threads=options.threads,
            options=options,
        )
        phased, phased_cache = _run_bam_phasing_stage(
            run,
            checkpoints,
            records=counted_measured.records,
            phased_vcf=phased_vcf,
            ctx=ctx,
            options=options,
            status=status,
        )
        data, measured, derivation = _orient_and_assemble_bam_bundle(
            out=out,
            phased=phased,
            chroms=ctx.chroms,
            prepared_counts=prepared_counts,
            genetic_map=ctx.maps,
            genome=plan.counts.genome,
            status=status,
            measured=counted_measured,
            phased_sites_cache=phased_cache,
            defer_molecule_counting=plan.defer_molecule_counting,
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
    return BamPreparation(data, status, out, measured, derivation)
