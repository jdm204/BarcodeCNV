"""Unified preprocessing lifecycle coordinator for counts, allele-table, and BAM modes."""

import hashlib
import json
import logging
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ..core.options import merge_stage_options
from ..core.provenance import ParalogProvenance
from ..io.expression import ExpressionInput, resolve_expression
from ..io.fs import package_version
from ..io.loading import chromosome, chromosome_key, load_cells, table
from ..io.software_identity import software_identity
from .evidence import (
    AlleleObservations,
    CountsEvidence,
    DualEvidence,
    PreparedCountsEvidence,
    PreparedDualEvidence,
    load_prepared,
    prepared_from_bundle,
    with_reference,
)
from .paralogs import (
    ParalogOptions,
    ParalogResource,
    _recorded_counts_policy,
    _recorded_snp_policy,
    collapse_paralogs,
    counts_paralog_policy,
    load_bundled_paralogs,
    snp_paralog_policy,
)
from .phasing import run_phasing_stage
from .ploidy import estimate_ploidy
from .preprocessing_checkpoints import Checkpoints, stage_key, workspace_lock
from .preprocessing_io import export_alleles, phased_sites_with_source
from .preprocessing_settings import ALLELE_DEFAULTS, AllelePreparationOptions
from .reference import (
    FittedReference,
    ReferencePanel,
    resolve_reference,
    write_fit,
)
from .resource_set import Resources, ResourceStore, load_resources
from .resources import EXPRESSION_PANELS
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


@dataclass(frozen=True)
class PreprocessingOptions(AllelePreparationOptions):
    chromosomes: tuple[str, ...] | None = None
    threads: int = 8
    memory_gb: int = 12
    seed: int = 42
    reference_method: str = "pln"
    reference_min_cpm: float = 2.0
    reference_iterations: int = 2000
    reference_bin_genes: int = 200
    ploidy_bin_width: int = 100_000_000
    paralogs: ParalogOptions | None = None
    collapse_paralogs: bool | None = None
    paralog_max_gap_bp: int | None = None
    paralog_min_perc_id: float | None = None
    collapse_coregulated: bool | None = None
    mask_paralog_snps: bool | None = None
    paralog_snp_min_perc_id: float | None = None
    paralog_snp_pad_bp: int | None = None

    def paralog_options(self) -> ParalogOptions:
        if self.paralogs is None:
            defaults = ParalogOptions()
            return ParalogOptions(
                collapse_tandem=(
                    defaults.collapse_tandem
                    if self.collapse_paralogs is None
                    else self.collapse_paralogs
                ),
                tandem_max_gap_bp=(
                    defaults.tandem_max_gap_bp
                    if self.paralog_max_gap_bp is None
                    else self.paralog_max_gap_bp
                ),
                tandem_min_perc_id=(
                    defaults.tandem_min_perc_id
                    if self.paralog_min_perc_id is None
                    else self.paralog_min_perc_id
                ),
                collapse_coregulated=self.collapse_coregulated,
                mask_paralog_snps=(
                    defaults.mask_paralog_snps
                    if self.mask_paralog_snps is None
                    else self.mask_paralog_snps
                ),
                snp_min_perc_id=(
                    defaults.snp_min_perc_id
                    if self.paralog_snp_min_perc_id is None
                    else self.paralog_snp_min_perc_id
                ),
                snp_pad_bp=(
                    defaults.snp_pad_bp
                    if self.paralog_snp_pad_bp is None
                    else self.paralog_snp_pad_bp
                ),
            )
        merged = merge_stage_options(
            self,
            self.paralogs,
            ParalogOptions,
            "paralogs",
            (
                ("collapse_paralogs", "collapse_tandem"),
                ("paralog_max_gap_bp", "tandem_max_gap_bp"),
                ("paralog_min_perc_id", "tandem_min_perc_id"),
                ("mask_paralog_snps", "mask_paralog_snps"),
                ("paralog_snp_min_perc_id", "snp_min_perc_id"),
                ("paralog_snp_pad_bp", "snp_pad_bp"),
                ("collapse_coregulated", "collapse_coregulated"),
            ),
        )
        if (
            self.collapse_paralogs is not None
            and self.collapse_coregulated is None
            and self.paralogs.collapse_coregulated == self.paralogs.collapse_tandem
            and merged.collapse_coregulated != merged.collapse_tandem
        ):
            merged = replace(merged, collapse_coregulated=merged.collapse_tandem)
        return merged

    def __post_init__(self):
        import argparse

        from .resources import chromosomes as parse_chromosomes

        super().__post_init__()
        if self.chromosomes is not None:
            try:
                parsed = parse_chromosomes(
                    self.chromosomes
                    if isinstance(self.chromosomes, str)
                    else ",".join(self.chromosomes)
                )
            except argparse.ArgumentTypeError as exc:
                raise ValueError(str(exc)) from exc
            object.__setattr__(self, "chromosomes", tuple(parsed))
        if any(
            isinstance(v, bool) or not isinstance(v, int) or v < 1
            for v in (
                self.threads,
                self.memory_gb,
                self.reference_iterations,
                self.reference_bin_genes,
                self.ploidy_bin_width,
            )
        ):
            raise ValueError(
                "preprocessing sizes and iteration counts must be positive integers"
            )
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if self.reference_method not in (
            "pln",
            "global",
            "regional_consensus",
        ) or not 0 <= self.reference_min_cpm < float("inf"):
            raise ValueError("invalid reference fitting settings")
        self.paralog_options()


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


def _source_identity(value):
    """Content identities, not path-only cache keys."""
    if value is None:
        return None
    if isinstance(value, FittedReference):
        return {"profile": value.profile, "audit": value.audit}
    if isinstance(value, ReferencePanel):
        digest = hashlib.sha256()
        digest.update(value.expression.tobytes())
        digest.update(json.dumps([value.genes, value.profiles]).encode())
        return {"panel": value.id, "sha256": digest.hexdigest()}
    if isinstance(value, Resources):
        return _source_identity(value.genes)
    if isinstance(value, pd.DataFrame):
        return hashlib.sha256(value.to_csv(index=False).encode()).hexdigest()
    if isinstance(value, dict):
        return value
    path = Path(value).expanduser()
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    if path.is_dir():
        return {
            str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(path.rglob("*"))
            if p.is_file()
        }
    return str(value)


def _load_counts(expression, *, genes, genome="hg38"):
    if genes is None:
        raise ValueError("count-input mode requires genes")
    from ..io.loading import unambiguous_gene_name_aliases

    labels = expression.cell_table(require_barcodes=True)
    bundle = load_cells(expression, labels, genes)
    aliases = unambiguous_gene_name_aliases(genes, keep_gene_ids=bundle.gene_ids)
    prov = dict(
        source=CountsEvidence(expression, genome).fingerprint(),
        preparation_key=dict(genes=_source_identity(genes)),
        command="preprocess",
        software=software_identity(),
        status="complete",
        version=package_version(),
        inputs=dict(
            expression=expression.provenance(),
            genes=provenance(genes, digest=True),
            alleles=None,
        ),
    )
    if aliases:
        prov["gene_name_aliases"] = aliases
    return prepared_from_bundle(bundle, kind="counts", genome=genome, provenance=prov)


def _resolve_paralog_resource(
    genome: str, options: PreprocessingOptions, paralog_resource=None
) -> ParalogResource | None:
    if paralog_resource is not None:
        if not isinstance(paralog_resource, ParalogResource):
            raise TypeError("paralog_resource must be a ParalogResource or None")
        return paralog_resource
    par_opts = options.paralog_options()
    if (
        not par_opts.collapse_tandem
        and not par_opts.collapse_coregulated
        and not par_opts.mask_paralog_snps
    ):
        return None
    if genome != "hg38":
        LOG.warning(
            "No bundled paralog resource for genome %r; skipping paralog collapsing/masking",
            genome,
        )
        return None
    return load_bundled_paralogs("hg38")


def _attach_ploidy_estimate(prepared, bin_width: int) -> None:
    """Estimate and log HF soft-vote ploidy onto a prepared dual evidence object."""
    LOG.info(
        "Estimating ploidy from HF soft votes (%g Mb bins)",
        bin_width / 1e6,
    )
    prepared.ploidy = estimate_ploidy(prepared, bin_width=bin_width)
    hint = prepared.ploidy.suggested_ploidy
    LOG.info(
        "HF ploidy suggestion: %s; votes %s (not ploidy probabilities)",
        f"{hint}N" if hint else "unresolved",
        ", ".join(f"{k} {v:.1%}" for k, v in prepared.ploidy.votes.items()),
    )


def _apply_paralogs(prepared, options: PreprocessingOptions, paralog_resource=None):
    par_opts = options.paralog_options()
    is_dual = isinstance(prepared, PreparedDualEvidence)
    counts = prepared.counts_evidence
    prev_counts_par = counts.paralog_provenance
    prev_dual_par = (
        ParalogProvenance.from_dict(prepared.provenance.get("paralogs"))
        if is_dual
        else None
    )
    already_counts = bool(
        prev_counts_par is not None and prev_counts_par.counts_collapsed
    )
    already_snps = bool(prev_dual_par is not None and prev_dual_par.snps_masked_applied)
    if (
        not par_opts.collapse_tandem
        and not par_opts.collapse_coregulated
        and not par_opts.mask_paralog_snps
        and not already_counts
        and not already_snps
    ):
        return prepared
    if paralog_resource is None and prepared.genome != "hg38":
        if not already_counts and not already_snps:
            LOG.warning(
                "No bundled paralog resource for genome %r; skipping paralog collapsing/masking",
                prepared.genome,
            )
            return prepared
    updated = collapse_paralogs(prepared, resource=paralog_resource, options=par_opts)
    info = (
        ParalogProvenance.from_dict(updated.provenance.get("paralogs"))
        if isinstance(updated, PreparedDualEvidence)
        else updated.paralog_provenance
    )
    if isinstance(updated, PreparedDualEvidence):
        if info is not None and info.snps_masked > 0:
            LOG.info(
                "Masked %d SNPs overlapping high-identity (>=%g%%) paralogs / immune loci",
                info.snps_masked,
                par_opts.snp_min_perc_id,
            )
    elif info is not None and info.clusters_collapsed > 0:
        LOG.info(
            "Collapsed %d tandem paralog clusters (%d -> %d genes; max gap %g kb)",
            info.clusters_collapsed,
            info.genes_before,
            info.genes_after,
            par_opts.tandem_max_gap_bp / 1e3,
        )
    return updated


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
        )
        bam = Path(bam)
    lineage_df = matrix.cell_table(require_barcodes=True)
    LOG.info("Selected %s cells and %s genes", len(matrix.cells), len(matrix.genes))
    if genome != "hg38":
        raise ValueError("preprocessing currently supports hg38 only")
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
        config_path = discover_config(config)
        settings = json.loads(config_path.read_text()) if config_path else {}
    if settings.get("genome", genome) != genome:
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

    # Validate every requested chromosome before expensive pileup, even if no sites survive.
    maps = {c: resolve_resource(genetic_map, c, "map") for c in chroms}
    panels = (
        {}
        if phased_vcf
        else {c: resolve_resource(phasing_panel, c, "panel") for c in chroms}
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
        reference_profile = cohort_self_reference(initial)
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
    pooled_max_other: int,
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
            k: provenance(v)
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


def _alleles_from_derived(measured, derivation, *, cell_ids, genetic_map):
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
        maps = read_map(genetic_map)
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
        run=run,
        checkpoints=checkpoints,
        preparation_context=_preparation_context,
    )
    manifest = out / "preprocessing.json"
    write_json(manifest, status)
    try:
        if fitted_reference:
            if resume and (out / "reference_fit").exists():
                (out / "reference_fit").rename(
                    out / f"reference_fit-previous-{uuid4().hex}"
                )
            write_fit(out / "reference_fit", fitted_reference)
            status["reference_fit"] = str(out / "reference_fit")
        ctx.labels[["cell", "barcode"]].to_csv(out / "cells.tsv", sep="\t", index=False)
        (out / "cell_barcodes.txt").write_text("\n".join(ctx.labels.cell) + "\n")
        from .measured_alleles import MeasuredAlleles

        LOG.info("[preprocess 2/5] Validating or counting per-cell alleles")
        counted_measured = None
        if cellsnp_dir:
            cellsnp = cellsnp_dir.resolve()
        else:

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
            cellsnp = stage / "cellsnp"

        LOG.info("[preprocess 3/5] Validating or phasing donor haplotypes")
        if phased_vcf:
            phased = phased_vcf.resolve()
            phased_cache = ctx.phased_sites_cache
        else:
            phased, phased_cache = run_phasing_stage(
                run=run,
                checkpoints=checkpoints,
                cellsnp=cellsnp,
                chroms=ctx.chroms,
                maps=ctx.maps,
                panels=ctx.panels,
                beagle_jar=ctx.beagle_jar,
                allele_settings=allele_settings,
                pooled_min_het_af=pooled_min_het_af,
                pooled_homo_alt_min_depth=pooled_homo_alt_min_depth,
                pooled_max_other=pooled_max_other,
                beagle_window_cm=beagle_window_cm,
                beagle_retry_window_cm=beagle_retry_window_cm,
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
            genetic_map=ctx.genetic_map,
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


def _validate_preprocess_inputs(
    evidence,
    *,
    out,
    resources,
    genes,
    reference,
    reference_panel,
    alleles,
    genetic_map,
    reuse,
    options,
    paralog_resource,
    cellsnp_dir,
    phased_vcf,
    resume,
):
    if isinstance(evidence, ExpressionInput):
        evidence = CountsEvidence(evidence)
    if not isinstance(evidence, (CountsEvidence, DualEvidence)):
        raise TypeError(
            "preprocess requires CountsEvidence, DualEvidence, or ExpressionInput"
        )
    if alleles is not None and isinstance(evidence, DualEvidence):
        raise ValueError("use either DualEvidence(bam) or alleles=, not both")
    if resume and (out is None or evidence.kind != "dual"):
        raise ValueError(
            "resume requires BAM dual evidence and a persistent output directory"
        )
    if out is not None and Path(out).exists() and not resume:
        raise FileExistsError(f"output directory already exists: {out}")
    if reference is not None and reference_panel is not None:
        raise ValueError("use either reference or reference_panel, not both")
    if evidence.kind == "counts" and (
        cellsnp_dir is not None or phased_vcf is not None
    ):
        raise ValueError("allele preprocessing inputs require dual evidence")
    if genetic_map is not None and alleles is None and evidence.kind == "counts":
        raise ValueError("genetic_map requires alleles or DualEvidence")

    counts = evidence.counts if isinstance(evidence, DualEvidence) else evidence
    if isinstance(reuse, PreparedDualEvidence):
        reuse = reuse.counts
    if reuse is not None:
        if (
            not isinstance(reuse, PreparedCountsEvidence)
            or reuse.provenance.get("source") != counts.fingerprint()
        ):
            raise ValueError(
                "reused counts differ in expression, library totals, barcode mapping or genome"
            )
    if options is None:
        options = PreprocessingOptions()
    if not isinstance(options, PreprocessingOptions):
        raise TypeError("options must be PreprocessingOptions")

    eff_paralog_resource = _resolve_paralog_resource(
        counts.genome, options, paralog_resource
    )
    par_opts = options.paralog_options()
    req_counts_paralog_policy = counts_paralog_policy(par_opts, eff_paralog_resource)
    req_snp_paralog_policy = snp_paralog_policy(par_opts, eff_paralog_resource)
    if reuse is not None:
        prev_par = reuse.paralog_provenance
        if prev_par is not None and prev_par.counts_collapsed:
            if _recorded_counts_policy(prev_par) != req_counts_paralog_policy:
                raise ValueError(
                    "reused counts were prepared with a different paralog collapsing "
                    "policy; supply the original uncollapsed counts instead of reusing "
                    "collapsed counts"
                )

    from ..io.loading import canonical_genome_build, unwrap_gene_annotation

    if genes is not None:
        genes = unwrap_gene_annotation(genes, genome=evidence.genome)
    requested_genes = genes
    if isinstance(evidence, DualEvidence) and cellsnp_dir is None:
        evidence.alignment.validate()
    if resources is not None and not isinstance(resources, Resources):
        resources = load_resources(resources)
    if resources is not None and canonical_genome_build(
        resources.genome
    ) != canonical_genome_build(evidence.genome):
        raise ValueError("resource and evidence genome differ")
    if reuse is not None:
        previous = reuse.provenance.get("preparation_key")
        if previous is None:
            raise ValueError(
                "reused counts lack the preparation identities required for validation"
            )
        requested = {}
        known_genes = (
            genes
            if genes is not None
            else resources.genes
            if resources is not None
            else None
        )
        if known_genes is not None:
            requested["genes"] = _source_identity(known_genes)
        if any(previous.get(k) != v for k, v in requested.items()):
            raise ValueError("reused counts differ in annotation")

    return (
        evidence,
        counts,
        reuse,
        options,
        eff_paralog_resource,
        req_counts_paralog_policy,
        req_snp_paralog_policy,
        genes,
        requested_genes,
        resources,
    )


def _resolve_preprocess_resources(
    evidence,
    *,
    resources,
    store,
    genes,
    reference_panel,
    reuse,
    options: PreprocessingOptions,
    cellsnp_dir,
    phased_vcf,
):
    # Managed resource handles retain their store, enabling count-to-dual upgrades.
    # Manually supplied paths are explicit and never silently replaced.
    # Pre-provisioned dual caches are reused read-only without locking, hashing,
    # or triggering implicit downloads when all required assets already exist.
    if (
        resources is not None
        and resources.cache_root is not None
        and evidence.kind == "dual"
    ):
        dual_req = evidence.requirements()
        if genes is not None:
            dual_req = replace(
                dual_req,
                assets=tuple(k for k in dual_req.assets if k != "genes"),
            )
        if not resources.satisfies(
            dual_req,
            chromosomes=options.chromosomes,
            genes_supplied=genes is not None,
            cellsnp_dir=cellsnp_dir,
            phased_vcf=phased_vcf,
        ):
            acquired = (store or ResourceStore(resources.cache_root)).ensure(
                evidence,
                chromosomes=options.chromosomes,
                requirements=dual_req,
            )
            resources = replace(
                acquired,
                **{
                    name: getattr(resources, name)
                    for name in (
                        "genes",
                        "reference_panel",
                        "genetic_map",
                        "snp_vcf",
                        "phasing_panel",
                        "beagle_jar",
                    )
                    if getattr(resources, name) is not None
                },
                tools={**acquired.tools, **resources.tools},
            )
    if reuse is not None and genes is None and resources is None:
        bundle = reuse.bundle
        genes = pd.DataFrame(
            dict(
                gene=bundle.gene_ids,
                chromosome=[bundle.grid.chrom[i] for i in bundle.gene_markers],
                position=bundle.grid.start[bundle.gene_markers],
            )
        )

    if resources is None and (
        genes is None
        or evidence.kind == "dual"
        or (
            isinstance(reference_panel, (str, Path))
            and str(reference_panel) in EXPRESSION_PANELS
        )
    ):
        panel = (
            reference_panel
            if isinstance(reference_panel, (str, Path))
            and not Path(reference_panel).exists()
            else None
        )
        requirements = evidence.requirements()
        if genes is not None:
            requirements = replace(
                requirements,
                assets=tuple(k for k in requirements.assets if k != "genes"),
            )
        resources = (store or ResourceStore()).ensure(
            evidence,
            expression_panel=str(panel) if panel is not None else None,
            chromosomes=options.chromosomes,
            requirements=requirements,
            readonly_reuse=True,
            genes_supplied=genes is not None,
            cellsnp_dir=cellsnp_dir,
            phased_vcf=phased_vcf,
        )
    if genes is None:
        genes = resources.genes if resources is not None else None
    if genes is None:
        raise ValueError("gene annotations are required")
    config = resources.config_path if resources is not None else None
    return resources, genes, config


def _prepare_counts_evidence(
    counts: CountsEvidence,
    *,
    reuse,
    genes,
    requested_genes,
    resources,
    reference,
    reference_panel,
    config,
    options: PreprocessingOptions,
    eff_paralog_resource,
):
    ref_options = {
        k: v for k, v in asdict(options).items() if k.startswith("reference_")
    }
    key = {"genes": _source_identity(genes)}
    if reuse is not None:
        previous = reuse.provenance.get("preparation_key")
        if (
            requested_genes is None
            and previous is not None
            and (resources is None or resources.genes is None)
        ):
            key["genes"] = previous["genes"]
        if previous is None or key["genes"] != previous.get("genes"):
            raise ValueError("reused counts differ in annotation")
        prepared_counts = reuse
    else:
        prepared_counts = _load_counts(
            counts.expression,
            genes=genes,
            genome=counts.genome,
        )
        prepared_counts.provenance.update(
            source=counts.fingerprint(), preparation_key=key
        )
    if reference is not None or reference_panel is not None:
        profile, fitted = resolve_reference(
            counts.expression,
            genes,
            reference=reference,
            reference_panel=reference_panel,
            config=config,
            genome=counts.genome,
            **ref_options,
        )
        prepared_counts = with_reference(prepared_counts, fitted or profile)
    return _apply_paralogs(prepared_counts, options, eff_paralog_resource)


def _preprocess_allele_table(
    counts: CountsEvidence,
    prepared_counts: PreparedCountsEvidence,
    *,
    alleles,
    genes,
    genetic_map,
    resources,
    options: PreprocessingOptions,
    eff_paralog_resource,
    out,
) -> PreparedDualEvidence:
    labels = counts.expression.cell_table(require_barcodes=True)
    allele_df = table(alleles)
    if "cell" in allele_df.columns:
        allele_df = allele_df[allele_df["cell"].isin(labels["cell"])].copy()

    if genetic_map is not None:
        allele_map = genetic_map
    else:
        # Respect complete per-SNP genetic_cm/cM columns on participating
        # cells unless --genetic-map was explicitly supplied. When the
        # column has missing/blank entries for participating cells, fall
        # back to resources.genetic_map (with a warning) or fail clearly.
        cm_col = (
            "genetic_cm"
            if "genetic_cm" in allele_df.columns
            else ("cM" if "cM" in allele_df.columns else None)
        )
        cm_vals = (
            pd.to_numeric(allele_df[cm_col], errors="coerce")
            if cm_col is not None
            else None
        )
        has_complete_cm = bool(cm_vals is not None and np.isfinite(cm_vals).all())
        if has_complete_cm:
            allele_map = None
        elif resources is not None and resources.genetic_map is not None:
            if cm_col is not None and cm_vals is not None:
                n_missing = int((~np.isfinite(cm_vals)).sum())
                LOG.warning(
                    "Allele table column %r has %d missing/non-numeric value(s) "
                    "among participating cells; falling back to genetic map %s",
                    cm_col,
                    n_missing,
                    resources.genetic_map,
                )
            allele_map = resources.genetic_map
        elif cm_col is not None and cm_vals is not None:
            n_missing = int((~np.isfinite(cm_vals)).sum())
            raise ValueError(
                f"allele table column {cm_col!r} has {n_missing} missing/non-numeric "
                "value(s) among participating cells; pass --genetic-map to interpolate genetic distances"
            )
        else:
            allele_map = None

    allele_bundle = load_cells(
        counts.expression,
        labels,
        genes,
        alleles=allele_df,
        genetic_map=allele_map,
    )
    dual_prov = dict(
        command="preprocess",
        software=software_identity(),
        status="complete",
        version=package_version(),
        inputs=dict(
            expression=counts.expression.provenance(),
            genes=provenance(genes, digest=True),
            alleles=provenance(alleles, digest=True),
        ),
        counts=prepared_counts.provenance,
    )
    prepared = PreparedDualEvidence(
        prepared_counts,
        AlleleObservations.from_bundle(allele_bundle),
        dual_prov,
        None,
    )
    prepared = _apply_paralogs(prepared, options, eff_paralog_resource)
    if len(prepared.bundle.loci):
        _attach_ploidy_estimate(prepared, options.ploidy_bin_width)
    if out is not None:
        prepared.save(out)
    return prepared


def _load_resumed_prepared(
    out,
    *,
    req_counts_paralog_policy: dict,
    req_snp_paralog_policy: dict,
):
    existing = load_prepared(Path(out) / "prepared.h5", require_versioned=True)
    existing_counts_par = existing.counts_evidence.paralog_provenance
    existing_par = (
        ParalogProvenance.from_dict(existing.provenance.get("paralogs"))
        if isinstance(existing, PreparedDualEvidence)
        else existing_counts_par
    )
    ex_counts_pol = (
        _recorded_counts_policy(existing_counts_par)
        if existing_counts_par is not None and existing_counts_par.counts_collapsed
        else {"enabled": False}
    )
    ex_snp_pol = (
        _recorded_snp_policy(existing_par)
        if existing_par is not None and existing_par.snps_masked_applied
        else {"enabled": False}
    )
    if (
        ex_counts_pol != req_counts_paralog_policy
        or ex_snp_pol != req_snp_paralog_policy
    ):
        raise ValueError(
            "completed workspace prepared.h5 was built with a different paralog "
            "policy; start a fresh output directory with the original inputs"
        )
    return existing


def _finalize_native_dual_evidence(
    prepared_counts: PreparedCountsEvidence,
    native,
    *,
    out,
    resume: bool,
    options: PreprocessingOptions,
    eff_paralog_resource,
) -> PreparedDualEvidence:
    try:
        prepared = PreparedDualEvidence(
            prepared_counts,
            AlleleObservations.from_bundle(native.bundle),
            {**native.provenance, "counts": prepared_counts.provenance},
            native.output_directory,
            measured_alleles=native.measured_alleles,
            allele_derivation=native.allele_derivation,
        )
        prepared = _apply_paralogs(prepared, options, eff_paralog_resource)
        if (
            prepared.measured_alleles is not None
            and prepared.measured_alleles.read_patterns is not None
            and prepared.allele_derivation is not None
            and "molecule_counting" not in prepared.provenance
        ):
            from .molecule_counting import apply_molecule_counting

            recounted_bundle, molecule_audit = apply_molecule_counting(
                prepared.bundle,
                prepared.measured_alleles,
                prepared.allele_derivation,
            )
            prepared = prepared._update_provenance(
                dual_only={"molecule_counting": molecule_audit},
                alleles=AlleleObservations.from_bundle(recounted_bundle),
            )
        if native.output_directory is not None:
            prepared = replace(prepared, output_directory=native.output_directory)
        _attach_ploidy_estimate(prepared, options.ploidy_bin_width)
        if out is not None:
            if prepared.reference_fit is not None:
                ref_fit_dir = Path(out) / "reference_fit"
                if not ref_fit_dir.exists():
                    write_fit(ref_fit_dir, prepared.reference_fit)
                prepared.provenance["reference_fit"] = str(ref_fit_dir)
            if resume and (Path(out) / "ploidy").exists():
                from uuid import uuid4

                (Path(out) / "ploidy").rename(
                    Path(out) / f"ploidy-previous-{uuid4().hex}"
                )
            prepared.ploidy.save(Path(out) / "ploidy")
            # Reports are ready before the authoritative prepared artifact is published.
            prepared._write_provenance(Path(out) / "preprocessing.json")
            prepared.provenance["status"] = "complete"
            prepared.write(Path(out) / "prepared.h5")
        prepared.provenance["status"] = "complete"
    except Exception as exc:
        if out is not None:
            write_json(
                Path(out) / "preprocessing.json",
                {**native.provenance, "status": "failed", "error": str(exc)},
            )
        raise

    if out is not None:
        try:
            prepared._write_provenance(Path(out) / "preprocessing.json")
        except OSError as exc:
            LOG.warning(
                "Prepared artifact is complete; could not update the audit sidecar: %s",
                exc,
            )
    return prepared


@workspace_lock
def preprocess(
    evidence,
    *,
    out=None,
    resources=None,
    store=None,
    genes=None,
    reference=None,
    reference_panel=None,
    alleles=None,
    genetic_map=None,
    reuse=None,
    options=None,
    paralog_resource=None,
    cellsnp_dir=None,
    phased_vcf=None,
    resume=False,
):
    """Prepare counts or dual evidence, provisioning only missing requirements.

    ``evidence`` accepts ``CountsEvidence``, ``DualEvidence`` (BAM-backed), or
    an ``ExpressionInput`` directly. Supply ``alleles`` (a phased per-cell
    h1/h2 table or Numbat TSV) with counts evidence to build dual evidence
    without BAM processing. No expression reference is provisioned or fitted
    unless explicitly requested. Reuse accepts prepared counts (or the counts
    component of prepared dual evidence). Content identities must agree before
    allele tools are invoked. Native BAM work uses temporary files when out is
    omitted. With a persistent dual-evidence workspace, resume=True validates
    inputs/resources/settings and reuses checksum-verified counting and
    per-chromosome phasing checkpoints. Completed prepared artifacts are
    verified and returned.
    """
    (
        evidence,
        counts,
        reuse,
        options,
        eff_paralog_resource,
        req_counts_paralog_policy,
        req_snp_paralog_policy,
        genes,
        requested_genes,
        resources,
    ) = _validate_preprocess_inputs(
        evidence,
        out=out,
        resources=resources,
        genes=genes,
        reference=reference,
        reference_panel=reference_panel,
        alleles=alleles,
        genetic_map=genetic_map,
        reuse=reuse,
        options=options,
        paralog_resource=paralog_resource,
        cellsnp_dir=cellsnp_dir,
        phased_vcf=phased_vcf,
        resume=resume,
    )
    resources, genes, config = _resolve_preprocess_resources(
        evidence,
        resources=resources,
        store=store,
        genes=genes,
        reference_panel=reference_panel,
        reuse=reuse,
        options=options,
        cellsnp_dir=cellsnp_dir,
        phased_vcf=phased_vcf,
    )
    prepared_counts = _prepare_counts_evidence(
        counts,
        reuse=reuse,
        genes=genes,
        requested_genes=requested_genes,
        resources=resources,
        reference=reference,
        reference_panel=reference_panel,
        config=config,
        options=options,
        eff_paralog_resource=eff_paralog_resource,
    )
    if alleles is not None:
        return _preprocess_allele_table(
            counts,
            prepared_counts,
            alleles=alleles,
            genes=genes,
            genetic_map=genetic_map,
            resources=resources,
            options=options,
            eff_paralog_resource=eff_paralog_resource,
            out=out,
        )
    if evidence.kind == "counts":
        if out is not None:
            prepared_counts.save(out)
        return prepared_counts

    effective_chromosomes = (
        options.chromosomes
        if options.chromosomes is not None
        else (
            tuple(resources.chromosomes)
            if resources is not None and resources.chromosomes
            else None
        )
    )
    native = preprocess_bam(
        counts.expression,
        bam=evidence.alignment.path,
        out=out,
        genes=genes,
        reference=dict(
            zip(
                prepared_counts.bundle.gene_ids,
                prepared_counts.bundle.reference_fractions,
            )
        ),
        config=resources,
        genome=counts.genome,
        prepared_counts=prepared_counts,
        _defer_publication=True,
        _defer_molecule_counting=bool(
            options.paralog_options().mask_paralog_snps
            and eff_paralog_resource is not None
        ),
        _preparation_context={
            **{
                k: v
                for k, v in asdict(options).items()
                if k not in ("memory_gb", "threads")
            },
            "chromosomes": effective_chromosomes,
            "paralog_counts_policy": req_counts_paralog_policy,
            "paralog_snp_policy": req_snp_paralog_policy,
        },
        resume=resume,
        chromosomes=effective_chromosomes,
        threads=options.threads,
        memory_gb=options.memory_gb,
        seed=options.seed,
        **{
            k: getattr(options, k)
            for k in AllelePreparationOptions.__dataclass_fields__
        },
        cellsnp_dir=cellsnp_dir,
        phased_vcf=phased_vcf,
    )
    if resume and out is not None and (Path(out) / "prepared.h5").exists():
        return _load_resumed_prepared(
            out,
            req_counts_paralog_policy=req_counts_paralog_policy,
            req_snp_paralog_policy=req_snp_paralog_policy,
        )
    return _finalize_native_dual_evidence(
        prepared_counts,
        native,
        out=out,
        resume=resume,
        options=options,
        eff_paralog_resource=eff_paralog_resource,
    )
