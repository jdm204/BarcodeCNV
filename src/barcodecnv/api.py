"""Evidence-first workflows shared by Python and CLI.

Adapt an AnnData/10x source into CountsEvidence; optionally add BamSource to
create DualEvidence. preprocess provisions required resources and returns typed
prepared evidence. infer composes subclonal discovery, extension, regional
calling and grouping. run_pipeline adds preprocessing. All analysis outputs are optional; resource
caches persist and native BAM tools use temporary files when out is omitted.
"""

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import pandas as pd

from .bundle import CellBundle
from .cell_assignment import (
    CellAssignmentCalibration,
    CellAssignmentDesign,
    CellAssignmentModel,
    CellAssignmentObservations,
    CellAssignmentOptions,
    CellAssignmentResult,
    assign_cells,
    calibrate_cell_assignment,
    prepare_cell_assignment,
)
from .cell_evidence import (
    CellEvidenceOptions,
    PreparedCellEvidence,
    collect_cell_evidence,
)
from .clone_borrowing import CloneBorrowingResult
from .clone_grouping import (
    GROUPING_METHODS,
    CloneProfileOptions,
    GenomicProfileOptions,
    WGECOptions,
    group_clones,
    grouping_options,
)
from .clone_states import CloneStateCallResult, call_clone_states
from .clone_summary import CloneSummaryResult
from .cn_plotting import CN_PALETTES
from .count_boundaries import CountBoundaryOptions, fit_count_boundaries
from .count_boundary_result import CountBoundaryResult
from .depth_controls import DepthOptions
from .discovery import DiscoveryOptions, discover_subclonal
from .event_evidence import (
    CountsEventEvidenceResult,
    CountsEventSelectionResult,
    DualEventEvidenceResult,
    DualEventSelectionResult,
    EventAssessmentOptions,
    EventEvidenceResult,
    EventSelectionResult,
    assess_events,
)
from .event_selection import (
    SELECTION_METHODS,
    DualRouteSelectionOptions,
    EventFilterOptions,
    HFSelectionOptions,
    MetricMixtureOptions,
    select_events,
    selection_options,
)
from .evidence import (
    AlleleObservations,
    BamSource,
    CountsEvidence,
    DualEvidence,
    PreparedCountsEvidence,
    PreparedDualEvidence,
    PreparedEvidence,
    load_prepared,
    prepared_from_bundle,
    with_reference,
)
from .expression import ExpressionInput, resolve_expression
from .expression import from_10x as from_10x
from .expression import from_anndata as from_anndata
from .fitting import FitOptions
from .loading import load_cells
from .measured_alleles import DerivedAlleles, MeasuredAlleles
from .model import CNVModel, HaplotypeCNModel, HaplotypeCNModel1, HaplotypeCNModelLarge
from .ploidy import PloidyEstimate, estimate_ploidy
from .preprocessing import provenance, write_json
from .preprocessing_checkpoints import workspace_lock
from .preprocessing_settings import AllelePreparationOptions
from .reference import FittedReference, ReferencePanel, resolve_reference, write_fit
from .region_extension import ExtensionOptions, extend_regions
from .region_report import RegionReport, region_report
from .region_states import RegionStateEvidence, validate_region_filter
from .regional import call_regions
from .resource_set import Resources, ResourceStore, load_resources
from .resources import CHROMOSOMES, EXPRESSION_PANELS
from .results import SignalResult
from .shared_boundaries import SharedBoundaryOptions, fit_shared_boundaries
from .shared_boundary_result import SharedBoundaryResult
from .signal import barcode_signal_test
from .software_identity import software_identity
from .stage_io import load_result
from .stages import (
    CountsCloneGroupingResult,
    CountsRegionalCallResult,
    CountsSubclonalDiscoveryResult,
    DualCloneGroupingResult,
    DualRegionalCallResult,
    DualSubclonalDiscoveryResult,
    SubclonalRegion,
)
from .total_cn import TotalCNModel, TotalCNModel3States, TotalCNModel6States

LOG = logging.getLogger("barcodecnv")


__all__ = [
    "SharedBoundaryOptions",
    "SharedBoundaryResult",
    "fit_shared_boundaries",
    "CountBoundaryOptions",
    "CountBoundaryResult",
    "fit_count_boundaries",
    "CellAssignmentCalibration",
    "CellAssignmentDesign",
    "CellAssignmentModel",
    "CellAssignmentObservations",
    "CellAssignmentOptions",
    "CellAssignmentResult",
    "assign_cells",
    "calibrate_cell_assignment",
    "prepare_cell_assignment",
    "CellEvidenceOptions",
    "PreparedCellEvidence",
    "collect_cell_evidence",
    "MeasuredAlleles",
    "DerivedAlleles",
    "CloneBorrowingResult",
    "CloneSummaryResult",
    "CloneStateCallResult",
    "call_clone_states",
    "CN_PALETTES",
    "GROUPING_METHODS",
    "SELECTION_METHODS",
    "CloneProfileOptions",
    "GenomicProfileOptions",
    "WGECOptions",
    "MetricMixtureOptions",
    "HFSelectionOptions",
    "DualRouteSelectionOptions",
    "EventFilterOptions",
    "select_events",
    "PloidyEstimate",
    "estimate_ploidy",
    "assess_events",
    "EventAssessmentOptions",
    "EventEvidenceResult",
    "EventSelectionResult",
    "CountsEventEvidenceResult",
    "CountsEventSelectionResult",
    "DualEventSelectionResult",
    "DualEventEvidenceResult",
    "DiscoveryOptions",
    "ExtensionOptions",
    "discover_subclonal",
    "extend_regions",
    "call_regions",
    "group_clones",
    "RegionStateEvidence",
    "RegionReport",
    "region_report",
    "SubclonalRegion",
    "CountsSubclonalDiscoveryResult",
    "DualSubclonalDiscoveryResult",
    "CountsRegionalCallResult",
    "DualRegionalCallResult",
    "CountsCloneGroupingResult",
    "DualCloneGroupingResult",
    "setup",
    "load_resources",
    "from_anndata",
    "from_10x",
    "fit_reference",
    "with_reference",
    "prepare",
    "preprocess",
    "signal",
    "infer",
    "run_pipeline",
    "ExpressionInput",
    "Resources",
    "ReferencePanel",
    "FittedReference",
    "PreparedEvidence",
    "PreparedCountsEvidence",
    "PreparedDualEvidence",
    "CountsEvidence",
    "DualEvidence",
    "BamSource",
    "ResourceStore",
    "CNVModel",
    "HaplotypeCNModel",
    "TotalCNModel",
    "HaplotypeCNModel1",
    "HaplotypeCNModelLarge",
    "TotalCNModel3States",
    "TotalCNModel6States",
    "InferenceOptions",
    "PreprocessingOptions",
    "load_prepared",
    "load_result",
    "SignalResult",
    "CellBundle",
]


def __dir__():
    """Keep notebook completion focused on the supported workflow interface."""
    return sorted(__all__)


def setup(
    evidence, *, store=None, expression_panel="b-cells-v1", chromosomes=CHROMOSOMES
):
    """Provision only the resources required by this evidence; reuse verified cache."""
    if not isinstance(evidence, (CountsEvidence, DualEvidence)):
        raise TypeError("setup requires CountsEvidence or DualEvidence")
    return (store or ResourceStore()).ensure(
        evidence, expression_panel=expression_panel, chromosomes=chromosomes
    )


def fit_reference(
    input=None,
    *,
    matrix=None,
    lineage_barcodes=None,
    adata=None,
    layer=None,
    use_raw=False,
    gene_id_key=None,
    library_size_key=None,
    genes=None,
    reference_panel,
    out=None,
    genome="hg38",
    reference_method="global",
    reference_min_cpm=2.0,
    reference_iterations=2000,
    reference_bin_genes=200,
    config=None,
) -> FittedReference:
    """Fit raw or prepared expression; return a standalone FittedReference.

    genes accepts an annotation DataFrame or file. reference_panel accepts a
    ReferencePanel, directory or installed name. out optionally saves the fit.
    Prepared evidence uses its retained genes and coordinates without reloading
    measurements. Raw inputs require genes. Without out, no files are written.
    Lineage annotations are not required for raw expression inputs.
    """
    if out is not None and Path(out).exists():
        raise FileExistsError(f"output directory already exists: {out}")
    if isinstance(input, PreparedEvidence):
        if (
            any(
                x is not None
                for x in (
                    matrix,
                    lineage_barcodes,
                    adata,
                    layer,
                    gene_id_key,
                    library_size_key,
                )
            )
            or use_raw
        ):
            raise ValueError(
                "prepared evidence cannot be combined with expression adapters"
            )
        bundle = input.bundle
        genome = input.genome
        expression = ExpressionInput(
            bundle.expression,
            bundle.gene_ids,
            bundle.cell_ids,
            bundle.libraries,
            bundle.barcode_labels,
        )
        if genes is None:
            genes = pd.DataFrame(
                dict(
                    gene=bundle.gene_ids,
                    chromosome=[bundle.grid.chrom[i] for i in bundle.gene_markers],
                    position=bundle.grid.start[bundle.gene_markers],
                )
            )
    else:
        expression = resolve_expression(
            input,
            matrix=matrix,
            lineage_barcodes=lineage_barcodes,
            adata=adata,
            layer=layer,
            use_raw=use_raw,
            gene_id_key=gene_id_key,
            library_size_key=library_size_key,
        )
    if genes is None:
        raise ValueError("gene annotations are required for raw expression inputs")
    _, fitted = resolve_reference(
        expression,
        genes,
        reference_panel=reference_panel,
        config=config,
        genome=genome,
        reference_method=reference_method,
        reference_min_cpm=reference_min_cpm,
        reference_iterations=reference_iterations,
        reference_bin_genes=reference_bin_genes,
    )
    if out is not None:
        write_fit(out, fitted)
    return fitted


def _load_counts(
    input=None,
    *,
    matrix=None,
    lineage_barcodes=None,
    adata=None,
    layer=None,
    use_raw=False,
    gene_id_key=None,
    library_size_key=None,
    genes,
    reference=None,
    reference_panel=None,
    alleles=None,
    genetic_map=None,
    genome="hg38",
    reference_method="global",
    reference_min_cpm=2.0,
    reference_iterations=2000,
    reference_bin_genes=200,
    config=None,
):
    if genes is None:
        raise ValueError("count-input mode requires genes")
    expression = resolve_expression(
        input,
        matrix=matrix,
        lineage_barcodes=lineage_barcodes,
        adata=adata,
        layer=layer,
        use_raw=use_raw,
        gene_id_key=gene_id_key,
        library_size_key=library_size_key,
    )
    labels = expression.cell_table(require_barcodes=True)
    profile, fitted = resolve_reference(
        expression,
        genes,
        reference=reference,
        reference_panel=reference_panel,
        config=config,
        genome=genome,
        reference_method=reference_method,
        reference_min_cpm=reference_min_cpm,
        reference_iterations=reference_iterations,
        reference_bin_genes=reference_bin_genes,
    )
    bundle = load_cells(
        expression,
        labels,
        genes,
        alleles=alleles,
        genetic_map=genetic_map,
    )
    prepared = prepared_from_bundle(
        bundle,
        kind="dual" if alleles is not None else "counts",
        genome=genome,
        provenance=dict(
            source=CountsEvidence(expression, genome).fingerprint(),
            preparation_key=dict(genes=_source_identity(genes)),
            command="prepare",
            software=software_identity(),
            status="complete",
            version=version("barcodecnv"),
            inputs=dict(
                expression=expression.provenance(),
                genes=provenance(genes, digest=True),
                alleles=provenance(alleles, digest=True)
                if alleles is not None
                else None,
            ),
        ),
    )
    return (
        with_reference(prepared, fitted or profile) if profile is not None else prepared
    )


def prepare(
    input=None,
    *,
    matrix=None,
    lineage_barcodes=None,
    adata=None,
    layer=None,
    use_raw=False,
    gene_id_key=None,
    library_size_key=None,
    genes,
    out=None,
    reference=None,
    reference_panel=None,
    alleles=None,
    genetic_map=None,
    genome="hg38",
    reference_method="global",
    reference_min_cpm=2.0,
    reference_iterations=2000,
    reference_bin_genes=200,
    config=None,
) -> PreparedEvidence:
    """Prepare measurements; optionally attach an explicitly supplied reference.

    input is an ExpressionInput; adata or matrix are convenience adapters.
    reference accepts a FittedReference, gene-to-fraction mapping or profile file.
    genes and alleles accept DataFrames or files. No BAM processing occurs.
    This is the alternative to preprocess() when allele counts already exist.
    Pass the returned PreparedEvidence to infer(). out optionally exports to a new
    directory, just like result.save(out); omitted means no output files.
    """
    inputs = dict(locals())
    inputs.pop("out")
    if out is not None and Path(out).exists():
        raise FileExistsError(f"output directory already exists: {out}")
    prepared = _load_counts(**inputs)
    if out is not None:
        prepared.save(out)
    return prepared


@dataclass(frozen=True)
class PreprocessingOptions(AllelePreparationOptions):
    chromosomes: tuple[str, ...] = CHROMOSOMES
    threads: int = 8
    memory_gb: int = 12
    seed: int = 42
    reference_method: str = "global"
    reference_min_cpm: float = 2.0
    reference_iterations: int = 2000
    reference_bin_genes: int = 200
    ploidy_bin_width: int = 100_000_000

    def __post_init__(self):
        from .resources import chromosomes as parse_chromosomes

        super().__post_init__()
        object.__setattr__(
            self,
            "chromosomes",
            tuple(
                parse_chromosomes(
                    self.chromosomes
                    if isinstance(self.chromosomes, str)
                    else ",".join(self.chromosomes)
                )
            ),
        )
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
            "global",
            "regional_consensus",
        ) or not 0 <= self.reference_min_cpm < float("inf"):
            raise ValueError("invalid reference fitting settings")


@dataclass(frozen=True)
class InferenceOptions:
    """Controls for discovery → extension → regional calls → grouping."""

    seed: int = 41001
    bootstraps: int = 64
    extension_bootstraps: int = 128
    discovery_window: int = 5_000_000
    extension_bin: int = 1_000_000
    expression_threshold: float = 3.0
    allele_threshold: float = 10.0
    phase_iterations: int = 60
    depth_outlier_probability: float = 0.05
    joint_depth_calibration: str = "offset_and_noise"
    likelihood_threads: int = 8
    calibration_checkpoint: str | None = None
    selection_method: str = "all"
    selection_options: (
        MetricMixtureOptions
        | HFSelectionOptions
        | DualRouteSelectionOptions
        | EventFilterOptions
        | None
    ) = None
    assessment_options: EventAssessmentOptions | None = None
    clone_method: str = "clone_profile"
    grouping_options: CloneProfileOptions | WGECOptions | None = None
    region_filter: str = "supported"
    restrict_boundaries: bool = True

    def __post_init__(self):
        self.discovery_options()
        self.extension_options()
        FitOptions(
            max_iterations=self.phase_iterations,
            joint_depth_calibration=self.joint_depth_calibration,
            calibration_checkpoint=self.calibration_checkpoint,
        )
        DepthOptions(
            self.depth_outlier_probability, likelihood_threads=self.likelihood_threads
        )
        validate_region_filter(self.region_filter)
        selection_options(self.selection_method, self.selection_options)
        grouping_options(self.clone_method, self.grouping_options)
        if self.assessment_options is not None and not isinstance(
            self.assessment_options, EventAssessmentOptions
        ):
            raise TypeError("assessment_options must be EventAssessmentOptions")
        if not isinstance(self.restrict_boundaries, bool):
            raise ValueError("restrict_boundaries must be boolean")

    def discovery_options(self):
        return DiscoveryOptions(
            seed=self.seed,
            bootstraps=self.bootstraps,
            window_bp=self.discovery_window,
            expression_threshold=self.expression_threshold,
            allele_threshold=self.allele_threshold,
            phase_iterations=self.phase_iterations,
        )

    def extension_options(self):
        return ExtensionOptions(
            bootstraps=self.extension_bootstraps,
            bin_bp=self.extension_bin,
            expression_seed=self.seed + 20007,
            allele_seed=self.seed + 20008,
        )


def _model_for(evidence, model):
    model = model or (
        TotalCNModel3States() if evidence.kind == "counts" else HaplotypeCNModel1()
    )
    if not isinstance(model, CNVModel):
        raise TypeError("model must implement CNVModel")
    if model.evidence_kind != evidence.kind:
        raise ValueError(
            f"{type(model).__name__} requires {model.evidence_kind} evidence, received {evidence.kind}"
        )
    return model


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
    reuse=None,
    options=None,
    cellsnp_dir=None,
    phased_vcf=None,
    resume=False,
):
    """Prepare counts or dual evidence, provisioning only missing requirements.

    No expression reference is provisioned or fitted unless explicitly requested.
    Reuse accepts prepared counts (or the counts component of prepared dual
    evidence). Content identities must agree before allele tools are invoked.
    Native BAM work uses temporary files when out is omitted. With a persistent
    dual-evidence workspace, resume=True validates inputs/resources/settings and
    reuses checksum-verified counting and per-chromosome phasing checkpoints.
    Completed prepared artifacts are verified and returned. Memory allocation may
    change on retry; scientific settings must agree. Inference is not resumed.
    """
    if not isinstance(evidence, (CountsEvidence, DualEvidence)):
        raise TypeError("preprocess requires CountsEvidence or DualEvidence")
    if resume and (out is None or evidence.kind != "dual"):
        raise ValueError(
            "resume requires dual evidence and a persistent output directory"
        )
    if out is not None and Path(out).exists() and not resume:
        raise FileExistsError(f"output directory already exists: {out}")
    if reference is not None and reference_panel is not None:
        raise ValueError("use either reference or reference_panel, not both")
    if evidence.kind == "counts" and (
        cellsnp_dir is not None or phased_vcf is not None
    ):
        raise ValueError("allele preprocessing inputs require dual evidence")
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
    if evidence.kind == "counts" and options.physical_phasing:
        raise ValueError("physical phasing requires dual evidence")
    requested_genes = genes
    if isinstance(evidence, DualEvidence) and cellsnp_dir is None:
        evidence.alignment.validate()
    if resources is not None and not isinstance(resources, Resources):
        resources = load_resources(resources)
    if resources is not None and resources.genome != evidence.genome:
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
    # Managed resource handles retain their store, enabling count-to-dual upgrades.
    # Manually supplied paths are explicit and never silently replaced.
    if (
        resources is not None
        and resources.cache_root is not None
        and evidence.kind == "dual"
    ):
        acquired = (store or ResourceStore(resources.cache_root)).ensure(
            evidence, chromosomes=options.chromosomes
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
        )
    if genes is None:
        genes = resources.genes if resources is not None else None
    if genes is None:
        raise ValueError("gene annotations are required")
    config = resources.config_path if resources is not None else None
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
    if evidence.kind == "counts":
        if out is not None:
            prepared_counts.save(out)
        return prepared_counts
    from .preprocessing import preprocess_bam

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
        _preparation_context={
            k: v for k, v in asdict(options).items() if k != "memory_gb"
        },
        resume=resume,
        chromosomes=options.chromosomes,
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
        return load_prepared(Path(out) / "prepared.h5", require_versioned=True)
    try:
        prepared = PreparedDualEvidence(
            prepared_counts,
            AlleleObservations.from_bundle(native.bundle),
            {**native.provenance, "counts": prepared_counts.provenance},
            native.output_directory,
            measured_alleles=native.measured_alleles,
            allele_derivation=native.allele_derivation,
        )
        LOG.info(
            "Estimating ploidy from HF soft votes (%g Mb bins)",
            options.ploidy_bin_width / 1e6,
        )
        prepared.ploidy = estimate_ploidy(prepared, bin_width=options.ploidy_bin_width)
        hint = prepared.ploidy.suggested_ploidy
        LOG.info(
            "HF ploidy suggestion: %s; votes %s (not ploidy probabilities)",
            f"{hint}N" if hint else "unresolved",
            ", ".join(f"{k} {v:.1%}" for k, v in prepared.ploidy.votes.items()),
        )
        if out is not None:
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
            from .preprocessing import write_json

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


def _prepared(input):
    if isinstance(input, PreparedEvidence):
        return input
    if isinstance(input, CellBundle):
        return prepared_from_bundle(input)
    if isinstance(input, (str, Path)):
        return load_prepared(input)
    raise TypeError("infer/signal require prepared evidence or a prepared file")


def signal(input, *, out=None, permutations=199, bin_width=10_000_000, seed=42):
    """Association diagnostic from prepared evidence, independent of CN models."""
    if out is not None and Path(out).exists():
        raise FileExistsError(f"output directory already exists: {out}")
    prepared = _prepared(input)
    result = barcode_signal_test(
        prepared.bundle, permutations=permutations, bin_width_bp=bin_width, seed=seed
    )
    if out is not None:
        result.save(out)
        prepared.write(Path(out) / "prepared.h5")
        prepared._write_provenance(Path(out) / "preprocessing.json")
    return result


def infer(input, *, reference=None, model=None, options=InferenceOptions(), out=None):
    """Reference-free discovery, extent fitting, absolute regional calls and groups.

    Returns CountsCloneGroupingResult or DualCloneGroupingResult. Access earlier
    stages through result.calls and result.calls.discovery. No clonal pass is
    performed; unassessed regions remain NaN. Diagnostic scores are not calibrated
    confidence probabilities. Output is derived from the completed result object.
    """
    if not isinstance(options, InferenceOptions):
        raise TypeError("options must be InferenceOptions")
    prepared = _prepared(input)
    if reference is not None:
        prepared = with_reference(prepared, reference)
    model = _model_for(prepared, model)
    if out is not None and Path(out).exists():
        raise FileExistsError(f"output directory already exists: {out}")
    started = perf_counter()
    try:
        LOG.info("[infer 1/4] Reference-free subclonal discovery (%s)", prepared.kind)
        seeds = discover_subclonal(prepared, options=options.discovery_options())
        LOG.info("[infer 2/4] Extending %s seed regions", len(seeds.regions))
        discovery = extend_regions(seeds, options=options.extension_options())
        selection = None
        if options.selection_method != "all":
            LOG.info("Assessing and selecting events (%s)", options.selection_method)
            assessment = assess_events(
                discovery,
                options=options.assessment_options
                or EventAssessmentOptions(seed=options.seed),
            )
            selection = select_events(
                assessment,
                method=options.selection_method,
                options=options.selection_options,
            )
            discovery = selection.discovery
        LOG.info("[infer 3/4] Calibrating and calling discovered regions")
        calls = call_regions(
            discovery,
            model=model,
            depth_options=DepthOptions(
                options.depth_outlier_probability,
                likelihood_threads=options.likelihood_threads,
            ),
            fit_options=FitOptions(
                max_iterations=options.phase_iterations,
                joint_depth_calibration=options.joint_depth_calibration,
                calibration_checkpoint=options.calibration_checkpoint
                or (
                    str(Path(out).with_name(Path(out).name + ".calibration.json"))
                    if out is not None
                    and options.joint_depth_calibration == "offset_and_noise"
                    else None
                ),
            ),
            restrict_boundaries=options.restrict_boundaries,
        )
        categories = calls.region_status_table().status.value_counts()
        LOG.info(
            "Regional state evidence: %d supported differences, %d shared states, %d unresolved intervals",
            categories.get("difference_supported", 0),
            categories.get("shared_state_supported", 0),
            categories.get("unresolved", 0),
        )
        LOG.info(
            "[infer 4/4] Grouping %s (%s)",
            "whole-genome self-centred expression"
            if options.clone_method == "wgec_allow1bcclone"
            else f"{options.region_filter} regions",
            options.clone_method,
        )
        result = group_clones(
            calls,
            method=options.clone_method,
            options=options.grouping_options,
            region_filter=options.region_filter,
        )
        result = replace(result, selection=selection)
        result.metadata.update(
            command="infer",
            version=version("barcodecnv"),
            evidence_kind=prepared.kind,
            model=model.metadata(),
            options=asdict(options),
            seconds=perf_counter() - started,
        )
        if out is not None:
            result.save(out)
    except Exception as exc:
        if out is not None:
            folder = Path(out)
            folder.mkdir(parents=True, exist_ok=True)
            prepared.write(folder / "prepared.h5")
            write_json(
                folder / "run.json",
                {
                    "status": "failed",
                    "error": str(exc),
                    "model": model.metadata(),
                    "options": asdict(options),
                    "seconds": perf_counter() - started,
                },
            )
        raise
    LOG.info(
        "Inference complete: %s groups; %s unresolved barcodes",
        len(set(result.groups) - {0}),
        int(sum(result.groups == 0)),
    )
    return result


@workspace_lock
def run_pipeline(
    evidence,
    *,
    model=None,
    reuse=None,
    out=None,
    store=None,
    resources=None,
    genes=None,
    reference=None,
    reference_panel=None,
    preprocessing=None,
    inference=InferenceOptions(),
    cellsnp_dir=None,
    phased_vcf=None,
    resume=False,
):
    """Provision required resources, preprocess evidence, then infer in Python."""
    if not isinstance(evidence, (CountsEvidence, DualEvidence)):
        raise TypeError("run_pipeline requires CountsEvidence or DualEvidence")
    if not isinstance(inference, InferenceOptions):
        raise TypeError("inference must be InferenceOptions")
    model = _model_for(evidence, model)
    if resume and out is None:
        raise ValueError("resume requires a persistent output directory")
    if resume and (Path(out) / "inference").exists():
        raise FileExistsError(
            "inference output already exists; resume preprocessing separately and use a fresh inference output"
        )
    if out is not None and Path(out).exists() and not resume:
        raise FileExistsError(f"output directory already exists: {out}")
    if reuse is not None and not isinstance(reuse, PreparedEvidence):
        raise TypeError("reuse requires prepared evidence")

    if (
        reference is None
        and reference_panel is None
        and (reuse is None or reuse.bundle.reference_fractions.sum() <= 0)
    ):
        if resources is not None and not isinstance(resources, Resources):
            resources = load_resources(resources)
        if resources is not None and resources.reference_panel is not None:
            reference_panel = resources.reference_panel
        else:
            from .evidence import ResourceRequirements

            panel_resources = (store or ResourceStore()).ensure(
                evidence,
                expression_panel="b-cells-v1",
                requirements=ResourceRequirements("counts", ()),
            )
            reference_panel = panel_resources.reference_panel

    out = Path(out) if out is not None else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=resume)
    metadata = dict(
        command="run_pipeline",
        evidence_kind=evidence.kind,
        model=model.metadata(),
        status="running",
        stage="preprocessing",
    )
    try:
        LOG.info("[run 1/2] Preparing %s evidence", evidence.kind)
        prepared = preprocess(
            evidence,
            out=out / "preprocessing" if out else None,
            resources=resources,
            store=store,
            genes=genes,
            reference=reference,
            reference_panel=reference_panel,
            reuse=reuse,
            options=preprocessing,
            cellsnp_dir=cellsnp_dir,
            phased_vcf=phased_vcf,
            resume=resume,
        )
        metadata["stage"] = "inference"
        LOG.info("[run 2/2] Inferring copy number and groups")
        result = infer(
            prepared,
            model=model,
            options=inference,
            out=out / "inference" if out else None,
        )
        metadata.update(status="complete", stage="complete")
        return result
    except Exception as error:
        metadata.update(status="failed", error=str(error))
        raise
    finally:
        if out is not None:
            write_json(out / "pipeline.json", metadata)
