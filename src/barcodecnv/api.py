"""Evidence-first workflows shared by Python and CLI.

Adapt an AnnData/10x source into CountsEvidence; optionally add BamSource to
create DualEvidence. preprocess provisions required resources and returns typed
prepared evidence. infer composes shared-boundary CN calling and clone grouping.
run_pipeline adds preprocessing. All analysis outputs are optional; resource
caches persist and native BAM tools use temporary files when out is omitted.
"""

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .barcode_placement import BarcodePlacementResult, place_constraint_barcodes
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
    group_clones,
    grouping_options,
)
from .clone_states import CloneStateCallResult, call_clone_states
from .clone_summary import CloneSummaryResult
from .cn_plotting import CN_PALETTES
from .cohort_calibration import calibrate_cohort_depth
from .cohort_partition import CohortCloneResult
from .depth_controls import DepthOptions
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
from .model import (
    CNVModel,
    HaplotypeCNModel,
    HaplotypeCNModel1,
    HaplotypeCNModelLarge,
    Parameters,
)
from .ploidy import PloidyEstimate, estimate_ploidy
from .preprocessing import provenance, write_json
from .preprocessing_checkpoints import workspace_lock
from .preprocessing_settings import AllelePreparationOptions
from .reference import FittedReference, ReferencePanel, resolve_reference, write_fit
from .reference_refit import refit_cohort_reference
from .region_states import RegionStateEvidence, validate_region_filter
from .resource_set import Resources, ResourceStore, load_resources
from .resources import CHROMOSOMES, EXPRESSION_PANELS
from .results import SignalResult
from .shared_boundaries import SharedBoundaryOptions, fit_shared_boundaries
from .shared_boundary_result import SharedBoundaryResult
from .signal import barcode_signal_test
from .software_identity import software_identity
from .stage_io import load_result
from .stages import (
    CloneGroupingResult,
    CountsCloneGroupingResult,
    DualCloneGroupingResult,
)
from .subclonal_mixture import (
    SubclonalMixtureOptions,
    SubclonalMixtureResult,
    group_subclonal_mixture,
)
from .total_cn import TotalCNModel, TotalCNModel3States, TotalCNModel6States
from .workspaces import DepthParameters

LOG = logging.getLogger("barcodecnv")


__all__ = [
    "SharedBoundaryOptions",
    "SharedBoundaryResult",
    "fit_shared_boundaries",
    "iter_cohort_boundary_fits",
    "group_cohort_fits",
    "calibrate_cohort_depth",
    "cohort_boundary_locations",
    "group_cohort_locations",
    "infer_cohort",
    "CohortCloneResult",
    "review_cohort_region",
    "cohort_gene_calls",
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
    "CloneProfileOptions",
    "PloidyEstimate",
    "estimate_ploidy",
    "group_clones",
    "group_subclonal_mixture",
    "SubclonalMixtureOptions",
    "SubclonalMixtureResult",
    "place_constraint_barcodes",
    "BarcodePlacementResult",
    "RegionStateEvidence",
    "CloneGroupingResult",
    "CountsCloneGroupingResult",
    "DualCloneGroupingResult",
    "setup",
    "load_resources",
    "from_anndata",
    "from_10x",
    "fit_reference",
    "refit_cohort_reference",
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
    "CohortInferenceOptions",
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


@dataclass(frozen=True, kw_only=True)
class CohortInferenceOptions:
    """Native shared-reference discovery and grouping on every fitted segment.

    Fields correspond to infer_cohort keyword arguments. The options field
    controls boundary discovery. Dual data estimate donor phase internally.
    """

    parameters: DepthParameters | Parameters | None = None
    fit_depth: bool = False
    regions: tuple[tuple[str, int, int], ...] | None = None
    options: SharedBoundaryOptions | None = None
    depth_options: DepthOptions | None = None
    redraw_strength: float = 1.0
    ase_annotation: str | Path | pd.DataFrame | None = None
    ase_probability: float = 0.0
    ase_bins: int = 32
    phase_inner_iterations: int = 0
    accelerate_profiles: bool = False
    profile_reference_edges: bool = False
    grouping_options: CloneProfileOptions | None = None
    common_clone_start: bool = True


@dataclass(frozen=True)
class InferenceOptions:
    """Controls for shared-boundary CN calling and clone grouping."""

    seed: int = 7311
    boundary_penalty: float = 5.0
    learn_reset_probabilities: bool = True
    centromere_policy: str = "include"
    search_threads: int = 8
    phase_iterations: int = 60
    depth_outlier_probability: float = 0.05
    # The conditional cohort approximation fails shared-reference invariants;
    # keep it opt-in until a coupled likelihood replaces it (RETHINK_TODO §1).
    depth_reference_error_sd: float = 0.0
    depth_reference_outlier_probability: float = 0.0
    rescue_zero_reference: bool = False
    joint_depth_calibration: str = "offset_and_noise"
    likelihood_threads: int = 8
    calibration_checkpoint: str | None = None
    clone_method: str = "subclonal_mixture"
    boundary_options: SharedBoundaryOptions | None = None
    grouping_options: SubclonalMixtureOptions | CloneProfileOptions | None = None
    root_divergence: float | None = None
    region_filter: str = "supported"

    focal_candidates: int = 0

    def __post_init__(self):
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise ValueError("seed must be a nonnegative integer")
        self.resolved_boundary_options()
        self.resolved_grouping_options()
        FitOptions(
            max_iterations=self.phase_iterations,
            joint_depth_calibration=self.joint_depth_calibration,
            calibration_checkpoint=self.calibration_checkpoint,
        )
        self.resolved_depth_options()
        validate_region_filter(self.region_filter)

    def resolved_depth_options(self) -> DepthOptions:
        return DepthOptions(
            self.depth_outlier_probability,
            likelihood_threads=self.likelihood_threads,
            reference_error_sd=self.depth_reference_error_sd,
            reference_outlier_probability=self.depth_reference_outlier_probability,
            rescue_zero_reference=self.rescue_zero_reference,
        )

    def resolved_boundary_options(self) -> SharedBoundaryOptions:
        if self.boundary_options is not None:
            if not isinstance(self.boundary_options, SharedBoundaryOptions):
                raise TypeError("boundary_options must be SharedBoundaryOptions")
            return self.boundary_options
        return SharedBoundaryOptions(
            boundary_penalty=self.boundary_penalty,
            learn_reset_probabilities=self.learn_reset_probabilities,
            centromere_policy=self.centromere_policy,
            search_threads=self.search_threads,
            focal_candidates=self.focal_candidates,
        )

    def resolved_grouping_options(self):
        if self.grouping_options is not None:
            if (
                self.root_divergence is not None
                and self.root_divergence != self.grouping_options.root_divergence
            ):
                raise ValueError("root_divergence disagrees with grouping_options")
            return grouping_options(self.clone_method, self.grouping_options)
        if self.clone_method == "subclonal_mixture":
            kwargs = dict(seed=self.seed, threads=self.search_threads)
            if self.root_divergence is not None:
                kwargs["root_divergence"] = self.root_divergence
            return SubclonalMixtureOptions(**kwargs)
        if self.clone_method == "clone_profile":
            return CloneProfileOptions(
                seed=self.seed, root_divergence=self.root_divergence
            )
        return grouping_options(self.clone_method, None)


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
    raise TypeError("supply prepared evidence, a CellBundle or a prepared file")


def iter_cohort_boundary_fits(
    input,
    *,
    parameters,
    model=None,
    regions=None,
    options=None,
    depth_options=None,
    redraw_strength=1.0,
    ase_annotation=None,
    ase_probability=0.0,
    ase_bins=32,
    phase_inner_iterations=0,
    accelerate_profiles=False,
    profile_reference_edges=False,
):
    """Yield (workspace, fit) for each experimental shared-reference discovery domain.

    Supply whole-sample calibration in DepthParameters (counts) or Parameters
    (dual). Regions are zero-based, half-open. Each fit searches from scratch
    on the union of eligible observations, with native phase for dual evidence
    and an additional common-trajectory initialization for counts. Supplying
    a positive ASE mixture probability requires a gene annotation.
    phase_inner_iterations bounds extra dual-evidence updates between gene
    reference integrations. Zero uses one joint update per reference sweep.

    fit.cuts are offsets in workspace.marker_indices. The two ends are
    zero and the marker count. Each interior offset indexes the right marker
    of an observed breakpoint gap.
    Inspect fit.converged before using fit.posterior and fit.profile.resets
    for joint clone grouping. Empty assessments yield no fits.
    """
    from .cohort_reference import SharedReferenceCohortEvidence
    from .gene_annotation import gene_spans
    from .gene_ase import locus_hosts
    from .model import Parameters
    from .shared_boundaries import _blocks, _intervals
    from .workspaces import DepthParameters

    prepared = _prepared(input)
    model = _model_for(prepared, model)
    dual = prepared.kind == "dual"
    if options is None:
        options = SharedBoundaryOptions(focal_candidates=12)
    if depth_options is None:
        depth_options = DepthOptions.cohort_robust()
    if not isinstance(parameters, Parameters if dual else DepthParameters):
        raise TypeError("supply calibration parameters matching the evidence kind")
    if not isinstance(options, SharedBoundaryOptions) or not isinstance(
        depth_options, DepthOptions
    ):
        raise TypeError("supply SharedBoundaryOptions and DepthOptions")
    if not 0 <= ase_probability < 1:
        raise ValueError("ASE probability must lie in [0, 1)")
    if ase_probability and (not dual or ase_annotation is None):
        raise ValueError("gene-level ASE requires dual evidence and a gene annotation")
    annotation = gene_spans(ase_annotation) if ase_probability else None
    data = prepared.bundle.prepared()
    regions = None if regions is None else _intervals(regions)
    if regions is not None and {c for c, _, _ in regions} - set(data.grid.chrom):
        raise ValueError("requested chromosome is absent from prepared evidence")
    for ix in _blocks(
        data,
        regions,
        options,
        dual=dual,
        depth_options=depth_options,
        shared_reference=True,
    ):
        hosts = None
        if annotation is not None:
            hosts, _ = locus_hosts(data, ix, annotation)
        work = SharedReferenceCohortEvidence.from_data(
            data,
            model,
            parameters,
            depth_options,
            marker_indices=ix,
            allele_hosts=hosts,
            ase_probability=ase_probability,
            ase_bins=ase_bins,
        )
        fit = work.search_redraws(
            options,
            strength=redraw_strength,
            common_counts_start=not dual,
            phase_inner_iterations=phase_inner_iterations,
            accelerate_profiles=accelerate_profiles,
            profile_reference_edges=profile_reference_edges,
        )
        yield work, fit


def group_cohort_fits(input, fits, *, grouping_options=None, common_clone_start=True):
    """Group previously discovered, disjoint native domains of the same input.

    Supply (workspace, fit) pairs from iter_cohort_boundary_fits. Every supplied
    boundary search must have converged. Memberships follow the input barcode
    order, with zero for an unresolved barcode. A regional collection assesses
    only those domains. By default the search also starts from one shared clone
    and retains the higher profiled score. Check result.initializations and
    result.converged before interpreting memberships.
    """
    from .cohort_partition import group_discovered_domains

    prepared = _prepared(input)
    return group_discovered_domains(
        prepared, fits, grouping_options, common_start=common_clone_start
    )


def cohort_boundary_locations(
    workspace,
    posterior,
    resets,
    *,
    radius=None,
    location_prior="gap",
    max_layouts=4096,
    max_bytes=256 << 20,
):
    """Enumerate shared cut locations conditional on cut count and fitted nuisance factors.

    A radius in marker gaps limits the neighborhood around each discovered cut.
    The gap prior is uniform over ordered layouts; the base prior is uniform
    over allowed coordinate tuples. Call condition() for cut and gene probabilities.
    """
    from .boundary_locations import cohort_boundary_locations as locate

    return locate(
        workspace,
        posterior,
        resets,
        radius=radius,
        location_prior=location_prior,
        max_layouts=max_layouts,
        max_bytes=max_bytes,
    )


def group_cohort_locations(input, locations, *, grouping_options=None, initial=None):
    """Infer clone membership jointly over coherent cut placements in disjoint domains.

    Each proposed membership updates the location weights from the location prior.
    Reference, phase, ASE, redraw frequencies and reset probabilities stay fixed.
    The returned domains carry the location posterior conditional on the selected groups.
    """
    from .boundary_locations import group_cohort_locations as group

    return group(
        _prepared(input), locations, grouping_options=grouping_options, initial=initial
    )


def infer_cohort(
    input,
    *,
    parameters=None,
    fit_depth=False,
    model=None,
    regions=None,
    options=None,
    depth_options=None,
    redraw_strength=1.0,
    ase_annotation=None,
    ase_probability=0.0,
    ase_bins=32,
    phase_inner_iterations=0,
    accelerate_profiles=False,
    profile_reference_edges=False,
    grouping_options=None,
    common_clone_start=True,
    out=None,
):
    """Discover shared boundaries and jointly infer clones with supplied or fitted depth calibration.

    Counts use a shared gene reference, and dual evidence also fits donor
    phase. Grouping uses every discovered segment. Each returned domain
    contains its workspace, grouped posterior and fitted reset probabilities.
    Omitting parameters fits the global offset and dispersion. Supplying
    parameters fixes them unless fit_depth=True. Calibration alternates these
    parameters with native posterior updates at the initial cuts and groups,
    then repeats discovery and grouping with the fitted parameters.
    Supply out to save the complete fit and prepared evidence for load_result.
    """
    if out is not None and Path(out).exists():
        raise FileExistsError(out)
    from .shared_boundaries import _intervals

    prepared = _prepared(input)
    model = _model_for(prepared, model)
    regions = None if regions is None else _intervals(regions)
    if options is None:
        options = SharedBoundaryOptions(focal_candidates=12)
    if depth_options is None:
        depth_options = DepthOptions.cohort_robust()
    if grouping_options is None:
        grouping_options = CloneProfileOptions()
    annotation_hash = _source_identity(ase_annotation) if ase_probability else None
    if not isinstance(fit_depth, (bool, np.bool_)):
        raise ValueError("fit_depth must be a boolean")
    if parameters is None:
        parameters = (Parameters if prepared.kind == "dual" else DepthParameters)(0.1)
        fit_depth = True

    def discover(parameters):
        fits = iter_cohort_boundary_fits(
            prepared,
            parameters=parameters,
            model=model,
            regions=regions,
            options=options,
            depth_options=depth_options,
            redraw_strength=redraw_strength,
            ase_annotation=ase_annotation,
            ase_probability=ase_probability,
            ase_bins=ase_bins,
            phase_inner_iterations=phase_inner_iterations,
            accelerate_profiles=accelerate_profiles,
            profile_reference_edges=profile_reference_edges,
        )
        return group_cohort_fits(
            prepared,
            fits,
            grouping_options=grouping_options,
            common_clone_start=common_clone_start,
        )

    result = discover(parameters)
    calibration = None
    if fit_depth and result.domains:
        if not result.converged:
            raise RuntimeError("initial clone fit did not converge before calibration")
        trained = calibrate_cohort_depth(result.domains)
        if not trained.converged:
            raise RuntimeError("shared-reference depth calibration did not converge")
        calibration = {
            "method": "conditional_shared_reference"
            if len(trained.history) > 1
            else "no_depth_evidence",
            "history": trained.history,
        }
        if trained.parameters != parameters:
            parameters = trained.parameters
            result = discover(parameters)
    elif fit_depth:
        calibration = {"method": "no_depth_evidence", "history": ()}
    result = replace(
        result,
        settings=dict(
            model=dict(type=type(model).__name__, fields=asdict(model)),
            parameters=asdict(parameters),
            depth_calibration=calibration,
            regions=regions,
            options=asdict(options),
            depth_options=asdict(depth_options),
            grouping_options=asdict(grouping_options),
            redraw_strength=redraw_strength,
            phase_inner_iterations=phase_inner_iterations,
            accelerate_profiles=accelerate_profiles,
            profile_reference_edges=profile_reference_edges,
            common_clone_start=common_clone_start,
            ase_bins=ase_bins,
            ase_probability=ase_probability,
            ase_annotation_sha256=annotation_hash,
        ),
    )
    if out is not None:
        result.save(out)
    return result


def cohort_gene_calls(input, workspace, posterior, genes):
    """Report full gene spans and barcode states on one native fitted domain.

    Supply a gene GTF, annotation DataFrame or Resources. The result has
    overlaps for every annotated gene touching a segment core or breakpoint
    gap, segment_states for every fitted barcode, and whole_gene_calls() for
    genes wholly inside one core. All coordinates are zero-based, half-open.
    """
    from .gene_annotation import cohort_gene_calls as annotate

    return annotate(_prepared(input), workspace, posterior, genes)


def review_cohort_region(
    input,
    workspace,
    posterior,
    *,
    start=None,
    end=None,
    barcodes=None,
    window_length=11,
):
    """Review a native fit with smoothed measured expression, allele depths and conditional cut support.

    Pass the input and the workspace and fit.posterior from iter_cohort_boundary_fits.
    The optional zero-based half-open interval can include flanking observations.
    Barcode order affects display only. The result exposes genes, alleles, segments
    and evidence tables and a plot() method returning a Matplotlib figure.
    """
    from .cohort_review import cohort_region_review

    return cohort_region_review(
        _prepared(input).bundle,
        workspace,
        posterior,
        start=start,
        end=end,
        barcodes=barcodes,
        window_length=window_length,
    )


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


def infer(
    input,
    *,
    reference=None,
    model=None,
    options=InferenceOptions(),
    genes=None,
    out=None,
):
    """Fit shared boundaries, call barcode CN states and group clones.

    CohortInferenceOptions returns a CohortCloneResult with native domain
    posteriors. InferenceOptions returns CountsCloneGroupingResult or
    DualCloneGroupingResult with boundary and barcode CN calls in result.calls.
    """
    if not isinstance(options, (InferenceOptions, CohortInferenceOptions)):
        raise TypeError("options must be InferenceOptions or CohortInferenceOptions")
    prepared = _prepared(input)
    if reference is not None:
        prepared = with_reference(prepared, reference)
    if isinstance(options, CohortInferenceOptions):
        return infer_cohort(prepared, model=model, out=out, **vars(options))
    model = _model_for(prepared, model)
    if out is not None and Path(out).exists():
        raise FileExistsError(f"output directory already exists: {out}")
    started = perf_counter()
    try:
        LOG.info(
            "[infer 1/2] Calibrating and fitting shared boundaries (%s)",
            prepared.kind,
        )
        calls = fit_shared_boundaries(
            prepared,
            model=model,
            options=options.resolved_boundary_options(),
            depth_options=options.resolved_depth_options(),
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
        )
        categories = calls.region_status_table().status.value_counts()
        LOG.info(
            "Segment state evidence: %d supported differences, %d shared states, %d unresolved segments",
            categories.get("difference_supported", 0),
            categories.get("shared_state_supported", 0),
            categories.get("unresolved", 0),
        )
        LOG.info(
            "[infer 2/2] Grouping %s segments (%s)",
            "nuclear"
            if options.clone_method == "subclonal_mixture"
            else options.region_filter,
            options.clone_method,
        )
        result = group_clones(
            calls,
            method=options.clone_method,
            options=options.resolved_grouping_options(),
            region_filter=options.region_filter,
            genes=genes,
        )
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
    if not isinstance(inference, (InferenceOptions, CohortInferenceOptions)):
        raise TypeError("inference must be InferenceOptions or CohortInferenceOptions")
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
        infer_kwargs = {}
        if isinstance(inference, InferenceOptions):
            infer_kwargs["genes"] = (
                genes
                if genes is not None
                else resources.genes
                if isinstance(resources, Resources)
                else None
            )
        result = infer(
            prepared,
            model=model,
            options=inference,
            out=out / "inference" if out else None,
            **infer_kwargs,
        )
        metadata.update(status="complete", stage="complete")
        return result
    except Exception as error:
        metadata.update(status="failed", error=str(error))
        raise
    finally:
        if out is not None:
            write_json(out / "pipeline.json", metadata)
