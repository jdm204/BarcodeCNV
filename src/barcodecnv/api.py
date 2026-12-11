"""Evidence-first workflows shared by Python and CLI.

Adapt an AnnData/10x source into CountsEvidence; optionally add BamSource to
create DualEvidence. preprocess provisions required resources and returns typed
prepared evidence. infer composes shared-boundary CN calling and clone grouping.
run_pipeline adds preprocessing. All analysis outputs are optional; resource
caches persist and native BAM tools use temporary files when out is omitted.
"""

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import pandas as pd

from .calling.clonal_hmm import (
    ClonalHMMOptions,
    ClonalProfileResult,
    infer_clonal_profile,
)
from .calling.depth_controls import DepthOptions
from .calling.fitting import FitOptions
from .calling.model import (
    CNVModel,
    HaplotypeCNModel1,
    HaplotypeCNModelLarge,
)
from .calling.shared_boundaries import SharedBoundaryOptions, fit_shared_boundaries
from .calling.shared_boundary_result import SharedBoundaryResult
from .calling.signal import barcode_signal_test
from .calling.total_cn import TotalCNModel3States, TotalCNModel6States
from .cells.cell_assignment import (
    CellAssignmentCalibration,
    CellAssignmentOptions,
    CellAssignmentResult,
    assign_cells,
    calibrate_cell_assignment,
    prepare_cell_assignment,
)
from .cells.cell_evidence import (
    CellEvidenceOptions,
    collect_cell_evidence,
)
from .core.genome import DEFAULT_GENOME
from .core.options import merge_stage_options
from .grouping.clone_states import CloneStateCallResult, call_clone_states
from .grouping.compose import (
    ComposedCloneStatesResult,
    compose_clone_states,
)
from .grouping.grouping_result import CloneGroupingResult
from .grouping.segment_evidence import resolve_inference_reference
from .grouping.subclonal_mixture import (
    GroupingPriorOptions,
    SegmentNuisanceOptions,
    SubclonalMixtureOptions,
    group_clones,
)
from .grouping.tree_contraction import collapse_unsupported_edges
from .io.bundle import CellBundle
from .io.expression import ExpressionInput, resolve_expression
from .io.expression import from_10x as from_10x
from .io.expression import from_anndata as from_anndata
from .io.fs import package_version
from .prep.evidence import (
    AlleleObservations as AlleleObservations,
)
from .prep.evidence import (
    BamSource,
    CountsEvidence,
    DualEvidence,
    PreparedEvidence,
    load_prepared,
    prepared_from_bundle,
    with_reference,
)
from .prep.evidence import (
    PreparedCountsEvidence as PreparedCountsEvidence,
)
from .prep.evidence import (
    PreparedDualEvidence as PreparedDualEvidence,
)
from .prep.panel_builder import (
    merge_panels as merge_panels,
)
from .prep.panel_builder import (
    panel_from_anndata as panel_from_anndata,
)
from .prep.panel_builder import (
    panel_from_table as panel_from_table,
)
from .prep.panel_builder import (
    reference_from_anndata as reference_from_anndata,
)
from .prep.paralogs import (
    ParalogOptions,
    ParalogResource,
    collapse_paralogs,
    load_bundled_paralogs,
    load_paralog_resource,
)
from .prep.pipeline import (
    PreprocessingOptions as PreprocessingOptions,
)
from .prep.pipeline import (
    preprocess as preprocess,
)
from .prep.ploidy import estimate_ploidy
from .prep.preprocessing_checkpoints import workspace_lock
from .prep.reference import (
    FittedReference,
    ReferencePanel,
    resolve_reference,
    write_fit,
)
from .prep.reference import (
    read_panel as read_panel,
)
from .prep.reference import (
    write_panel as write_panel,
)
from .prep.resource_set import Resources, ResourceStore, load_resources
from .prep.resources import CHROMOSOMES
from .prep.sex_chromosomes import SexInference, infer_donor_sex
from .prep.tools import write_json
from .stage_io import load_result

LOG = logging.getLogger("barcodecnv")


__all__ = [
    # Inputs & resources
    "from_anndata",
    "from_10x",
    "CountsEvidence",
    "DualEvidence",
    "BamSource",
    "Resources",
    "ResourceStore",
    "setup",
    "load_resources",
    # Preparation & references
    "preprocess",
    "collapse_paralogs",
    "collapse_unsupported_edges",
    "load_bundled_paralogs",
    "load_paralog_resource",
    "ReferencePanel",
    "read_panel",
    "write_panel",
    "panel_from_anndata",
    "reference_from_anndata",
    "panel_from_table",
    "merge_panels",
    "fit_reference",
    "with_reference",
    "load_prepared",
    # Inference & clone grouping
    "infer",
    "run_pipeline",
    "call_boundaries",
    "fit_shared_boundaries",
    "group_clones",
    "signal",
    "estimate_ploidy",
    "infer_donor_sex",
    "SexInference",
    "infer_clonal_profile",
    "compose_clone_states",
    "call_clone_states",
    "load_result",
    # Cell assignment
    "collect_cell_evidence",
    "prepare_cell_assignment",
    "calibrate_cell_assignment",
    "assign_cells",
    # Options
    "PreprocessingOptions",
    "ParalogOptions",
    "ParalogResource",
    "InferenceOptions",
    "SharedBoundaryOptions",
    "SubclonalMixtureOptions",
    "SegmentNuisanceOptions",
    "GroupingPriorOptions",
    "ClonalHMMOptions",
    "CellEvidenceOptions",
    "CellAssignmentOptions",
    # Models
    "TotalCNModel3States",
    "TotalCNModel6States",
    "HaplotypeCNModel1",
    "HaplotypeCNModelLarge",
    # Results
    "SharedBoundaryResult",
    "CloneGroupingResult",
    "CloneStateCallResult",
    "ClonalProfileResult",
    "ComposedCloneStatesResult",
    "CellAssignmentResult",
    "CellAssignmentCalibration",
]


def __dir__():
    """Keep notebook completion focused on the supported workflow interface."""
    return sorted(__all__)


def setup(
    evidence,
    *,
    store=None,
    expression_panel=None,
    chromosomes=CHROMOSOMES,
    panel_source=None,
):
    """Provision only the resources required by this evidence; reuse verified cache."""
    if not isinstance(evidence, (CountsEvidence, DualEvidence)):
        raise TypeError("setup requires CountsEvidence or DualEvidence")
    return (store or ResourceStore()).ensure(
        evidence,
        expression_panel=expression_panel,
        chromosomes=chromosomes,
        panel_source=panel_source,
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
    filter_obs=None,
    gene_prefix=None,
    na_barcodes=None,
    min_barcode_cells=1,
    genes=None,
    reference_panel,
    out=None,
    genome=DEFAULT_GENOME,
    reference_method="pln",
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
                    filter_obs,
                    gene_prefix,
                    na_barcodes,
                )
            )
            or use_raw
            or min_barcode_cells != 1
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
        par_prov = input.paralog_provenance
        if par_prov is not None and par_prov.has_clusters:
            from .prep.reference import collapse_panel_paralogs, read_panel
            from .prep.resources import resolve_expression_panel

            panel_obj = (
                reference_panel
                if isinstance(reference_panel, ReferencePanel)
                else read_panel(resolve_expression_panel(reference_panel, config))
            )
            reference_panel = collapse_panel_paralogs(panel_obj, par_prov.clusters)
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
            filter_obs=filter_obs,
            gene_prefix=gene_prefix,
            na_barcodes=na_barcodes,
            min_barcode_cells=min_barcode_cells,
        )
    if genes is None and config is not None:
        loaded_cfg = config if isinstance(config, Resources) else load_resources(config)
        genes = loaded_cfg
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


@dataclass(frozen=True)
class InferenceOptions:
    """Controls for shared-boundary CN calling and subclonal_mixture clone grouping."""

    seed: int | None = None
    boundary_penalty: float | None = None
    learn_reset_probabilities: bool | None = None
    centromere_policy: str | None = None
    search_threads: int | None = None
    phase_iterations: int = 60
    shared_phase: bool = True
    depth_outlier_probability: float | None = None
    joint_depth_calibration: str = "auto"
    likelihood_threads: int = 8
    calibration_checkpoint: str | None = None
    reference_mode: str | None = None
    placement_odds: float | None = None
    grouping_structure: str | None = None
    boundary_options: SharedBoundaryOptions | None = None
    grouping_options: SubclonalMixtureOptions | None = None
    focal_candidates: int | None = None
    sex: str = "auto"
    save_segmentation: bool = False
    save_snapshot: bool = True

    def __post_init__(self):
        from .core.haploid import VALID_SEX_OPTIONS

        if self.sex not in VALID_SEX_OPTIONS:
            raise ValueError(
                f"sex must be one of {VALID_SEX_OPTIONS}, got {self.sex!r}"
            )
        if self.seed is not None and (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise ValueError("seed must be a nonnegative integer")
        if not isinstance(self.shared_phase, bool):
            raise ValueError("shared_phase must be boolean")
        if self.joint_depth_calibration not in (
            "auto",
            "offset_and_noise",
            "noise_only",
        ):
            raise ValueError(
                "joint_depth_calibration must be auto, offset_and_noise, or noise_only"
            )
        self.resolved_boundary_options()
        self.resolved_grouping_options()
        FitOptions(
            max_iterations=self.phase_iterations,
            joint_depth_calibration=(
                "offset_and_noise"
                if self.joint_depth_calibration == "auto"
                else self.joint_depth_calibration
            ),
            calibration_checkpoint=self.calibration_checkpoint,
        )
        self.resolved_depth_options()

    def resolved_depth_options(self) -> DepthOptions:
        return DepthOptions(
            0.05
            if self.depth_outlier_probability is None
            else self.depth_outlier_probability,
            likelihood_threads=self.likelihood_threads,
        )

    def _resolve_stage_options(self, stage_obj, stage_cls, attr_name: str, mappings):
        if stage_obj is None:
            defaults = stage_cls()
            return stage_cls(
                **{
                    stage_name: (
                        getattr(defaults, stage_name)
                        if getattr(self, top_name) is None
                        else getattr(self, top_name)
                    )
                    for top_name, stage_name in mappings
                }
            )
        return merge_stage_options(self, stage_obj, stage_cls, attr_name, mappings)

    def resolved_boundary_options(self) -> SharedBoundaryOptions:
        return self._resolve_stage_options(
            self.boundary_options,
            SharedBoundaryOptions,
            "boundary_options",
            (
                ("boundary_penalty", "boundary_penalty"),
                ("learn_reset_probabilities", "learn_reset_probabilities"),
                ("centromere_policy", "centromere_policy"),
                ("search_threads", "search_threads"),
                ("focal_candidates", "focal_candidates"),
            ),
        )

    def resolved_grouping_options(self) -> SubclonalMixtureOptions:
        return self._resolve_stage_options(
            self.grouping_options,
            SubclonalMixtureOptions,
            "grouping_options",
            (
                ("seed", "seed"),
                ("search_threads", "threads"),
                ("reference_mode", "reference_mode"),
                ("placement_odds", "placement_odds"),
                ("grouping_structure", "structure"),
            ),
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


def _prepared(input):
    if isinstance(input, PreparedEvidence):
        return input
    if isinstance(input, CellBundle):
        return prepared_from_bundle(input)
    if isinstance(input, (str, Path)):
        return load_prepared(input)
    raise TypeError("supply prepared evidence, a CellBundle or a prepared file")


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


def _resolve_boundary_inputs(input, *, reference, model, options):
    """Validate options/reference and run pre-Stage-1 reference resolution."""
    from .prep.evidence import with_sex_info
    from .prep.sex_chromosomes import resolve_sex_info

    if not isinstance(options, InferenceOptions):
        raise TypeError("options must be InferenceOptions")
    prepared = _prepared(input)
    sex_info = resolve_sex_info(prepared, sex=options.sex)
    cached_sex = prepared.sex_provenance
    if options.sex != "auto" or (
        cached_sex is not None and cached_sex.sex_option != "auto"
    ):
        prepared = with_sex_info(prepared, sex_info)
    if sex_info.karyotype == "XY":
        LOG.info(
            "Donor sex karyotype: XY (Yp-intact %d/%d, Yq-intact %d/%d barcodes)",
            len(sex_info.yp_intact_barcodes),
            sex_info.n_barcodes,
            len(sex_info.yq_intact_barcodes),
            sex_info.n_barcodes,
        )
    elif sex_info.karyotype == "XX":
        LOG.info(
            "Donor sex karyotype: XX (XIST median %.1f CPM; chrY excluded, chrX non-PAR alleles masked)",
            sex_info.xist_median_cpm,
        )
    elif sex_info.karyotype == "X0":
        LOG.info(
            "Donor sex karyotype: X0 (clonal absence of chrY and XIST; chrY excluded, chrX non-PAR counts-only)",
        )
    boundary_options = options.resolved_boundary_options()
    grouping_options = options.resolved_grouping_options()
    if reference is not None:
        if (
            isinstance(reference, str)
            and reference == "self"
            and grouping_options.reference_mode == "external"
        ):
            raise ValueError(
                "Conflicting reference settings: reference='self' cannot be combined "
                "with reference_mode='external'. Pass an external reference (profile, "
                "FittedReference, or path) or use reference_mode='self' or 'auto'."
            )
        prepared = with_reference(prepared, reference)
    elif prepared.bundle.reference_fractions.sum() <= 0:
        if grouping_options.reference_mode == "external":
            raise ValueError(
                "reference_mode='external' requires an external expression reference, "
                "but none is attached to the prepared input. Pass reference=... to "
                "infer() (or --reference / --reference-panel during preprocess/run), "
                "or use reference_mode='auto' or 'self'."
            )
        LOG.info(
            "No expression reference provided; using barcode-balanced cohort "
            "self-reference (supply --reference or --reference-panel to use an "
            "external normal reference)."
        )
        prepared = with_reference(prepared, "self")
    model = _model_for(prepared, model)
    (
        prepared,
        depth_options,
        calibration_mode,
        stage1_min_alpha,
        pre_ref_diag,
    ) = resolve_inference_reference(
        prepared,
        model,
        depth_outlier_probability=options.depth_outlier_probability,
        joint_depth_calibration=options.joint_depth_calibration,
        likelihood_threads=options.likelihood_threads,
        grouping_options=grouping_options,
    )
    return (
        prepared,
        model,
        boundary_options,
        grouping_options,
        depth_options,
        calibration_mode,
        stage1_min_alpha,
        pre_ref_diag,
    )


def call_boundaries(
    input,
    *,
    reference=None,
    model=None,
    options=InferenceOptions(),
    out=None,
    _resolved_inputs=None,
    _checkpoint_out=None,
) -> SharedBoundaryResult:
    """Run Stage 1 of the default inference workflow (reference resolution,
    shared-phase estimation, calibration, and shared-boundary discovery).

    For dual evidence this runs allele-only cohort shared-phase inference (when
    ``options.shared_phase=True``) and decoupled RNA + allele breakpoint
    discovery merged into a joint dual ``SharedBoundaryResult``, matching
    ``infer()`` identically. Pass the returned result to
    ``group_clones(calls, options=options.resolved_grouping_options())`` to
    reproduce ``infer()`` in two inspectable stages.
    """
    if not isinstance(options, InferenceOptions):
        raise TypeError("options must be InferenceOptions")
    if out is not None and Path(out).exists():
        raise FileExistsError(f"output directory already exists: {out}")
    (
        prepared,
        model,
        boundary_options,
        grouping_options,
        depth_options,
        calibration_mode,
        stage1_min_alpha,
        pre_ref_diag,
    ) = (
        _resolved_inputs
        if _resolved_inputs is not None
        else _resolve_boundary_inputs(
            input, reference=reference, model=model, options=options
        )
    )
    checkpoint_target = out if _checkpoint_out is None else _checkpoint_out
    phase_paths = None
    shared_phase = None
    shared_phase_stats = dict(
        windows_total=0,
        windows_kept=0,
        loci_covered=0,
        loci_total=int(len(prepared.bundle.loci.marker)),
    )
    if prepared.kind == "dual" and options.shared_phase:
        from .calling.phase_paths import infer_shared_phase_paths

        LOG.info("[infer 0/2] Inferring allele-only cohort shared phase paths")
        phase_paths, shared_phase_stats = infer_shared_phase_paths(
            prepared,
            model,
            max_iterations=options.phase_iterations,
            seed=grouping_options.seed,
            return_stats=True,
        )
        if phase_paths is not None:
            shared_phase = phase_paths.probabilities
            LOG.info(
                "Cohort shared phase kept %d/%d windows (%d/%d loci)",
                shared_phase_stats["windows_kept"],
                shared_phase_stats["windows_total"],
                shared_phase_stats["loci_covered"],
                shared_phase_stats["loci_total"],
            )
        else:
            LOG.info(
                "Cohort shared phase kept 0/%d windows; retaining Beagle + physical phase transitions",
                shared_phase_stats["windows_total"],
            )
    layer1_p_out = (
        0.05
        if options.depth_outlier_probability is None
        else float(options.depth_outlier_probability)
    )
    ref_mode_pre = (
        pre_ref_diag["reference_mode_used"]
        if isinstance(pre_ref_diag, dict)
        else "external"
    )
    is_self_pre = ref_mode_pre in ("self_input", "self", "self_fallback")
    use_decoupled_stage1 = prepared.kind == "dual"
    stage1_mode = (
        ("decoupled_self_ref" if is_self_pre else "decoupled_external")
        if use_decoupled_stage1
        else "coupled"
    )
    LOG.info(
        "[infer 1/2] Calibrating and fitting shared boundaries (%s; mode=%s, cal=%s, stage1_p_out=%.2f, layer1_p_out=%.2f)",
        prepared.kind,
        stage1_mode,
        calibration_mode,
        depth_options.outlier_probability,
        layer1_p_out,
    )
    stage1_fit_options = FitOptions(
        max_iterations=options.phase_iterations,
        joint_depth_calibration=calibration_mode,
        calibration_checkpoint=(
            options.calibration_checkpoint
            or (
                str(
                    Path(checkpoint_target).with_name(
                        Path(checkpoint_target).name + ".calibration.json"
                    )
                )
                if checkpoint_target is not None
                and calibration_mode == "offset_and_noise"
                else None
            )
        )
        if calibration_mode == "offset_and_noise"
        else None,
    )
    if use_decoupled_stage1:
        from .calling.shared_boundaries import fit_decoupled_dual_boundaries

        calls = fit_decoupled_dual_boundaries(
            prepared,
            model=model,
            options=boundary_options,
            depth_options=depth_options,
            fit_options=stage1_fit_options,
            shared_phase=shared_phase,
            phase_paths=phase_paths,
            min_alpha=stage1_min_alpha,
            stage1_mode=stage1_mode,
            _fit_fn=fit_shared_boundaries,
        )
    else:
        calls = fit_shared_boundaries(
            prepared,
            model=model,
            options=boundary_options,
            depth_options=depth_options,
            fit_options=stage1_fit_options,
            shared_phase=shared_phase,
            phase_paths=phase_paths,
            min_alpha=stage1_min_alpha,
        )
    calls.metadata["layer1_depth_outlier_probability"] = layer1_p_out
    if pre_ref_diag is not None:
        calls.metadata["reference_resolution"] = pre_ref_diag
    resolved_summary = dict(
        evidence_kind=prepared.kind,
        model_type=type(model).__name__,
        baseline_ploidy=int(getattr(model, "baseline_ploidy", 2)),
        reference_mode_requested=grouping_options.reference_mode,
        reference_mode_used=(
            pre_ref_diag["reference_mode_used"]
            if isinstance(pre_ref_diag, dict)
            else "external"
        ),
        reference_mismatch_detected=bool(
            pre_ref_diag.get("reference_mismatch_detected", False)
            if isinstance(pre_ref_diag, dict)
            else False
        ),
        external_alpha=(
            pre_ref_diag.get("external_alpha")
            if isinstance(pre_ref_diag, dict)
            else None
        ),
        self_reference_alpha=(
            pre_ref_diag.get("self_reference_alpha")
            if isinstance(pre_ref_diag, dict)
            else None
        ),
        shared_phase_requested=bool(options.shared_phase),
        shared_phase_used=bool(shared_phase is not None),
        phase_paths_used=bool(phase_paths is not None),
        physical_phase_used=bool(
            prepared.kind == "dual"
            and prepared.bundle.loci.physical_transitions is not None
        ),
        shared_phase_windows_kept=int(shared_phase_stats["windows_kept"]),
        shared_phase_windows_total=int(shared_phase_stats["windows_total"]),
        shared_phase_loci_covered=int(shared_phase_stats["loci_covered"]),
        shared_phase_loci_total=int(shared_phase_stats["loci_total"]),
        depth_outlier_probability_requested=options.depth_outlier_probability,
        stage1_depth_outlier_probability_used=float(depth_options.outlier_probability),
        layer1_depth_outlier_probability_used=float(layer1_p_out),
        calibration_mode_requested=options.joint_depth_calibration,
        calibration_mode_used=calibration_mode,
        stage1_mode=stage1_mode,
        stage1_alpha_floor=float(stage1_min_alpha),
        stage1_alpha_fitted=calls.metadata.get("stage1_alpha_fitted"),
        stage1_alpha_used=calls.metadata.get("stage1_alpha_used"),
        stage1_mu_used=calls.metadata.get("stage1_mu_used"),
        grouping_structure=grouping_options.structure,
        n_barcodes=int(len(prepared.bundle.barcodes)),
        n_cells=int(len(prepared.bundle.cell_ids)),
        n_segments=int(len(calls.segments)),
    )
    calls.metadata["resolved"] = dict(resolved_summary)
    if out is not None:
        calls.save(out)
    return calls


def _finalize_infer_metadata(
    result, calls, *, prepared, model, options: InferenceOptions, started: float
) -> tuple[int, int, int]:
    """Update resolved summary and top-level run metadata after clone grouping."""
    resolved_summary = dict(calls.metadata["resolved"])
    statuses = result.metadata.get("placement_status") or []
    n_assigned = int(sum(result.groups > 0))
    n_clade = int(sum(s == "clade" for s in statuses))
    n_abstained = int(sum(s == "abstained" for s in statuses))
    resolved_summary.update(
        reference_mode_used=result.metadata.get(
            "reference_mode_used", resolved_summary["reference_mode_used"]
        ),
        reference_mismatch_detected=bool(
            result.metadata.get(
                "reference_mismatch_detected",
                resolved_summary["reference_mismatch_detected"],
            )
        ),
        external_alpha=result.metadata.get(
            "external_alpha", resolved_summary["external_alpha"]
        ),
        self_reference_alpha=result.metadata.get(
            "self_reference_alpha", resolved_summary["self_reference_alpha"]
        ),
        baseline_ploidy_inferred=result.metadata.get(
            "baseline_ploidy", resolved_summary["baseline_ploidy"]
        ),
        grouping_structure=result.metadata.get(
            "structure", resolved_summary["grouping_structure"]
        ),
        n_clones=int(result.metadata.get("n_groups", len(set(result.groups) - {0}))),
        n_assigned=n_assigned,
        n_clade_placed=n_clade,
        n_abstained=n_abstained,
    )
    result.metadata.update(
        command="infer",
        version=package_version(),
        evidence_kind=prepared.kind,
        model=model.metadata(),
        options=asdict(options),
        resolved=resolved_summary,
        seconds=perf_counter() - started,
    )
    return n_assigned, n_clade, n_abstained


def _record_failed_infer(
    out,
    input,
    prepared,
    model,
    options: InferenceOptions,
    exc: Exception,
    started: float,
) -> None:
    """Persist prepared evidence (if in-memory) and failure metadata on infer() error."""
    if out is None:
        return
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    if not isinstance(input, (str, Path)):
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

    Composes ``call_boundaries()`` and ``group_clones()``. Returns
    CountsCloneGroupingResult or DualCloneGroupingResult with boundary and
    barcode CN calls in result.calls, enriched placement/clade tables in
    result.groups_table(), and F81 tree edges in result.tree_edges_table().
    """
    resolved_inputs = _resolve_boundary_inputs(
        input, reference=reference, model=model, options=options
    )
    prepared, model, _, grouping_options, _, _, _, _ = resolved_inputs
    if out is not None and Path(out).exists():
        raise FileExistsError(f"output directory already exists: {out}")
    started = perf_counter()
    try:
        calls = call_boundaries(
            prepared,
            model=model,
            options=options,
            _resolved_inputs=resolved_inputs,
            _checkpoint_out=out,
        )
        categories = calls.region_status_table().status.value_counts()
        LOG.info(
            "Segment state evidence: %d supported differences, %d shared states, %d unresolved segments",
            categories.get("difference_supported", 0),
            categories.get("shared_state_supported", 0),
            categories.get("unresolved", 0),
        )
        LOG.info("[infer 2/2] Grouping nuclear segments (subclonal_mixture)")
        result = group_clones(calls, options=grouping_options, genes=genes)
        n_assigned, n_clade, n_abstained = _finalize_infer_metadata(
            result,
            calls,
            prepared=prepared,
            model=model,
            options=options,
            started=started,
        )
        result._populate_derived_states(genes=genes)
        if out is not None:
            result.save(
                out,
                segmentation=options.save_segmentation,
                snapshot=options.save_snapshot,
                genes=genes,
            )
    except Exception as exc:
        _record_failed_infer(out, input, prepared, model, options, exc, started)
        raise
    ref_mode = result.metadata.get("reference_mode_used", "external")
    LOG.info(
        "Inference complete: %d clones (reference=%s); %d assigned, %d clade-placed, %d abstained",
        int(result.metadata.get("n_groups", len(set(result.groups) - {0}))),
        ref_mode,
        n_assigned,
        n_clade,
        n_abstained,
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
    alleles=None,
    genetic_map=None,
    preprocessing=None,
    paralog_resource=None,
    inference=InferenceOptions(),
    cellsnp_dir=None,
    phased_vcf=None,
    resume=False,
):
    """Provision required resources, preprocess evidence, then infer in Python."""
    if isinstance(evidence, ExpressionInput):
        evidence = CountsEvidence(evidence)
    if not isinstance(evidence, (CountsEvidence, DualEvidence)):
        raise TypeError(
            "run_pipeline requires CountsEvidence, DualEvidence, or ExpressionInput"
        )
    if not isinstance(inference, InferenceOptions):
        raise TypeError("inference must be InferenceOptions")
    grouping_options = inference.resolved_grouping_options()
    effective_kind = (
        "dual" if (alleles is not None or evidence.kind == "dual") else "counts"
    )
    if model is not None:
        if not isinstance(model, CNVModel):
            raise TypeError("model must implement CNVModel")
        if model.evidence_kind != effective_kind:
            raise ValueError(
                f"{type(model).__name__} requires {model.evidence_kind} evidence, received {effective_kind}"
            )
    else:
        model = (
            TotalCNModel3States() if effective_kind == "counts" else HaplotypeCNModel1()
        )
    if resume and (out is None or evidence.kind != "dual"):
        raise ValueError(
            "resume requires BAM dual evidence and a persistent output directory"
        )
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
        elif grouping_options.reference_mode == "external":
            raise ValueError(
                "grouping_options.reference_mode='external' requires an external reference "
                "or reference_panel (none supplied)"
            )
        else:
            LOG.info(
                "No expression reference provided; using barcode-balanced cohort "
                "self-reference (supply --reference or --reference-panel to use an "
                "external normal reference)."
            )
            reference = "self"

    out = Path(out) if out is not None else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=resume)
    metadata = dict(
        command="run_pipeline",
        evidence_kind=effective_kind,
        model=model.metadata(),
        status="running",
        stage="preprocessing",
    )
    try:
        LOG.info("[run 1/2] Preparing %s evidence", effective_kind)
        prepared = preprocess(
            evidence,
            out=out / "preprocessing" if out else None,
            resources=resources,
            store=store,
            genes=genes,
            reference=reference,
            reference_panel=reference_panel,
            alleles=alleles,
            genetic_map=genetic_map,
            reuse=reuse,
            options=preprocessing,
            paralog_resource=paralog_resource,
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
            genes=(
                genes
                if genes is not None
                else resources.genes
                if isinstance(resources, Resources)
                else None
            ),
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
