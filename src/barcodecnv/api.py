"""Evidence-first workflows shared by Python and CLI.

Adapt an AnnData/10x source into CountsEvidence; optionally add BamSource to
create DualEvidence. preprocess provisions required resources and returns typed
prepared evidence. infer compiles a compatible CNVModel and returns an in-memory
result. run_pipeline composes both. All analysis outputs are optional; resource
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
from .clone_calling import (
    default_clone_method,
    requires_haplotypes,
    validate_clone_method,
)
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
)
from .expression import ExpressionInput, resolve_expression
from .expression import from_10x as from_10x
from .expression import from_anndata as from_anndata
from .fitting import FitOptions
from .grouping_stability import STABILITY_METHODS, GroupingStability
from .loading import load_cells
from .model import CNVModel, HaplotypeCNModel, HaplotypeCNModel1, HaplotypeCNModelLarge
from .preprocessing import provenance, write_json
from .reference import FittedReference, ReferencePanel, resolve_reference, write_fit
from .resource_set import Resources, ResourceStore, load_resources
from .resources import CHROMOSOMES, EXPRESSION_PANELS
from .results import CountsResult, DualResult, SignalResult
from .signal import barcode_signal_test
from .total_cn import TotalCNModel, TotalCNModel3States, TotalCNModel6States
from .workflow import run_pbpc

LOG = logging.getLogger("barcodecnv")

__all__ = [
    "setup",
    "load_resources",
    "from_anndata",
    "from_10x",
    "fit_reference",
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
    "GroupingStability",
    "PreprocessingOptions",
    "load_prepared",
    "SignalResult",
    "CountsResult",
    "DualResult",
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


def _arguments(values):
    """JSON metadata for workflow inputs, without copying in-memory counts."""
    return {
        k: str(v)
        if isinstance(v, Path)
        else str(v.config_path)
        if isinstance(v, Resources)
        else v.provenance()
        if isinstance(v, ExpressionInput)
        else {"kind": "fitted_reference", "audit": v.audit}
        if isinstance(v, FittedReference)
        else {"kind": "reference_panel", "id": v.id}
        if isinstance(v, ReferencePanel)
        else "<AnnData>"
        if k == "adata" and v is not None
        else "<DataFrame>"
        if isinstance(v, pd.DataFrame)
        else "<PreparedEvidence>"
        if isinstance(v, PreparedEvidence)
        else "<CellBundle>"
        if isinstance(v, CellBundle)
        else v
        for k, v in values.items()
    }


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
    genes,
    reference_panel,
    out=None,
    genome="hg38",
    reference_method="global",
    reference_min_cpm=2.0,
    reference_iterations=2000,
    reference_bin_genes=200,
    config=None,
) -> FittedReference:
    """Fit an ExpressionInput (or adapt AnnData/10x inputs); return FittedReference.

    genes accepts an annotation DataFrame or file. reference_panel accepts a
    ReferencePanel, directory or installed name. out optionally saves the fit.
    Without out, no files are written. Lineage annotations are not required.
    """
    if out is not None and Path(out).exists():
        raise FileExistsError(f"output directory already exists: {out}")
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
    arguments = _arguments(locals())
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
        reference=profile,
        alleles=alleles,
        genetic_map=genetic_map,
    )
    return prepared_from_bundle(
        bundle,
        kind="dual" if alleles is not None else "counts",
        reference_fit=fitted,
        genome=genome,
        provenance=dict(
            source=CountsEvidence(expression, genome).fingerprint(),
            preparation_key=dict(
                genes=_source_identity(genes),
                reference=_source_identity(reference),
                reference_panel=_source_identity(reference_panel),
                reference_method=reference_method,
                reference_min_cpm=reference_min_cpm,
                reference_iterations=reference_iterations,
                reference_bin_genes=reference_bin_genes,
            ),
            command="prepare",
            status="complete",
            version=version("barcodecnv"),
            arguments=arguments,
            inputs=dict(
                expression=expression.provenance(),
                genes=provenance(genes, digest=True),
                alleles=provenance(alleles, digest=True)
                if alleles is not None
                else None,
                reference=provenance(
                    fitted if fitted is not None else profile, digest=True
                )
                if fitted is not None or profile is not None
                else None,
            ),
        ),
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
    """Prepare existing count tables; return counts, reference fit and provenance.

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
class PreprocessingOptions:
    chromosomes: tuple[str, ...] = CHROMOSOMES
    threads: int = 8
    memory_gb: int = 12
    seed: int = 42
    reference_method: str = "global"
    reference_min_cpm: float = 2.0
    reference_iterations: int = 2000
    reference_bin_genes: int = 200

    def __post_init__(self):
        from .resources import chromosomes as parse_chromosomes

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
            not isinstance(v, int) or v < 1
            for v in (
                self.threads,
                self.memory_gb,
                self.reference_iterations,
                self.reference_bin_genes,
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
    """Inference settings; clone_method=None selects the evidence-specific default."""

    seed: int = 42
    permutations: int = 199
    bin_width: int = 10_000_000
    bootstraps: int = 64
    draws: int = 256
    phase_iterations: int = 60
    depth_outlier_probability: float = 0.05
    barcode_phase: str = "joint"
    joint_depth_calibration: str = "offset_and_noise"
    skip_signal: bool = False
    cn_refinement: bool = True
    clone_method: str | None = None
    hf_refinement: bool | None = None
    grouping_bootstraps: int | None = None
    min_membership_stability: float = 0.9
    grouping_workers: int = 1

    def __post_init__(self):
        if self.clone_method is not None:
            validate_clone_method(self.clone_method)
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if any(
            not isinstance(v, int) or v < 1
            for v in (
                self.permutations,
                self.bin_width,
                self.draws,
                self.phase_iterations,
            )
        ):
            raise ValueError(
                "permutations, bin_width, draws and phase_iterations must be positive integers"
            )
        if not isinstance(self.bootstraps, int) or self.bootstraps < 20:
            raise ValueError("at least 20 bootstraps are required")
        if self.grouping_bootstraps is not None and (
            not isinstance(self.grouping_bootstraps, int)
            or self.grouping_bootstraps != 0
            and self.grouping_bootstraps < 20
        ):
            raise ValueError("grouping_bootstraps must be 0 or at least 20")
        if not 0 <= self.min_membership_stability <= 1:
            raise ValueError("min_membership_stability must be in [0, 1]")
        if not isinstance(self.grouping_workers, int) or self.grouping_workers < 1:
            raise ValueError("grouping_workers must be positive")
        FitOptions(
            max_iterations=self.phase_iterations,
            barcode_phase=self.barcode_phase,
            joint_depth_calibration=self.joint_depth_calibration,
        )
        DepthOptions(self.depth_outlier_probability)


def _grouping_resamples(kind, options):
    method = options.clone_method or default_clone_method(kind)
    hf = kind == "dual" if options.hf_refinement is None else options.hf_refinement
    supported = method in STABILITY_METHODS and options.cn_refinement and not hf
    count = options.grouping_bootstraps
    if count is None:
        return 64 if supported else 0
    if count and not supported:
        raise ValueError(
            "grouping_bootstraps requires self_expression or self_expression_correlation, "
            "enabled clone calling and disabled HF refinement"
        )
    return count


def _model_for(evidence, model, options):
    model = model or (
        TotalCNModel6States() if evidence.kind == "counts" else HaplotypeCNModel1()
    )
    if not isinstance(model, CNVModel):
        raise TypeError("model must implement CNVModel")
    if model.evidence_kind != evidence.kind:
        raise ValueError(
            f"{type(model).__name__} requires {model.evidence_kind} evidence, received {evidence.kind}"
        )
    if evidence.kind == "counts" and (
        (options.clone_method is not None and requires_haplotypes(options.clone_method))
        or options.hf_refinement is True
    ):
        raise ValueError("HF grouping/refinement requires dual evidence")
    _grouping_resamples(evidence.kind, options)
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
):
    """Prepare counts or dual evidence, provisioning only missing requirements.

    Reuse accepts prepared counts (or the counts component of prepared dual
    evidence). Content identities must agree before allele tools are invoked.
    Native BAM work uses temporary files when out is omitted.
    """
    if not isinstance(evidence, (CountsEvidence, DualEvidence)):
        raise TypeError("preprocess requires CountsEvidence or DualEvidence")
    if out is not None and Path(out).exists():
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
        inherited = (
            reuse.provenance.get("preparation_key", {}) if reuse is not None else {}
        )
        options = PreprocessingOptions(
            **{
                k: v
                for k, v in inherited.items()
                if k in PreprocessingOptions.__dataclass_fields__
                and k.startswith("reference_")
            }
        )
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
        requested = {
            k: v for k, v in asdict(options).items() if k.startswith("reference_")
        }
        known_genes = (
            genes
            if genes is not None
            else resources.genes
            if resources is not None
            else None
        )
        if known_genes is not None:
            requested["genes"] = _source_identity(known_genes)
        if reference is not None or reference_panel is not None:
            requested.update(
                reference=_source_identity(reference),
                reference_panel=_source_identity(reference_panel),
            )
        if any(previous.get(k) != v for k, v in requested.items()):
            raise ValueError(
                "reused counts differ in annotation, reference or reference-fitting settings"
            )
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
        or (reference is None and reference_panel is None and reuse is None)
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
        if reference is None and reference_panel is None and reuse is None:
            panel = "b-cells-v1"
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
    if reference is None and reference_panel is None and reuse is None:
        reference_panel = resources.reference_panel
    config = resources.config_path if resources is not None else None
    ref_options = {
        k: v for k, v in asdict(options).items() if k.startswith("reference_")
    }
    key = {
        "genes": _source_identity(genes),
        "reference": _source_identity(reference),
        "reference_panel": _source_identity(reference_panel),
        **ref_options,
    }
    if reuse is not None:
        previous = reuse.provenance.get("preparation_key")
        if (
            requested_genes is None
            and previous is not None
            and (resources is None or resources.genes is None)
        ):
            key["genes"] = previous["genes"]
        if reference is None and reference_panel is None and previous is not None:
            key["reference"], key["reference_panel"] = (
                previous["reference"],
                previous["reference_panel"],
            )
        if key != previous:
            raise ValueError(
                "reused counts differ in annotation, reference or reference-fitting settings"
            )
        prepared_counts = reuse
    else:
        prepared_counts = _load_counts(
            counts.expression,
            genes=genes,
            reference=reference,
            reference_panel=reference_panel,
            config=config,
            genome=counts.genome,
            **ref_options,
        )
        prepared_counts.provenance.update(
            source=counts.fingerprint(), preparation_key=key
        )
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
        chromosomes=options.chromosomes,
        threads=options.threads,
        memory_gb=options.memory_gb,
        seed=options.seed,
        cellsnp_dir=cellsnp_dir,
        phased_vcf=phased_vcf,
    )
    # Native output's digest predates embedding context. Do not retain a stale
    # (or circular self-referential) file hash inside the prepared snapshot.
    native.provenance.pop("prepared", None)
    prepared = PreparedDualEvidence(
        prepared_counts,
        AlleleObservations.from_bundle(native.bundle),
        {**native.provenance, "counts": prepared_counts.provenance},
        native.output_directory,
    )
    if out is not None:
        prepared._write_context(Path(out) / "prepared.h5")
        prepared._write_provenance(Path(out) / "preprocessing.json")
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


def infer(input, *, model=None, options=InferenceOptions(), out=None):
    """Fit a compatible model to prepared evidence; optionally export the result."""
    LOG.info("[infer 1/4] Validating prepared evidence and model")
    prepared = _prepared(input)
    model = _model_for(prepared, model, options)
    options = replace(
        options,
        clone_method=options.clone_method or default_clone_method(prepared.kind),
        grouping_bootstraps=_grouping_resamples(prepared.kind, options),
    )
    out = Path(out) if out is not None else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    metadata = dict(
        command="infer",
        version=version("barcodecnv"),
        evidence_kind=prepared.kind,
        model=model.metadata(),
        options=asdict(options),
        status="running",
        input_kind="memory",
    )
    try:
        if out is not None:
            prepared.write(out / "prepared.h5")
            metadata["input"] = str((out / "prepared.h5").resolve())
            if prepared.reference_fit is not None:
                write_fit(out / "reference_fit", prepared.reference_fit)
                metadata["reference_fit"] = str((out / "reference_fit").resolve())
            with (out / "prepared.h5").open("rb") as handle:
                metadata["input_sha256"] = hashlib.file_digest(
                    handle, "sha256"
                ).hexdigest()
        LOG.info(
            "[infer 2/4] Barcode signal diagnostic%s",
            " skipped" if options.skip_signal else "",
        )
        diagnostic = (
            None
            if options.skip_signal
            else signal(
                prepared,
                permutations=options.permutations,
                bin_width=options.bin_width,
                seed=options.seed,
            )
        )
        LOG.info("[infer 3/4] Fitting CN model and grouping barcodes")
        values = run_pbpc(
            prepared.bundle,
            model=model,
            replicates=options.bootstraps,
            draws=options.draws,
            seed=options.seed,
            cn_refinement=options.cn_refinement,
            clone_method=options.clone_method,
            grouping_bootstraps=options.grouping_bootstraps,
            min_membership_stability=options.min_membership_stability,
            grouping_workers=options.grouping_workers,
            hf_refinement=(prepared.kind == "dual")
            if options.hf_refinement is None
            else options.hf_refinement,
            depth_options=DepthOptions(options.depth_outlier_probability),
            options=FitOptions(
                max_iterations=options.phase_iterations,
                barcode_phase=options.barcode_phase,
                joint_depth_calibration=options.joint_depth_calibration,
            ),
            progress=LOG.info,
        )
        result_type = DualResult if prepared.kind == "dual" else CountsResult
        if prepared.kind == "counts":
            for key in (
                "phase_groups",
                "pre_hf_groups",
                "hf_features",
                "hf_audit",
                "hf_stability",
                "hf_status",
            ):
                values.pop(key)
        result = result_type(
            **values,
            prepared=prepared,
            reference_fit=prepared.reference_fit,
            signal=diagnostic,
            metadata=metadata,
            output_directory=out,
        )
        LOG.info(
            "[infer 4/4] Results ready%s", "; exporting report" if out else " in memory"
        )
        if out is not None:
            metadata.update(result._write_report(out))
        metadata.update(status="complete", seconds=perf_counter() - started)
        result.metadata = metadata.copy()
        return result
    except Exception as error:
        metadata.update(status="failed", error=str(error))
        raise
    finally:
        if out is not None:
            write_json(out / "run.json", metadata)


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
):
    """Provision required resources, preprocess evidence, then infer in Python."""
    if not isinstance(evidence, (CountsEvidence, DualEvidence)):
        raise TypeError("run_pipeline requires CountsEvidence or DualEvidence")
    model = _model_for(evidence, model, inference)
    out = Path(out) if out is not None else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=False)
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
