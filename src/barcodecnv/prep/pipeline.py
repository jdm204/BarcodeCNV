"""Unified preprocessing lifecycle coordinator for counts, allele-table, and BAM modes."""

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.genome import DEFAULT_GENOME, get_genome
from ..core.options import merge_stage_options
from ..core.provenance import ParalogProvenance
from ..io.expression import ExpressionInput
from ..io.fs import package_version
from ..io.loading import load_cells, table
from ..io.software_identity import software_identity
from .bam_pipeline import BamPreparation as BamPreparation
from .bam_pipeline import preprocess_bam as preprocess_bam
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
from .ploidy import estimate_ploidy
from .preprocessing_checkpoints import workspace_lock
from .preprocessing_settings import AllelePreparationOptions
from .reference import (
    FittedReference,
    ReferencePanel,
    resolve_reference,
    write_fit,
)
from .resource_set import Resources, ResourceStore, load_resources
from .resources import EXPRESSION_PANELS
from .tools import (
    provenance,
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


def _load_counts(expression, *, genes, genome=DEFAULT_GENOME):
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
    spec = get_genome(genome)
    if not spec.bundled_paralogs:
        LOG.warning(
            "No bundled paralog resource for genome %r; skipping paralog collapsing/masking",
            genome,
        )
        return None
    return load_bundled_paralogs(spec.name)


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
    if paralog_resource is None and not get_genome(prepared.genome).bundled_paralogs:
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
    if alleles is not None:
        get_genome(evidence.genome, dual_only=True)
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
        genome=counts.genome,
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


def _run_native_bam_preprocess(
    counts,
    evidence,
    prepared_counts,
    *,
    out,
    genes,
    resources,
    options: PreprocessingOptions,
    eff_paralog_resource,
    req_counts_paralog_policy,
    req_snp_paralog_policy,
    cellsnp_dir,
    phased_vcf,
    resume: bool,
):
    """Run native BAM preprocessing with the effective chromosomes and paralog policies."""
    effective_chromosomes = (
        options.chromosomes
        if options.chromosomes is not None
        else (
            tuple(resources.chromosomes)
            if resources is not None and resources.chromosomes
            else None
        )
    )
    return preprocess_bam(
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

    native = _run_native_bam_preprocess(
        counts,
        evidence,
        prepared_counts,
        out=out,
        genes=genes,
        resources=resources,
        options=options,
        eff_paralog_resource=eff_paralog_resource,
        req_counts_paralog_policy=req_counts_paralog_policy,
        req_snp_paralog_policy=req_snp_paralog_policy,
        cellsnp_dir=cellsnp_dir,
        phased_vcf=phased_vcf,
        resume=resume,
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
