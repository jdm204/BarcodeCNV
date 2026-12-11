"""Optional per-cell measurements without lineage labels or clone inference."""

import argparse
import json
import logging
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import h5py
import numpy as np
import pandas as pd

from ..core.genome import DEFAULT_GENOME, get_genome
from ..core.genome import normalize_chromosome as chromosome
from ..io.bundle import read_sparse, write_sparse
from ..io.expression import ExpressionInput
from ..io.prepared_io import publish, verify
from ..io.software_identity import software_identity
from ..prep.allele_counting import count_alleles
from ..prep.measured_alleles import (
    DerivedAlleles,
    MeasuredAlleles,
    read_layers,
    write_layers,
)
from ..prep.preprocessing_checkpoints import (
    Checkpoints,
    atomic_json,
    stage_key,
    workspace_lock,
)
from ..prep.preprocessing_io import phased_sites
from ..prep.preprocessing_settings import AlleleCountingOptions
from ..prep.resource_set import Resources, load_resources
from ..prep.resources import _parse_raw_chromosomes
from ..prep.resources import chromosomes as parse_chromosomes
from ..prep.tools import Commands, discover_config, resolve_tools

LOG = logging.getLogger(__name__)
SCHEMA = "barcodecnv-cell-evidence"


@dataclass(frozen=True)
class CellEvidenceOptions(AlleleCountingOptions):
    chromosomes: tuple[str, ...] | None = None
    threads: int = 8

    def __post_init__(self):
        super().__post_init__()
        if self.chromosomes is not None:
            try:
                chroms = _parse_raw_chromosomes(
                    self.chromosomes
                    if isinstance(self.chromosomes, str)
                    else ",".join(self.chromosomes)
                )
            except argparse.ArgumentTypeError as exc:
                raise ValueError(str(exc)) from exc
            object.__setattr__(self, "chromosomes", tuple(chroms))
        if (
            isinstance(self.threads, bool)
            or not isinstance(self.threads, int)
            or self.threads < 1
        ):
            raise ValueError("threads must be a positive integer")


@dataclass(frozen=True)
class PreparedCellEvidence:
    """Unpooled raw expression and optional measured/externally phased alleles.

    This artifact is not a lineage-labelled PreparedEvidence and cannot be sent
    to discovery/infer. No labels, reference profiles or genotypes are fitted.
    """

    expression: ExpressionInput
    measured_alleles: MeasuredAlleles | None = None
    allele_derivation: DerivedAlleles | None = None
    provenance: dict = field(default_factory=dict)
    genome: str = DEFAULT_GENOME
    output_directory: Path | None = None

    def __post_init__(self):
        if not isinstance(self.expression, ExpressionInput):
            raise TypeError("cell evidence requires an ExpressionInput")
        spec = get_genome(self.genome, dual_only=(self.measured_alleles is not None))
        object.__setattr__(self, "genome", spec.name)
        if self.measured_alleles is not None:
            if not isinstance(self.measured_alleles, MeasuredAlleles):
                raise TypeError("measured_alleles must be MeasuredAlleles")
            if self.measured_alleles.cell_ids != self.expression.cells:
                raise ValueError("expression and allele cell axes differ")
        if self.allele_derivation is not None:
            if not isinstance(self.allele_derivation, DerivedAlleles):
                raise TypeError("allele_derivation must be DerivedAlleles")
            if self.measured_alleles is None:
                raise ValueError("allele derivation requires measured alleles")
            if np.any(
                self.allele_derivation.source_rows >= len(self.measured_alleles.records)
            ):
                raise ValueError("derived rows exceed measured variant axis")
        object.__setattr__(
            self, "provenance", json.loads(json.dumps(self.provenance, allow_nan=False))
        )

    @property
    def kind(self):
        return "dual" if self.measured_alleles is not None else "counts"

    @property
    def cell_ids(self):
        return self.expression.cells

    def cell_qc(self):
        expression = self.expression
        result = expression.cell_table()
        result["library_size"] = expression.libraries.astype(np.int64)
        result["retained_gene_counts"] = np.asarray(
            expression.counts.sum(axis=0)
        ).ravel()
        result["detected_genes"] = np.asarray(
            (expression.counts > 0).sum(axis=0)
        ).ravel()
        measured = self.measured_alleles
        if measured is not None:
            total = measured.ref + measured.alt
            result["measured_observed_sites"] = np.asarray(
                (total > 0).sum(axis=0)
            ).ravel()
            result["measured_ref_alt_counts"] = np.asarray(total.sum(axis=0)).ravel()
            if measured.other is not None:
                result["measured_other_counts"] = np.asarray(
                    measured.other.sum(axis=0)
                ).ravel()
            if self.allele_derivation is not None:
                selected = total[self.allele_derivation.source_rows]
                result["derived_observed_sites"] = np.asarray(
                    (selected > 0).sum(axis=0)
                ).ravel()
                result["derived_ref_alt_counts"] = np.asarray(
                    selected.sum(axis=0)
                ).ravel()
        return result

    def write(self, path):
        """Atomically publish an owned, integrity-checked HDF5 snapshot."""

        def payload(temporary):
            with h5py.File(temporary, "w") as f:
                f.attrs["evidence_kind"] = self.kind
                f.attrs["genome"] = self.genome
                f.create_dataset(
                    "preparation_provenance",
                    data=json.dumps(self.provenance, allow_nan=False),
                )
                e = f.create_group("expression")
                for name in ("genes", "cells", "barcode_labels", "metadata"):
                    e.create_dataset(
                        name,
                        data=json.dumps(
                            getattr(self.expression, name), allow_nan=False
                        ),
                    )
                e.create_dataset("libraries", data=self.expression.libraries)
                write_sparse(e, "counts", self.expression.counts)
                write_layers(f, self.measured_alleles, self.allele_derivation)

        return publish(path, payload, schema=SCHEMA)

    def save(self, out):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
        self.cell_qc().to_csv(out / "cell_qc.tsv", sep="\t", index=False)
        atomic_json(out / "collection.json", self.provenance)
        self.write(out / "cell_evidence.h5")
        return out

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.is_dir():
            path = path / "cell_evidence.h5"
        with h5py.File(path, "r") as f:
            if not verify(f, schema=SCHEMA):
                raise ValueError("cell evidence requires a versioned artifact")
            e = f["expression"]
            expression = ExpressionInput(
                counts=read_sparse(e["counts"]),
                libraries=e["libraries"][:],
                **{
                    name: json.loads(e[name].asstr()[()])
                    for name in (
                        "genes",
                        "cells",
                        "barcode_labels",
                        "metadata",
                    )
                },
            )
            measured, derived = read_layers(f)
            result = cls(
                expression,
                measured,
                derived,
                json.loads(f["preparation_provenance"].asstr()[()]),
                str(f.attrs["genome"]),
                path.parent,
            )
            if f.attrs["evidence_kind"] != result.kind:
                raise ValueError("cell evidence kind disagrees with measurements")
            return result

    @classmethod
    def from_prepared(cls, prepared, *, cells=None):
        """Construct unpooled cell evidence from a PreparedEvidence cohort."""
        from ..prep.evidence import PreparedEvidence

        if not isinstance(prepared, PreparedEvidence):
            raise TypeError("prepared must be a PreparedEvidence")
        counts = prepared.counts_evidence
        bundle = counts.bundle
        par_prov = prepared.paralog_provenance
        expr_meta: dict = {}
        provenance = deepcopy(prepared.provenance)
        if par_prov is not None:
            expr_meta["paralogs_collapsed"] = bool(par_prov.counts_collapsed)
            if par_prov.has_clusters:
                expr_meta["paralog_clusters"] = {
                    str(rep): [str(m) for m in members]
                    for rep, members in par_prov.clusters.items()
                }
            provenance.setdefault("paralogs", par_prov.to_dict())
        expression = ExpressionInput(
            counts=bundle.expression,
            genes=bundle.gene_ids,
            cells=bundle.cell_ids,
            libraries=bundle.libraries,
            barcode_labels=bundle.barcode_labels,
            metadata=expr_meta,
        )
        measured = getattr(prepared, "measured_alleles", None)
        derived = getattr(prepared, "allele_derivation", None)
        if cells is not None:
            expression = _select_cells(expression, cells)
            if measured is not None and expression.cells != measured.cell_ids:
                order = pd.Index(measured.cell_ids).get_indexer(expression.cells)
                if np.any(order < 0):
                    raise ValueError("selected cells are missing from measured alleles")
                measured = MeasuredAlleles(
                    expression.cells,
                    measured.records,
                    measured.ref[:, order],
                    measured.alt[:, order],
                    measured.other[:, order] if measured.other is not None else None,
                    read_patterns=None,
                )
        return cls(
            expression=expression,
            measured_alleles=measured,
            allele_derivation=derived,
            provenance=provenance,
            genome=prepared.genome,
            output_directory=None,
        )


def _select_cells(expression, cells):
    if cells is None:
        return expression
    if isinstance(cells, (str, Path)):
        cells = Path(cells).read_text().splitlines()
    cells = tuple(cells)
    if (
        not cells
        or len(set(cells)) != len(cells)
        or any(not isinstance(c, str) or not c or c.strip() != c for c in cells)
    ):
        raise ValueError("selected cells must be nonempty unique cell IDs")
    indices = pd.Index(expression.cells).get_indexer(cells)
    if np.any(indices < 0):
        raise ValueError("selected cells are missing from the expression input")
    return ExpressionInput(
        expression.counts[:, indices],
        expression.genes,
        cells,
        expression.libraries[indices],
        tuple(expression.barcode_labels[i] for i in indices)
        if expression.barcode_labels is not None
        else None,
        {**expression.metadata, "selected_cells": len(cells)},
    )


@workspace_lock
def collect_cell_evidence(
    expression,
    *,
    cells=None,
    bam=None,
    resources=None,
    options=None,
    cellsnp_dir=None,
    phased_vcf=None,
    out=None,
    resume=False,
    genome=DEFAULT_GENOME,
):
    """Collect raw evidence for selected cells with optional lineage labels.

    ``expression`` is an ExpressionInput from from_10x/from_anndata. ``cells``
    optionally selects exact IDs (a sequence or headerless one-ID-per-line file).
    With neither BAM nor imported cellSNP counts this is counts-only and needs
    no resources. Allele counting needs only cellSNP-lite, bcftools and a SNP
    catalogue from existing Resources/config. No resources are downloaded.
    ``phased_vcf`` optionally applies an existing same-donor phase; no phasing,
    reference fitting, pooling, QC filtering or clone assignment is performed.

    Persistent runs retain validated counting checkpoints and support resume.
    Existing artifacts are never overwritten. Temporary native files are cleaned
    when out is omitted; all returned measurements remain owned in memory.
    """
    if not isinstance(expression, ExpressionInput):
        raise TypeError("expression must be an ExpressionInput")
    dual = bam is not None or cellsnp_dir is not None
    genome = get_genome(genome, dual_only=dual).name
    options = CellEvidenceOptions() if options is None else options
    if not isinstance(options, CellEvidenceOptions):
        raise TypeError("options must be CellEvidenceOptions")
    expression = _select_cells(expression, cells)
    if any("\n" in c or "\r" in c or "\t" in c for c in expression.cells):
        raise ValueError("cell IDs cannot contain tabs or newlines")
    if bam is not None and cellsnp_dir is not None:
        raise ValueError("provide bam or cellsnp_dir, not both")
    if phased_vcf is not None:
        if not dual:
            raise ValueError("phased_vcf requires BAM or measured allele counts")
        phased_vcf = Path(phased_vcf).resolve()
        phased_sites(phased_vcf)
    if resume and out is None:
        raise ValueError("resume requires a persistent output directory")
    if out is None:
        if not dual:
            import tempfile

            software = software_identity()
            chroms = (
                tuple(chromosome(c) for c in options.chromosomes)
                if options.chromosomes is not None
                else ()
            )
            ephemeral_path = str(
                Path(tempfile.gettempdir()) / f"barcodecnv-cells-{uuid4().hex}"
            )
            status = dict(
                status="complete",
                software=software,
                genome=genome,
                workspace=dict(path=ephemeral_path, retained=False),
                cells=len(expression.cells),
                genes=len(expression.genes),
                expression=expression.provenance(),
                chromosomes=list(chroms),
                counting_source=None,
                counting_settings=None,
                phasing_source=None,
                inputs={
                    "bam": None,
                    "cellsnp_dir": None,
                    "phased_vcf": None,
                    "snp_vcf": None,
                },
                measured_variants=0,
                derived_variants=0,
            )
            LOG.info(
                "Collected expression evidence for %s cells", len(expression.cells)
            )
            return PreparedCellEvidence(expression, None, None, status, genome, None)
        with TemporaryDirectory(prefix="barcodecnv-cells-") as temporary:
            result = _collect_cell_evidence_workspace(
                expression,
                bam=bam,
                resources=resources,
                options=options,
                cellsnp_dir=cellsnp_dir,
                phased_vcf=phased_vcf,
                out=Path(temporary) / "work",
                resume=False,
                genome=genome,
                persist=False,
            )
        provenance = deepcopy(result.provenance)
        provenance["workspace"]["retained"] = False
        return PreparedCellEvidence(
            expression,
            result.measured_alleles,
            result.allele_derivation,
            provenance,
            genome,
        )
    return _collect_cell_evidence_workspace(
        expression,
        bam=bam,
        resources=resources,
        options=options,
        cellsnp_dir=cellsnp_dir,
        phased_vcf=phased_vcf,
        out=Path(out),
        resume=resume,
        genome=genome,
        persist=True,
    )


def _collect_cell_evidence_workspace(
    expression: ExpressionInput,
    *,
    bam,
    resources,
    options: CellEvidenceOptions,
    cellsnp_dir,
    phased_vcf,
    out: Path,
    resume: bool,
    genome: str,
    persist: bool,
) -> PreparedCellEvidence:
    dual = bam is not None or cellsnp_dir is not None
    out = Path(out).resolve()
    if resume and not out.is_dir():
        raise ValueError("resume requires an existing collection workspace")
    if out.exists() and not resume:
        raise FileExistsError(f"output directory already exists: {out}")
    if options.chromosomes is not None:
        if dual:
            try:
                bare_chroms = parse_chromosomes(
                    ",".join(options.chromosomes), genome=genome
                )
            except argparse.ArgumentTypeError as exc:
                raise ValueError(str(exc)) from exc
            chroms = tuple(chromosome(c) for c in bare_chroms)
        else:
            chroms = tuple(chromosome(c) for c in options.chromosomes)
    elif dual:
        chroms = tuple(get_genome(genome, dual_only=True).dual_chromosomes)
    else:
        chroms = ()
    tools = {}
    snp_vcf = None
    if bam is not None:
        from ..prep.evidence import BamSource

        source = BamSource(bam)
        source.validate()
        bam = source.path
        if resources is None:
            config = discover_config(genome=genome)
            if config is None:
                raise ValueError("allele counting requires existing resources/config")
            resources = load_resources(config)
        elif not isinstance(resources, Resources):
            resources = load_resources(resources)
        from ..io.loading import canonical_genome_build

        if canonical_genome_build(resources.genome) != canonical_genome_build(genome):
            raise ValueError("configured resource build differs from genome")
        snp_vcf = resources.snp_vcf
        if snp_vcf is None or not Path(snp_vcf).is_file():
            raise ValueError("provide a SNP catalogue in resources.snp_vcf")
        tools = resolve_tools(["bcftools", "cellsnp-lite", "samtools"], resources.tools)
    if cellsnp_dir is not None:
        cellsnp_dir = Path(cellsnp_dir).resolve()
        if not cellsnp_dir.is_dir():
            raise ValueError("cellsnp_dir must be an existing count directory")
    out.mkdir(parents=True, exist_ok=resume)
    checkpoints = Checkpoints(out, resume=resume)
    software = software_identity()
    manifest = out / "collection.json"
    status = dict(
        status="validating",
        software=software,
        genome=genome,
        workspace=dict(path=str(out), retained=True),
        cells=len(expression.cells),
        genes=len(expression.genes),
        expression=expression.provenance(),
        chromosomes=list(chroms),
        counting_source="cellsnp-lite"
        if bam is not None
        else "imported"
        if dual
        else None,
        counting_settings=asdict(options) if bam is not None else None,
        phasing_source="supplied" if phased_vcf is not None else None,
        inputs={
            "bam": str(bam) if bam is not None else None,
            "cellsnp_dir": str(cellsnp_dir) if cellsnp_dir else None,
            "phased_vcf": str(phased_vcf) if phased_vcf else None,
            "snp_vcf": str(snp_vcf) if snp_vcf else None,
        },
    )
    # Write progress before hashing a potentially very large alignment input.
    if not resume:
        atomic_json(manifest, status)
    try:
        identity = dict(
            implementation=2,
            expression=expression.provenance()["sha256"],
            genome=genome,
            options=asdict(options),
            phase=checkpoints.identity(phased_vcf) if phased_vcf else None,
            tools={k: checkpoints.identity(p) for k, p in tools.items()},
        )
        if bam is not None:
            from ..io.fs import find_bam_index

            index = find_bam_index(bam)
            if index is None:
                raise ValueError("dual evidence requires an indexed BAM")
            identity["counts"] = dict(
                bam=checkpoints.identity(bam),
                index=checkpoints.identity(index),
                sites=checkpoints.identity(snp_vcf),
            )
        elif cellsnp_dir is not None:
            identity["counts"] = checkpoints.directory_identity(cellsnp_dir)
        checkpoints.begin(identity, software=software)
        artifact = out / "cell_evidence.h5"
        if artifact.exists():
            return PreparedCellEvidence.load(artifact)
        (out / "cell_barcodes.txt").write_text("\n".join(expression.cells) + "\n")
        logs = out / "logs" / uuid4().hex
        logs.mkdir(parents=True)
        run = Commands(tools, logs)
        status.update(
            status="counting" if bam is not None else "assembling",
            input_identity=identity,
            commands=run.history,
            checkpoints=checkpoints.events,
            checkpoint_software=checkpoints.producers,
        )
        atomic_json(manifest, status)
        loaded_measured = None
        if bam is not None:

            def count(work):
                nonlocal loaded_measured
                count_alleles(
                    run,
                    work,
                    bam=bam,
                    cell_file=out / "cell_barcodes.txt",
                    snp_vcf=snp_vcf,
                    chromosomes=chroms,
                    threads=options.threads,
                    options=options,
                )
                loaded_measured = MeasuredAlleles.from_cellsnp(
                    work / "cellsnp", cell_ids=expression.cells
                )

            stage, _ = checkpoints.run("counting", stage_key("counting"), count)
            cellsnp_dir = stage / "cellsnp"
        measured = (
            loaded_measured
            if loaded_measured is not None
            else (
                MeasuredAlleles.from_cellsnp(cellsnp_dir, cell_ids=expression.cells)
                if dual
                else None
            )
        )
        derived = (
            measured.derive(phased_vcf, chromosomes=chroms, allow_empty=True)
            if phased_vcf
            else None
        )
        status.update(
            status="complete",
            measured_variants=len(measured.records) if measured else 0,
            derived_variants=len(derived.source_rows) if derived else 0,
        )
        result = PreparedCellEvidence(
            expression, measured, derived, status, genome, out if persist else None
        )
        if persist:
            result.cell_qc().to_csv(out / "cell_qc.tsv", sep="\t", index=False)
            result.write(artifact)
            atomic_json(manifest, status)
        LOG.info(
            "Collected %s evidence for %s cells", result.kind, len(result.cell_ids)
        )
        return result
    except Exception as exc:
        # A rejected resume must not damage an existing completed run's audit.
        if not resume or not (out / "cell_evidence.h5").exists():
            atomic_json(manifest, {**status, "status": "failed", "error": str(exc)})
        raise
