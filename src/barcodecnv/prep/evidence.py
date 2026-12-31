"""Evidence inputs and prepared scientific data; no implicit provisioning."""

import json
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from io import StringIO
from pathlib import Path
from typing import ClassVar

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix

from ..core.genome import (
    DEFAULT_GENOME,
    canonical_genome_build,
    get_genome,
    normalize_chromosome,
)
from ..core.provenance import (
    ParalogProvenance,
    ReferenceProvenance,
    SexProvenance,
    extract_provenance_mapping,
)
from ..io.bundle import CellBundle, read_bundle, write_bundle
from ..io.data import Grid, Loci
from ..io.expression import ExpressionInput
from ..io.fs import atomic_json
from .allele_counting import ALLELE_COUNTER
from .measured_alleles import DerivedAlleles, MeasuredAlleles
from .ploidy import PloidyEstimate
from .reference import FittedReference, PanelSummary, write_fit

_UNSET = object()


@dataclass(frozen=True)
class ResourceRequirements:
    kind: str
    assets: tuple[str, ...]
    tools: tuple[str, ...] = ()
    phasing_panels: bool = False


@dataclass(frozen=True)
class CountsEvidence:
    expression: ExpressionInput
    genome: str = DEFAULT_GENOME
    kind: ClassVar[str] = "counts"

    def __post_init__(self):
        if not isinstance(self.expression, ExpressionInput):
            raise TypeError("CountsEvidence requires an ExpressionInput")
        self.expression.cell_table(require_barcodes=True)
        spec = get_genome(self.genome)
        object.__setattr__(self, "genome", spec.name)

    @staticmethod
    def requirements():
        return ResourceRequirements("counts", ("genes",))

    def fingerprint(self):
        return {
            "genome": self.genome,
            "expression": self.expression.provenance()["sha256"],
        }


@dataclass(frozen=True)
class BamSource:
    path: Path

    def __post_init__(self):
        object.__setattr__(self, "path", Path(self.path).expanduser().resolve())

    def validate(self):
        from ..io.fs import find_bam_index

        if not self.path.is_file() or find_bam_index(self.path) is None:
            raise ValueError("dual evidence requires an indexed BAM")


@dataclass(frozen=True)
class DualEvidence:
    counts: CountsEvidence
    alignment: BamSource
    kind: ClassVar[str] = "dual"

    def __post_init__(self):
        if not isinstance(self.counts, CountsEvidence) or not isinstance(
            self.alignment, BamSource
        ):
            raise TypeError("DualEvidence requires CountsEvidence and BamSource")
        get_genome(self.counts.genome, dual_only=True)

    @property
    def genome(self):
        return self.counts.genome

    @staticmethod
    def requirements():
        return ResourceRequirements(
            "dual",
            ("genes", "snp_vcf", "maps", "beagle_jar", "bref3_jar"),
            (ALLELE_COUNTER, "bcftools", "java"),
            True,
        )


def counts_component(bundle):
    """Extract a gene-only coordinate grid, retaining owned count data and unoccupied bins."""
    n_grid = len(bundle.grid)
    gene_set = set(int(i) for i in bundle.gene_markers)
    snp_only = set(int(i) for i in bundle.loci.marker) - gene_set
    if not snp_only:
        return replace(
            bundle,
            loci=Loci([], [], []),
            het=np.array([]),
            h1=csc_matrix((0, len(bundle.cell_ids))),
            h2=csc_matrix((0, len(bundle.cell_ids))),
        )
    keep = np.array([i for i in range(n_grid) if i not in snp_only], dtype=np.int64)
    remap = np.full(n_grid, -1, dtype=np.int64)
    remap[keep] = np.arange(len(keep), dtype=np.int64)
    return replace(
        bundle,
        grid=Grid(
            tuple(bundle.grid.chrom[i] for i in keep),
            bundle.grid.start[keep],
            bundle.grid.end[keep],
        ),
        gene_markers=remap[bundle.gene_markers],
        loci=Loci([], [], []),
        het=np.array([]),
        h1=csc_matrix((0, len(bundle.cell_ids))),
        h2=csc_matrix((0, len(bundle.cell_ids))),
    )


def is_self_referenced_prepared(prepared) -> bool:
    """Return True when ``prepared`` provenance records a cohort self-reference."""
    if isinstance(prepared, PreparedEvidence):
        return prepared.is_self_referenced
    ref = ReferenceProvenance.from_dict(
        extract_provenance_mapping(prepared, "reference")
    )
    return bool(ref is not None and ref.is_self_reference)


class PreparedEvidence:
    """Common save/load boundary; concrete types determine available evidence."""

    @property
    def counts_evidence(self):
        return self.counts if isinstance(self, PreparedDualEvidence) else self

    def to_expression(self, *, cells=None) -> ExpressionInput:
        """Export unpooled counts with original library sizes and gene-collapse metadata."""
        bundle = self.counts_evidence.bundle
        metadata = {"genome": self.genome}
        paralogs = self.paralog_provenance
        if paralogs is not None:
            metadata["paralogs_collapsed"] = paralogs.counts_collapsed
            if paralogs.has_clusters:
                metadata["paralog_clusters"] = {
                    str(rep): list(members)
                    for rep, members in paralogs.clusters.items()
                }
        ids = bundle.cell_ids if cells is None else tuple(cells)
        index = (
            slice(None) if cells is None else pd.Index(bundle.cell_ids).get_indexer(ids)
        )
        if cells is not None and np.any(index < 0):
            raise ValueError("selected cells are missing from prepared expression")
        return ExpressionInput(
            bundle.expression[:, index] if cells is not None else bundle.expression,
            bundle.gene_ids,
            ids,
            bundle.libraries[index],
            tuple(np.asarray(bundle.barcode_labels, dtype=object)[index]),
            metadata,
        )

    @property
    def reference_provenance(self) -> ReferenceProvenance | None:
        return ReferenceProvenance.from_dict(
            extract_provenance_mapping(self, "reference")
        )

    @property
    def original_external_reference(self) -> ReferenceProvenance | None:
        return ReferenceProvenance.from_dict(
            extract_provenance_mapping(self, "original_external_reference")
        )

    @property
    def paralog_provenance(self) -> ParalogProvenance | None:
        return ParalogProvenance.from_dict(extract_provenance_mapping(self, "paralogs"))

    @property
    def sex_provenance(self) -> SexProvenance | None:
        return SexProvenance.from_dict(extract_provenance_mapping(self, "sex"))

    @property
    def is_self_referenced(self) -> bool:
        """True when provenance records a cohort self-reference."""
        ref = self.reference_provenance
        return bool(ref is not None and ref.is_self_reference)

    def _update_provenance(
        self,
        *,
        shared: Mapping[str, object] | None = None,
        counts_only: Mapping[str, object] | None = None,
        dual_only: Mapping[str, object] | None = None,
        remove_keys: Iterable[str] = (),
        bundle: CellBundle | None = None,
        reference_fit=_UNSET,
        alleles=None,
        ploidy=_UNSET,
        clear_output_directory: bool = True,
    ):
        """Return a copy of prepared evidence with synchronized counts/dual provenance."""
        counts = self.counts_evidence
        remove_tuple = tuple(remove_keys)
        counts_changed = bool(
            shared
            or counts_only
            or any(k in counts.provenance for k in remove_tuple)
            or bundle is not None
            or reference_fit is not _UNSET
        )
        if counts_changed:
            counts_prov = deepcopy(counts.provenance)
            for k in remove_tuple:
                counts_prov.pop(k, None)
            if shared:
                counts_prov.update(deepcopy(dict(shared)))
            if counts_only:
                counts_prov.update(deepcopy(dict(counts_only)))
            counts_updates: dict[str, object] = {"provenance": counts_prov}
            if bundle is not None:
                counts_updates["bundle"] = bundle
            if reference_fit is not _UNSET:
                counts_updates["reference_fit"] = reference_fit
            if clear_output_directory:
                counts_updates["output_directory"] = None
            updated_counts = replace(counts, **counts_updates)
        else:
            updated_counts = counts

        if isinstance(self, PreparedDualEvidence):
            dual_prov = deepcopy(self.provenance)
            for k in remove_tuple:
                dual_prov.pop(k, None)
            if shared:
                dual_prov.update(deepcopy(dict(shared)))
            if dual_only:
                dual_prov.update(deepcopy(dict(dual_only)))
            if counts_changed or isinstance(dual_prov.get("counts"), Mapping):
                dual_prov["counts"] = deepcopy(updated_counts.provenance)
            dual_updates: dict[str, object] = {
                "counts": updated_counts,
                "provenance": dual_prov,
            }
            if alleles is not None:
                dual_updates["alleles"] = alleles
            if ploidy is not _UNSET:
                dual_updates["ploidy"] = ploidy
            if clear_output_directory:
                dual_updates["output_directory"] = None
            return replace(self, **dual_updates)
        return updated_counts

    def _write_provenance(self, path):
        atomic_json(Path(path), self.provenance, allow_nan=True)

    def write(self, path):
        """Write a self-contained prepared snapshot, including any attached reference."""
        from ..io.prepared_io import publish

        def payload(temporary):
            write_bundle(temporary, self.bundle)
            self._write_context(temporary)

        return publish(path, payload)

    def _write_context(self, path):
        with h5py.File(path, "a") as handle:
            if self.kind == "dual" and "allele_evidence" not in handle:
                from .measured_alleles import write_layers

                write_layers(handle, self.measured_alleles, self.allele_derivation)
            handle.attrs["evidence_kind"] = self.kind
            handle.attrs["genome"] = self.genome
            handle.create_dataset(
                "preparation_provenance",
                data=json.dumps(self.provenance, allow_nan=False),
            )
            if self.kind == "dual" and self.ploidy is not None:
                group = handle.create_group("ploidy")
                group.create_dataset(
                    "metadata", data=json.dumps(self.ploidy.metadata, allow_nan=False)
                )
                for key in ("observations", "bins"):
                    group.create_dataset(
                        key,
                        data=getattr(self.ploidy, key).to_json(
                            orient="table", index=False, double_precision=15
                        ),
                    )
            if self.reference_fit is not None:
                fit = self.reference_fit
                panel = fit.panel
                group = handle.create_group("fitted_reference")
                for key in (
                    "id",
                    "genome",
                    "annotation",
                    "profiles",
                    "provenance",
                ):
                    group.create_dataset(
                        key, data=json.dumps(getattr(panel, key), allow_nan=False)
                    )
                group.create_dataset(
                    "metadata", data=panel.metadata.to_json(orient="table", index=False)
                )
                for key in ("profile", "weights", "audit"):
                    group.create_dataset(
                        key, data=json.dumps(getattr(fit, key), allow_nan=False)
                    )

    def save(self, out):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
        if self.reference_fit is not None:
            write_fit(out / "reference_fit", self.reference_fit)
        self._write_provenance(out / "preprocessing.json")
        if self.kind == "dual" and self.ploidy is not None:
            self.ploidy.save(out / "ploidy")
        if (
            self.kind == "dual"
            and self.measured_alleles is not None
            and self.allele_derivation is not None
        ):
            self.measured_alleles.cell_qc(self.allele_derivation).to_csv(
                out / "allele_cell_qc.tsv", sep="\t", index=False
            )
        self.write(out / "prepared.h5")
        self.output_directory = out
        return out


@dataclass
class PreparedCountsEvidence(PreparedEvidence):
    bundle: CellBundle
    reference_fit: FittedReference | None = None
    provenance: dict = field(default_factory=dict)
    output_directory: Path | None = None
    genome: str = DEFAULT_GENOME
    kind: ClassVar[str] = "counts"

    def __post_init__(self):
        self.genome = canonical_genome_build(self.genome)
        self.provenance = deepcopy(self.provenance)
        if len(self.bundle.loci):
            raise ValueError("prepared counts evidence cannot contain allele loci")
        primary = self.bundle.primary_counts(self.genome)
        if primary is not self.bundle:
            excluded = set(self.bundle.gene_ids) - set(primary.gene_ids)
            self.provenance["nonprimary_features"] = sorted(
                excluded | set(self.provenance.get("nonprimary_features", ()))
            )
            self.bundle = primary


@dataclass(frozen=True)
class AlleleObservations:
    """Observed alleles and their coordinates; inferred phase is a model result."""

    cell_ids: tuple[str, ...]
    chromosomes: tuple[str, ...]
    positions: np.ndarray
    genetic_cm: np.ndarray
    h1: csc_matrix
    h2: csc_matrix
    het: np.ndarray
    physical_transitions: np.ndarray | None = None

    def __post_init__(self):
        for name in ("positions", "genetic_cm", "het"):
            value = np.array(getattr(self, name), copy=True)
            value.flags.writeable = False
            object.__setattr__(self, name, value)
        for name in ("h1", "h2"):
            value = csc_matrix(getattr(self, name), copy=True)
            for array in (value.data, value.indices, value.indptr):
                array.flags.writeable = False
            object.__setattr__(self, name, value)
        n = len(self.positions)
        if any(
            len(getattr(self, k)) != n for k in ("chromosomes", "genetic_cm", "het")
        ) or any(
            getattr(self, k).shape != (n, len(self.cell_ids)) for k in ("h1", "h2")
        ):
            raise ValueError("allele observation axes disagree")
        if self.physical_transitions is not None:
            pt = np.array(self.physical_transitions, dtype=float, copy=True)
            if pt.shape != (max(0, n - 1), 2, 2):
                raise ValueError("physical phase transition axes disagree")
            pt.flags.writeable = False
            object.__setattr__(self, "physical_transitions", pt)

    @classmethod
    def from_bundle(cls, bundle):
        return cls(
            bundle.cell_ids,
            tuple(bundle.grid.chrom[i] for i in bundle.loci.marker),
            bundle.loci.position,
            bundle.loci.genetic_cm,
            bundle.h1,
            bundle.h2,
            bundle.het,
            bundle.loci.physical_transitions,
        )

    def primary_only(self, genome):
        allowed = get_genome(genome).primary_chromosomes
        if all(normalize_chromosome(c) in allowed for c in set(self.chromosomes)):
            return self
        rows = np.flatnonzero(
            [normalize_chromosome(c) in allowed for c in self.chromosomes]
        )
        transitions = self.physical_transitions
        if transitions is not None:
            transitions = transitions[rows[:-1]]
            # Removing entire contigs only creates gaps between chromosomes.
            transitions[np.diff(rows) != 1] = -np.log(2.0)
        return replace(
            self,
            chromosomes=tuple(self.chromosomes[i] for i in rows),
            positions=self.positions[rows],
            genetic_cm=self.genetic_cm[rows],
            h1=self.h1[rows],
            h2=self.h2[rows],
            het=self.het[rows],
            physical_transitions=transitions,
        )

    def combine(self, counts):
        from ..io.loading import chromosome_key

        if self.cell_ids != counts.cell_ids:
            raise ValueError("allele and count evidence cell axes differ")
        grid_keys = [
            (counts.grid.chrom[i], int(counts.grid.start[i]), int(counts.grid.end[i]))
            for i in range(len(counts.grid))
        ]
        gene_keys = [grid_keys[int(i)] for i in counts.gene_markers]
        snp_keys = [
            (c, int(p), int(p)) for c, p in zip(self.chromosomes, self.positions)
        ]
        # Preserve the existing contig order when compatible with locus order
        # (so valid non-canonical contig orders like ("chr2", "chr1") round-trip
        # without breaking non-decreasing Loci marker order); otherwise fall back
        # to canonical chromosome_key ordering.
        counts_chroms = list(dict.fromkeys(counts.grid.chrom))
        locus_chroms = list(dict.fromkeys(self.chromosomes))
        combined_order = list(counts_chroms) + [
            c for c in locus_chroms if c not in set(counts_chroms)
        ]
        rank_map = {c: i for i, c in enumerate(combined_order)}
        locus_ranks = [rank_map[c] for c in locus_chroms]
        is_canonical = counts_chroms == sorted(counts_chroms, key=chromosome_key)
        use_existing_order = (not is_canonical) and (locus_ranks == sorted(locus_ranks))

        def _sort_key(k):
            return (
                rank_map[k[0]] if use_existing_order else chromosome_key(k[0]),
                k[1],
                k[2],
            )

        keys = sorted(set(grid_keys + snp_keys), key=_sort_key)
        # Preserve interval grids too: a SNP inside a gene interval shares its marker.
        merged, index = [], {}
        for key in keys:
            chrom, start, end = key
            if merged and chrom == merged[-1][0] and start <= merged[-1][2]:
                merged[-1] = (chrom, merged[-1][1], max(end, merged[-1][2]))
            else:
                merged.append(key)
            index[key] = len(merged) - 1
        keys = merged
        return replace(
            counts,
            grid=Grid(
                tuple(k[0] for k in keys), [k[1] for k in keys], [k[2] for k in keys]
            ),
            gene_markers=np.array([index[k] for k in gene_keys]),
            loci=Loci(
                [index[k] for k in snp_keys],
                self.positions,
                self.genetic_cm,
                physical_transitions=self.physical_transitions,
            ),
            h1=self.h1,
            h2=self.h2,
            het=self.het,
        )


@dataclass
class PreparedDualEvidence(PreparedEvidence):
    counts: PreparedCountsEvidence
    alleles: AlleleObservations
    provenance: dict = field(default_factory=dict)
    output_directory: Path | None = None
    ploidy: PloidyEstimate | None = None
    measured_alleles: MeasuredAlleles | None = None
    allele_derivation: DerivedAlleles | None = None
    kind: ClassVar[str] = "dual"
    _bundle: CellBundle = field(init=False, repr=False)

    def __post_init__(self):
        spec = get_genome(self.counts.genome, dual_only=True)
        primary = self.alleles.primary_only(spec)
        if primary is not self.alleles and self.allele_derivation is not None:
            raise ValueError(
                "nonprimary loci in derived allele records, re-run preprocessing"
            )
        self.alleles = primary
        self.provenance = deepcopy(self.provenance)
        if self.measured_alleles is not None:
            if self.measured_alleles.cell_ids != self.counts.bundle.cell_ids:
                raise ValueError("measured allele and expression cell axes differ")
            if self.allele_derivation is not None:
                rows = self.allele_derivation.source_rows
                if len(rows) != len(self.alleles.positions) or np.any(
                    rows >= len(self.measured_alleles.records)
                ):
                    raise ValueError("derived and prepared allele axes disagree")
                from .preprocessing_io import variant_key

                keys = [variant_key(self.measured_alleles.records[i]) for i in rows]
                mismatch = (
                    tuple(k[0] for k in keys) != self.alleles.chromosomes
                    or not np.array_equal([k[1] for k in keys], self.alleles.positions)
                    or not np.array_equal(self.allele_derivation.het, self.alleles.het)
                )
                par_prov = ParalogProvenance.from_dict(self.provenance.get("paralogs"))
                if (
                    not mismatch
                    and self.alleles.physical_transitions is None
                    and not (par_prov is not None and par_prov.snps_masked)
                ):
                    h1, h2 = self.allele_derivation.haplotype_counts(
                        self.measured_alleles
                    )
                    mismatch = bool(
                        (h1 != self.alleles.h1).nnz or (h2 != self.alleles.h2).nnz
                    )
                if mismatch:
                    raise ValueError(
                        "derived decisions disagree with prepared allele view"
                    )
        elif self.allele_derivation is not None:
            raise ValueError("allele derivation requires measured evidence")
        self._bundle = self.alleles.combine(self.counts.bundle)

    @property
    def bundle(self):
        return self._bundle

    @property
    def reference_fit(self):
        return self.counts.reference_fit

    @property
    def genome(self):
        return self.counts.genome


def prepared_from_bundle(
    bundle, *, kind=None, provenance=None, reference_fit=None, genome=DEFAULT_GENOME
):
    kind = kind or ("dual" if len(bundle.loci) else "counts")
    counts = PreparedCountsEvidence(
        counts_component(bundle),
        reference_fit,
        (provenance or {}).get("counts", provenance or {}),
        genome=genome,
    )
    # A saved cohort profile depends on *individual* barcode exposures.
    # Conditioning its average on retained genes would weight barcodes differently.
    if (
        len(counts.bundle.gene_ids) != len(bundle.gene_ids)
        and counts.is_self_referenced
    ):
        previous = counts.reference_provenance.pseudocount
        counts = with_self_reference(
            counts, pseudocount=0.05 if previous is None else previous
        )
    if kind == "counts":
        if len(bundle.loci):
            raise ValueError("counts evidence file contains allele loci")
        return counts
    if kind != "dual":
        raise ValueError("unknown evidence kind")
    return PreparedDualEvidence(
        counts, AlleleObservations.from_bundle(bundle), provenance or {}
    )


def with_sex_info(prepared, sex_info):
    """Attach a resolved SexInference record to prepared provenance."""
    if not isinstance(prepared, PreparedEvidence):
        raise TypeError("with_sex_info requires prepared evidence")
    sex_dict = sex_info.to_dict() if hasattr(sex_info, "to_dict") else dict(sex_info)
    return prepared._update_provenance(shared={"sex": sex_dict})


def cohort_self_reference(
    source, *, pseudocount: float = 0.05, sex_info=None, genome=None
) -> dict[str, float]:
    """Re-export of ``barcodecnv.prep.reference.cohort_self_reference``."""
    from .reference import cohort_self_reference as _cohort_self_reference

    return _cohort_self_reference(
        source, pseudocount=pseudocount, sex_info=sex_info, genome=genome
    )


def with_self_reference(prepared, *, pseudocount: float = 0.05, sex_info=None):
    """Return prepared evidence backed by its barcode-balanced cohort self-reference."""
    from .sex_chromosomes import resolve_sex_info

    if not isinstance(prepared, PreparedEvidence):
        raise TypeError("with_self_reference requires prepared evidence")
    if sex_info is None:
        sex_info = resolve_sex_info(prepared)
    fractions = cohort_self_reference(
        prepared, pseudocount=pseudocount, sex_info=sex_info
    )
    counts = prepared.counts_evidence
    values = [fractions.get(g, 0.0) for g in counts.bundle.gene_ids]
    shared: dict[str, object] = {
        "sex": sex_info.to_dict(),
        "reference": ReferenceProvenance(
            source="cohort_self_reference",
            kind="cohort_self_reference",
            pseudocount=float(pseudocount),
            profile=fractions,
        ).to_dict(),
    }
    # Preserve any prior external reference so downstream clonal HMMs can still
    # shrink it against NB-inverted detection even after self-ref fallback.
    if "original_external_reference" not in counts.provenance:
        prev_ref = counts.reference_provenance
        prev_is_self = prev_ref is not None and prev_ref.is_self_reference
        if not prev_is_self and float(counts.bundle.reference_fractions.sum()) > 0:
            prev_profile = {
                g: float(v)
                for g, v in zip(
                    counts.bundle.gene_ids, counts.bundle.reference_fractions
                )
                if float(v) > 0
            }
            shared["original_external_reference"] = ReferenceProvenance(
                source=prev_ref.source if prev_ref is not None else None,
                profile=prev_profile,
            ).to_dict()
    return prepared._update_provenance(
        shared=shared,
        bundle=replace(counts.bundle, reference_fractions=values),
        reference_fit=None,
    )


def project_reference_fractions(
    fractions: Mapping[str, float],
    gene_ids,
    provenance: Mapping | None = None,
) -> dict[str, float]:
    """Project an external gene reference map onto ``gene_ids``.

    When ``provenance["paralogs"]["clusters"]`` records collapsed tandem-paralog
    clusters, reference fractions of all members in each cluster are summed onto
    the cluster representative. Uses the Ensembl-specific ``canonical_genes``
    version-stripping rule (preserving ``_PAR_Y`` suffixes and literal dotted
    gene symbols, and rejecting ambiguous versioned keys), and is idempotent on
    already-projected maps.
    """
    from ..io.loading import canonical_gene, canonical_genes, primary_fractions

    par_prov = ParalogProvenance.from_dict(
        provenance.get("paralogs") if isinstance(provenance, Mapping) else None
    )
    collapse_map = par_prov.clusters if par_prov is not None else {}
    alias_map = (provenance or {}).get("gene_name_aliases") or {}
    raw_keys = list(fractions.keys())
    canon_keys = canonical_genes(raw_keys)
    canon_lookup: dict[str, float] = {}
    for rk, ck in zip(raw_keys, canon_keys):
        val = float(fractions[rk])
        if not np.isfinite(val) or val < 0.0:
            raise ValueError(
                f"reference fraction for {rk!r} must be finite and nonnegative, "
                f"got {fractions[rk]!r}"
            )
        canon_lookup[ck] = val

    canon_lookup = primary_fractions(
        canon_lookup, (provenance or {}).get("nonprimary_features", ())
    )

    def _lookup_one(gid: str) -> float:
        ck = canonical_gene(gid)
        val = canon_lookup.get(ck)
        if val is not None:
            return val
        alias = alias_map.get(gid) or alias_map.get(ck)
        if alias:
            return canon_lookup.get(canonical_gene(alias), 0.0)
        return 0.0

    projected: dict[str, float] = {}
    for g in gene_ids:
        members = collapse_map.get(g)
        if members:
            val = sum(_lookup_one(m) for m in members)
        else:
            val = _lookup_one(g)
        if val > 0.0:
            projected[str(g)] = float(val)
    return projected


def with_reference(prepared, reference):
    """Return independent evidence with a fitted/profile reference attached.

    Measurements, gene/SNP axes and preparation identity are preserved. Missing
    or zero reference genes contribute no depth likelihood, but remain available
    for discovery. Accept ``"self"`` (barcode-balanced cohort self-reference),
    a FittedReference, profile mapping or profile file.
    This operation does not provision resources, fit models or write files.
    """
    from ..io.loading import reference_fractions
    from .reference import resolve_reference

    if not isinstance(prepared, PreparedEvidence):
        raise TypeError("with_reference requires prepared evidence")
    if reference is None:
        raise ValueError("a reference is required")
    if isinstance(reference, str) and reference == "self":
        return with_self_reference(prepared)
    profile, fitted = resolve_reference(
        None, None, reference=reference, genome=prepared.genome
    )
    fractions = reference_fractions(profile)
    counts = prepared.counts_evidence
    projected = project_reference_fractions(
        fractions, counts.bundle.gene_ids, counts.provenance
    )
    values = [projected.get(g, 0.0) for g in counts.bundle.gene_ids]
    if not any(values):
        raise ValueError("no prepared genes have positive reference fractions")
    ref_prov = ReferenceProvenance(
        source=(
            str(Path(reference).expanduser().resolve())
            if isinstance(reference, (str, Path))
            else None
        ),
        profile=fractions,
    ).to_dict()
    return prepared._update_provenance(
        shared={"reference": ref_prov},
        remove_keys=("original_external_reference",),
        bundle=replace(counts.bundle, reference_fractions=values),
        reference_fit=fitted,
    )


def load_prepared(path, *, require_versioned=False):
    """Load and verify prepared evidence; optionally reject legacy count bundles."""
    path = Path(path)
    if path.is_dir():
        path = path / "prepared.h5"
    fitted = None
    ploidy = None
    with h5py.File(path) as handle:
        from ..io.prepared_io import verify

        if not verify(handle) and require_versioned:
            raise ValueError("legacy bundle has no complete prepared-artifact envelope")
        from .measured_alleles import read_layers

        measured, derivation = read_layers(handle)
        if "ploidy" in handle:
            group = handle["ploidy"]
            ploidy = PloidyEstimate(
                *(
                    pd.read_json(StringIO(group[k].asstr()[()]), orient="table")
                    for k in ("observations", "bins")
                ),
                json.loads(group["metadata"].asstr()[()]),
            )
        if "fitted_reference" in handle:
            group = handle["fitted_reference"]
            fields = {
                k: json.loads(group[k].asstr()[()])
                for k in (
                    "id",
                    "genome",
                    "annotation",
                    "profiles",
                    "provenance",
                )
            }
            fields["profiles"] = tuple(fields["profiles"])
            panel = PanelSummary(
                **fields,
                metadata=pd.read_json(
                    StringIO(group["metadata"].asstr()[()]), orient="table"
                ),
            )
            fitted = FittedReference(
                panel,
                **{
                    k: json.loads(group[k].asstr()[()])
                    for k in ("profile", "weights", "audit")
                },
            )
        kind = handle.attrs.get("evidence_kind")
        genome = handle.attrs.get("genome", DEFAULT_GENOME)
        provenance = (
            json.loads(handle["preparation_provenance"].asstr()[()])
            if "preparation_provenance" in handle
            else {}
        )
    result = prepared_from_bundle(
        read_bundle(path),
        kind=kind,
        provenance=provenance,
        genome=genome,
        reference_fit=fitted,
    )

    if isinstance(result, PreparedDualEvidence):
        result = replace(
            result,
            ploidy=ploidy,
            measured_alleles=measured,
            allele_derivation=derivation,
        )
    return result
