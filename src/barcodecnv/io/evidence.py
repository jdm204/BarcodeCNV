"""Evidence inputs and prepared scientific data; no implicit provisioning."""

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from io import StringIO
from pathlib import Path
from typing import ClassVar

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix

from ..prep.measured_alleles import DerivedAlleles, MeasuredAlleles
from ..prep.ploidy import PloidyEstimate
from ..prep.reference import FittedReference, PanelSummary, write_fit
from .bundle import CellBundle, read_bundle, write_bundle
from .data import Grid, Loci
from .expression import ExpressionInput


@dataclass(frozen=True)
class ResourceRequirements:
    kind: str
    assets: tuple[str, ...]
    tools: tuple[str, ...] = ()
    phasing_panels: bool = False


@dataclass(frozen=True)
class CountsEvidence:
    expression: ExpressionInput
    genome: str = "hg38"
    kind: ClassVar[str] = "counts"

    def __post_init__(self):
        if not isinstance(self.expression, ExpressionInput):
            raise TypeError("CountsEvidence requires an ExpressionInput")
        self.expression.cell_table(require_barcodes=True)
        if self.genome != "hg38":
            raise ValueError("currently supported genome: hg38")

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
        from .fs import find_bam_index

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

    @property
    def genome(self):
        return self.counts.genome

    @staticmethod
    def requirements():
        return ResourceRequirements(
            "dual",
            ("genes", "snp_vcf", "maps", "beagle_jar", "bref3_jar"),
            ("cellsnp-lite", "bcftools", "samtools", "java"),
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


class PreparedEvidence:
    """Common save/load boundary; concrete types determine available evidence."""

    def _write_provenance(self, path):
        from ..prep.preprocessing import write_json

        write_json(Path(path), self.provenance)

    def write(self, path):
        """Write a self-contained prepared snapshot, including any attached reference."""
        from .prepared_io import publish

        def payload(temporary):
            write_bundle(temporary, self.bundle)
            self._write_context(temporary)

        return publish(path, payload)

    def _write_context(self, path):
        with h5py.File(path, "a") as handle:
            if self.kind == "dual" and "allele_evidence" not in handle:
                from ..prep.measured_alleles import write_layers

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
    genome: str = "hg38"
    kind: ClassVar[str] = "counts"

    def __post_init__(self):
        self.provenance = deepcopy(self.provenance)
        if len(self.bundle.loci):
            raise ValueError("prepared counts evidence cannot contain allele loci")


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

    def combine(self, counts):
        from .loading import chromosome_key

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
        use_existing_order = locus_ranks == sorted(locus_ranks)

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
                from ..prep.preprocessing_io import variant_key

                keys = [variant_key(self.measured_alleles.records[i]) for i in rows]
                mismatch = (
                    tuple(k[0] for k in keys) != self.alleles.chromosomes
                    or not np.array_equal([k[1] for k in keys], self.alleles.positions)
                    or not np.array_equal(self.allele_derivation.het, self.alleles.het)
                )
                if (
                    not mismatch
                    and self.alleles.physical_transitions is None
                    and not self.provenance.get("paralogs", {}).get("snps_masked")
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
    bundle, *, kind=None, provenance=None, reference_fit=None, genome="hg38"
):
    kind = kind or ("dual" if len(bundle.loci) else "counts")
    counts = PreparedCountsEvidence(
        counts_component(bundle),
        reference_fit,
        (provenance or {}).get("counts", provenance or {}),
        genome=genome,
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
    counts = prepared.counts if isinstance(prepared, PreparedDualEvidence) else prepared
    updated_counts = replace(
        counts,
        provenance={**counts.provenance, "sex": sex_dict},
        output_directory=None,
    )
    if isinstance(prepared, PreparedDualEvidence):
        return replace(
            prepared,
            counts=updated_counts,
            output_directory=None,
            provenance={
                **prepared.provenance,
                "sex": sex_dict,
                "counts": updated_counts.provenance,
            },
        )
    return updated_counts


def cohort_self_reference(
    source, *, pseudocount: float = 0.05, sex_info=None
) -> dict[str, float]:
    """Build a barcode-balanced cohort self-reference gene fraction profile.

    Pools UMI counts and library sizes per barcode, computes regularized gene
    expression fractions ``(Y_{b,g} + pseudocount) / (L_b + pseudocount * G)``,
    averages equally across active barcodes (so no single dominant clone owns
    the baseline), and zeros unobserved cohort genes while preserving whole-assay
    library scale (capping total fraction at 1).

    When donor sex indicates ``chrY`` presence (``XY``), genes on ``chrYp`` +
    ``chrX_PAR1`` are anchored to the ``Yp``-intact barcode subset and genes on
    ``chrYq`` + ``chrX_PAR2`` are anchored to the ``Yq``-intact barcode subset
    so majority loss of Y (or ``Yp+PAR1`` deletion) is not inverted into a false
    gain.
    """
    from ..genome import sex_region_kind
    from ..prep.sex_chromosomes import (
        infer_donor_sex,
        resolve_sex_info,
    )

    if isinstance(source, PreparedEvidence):
        bundle = source.bundle
        if sex_info is None:
            sex_info = resolve_sex_info(source)
    elif isinstance(source, CellBundle):
        bundle = source
        if sex_info is None:
            sex_info = infer_donor_sex(bundle)
    else:
        raise TypeError("cohort_self_reference requires PreparedEvidence or CellBundle")
    if (
        isinstance(pseudocount, (bool, np.bool_))
        or not isinstance(pseudocount, (int, float, np.integer, np.floating))
        or not np.isfinite(pseudocount)
        or pseudocount < 0
    ):
        raise ValueError("pseudocount must be a finite nonnegative real number")

    gene_ids = list(bundle.gene_ids)
    n_genes = len(gene_ids)
    if n_genes == 0:
        raise ValueError("cohort_self_reference requires at least one gene")

    expr = bundle.expression
    b_labels = np.asarray(bundle.barcode_labels)
    uniq_bcs = list(bundle.barcodes)
    bc_to_idx = {bc: i for i, bc in enumerate(uniq_bcs)}
    cell_bc = np.array([bc_to_idx[bc] for bc in b_labels], dtype=np.int64)
    libs = np.asarray(bundle.libraries, dtype=np.float64)

    yp_intact = set(sex_info.yp_intact_barcodes) if sex_info.y_present else set()
    yq_intact = set(sex_info.yq_intact_barcodes) if sex_info.y_present else set()
    track_yp = bool(yp_intact)
    track_yq = bool(yq_intact)

    bc_frac_sum = np.zeros(n_genes, dtype=np.float64)
    yp_frac_sum = np.zeros(n_genes, dtype=np.float64) if track_yp else None
    yq_frac_sum = np.zeros(n_genes, dtype=np.float64) if track_yq else None
    n_active = 0
    n_yp = 0
    n_yq = 0
    for bi, bc in enumerate(uniq_bcs):
        cols = np.flatnonzero(cell_bc == bi)
        if not len(cols):
            continue
        lib_b = float(libs[cols].sum())
        if lib_b <= 0:
            continue
        cnt_b = np.asarray(expr[:, cols].sum(axis=1), dtype=np.float64).ravel()
        frac_b = (cnt_b + float(pseudocount)) / (lib_b + float(pseudocount) * n_genes)
        bc_frac_sum += frac_b
        n_active += 1
        if track_yp and bc in yp_intact:
            yp_frac_sum += frac_b
            n_yp += 1
        if track_yq and bc in yq_intact:
            yq_frac_sum += frac_b
            n_yq += 1
    if n_active == 0:
        raise ValueError("cohort_self_reference requires at least one active barcode")

    total_cnt = np.asarray(expr.sum(axis=1), dtype=np.float64).ravel()
    profile_arr = np.where(total_cnt > 0, bc_frac_sum / n_active, 0.0)

    if n_yp > 0 or n_yq > 0:
        chroms = np.asarray(bundle.grid.chrom)[bundle.gene_markers]
        starts, ends = bundle.gene_spans(dtype=np.float64)
        kinds = [sex_region_kind(c, s, e) for c, s, e in zip(chroms, starts, ends)]
        if n_yp > 0:
            yp_par1_mask = np.array(
                [k in ("chrYp", "chrX_PAR1") for k in kinds], dtype=bool
            )
            if np.any(yp_par1_mask):
                profile_arr[yp_par1_mask] = np.where(
                    total_cnt[yp_par1_mask] > 0,
                    yp_frac_sum[yp_par1_mask] / n_yp,
                    0.0,
                )
        if n_yq > 0:
            yq_par2_mask = np.array(
                [k in ("chrYq", "chrX_PAR2") for k in kinds], dtype=bool
            )
            if np.any(yq_par2_mask):
                profile_arr[yq_par2_mask] = np.where(
                    total_cnt[yq_par2_mask] > 0,
                    yq_frac_sum[yq_par2_mask] / n_yq,
                    0.0,
                )

    total_frac = float(profile_arr.sum())
    if total_frac <= 0:
        raise ValueError("cohort_self_reference found no positive gene counts")
    if total_frac > 1.0:
        profile_arr /= total_frac
    return {g: float(v) for g, v in zip(gene_ids, profile_arr) if v > 0}


def with_self_reference(prepared, *, pseudocount: float = 0.05, sex_info=None):
    """Return prepared evidence backed by its barcode-balanced cohort self-reference."""
    from ..prep.sex_chromosomes import resolve_sex_info

    if not isinstance(prepared, PreparedEvidence):
        raise TypeError("with_self_reference requires prepared evidence")
    if sex_info is None:
        sex_info = resolve_sex_info(prepared)
    fractions = cohort_self_reference(
        prepared, pseudocount=pseudocount, sex_info=sex_info
    )
    counts = prepared.counts if isinstance(prepared, PreparedDualEvidence) else prepared
    values = [fractions.get(g, 0.0) for g in counts.bundle.gene_ids]
    context = {**counts.provenance}
    context["sex"] = sex_info.to_dict()
    # Preserve any prior external reference so downstream clonal HMMs can still
    # shrink it against NB-inverted detection even after self-ref fallback.
    if "original_external_reference" not in context:
        prev_ref = counts.provenance.get("reference")
        prev_is_self = (
            isinstance(prev_ref, dict)
            and prev_ref.get("kind") == "cohort_self_reference"
        )
        if not prev_is_self and float(counts.bundle.reference_fractions.sum()) > 0:
            prev_profile = {
                g: float(v)
                for g, v in zip(
                    counts.bundle.gene_ids, counts.bundle.reference_fractions
                )
                if float(v) > 0
            }
            context["original_external_reference"] = {
                "source": (
                    prev_ref.get("source") if isinstance(prev_ref, dict) else None
                ),
                "profile": prev_profile,
            }
    context["reference"] = {
        "source": "cohort_self_reference",
        "kind": "cohort_self_reference",
        "pseudocount": float(pseudocount),
        "profile": fractions,
    }
    updated = replace(
        counts,
        bundle=replace(counts.bundle, reference_fractions=values),
        reference_fit=None,
        provenance=context,
        output_directory=None,
    )
    if isinstance(prepared, PreparedDualEvidence):
        dual_prov = {
            **prepared.provenance,
            "sex": sex_info.to_dict(),
            "reference": context["reference"],
            "counts": updated.provenance,
        }
        if "original_external_reference" in context:
            dual_prov["original_external_reference"] = context[
                "original_external_reference"
            ]
        return replace(
            prepared,
            counts=updated,
            output_directory=None,
            provenance=dual_prov,
        )
    return updated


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
    from .loading import canonical_gene, canonical_genes

    collapse_map = (provenance or {}).get("paralogs", {}).get("clusters", {}) or {}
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
    from ..prep.reference import resolve_reference
    from .loading import reference_fractions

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
    counts = prepared.counts if isinstance(prepared, PreparedDualEvidence) else prepared
    projected = project_reference_fractions(
        fractions, counts.bundle.gene_ids, counts.provenance
    )
    values = [projected.get(g, 0.0) for g in counts.bundle.gene_ids]
    if not any(values):
        raise ValueError("no prepared genes have positive reference fractions")
    context = {
        k: v for k, v in counts.provenance.items() if k != "original_external_reference"
    }
    context["reference"] = {
        "source": str(Path(reference).expanduser().resolve())
        if isinstance(reference, (str, Path))
        else None,
        "profile": fractions,
    }
    updated = replace(
        counts,
        bundle=replace(counts.bundle, reference_fractions=values),
        reference_fit=fitted,
        provenance=context,
        output_directory=None,
    )
    if isinstance(prepared, PreparedDualEvidence):
        dual_prov = {
            k: v
            for k, v in prepared.provenance.items()
            if k != "original_external_reference"
        }
        dual_prov["reference"] = context["reference"]
        dual_prov["counts"] = updated.provenance
        return replace(
            prepared,
            counts=updated,
            output_directory=None,
            provenance=dual_prov,
        )
    return updated


def load_prepared(path, *, require_versioned=False):
    """Load and verify prepared evidence; optionally reject legacy count bundles."""
    path = Path(path)
    if path.is_dir():
        path = path / "prepared.h5"
    fitted = None
    ploidy = None
    with h5py.File(path) as handle:
        from .prepared_io import verify

        if not verify(handle) and require_versioned:
            raise ValueError("legacy bundle has no complete prepared-artifact envelope")
        from ..prep.measured_alleles import read_layers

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
        genome = handle.attrs.get("genome", "hg38")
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
