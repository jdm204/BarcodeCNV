"""Original gene intervals for allele evidence, independent of RNA row collapsing."""

from dataclasses import dataclass

import numpy as np

from ..core.genome import allele_intervals


def removed_gene_spans(prepared):
    provenance = prepared.counts_evidence.paralog_provenance
    return provenance.removed_gene_spans if provenance else {}


@dataclass(frozen=True)
class AlleleGenes:
    names: np.ndarray
    chroms: np.ndarray
    starts: np.ndarray
    ends: np.ndarray

    @classmethod
    def from_prepared(cls, prepared):
        return cls.from_bundle(prepared.bundle, removed_gene_spans(prepared))

    @classmethod
    def from_bundle(cls, bundle, removed=None):
        if bundle.gene_starts is None or bundle.gene_ends is None:
            return None
        names = np.asarray(bundle.gene_ids, dtype=object)
        chroms = np.asarray(bundle.grid.chrom)[bundle.gene_markers]
        starts, ends = bundle.gene_starts, bundle.gene_ends
        if removed:
            # Keep the original intervals separate even if the RNA counts were summed.
            ids = sorted(removed)
            extra_chroms, extra_starts, extra_ends = zip(*(removed[i] for i in ids))
            names = np.concatenate((names, ids))
            chroms = np.concatenate((chroms, extra_chroms))
            starts = np.concatenate((starts, extra_starts))
            ends = np.concatenate((ends, extra_ends))
        return cls(names, chroms, starts, ends)

    @classmethod
    def for_discovery(cls, prepared, data):
        genes = cls.from_prepared(prepared)
        if genes is None or not len(data.loci.position):
            return genes
        chroms = np.asarray(data.grid.chrom)[data.loci.marker]
        positions = np.asarray(data.loci.position)
        parts = []
        for chrom in np.unique(chroms):
            starts, ends, names = genes.on_chromosome(chrom)
            rows, left, right = allele_intervals(
                starts, ends, positions[chroms == chrom]
            )
            labels = np.empty(len(rows), dtype=object)
            labels[rows >= 0] = names[rows[rows >= 0]]
            labels[rows < 0] = [f"gap-{chrom}-{x}" for x in left[rows < 0]]
            parts.append((labels, np.full(len(rows), chrom, dtype=object), left, right))
        return cls(*(np.concatenate(column) for column in zip(*parts)))

    def on_chromosome(self, chrom):
        mask = self.chroms == chrom
        return self.starts[mask], self.ends[mask], self.names[mask]


def make_logo_audit_entry(
    *,
    source: str,
    chromosome: str,
    block: str,
    coordinate: int,
    gap_start: int,
    gap_end: int,
    removal_gain: float | None,
    logo_status: str,
    logo_removal_gain: float | None,
    dominant_flank_gene: str,
    dominant_flank_obs_fraction: float | None,
    dominant_flank_ambiguous_snps: int,
    decision: str,
    stage1b_boundary_id: str | None = None,
) -> dict:
    """Build a canonical Stage-1 allele LOGO audit record."""
    return {
        "source": source,
        "chromosome": str(chromosome),
        "block": str(block),
        "stage1b_boundary_id": stage1b_boundary_id,
        "coordinate": int(coordinate),
        "gap_start": int(gap_start),
        "gap_end": int(gap_end),
        "removal_gain": removal_gain,
        "logo_status": str(logo_status),
        "logo_removal_gain": logo_removal_gain,
        "dominant_flank_gene": str(dominant_flank_gene),
        "dominant_flank_obs_fraction": dominant_flank_obs_fraction,
        "dominant_flank_ambiguous_snps": int(dominant_flank_ambiguous_snps),
        "decision": decision,
        "joint_boundary_id": None,
        "joint_coordinate": None,
    }
