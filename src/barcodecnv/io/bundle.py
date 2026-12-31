"""Versioned cell-count boundary for both CLI commands; no BAM/reference fitting."""

from dataclasses import dataclass, replace

import h5py
import numpy as np
from scipy.sparse import csc_matrix, csr_matrix

from ..core.genome import (
    DEFAULT_GENOME,
    get_genome,
    mask_sex_nonpar_het,
    normalize_chromosome,
)
from .data import AlleleCounts, GeneCounts, Grid, Loci, PreparedCounts, owned


def nuclear_libraries(libraries, counts, excluded_rows):
    """Remove measured off-genome UMIs once, preserving any unobserved assay depth."""
    if not len(excluded_rows):
        return libraries
    depth = libraries - np.asarray(counts[excluded_rows].sum(axis=0)).ravel()
    if np.any(depth <= 0):
        raise ValueError(
            "cells with no primary library depth after chromosome filtering"
        )
    return depth


def sparse_counts(value, shape):
    a = csc_matrix(value, copy=True)
    if np.issubdtype(a.dtype, np.bool_):
        raise ValueError("sparse counts must be numeric integers, not booleans")
    if (
        a.shape != shape
        or np.any(~np.isfinite(a.data))
        or np.any(a.data < 0)
        or np.any(a.data != np.floor(a.data))
    ):
        raise ValueError("sparse count axes disagree or counts are invalid")
    if a.data.size:
        max_i64 = np.iinfo(np.int64).max
        if np.issubdtype(a.dtype, np.floating):
            if np.any(a.data >= float(max_i64)):
                raise ValueError("sparse counts overflow int64")
        elif np.issubdtype(a.dtype, np.integer):
            if int(a.data.max()) > max_i64:
                raise ValueError("sparse counts overflow int64")
    a = a.astype(np.int64)
    a.sum_duplicates()
    a.eliminate_zeros()
    a.sort_indices()
    for array in (a.data, a.indices, a.indptr):
        array.flags.writeable = False
    return a


@dataclass(frozen=True)
class CellBundle:
    grid: Grid
    loci: Loci
    gene_ids: tuple[str, ...]
    gene_markers: np.ndarray
    reference_fractions: np.ndarray
    cell_ids: tuple[str, ...]
    barcode_labels: tuple[str, ...]
    libraries: np.ndarray
    expression: csc_matrix
    h1: csc_matrix
    h2: csc_matrix
    het: np.ndarray
    gene_starts: np.ndarray | None = None
    gene_ends: np.ndarray | None = None

    def __post_init__(self):
        for name in ("gene_ids", "cell_ids", "barcode_labels"):
            labels = tuple(getattr(self, name))
            if any(not isinstance(x, str) or not x for x in labels):
                raise ValueError(f"invalid {name}")
            object.__setattr__(self, name, labels)
        c = len(self.cell_ids)
        g = len(self.gene_ids)
        n_loci = len(self.loci)
        if (
            not c
            or not g
            or len(set(self.cell_ids)) != c
            or len(set(self.gene_ids)) != g
        ):
            raise ValueError("cell and gene identifiers must be nonempty and unique")
        for name, dtype, size in (
            ("gene_markers", np.int64, g),
            ("reference_fractions", float, g),
            ("libraries", float, c),
            ("het", float, n_loci),
        ):
            a = owned(getattr(self, name), dtype)
            if len(a) != size or np.any(~np.isfinite(a)) or np.any(a < 0):
                raise ValueError(f"invalid {name}")
            object.__setattr__(self, name, a)
        if (self.gene_starts is None) != (self.gene_ends is None):
            raise ValueError("gene_starts and gene_ends must both be set or both None")
        if self.gene_starts is not None:
            gs = owned(self.gene_starts, np.int64)
            ge = owned(self.gene_ends, np.int64)
            if len(gs) != g or len(ge) != g or np.any(gs < 1) or np.any(ge < gs):
                raise ValueError("invalid gene_starts/gene_ends spans")
            object.__setattr__(self, "gene_starts", gs)
            object.__setattr__(self, "gene_ends", ge)
        if (
            len(self.barcode_labels) != c
            or np.any(self.gene_markers >= len(self.grid))
            or np.any(np.diff(self.gene_markers) < 0)
        ):
            raise ValueError("bundle label or gene-position axes disagree")
        if np.any(self.het > 1) or np.any(self.libraries <= 0):
            raise ValueError("invalid heterozygosity or library exposure")
        if self.reference_fractions.sum() > 1 + 1e-8:
            raise ValueError("reference fractions exceed the whole assay")
        for name, shape in (
            ("expression", (g, c)),
            ("h1", (n_loci, c)),
            ("h2", (n_loci, c)),
        ):
            object.__setattr__(self, name, sparse_counts(getattr(self, name), shape))
        if np.any(np.asarray(self.expression.sum(axis=0)).ravel() > self.libraries):
            raise ValueError(
                "whole-assay library sizes must cover selected gene counts"
            )
        # Reuse the inference boundary's genomic/SNP validation without pooling.
        PreparedCounts(
            self.grid,
            ("validation",),
            GeneCounts([], [], [], [], []),
            AlleleCounts([], [], [], [], []),
            self.loci,
        )

    def primary_counts(self, genome):
        """Restrict an imported counts bundle before calibration or pooling."""
        primary = get_genome(genome).primary_chromosomes
        if all(normalize_chromosome(c) in primary for c in set(self.grid.chrom)):
            return self
        if len(self.loci):
            raise ValueError("primary_counts requires a counts-only bundle")
        keep = np.array([normalize_chromosome(c) in primary for c in self.grid.chrom])
        genes = keep[self.gene_markers]
        if not genes.any():
            raise ValueError("no genes on primary chromosomes")
        scale = 1.0 - self.reference_fractions[~genes].sum()
        if scale <= 0:
            raise ValueError("no reference mass on primary chromosomes")
        return replace(
            self,
            grid=Grid(
                tuple(np.asarray(self.grid.chrom)[keep]),
                self.grid.start[keep],
                self.grid.end[keep],
            ),
            gene_ids=tuple(np.asarray(self.gene_ids)[genes]),
            gene_markers=(keep.cumsum() - 1)[self.gene_markers[genes]],
            gene_starts=None if self.gene_starts is None else self.gene_starts[genes],
            gene_ends=None if self.gene_ends is None else self.gene_ends[genes],
            reference_fractions=self.reference_fractions[genes] / scale,
            expression=self.expression[genes],
            libraries=nuclear_libraries(
                self.libraries, self.expression, np.flatnonzero(~genes)
            ),
        )

    @property
    def barcodes(self):
        return tuple(sorted(set(self.barcode_labels)))

    @property
    def membership(self):
        index = {b: i for i, b in enumerate(self.barcodes)}
        return np.array([index[b] for b in self.barcode_labels])

    def gene_spans(self, dtype=np.float64) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(starts, ends)`` per gene, falling back to marker intervals."""
        starts = (
            np.asarray(self.gene_starts, dtype=dtype)
            if self.gene_starts is not None
            else np.asarray(self.grid.start, dtype=dtype)[self.gene_markers]
        )
        ends = (
            np.asarray(self.gene_ends, dtype=dtype)
            if self.gene_ends is not None
            else np.asarray(self.grid.end, dtype=dtype)[self.gene_markers]
        )
        return starts, ends

    def prepared(
        self,
        labels=None,
        *,
        exclude_unresolved=False,
        mask_sex_nonpar_alleles=True,
        sex_karyotype=None,
        genome=None,
    ):
        """Pseudobulk cells directly, preserving individual gene/SNP likelihood terms."""
        if labels is None:
            ids = self.barcodes
            membership = self.membership
        else:
            labels = np.asarray(labels)
            if (
                labels.shape != (len(self.barcodes),)
                or not np.issubdtype(labels.dtype, np.integer)
                or np.any(labels < (0 if exclude_unresolved else 1))
            ):
                raise ValueError(
                    "groups must be integer labels per barcode; zero requires exclude_unresolved"
                )
            unique = sorted(set(labels) - {0})
            lookup = {x: i for i, x in enumerate(unique)}
            if not unique:
                raise ValueError("no resolved groups to pseudobulk")
            ids = tuple(f"G{x}" for x in unique)
            membership = np.array([lookup.get(labels[i], -1) for i in self.membership])
        selected = np.flatnonzero(membership >= 0)
        weights = csr_matrix(
            (np.ones(len(selected), dtype=np.int64), (selected, membership[selected])),
            shape=(len(membership), len(ids)),
        )
        counts = (self.expression @ weights).toarray().T
        exposure = np.asarray(self.libraries @ weights).ravel()
        g = len(self.gene_ids)
        genes = GeneCounts(
            np.repeat(np.arange(len(ids)), g),
            np.tile(self.gene_markers, len(ids)),
            counts.ravel(),
            (exposure[:, None] * self.reference_fractions).ravel(),
            np.ones(counts.size),
            gene=np.tile(np.arange(g), len(ids)),
        )
        a = (self.h1 @ weights).toarray().T
        b = (self.h2 @ weights).toarray().T
        groups, loci = np.nonzero(a + b)
        het = self.het
        resolved_genome = DEFAULT_GENOME if genome is None else genome
        if mask_sex_nonpar_alleles and len(het) > 0:
            het = mask_sex_nonpar_het(
                het, self.grid.chrom, self.loci, genome=resolved_genome
            )
        alleles = AlleleCounts(
            groups, loci, a[groups, loci], b[groups, loci], het[loci]
        )
        return PreparedCounts(
            self.grid,
            ids,
            genes,
            alleles,
            self.loci,
            exposures=exposure,
            sex_karyotype=sex_karyotype,
            genome=resolved_genome,
        )


def write_sparse(f, name, a):
    group = f.create_group(name)
    for key, value in (
        ("data", a.data),
        ("indices", a.indices),
        ("indptr", a.indptr),
    ):
        kwargs = (
            {"compression": "gzip", "compression_opts": 4} if len(value) > 0 else {}
        )
        group.create_dataset(key, data=value, **kwargs)
    group.create_dataset("shape", data=a.shape)


def read_sparse(f):
    return csc_matrix(
        (f["data"][:], f["indices"][:], f["indptr"][:]), shape=tuple(f["shape"][:])
    )


def write_bundle(path, data):
    """Write a fresh bundle. IDs remain strings, including numeric-looking IDs."""
    with h5py.File(path, "x") as f:
        f.attrs["bundle_schema"] = "barcodecnv-bundle-v1"

        def strings(key, x):
            f.create_dataset(key, data=np.array(x, dtype=h5py.string_dtype()))

        def numeric(key, x):
            arr = np.asarray(x)
            kwargs = (
                {"compression": "gzip", "compression_opts": 4} if arr.size > 0 else {}
            )
            f.create_dataset(key, data=arr, **kwargs)

        strings("grid/chrom", data.grid.chrom)
        for key, value in (
            ("grid/start", data.grid.start),
            ("grid/end", data.grid.end),
            ("genes/marker", data.gene_markers),
            ("genes/reference_fraction", data.reference_fractions),
            ("cells/library", data.libraries),
            ("snps/het", data.het),
        ):
            numeric(key, value)
        if data.gene_starts is not None and data.gene_ends is not None:
            numeric("genes/start", data.gene_starts)
            numeric("genes/end", data.gene_ends)
        for name in ("marker", "position", "genetic_cm"):
            numeric("snps/" + name, getattr(data.loci, name))
        if data.loci.physical_transitions is not None:
            numeric("snps/physical_phase_transitions", data.loci.physical_transitions)
        for key, value in (
            ("genes/id", data.gene_ids),
            ("cells/id", data.cell_ids),
            ("cells/barcode", data.barcode_labels),
        ):
            strings(key, value)
        for name in ("expression", "h1", "h2"):
            write_sparse(f, "counts/" + name, getattr(data, name))


def read_bundle(path):
    with h5py.File(path, "r") as f:
        if f.attrs.get("bundle_schema") != "barcodecnv-bundle-v1":
            raise ValueError("expected a supported barcodecnv-bundle-v1 file")

        def strings(key):
            return tuple(f[key].asstr()[:])

        has_spans = "start" in f["genes"] and "end" in f["genes"]
        return CellBundle(
            Grid(strings("grid/chrom"), f["grid/start"][:], f["grid/end"][:]),
            Loci(
                *(f["snps/" + k][:] for k in ("marker", "position", "genetic_cm")),
                physical_transitions=(
                    f["snps/physical_phase_transitions"][:]
                    if "physical_phase_transitions" in f["snps"]
                    else None
                ),
            ),
            strings("genes/id"),
            f["genes/marker"][:],
            f["genes/reference_fraction"][:],
            strings("cells/id"),
            strings("cells/barcode"),
            f["cells/library"][:],
            *(read_sparse(f["counts/" + k]) for k in ("expression", "h1", "h2")),
            f["snps/het"][:],
            gene_starts=f["genes/start"][:] if has_spans else None,
            gene_ends=f["genes/end"][:] if has_spans else None,
        )
