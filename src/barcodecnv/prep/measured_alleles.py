"""Durable per-cell variant measurements and replaceable phase-derived views."""

import csv
import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import mmwrite

from ..io.bundle import read_sparse, sparse_counts, write_sparse
from .preprocessing_io import (
    matrix_file,
    phased_sites,
    read_counts,
    unique_count_rows,
    variant_key,
    vcf_records,
)


@dataclass(frozen=True)
class MeasuredAlleles:
    """All counted catalogue rows, before genotype selection or phasing.

    REF/ALT and original VCF fields preserve variant identity and pooled counting
    annotations. Counts remain per cell. No unobserved catalogue sites or reads
    excluded by the original counting settings can be recovered from this object.
    """

    cell_ids: tuple[str, ...]
    records: tuple[tuple[str, ...], ...]
    ref: object
    alt: object
    other: object = None
    read_patterns: bytes | None = None

    def __post_init__(self):
        cells = tuple(self.cell_ids)
        records = tuple(tuple(r) for r in self.records)
        if not cells or len(set(cells)) != len(cells) or any(not c for c in cells):
            raise ValueError("measured allele cells must be nonempty and unique")
        for r in records:
            if len(r) < 8 or variant_key(r)[1] <= 0:
                raise ValueError("invalid measured variant record")
        object.__setattr__(self, "cell_ids", cells)
        object.__setattr__(self, "records", records)
        if self.read_patterns is not None:
            from .read_patterns import validate_catalogue

            validate_catalogue(self.read_patterns, records, cells)
        for name in ("ref", "alt", "other"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(
                    self, name, sparse_counts(value, (len(records), len(cells)))
                )
            elif name != "other":
                raise ValueError("REF and ALT measurements are required")

    @classmethod
    def from_cellsnp(cls, directory, *, cell_ids=None):
        directory = Path(directory)
        samples = tuple((directory / "cellSNP.samples.tsv").read_text().splitlines())
        cells = samples if cell_ids is None else tuple(cell_ids)
        if (
            len(set(samples)) != len(samples)
            or len(set(cells)) != len(cells)
            or set(samples) != set(cells)
        ):
            raise ValueError(
                "cellSNP sample IDs must match the selected cell map exactly"
            )
        records = tuple(
            tuple(r) for r in vcf_records(directory / "cellSNP.base.vcf.gz")
        )
        alt = read_counts(matrix_file(directory, "cellSNP.tag.AD"))
        dp = read_counts(matrix_file(directory, "cellSNP.tag.DP"))
        if alt.shape != dp.shape or alt.shape != (len(records), len(samples)):
            raise ValueError("cellSNP VCF, matrix and sample dimensions disagree")
        ref = dp - alt
        if np.any(ref.data < 0):
            raise ValueError("cellSNP AD exceeds DP")
        index = {c: i for i, c in enumerate(samples)}
        order = [index[c] for c in cells]
        try:
            other_path = matrix_file(directory, "cellSNP.tag.OTH")
        except FileNotFoundError:
            other = None
        else:
            other = read_counts(other_path)
            if other.shape != alt.shape:
                raise ValueError("cellSNP OTH dimensions disagree")
            other = other[:, order]
        from .read_patterns import FILENAME

        path = directory / FILENAME
        return cls(
            cells,
            records,
            ref[:, order],
            alt[:, order],
            other,
            path.read_bytes() if path.is_file() else None,
        )

    def iter_read_patterns(self):
        """Iterate chromosome, cell ID, UMI, GX and distinct same-alignment patterns."""
        from .read_patterns import iter_patterns

        if self.read_patterns is None:
            raise ValueError("physical read patterns were not collected")
        return iter_patterns(self.read_patterns)

    def variants_table(self):
        """Return raw variant identities with stable source-row indices."""
        import pandas as pd

        return pd.DataFrame(
            [(i, *variant_key(r), r[2], r[7]) for i, r in enumerate(self.records)],
            columns=[
                "source_row",
                "chromosome",
                "position",
                "ref",
                "alt",
                "id",
                "info",
            ],
        )

    def write_cellsnp(self, out):
        """Export reusable counting input for revised genotype filters/phasing."""
        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
        (out / "cellSNP.samples.tsv").write_text("\n".join(self.cell_ids) + "\n")
        with gzip.open(out / "cellSNP.base.vcf.gz", "wt") as f:
            f.write(
                "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
            )
            for r in self.records:
                f.write("\t".join(r) + "\n")
        for name, matrix in [
            ("AD", self.alt),
            ("DP", self.ref + self.alt),
            ("OTH", self.other),
        ]:
            if matrix is not None:
                mmwrite(out / f"cellSNP.tag.{name}.mtx", matrix)
        if self.read_patterns is not None:
            from .read_patterns import FILENAME

            (out / FILENAME).write_bytes(self.read_patterns)
        return out

    def cell_qc(self, derivation):
        """Per-cell observed sites and REF+ALT counts before/after derivation.

        Counts are summed over original catalogue rows; duplicate rows, if present,
        remain in measured totals. OTH counts are reported separately when retained.
        """
        import pandas as pd

        counts = self.ref + self.alt
        selected = counts.tocsr()[derivation.source_rows]
        result = pd.DataFrame(
            {
                "cell": self.cell_ids,
                "measured_observed_sites": np.asarray((counts > 0).sum(axis=0)).ravel(),
                "measured_ref_alt_counts": np.asarray(counts.sum(axis=0)).ravel(),
                "derived_observed_sites": np.asarray(
                    (selected > 0).sum(axis=0)
                ).ravel(),
                "derived_ref_alt_counts": np.asarray(selected.sum(axis=0)).ravel(),
            }
        )
        if self.other is not None:
            result["measured_other_counts"] = np.asarray(self.other.sum(axis=0)).ravel()
        return result

    def derive(self, phased_vcf, *, chromosomes=None, allow_empty=False):
        """Select phased SNVs without changing measurements.

        Collection-only callers can retain an empty observed phase intersection
        with allow_empty=True; ordinary CN preparation requires usable loci.
        """
        chroms = (
            set(chromosomes)
            if chromosomes is not None
            else {variant_key(r)[0] for r in self.records}
        )
        ref, alt = self.ref.tocsr(), self.alt.tocsr()
        retained, duplicates, _ = unique_count_rows(self.records, chroms)
        for i, j in duplicates:
            if (ref[i] != ref[j]).nnz or (alt[i] != alt[j]).nnz:
                raise ValueError(
                    "duplicate SNP records have conflicting per-cell counts"
                )
        sites = phased_sites(phased_vcf)
        formats = {
            variant_key(r): dict(zip(r[8].split(":"), r[9].split(":")))
            for r in vcf_records(phased_vcf)
            if len(r) == 10
        }
        rows = []
        orientation = []
        het = []
        hs = []
        from ..io.loading import chromosome_key

        for i in sorted(
            retained,
            key=lambda i: (
                chromosome_key(variant_key(self.records[i])[0]),
                variant_key(self.records[i])[1],
            ),
        ):
            key = variant_key(self.records[i])
            if key not in sites or not (ref[i].nnz or alt[i].nnz):
                continue
            gt, h = sites[key]
            fmt = formats[key]
            rows.append(i)
            orientation.append(gt == "1|0")
            het.append(h)
            hs.append("GP" if fmt.get("GP", ".") != "." else "assumed_heterozygous")
        if not rows and not allow_empty:
            raise ValueError(
                "no phased alleles matched the cellSNP counts (check build and REF/ALT)"
            )
        return DerivedAlleles(
            np.array(rows),
            np.array(orientation),
            np.array(het),
            tuple(hs),
        )


@dataclass(frozen=True)
class DerivedAlleles:
    """Replaceable decisions referencing immutable measured variant rows."""

    source_rows: np.ndarray
    h1_is_alt: np.ndarray
    het: np.ndarray
    het_source: tuple[str, ...]

    def __post_init__(self):
        for name, dtype in [
            ("source_rows", int),
            ("h1_is_alt", bool),
            ("het", float),
        ]:
            a = np.array(getattr(self, name), dtype=dtype, copy=True)
            a.flags.writeable = False
            object.__setattr__(self, name, a)
        n = len(self.source_rows)
        if (
            any(getattr(self, k).shape != (n,) for k in ("h1_is_alt", "het"))
            or len(set(self.source_rows)) != n
            or np.any(self.source_rows < 0)
        ):
            raise ValueError("invalid derived allele axes")
        for name in ("het",):
            a = getattr(self, name)
            if not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
                raise ValueError("invalid derived allele probabilities")
        for name in ("het_source",):
            value = tuple(getattr(self, name))
            if len(value) != n:
                raise ValueError("invalid confidence provenance axes")
            object.__setattr__(self, name, value)

    def haplotype_counts(self, measured):
        """Return sparse H1/H2 views; measured REF/ALT counts remain unchanged."""
        from scipy.sparse import diags

        if np.any(self.source_rows >= len(measured.records)):
            raise ValueError("derived rows exceed measured variant axis")
        ref, alt = measured.ref[self.source_rows], measured.alt[self.source_rows]
        flip = diags(self.h1_is_alt.astype(int), dtype=np.int64)
        keep = diags((~self.h1_is_alt).astype(int), dtype=np.int64)
        return (keep @ ref + flip @ alt).tocsc(), (flip @ ref + keep @ alt).tocsc()

    def write_alleles(self, measured, path):
        """Materialize the derived view in the standard allele input TSV format."""
        if np.any(self.source_rows >= len(measured.records)):
            raise ValueError("derived rows exceed measured variant axis")
        path = Path(path)
        opener = gzip.open if path.suffix == ".gz" else open
        alt_counts = measured.alt.tocsr()
        totals = (measured.ref + measured.alt).tocsr()
        with opener(path, "wt") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            w.writerow(["cell", "chromosome", "position", "h1", "h2", "het"])
            for j, i in enumerate(self.source_rows):
                chrom, pos, *_ = variant_key(measured.records[i])
                a = alt_counts[i]
                d = totals[i]
                alts = dict(zip(a.indices, a.data))
                for col, total in zip(d.indices, d.data):
                    alt = int(alts.get(col, 0))
                    h1 = alt if self.h1_is_alt[j] else int(total) - alt
                    w.writerow(
                        [
                            measured.cell_ids[col],
                            chrom,
                            pos,
                            h1,
                            int(total) - h1,
                            self.het[j],
                        ]
                    )
        return path


def write_layers(handle, measured, derived):
    if measured is None:
        return
    g = handle.create_group("allele_evidence")
    g.attrs["schema"] = "measured-derived-v2"
    g.create_dataset("cells", data=json.dumps(measured.cell_ids))
    g.create_dataset(
        "records",
        data=np.frombuffer(json.dumps(measured.records).encode(), dtype=np.uint8),
        compression="gzip",
    )
    for name in ("ref", "alt", "other"):
        if getattr(measured, name) is not None:
            write_sparse(g, name, getattr(measured, name))
    if measured.read_patterns is not None:
        g.create_dataset(
            "read_patterns", data=np.frombuffer(measured.read_patterns, dtype=np.uint8)
        )
    if derived is not None:
        d = g.create_group("derived")
        for name in ("source_rows", "h1_is_alt", "het"):
            arr = np.asarray(getattr(derived, name))
            kw = {"compression": "gzip", "compression_opts": 4} if arr.size > 0 else {}
            d.create_dataset(name, data=arr, **kw)
        for name in ("het_source",):
            d.create_dataset(name, data=json.dumps(getattr(derived, name)))


def read_layers(handle):
    if "allele_evidence" not in handle:
        return None, None
    g = handle["allele_evidence"]
    if g.attrs.get("schema") not in ("measured-derived-v1", "measured-derived-v2"):
        raise ValueError("unsupported allele evidence schema")
    m = MeasuredAlleles(
        tuple(json.loads(g["cells"].asstr()[()])),
        tuple(json.loads(g["records"][:].tobytes().decode())),
        read_sparse(g["ref"]),
        read_sparse(g["alt"]),
        read_sparse(g["other"]) if "other" in g else None,
        g["read_patterns"][:].tobytes() if "read_patterns" in g else None,
    )
    d = None
    if "derived" in g:
        a = g["derived"]
        d = DerivedAlleles(
            *(a[k][:] for k in ("source_rows", "h1_is_alt", "het")),
            *(tuple(json.loads(a[k].asstr()[()])) for k in ("het_source",)),
        )
        if np.any(d.source_rows >= len(m.records)):
            raise ValueError("derived rows exceed measured variant axis")
    return m, d
