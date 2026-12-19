"""cellSNP-lite/Beagle adapters, adapted from BarcodeCNV's Julia preprocessing.

Genotype selection follows GermlineCalling.create_pseudobulk_vcf. Matrix rows
are joined by chromosome, position AND alleles; columns always use samples.tsv.
"""

import gzip
import logging
from pathlib import Path

import numpy as np
from scipy.io import mmread
from scipy.sparse import csr_matrix

from ..io.loading import chromosome, chromosome_key
from .preprocessing_settings import ALLELE_DEFAULTS

LOG = logging.getLogger(__name__)


def open_text(path, mode="rt"):
    path = Path(path)
    return (
        gzip.open(path, mode)
        if path.suffix.lower() in {".gz", ".bgz"}
        else path.open(mode)
    )


def vcf_records(path):
    with open_text(path) as handle:
        for line in handle:
            if not line.startswith("#"):
                fields = line.rstrip("\r\n").split("\t")
                if len(fields) < 8:
                    raise ValueError(f"malformed VCF record in {path}")
                yield fields


def variant_key(fields):
    return chromosome(fields[0]), int(fields[1]), fields[3], fields[4]


def unique_count_rows(base, chromosomes):
    """Select original matrix row indices; never sum duplicate observations.

    Different rsIDs can describe the same variant. Competing REF/ALT pairs at
    one coordinate are excluded entirely, even if just one passes AF filters.
    Return duplicate row pairs too, so callers can check their counts agree.
    """
    first = {}
    ambiguous = set()
    duplicates = []
    eligible = 0
    for i, fields in enumerate(base):
        chrom, pos, ref, alt = variant_key(fields)
        if chrom not in chromosomes or len(ref) != 1 or len(alt) != 1:
            continue
        eligible += 1
        coordinate = chrom, pos
        if coordinate not in first:
            first[coordinate] = i
        else:
            previous = first[coordinate]
            if variant_key(base[previous])[2:] != (ref, alt):
                ambiguous.add(coordinate)
            else:
                duplicates.append((previous, i))
    retained = [i for coordinate, i in first.items() if coordinate not in ambiguous]
    duplicates = [
        (i, j) for i, j in duplicates if variant_key(base[i])[:2] not in ambiguous
    ]
    audit = dict(
        retained_snp_rows=len(retained),
        duplicate_rows_removed=len(duplicates),
        ambiguous_positions_removed=len(ambiguous),
        ambiguous_rows_removed=eligible - len(retained) - len(duplicates),
    )
    if duplicates or ambiguous:
        LOG.info(
            "SNP selection: removed %d duplicate records and %d records at %d "
            "positions with competing alleles",
            audit["duplicate_rows_removed"],
            audit["ambiguous_rows_removed"],
            audit["ambiguous_positions_removed"],
        )
    return retained, duplicates, audit


def _pooled_counts_from_info(chrom, pos, info_field):
    ad = dp = oth = 0
    for item in info_field.split(";"):
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        if k == "AD":
            ad = int(v)
        elif k == "DP":
            dp = int(v)
        elif k == "OTH":
            oth = int(v)
    if ad < 0 or dp < ad or oth < 0:
        raise ValueError(f"invalid pooled counts at {chrom}:{pos}")
    return ad, dp, oth


def pooled_counts(fields):
    chrom, pos, *_ = variant_key(fields)
    return _pooled_counts_from_info(chrom, pos, fields[7])


def pooled_vcf(
    base_vcf,
    destination,
    chromosomes,
    *,
    min_het_af=ALLELE_DEFAULTS.pooled_min_het_af,
    homo_alt_min_depth=ALLELE_DEFAULTS.pooled_homo_alt_min_depth,
    max_other=ALLELE_DEFAULTS.pooled_max_other,
    max_other_fraction=ALLELE_DEFAULTS.pooled_max_other_fraction,
):
    """Select pooled SNV genotypes and homozygous (0/0, 1/1) phasing anchors."""
    from .preprocessing_settings import AllelePreparationOptions

    AllelePreparationOptions(
        pooled_min_het_af=min_het_af,
        pooled_homo_alt_min_depth=homo_alt_min_depth,
        pooled_max_other=max_other,
        pooled_max_other_fraction=max_other_fraction,
    )
    chrom_set = set(chromosomes)
    first = {}
    ambiguous = set()
    dup_infos = {}
    eligible = 0
    for fields in vcf_records(base_vcf):
        chrom, pos, ref, alt = variant_key(fields)
        if chrom not in chrom_set or len(ref) != 1 or len(alt) != 1:
            continue
        eligible += 1
        coord = chrom, pos
        if coord in ambiguous:
            continue
        prev = first.get(coord)
        if prev is None:
            first[coord] = (ref, alt, fields[7])
        elif (ref, alt) != prev[:2]:
            ambiguous.add(coord)
            dup_infos.pop(coord, None)
        else:
            dup_infos.setdefault(coord, []).append(fields[7])

    dup_count = sum(len(v) for v in dup_infos.values())
    retained_count = len(first) - len(ambiguous)
    if dup_count or ambiguous:
        LOG.info(
            "SNP selection: removed %d duplicate records and %d records at %d "
            "positions with competing alleles",
            dup_count,
            eligible - retained_count - dup_count,
            len(ambiguous),
        )

    for coord, d_infos in dup_infos.items():
        ref, alt, first_info = first[coord]
        first_counts = _pooled_counts_from_info(coord[0], coord[1], first_info)
        for d_info in d_infos:
            if _pooled_counts_from_info(coord[0], coord[1], d_info) != first_counts:
                raise ValueError(
                    "duplicate SNP records have conflicting pooled counts: "
                    f"{(coord[0], coord[1], ref, alt)}"
                )

    records = []
    for (chrom, pos), (ref, alt, info_field) in first.items():
        if (chrom, pos) in ambiguous:
            continue
        ad, dp, oth = _pooled_counts_from_info(chrom, pos, info_field)
        if dp == 0:
            continue
        if max_other is not None and oth > max_other:
            continue
        if max_other_fraction is not None and (oth / (dp + oth)) > max_other_fraction:
            continue
        af = ad / dp
        gt = (
            "0/1"
            if min_het_af <= af <= 1 - min_het_af
            else "1/1"
            if ad == dp and dp >= homo_alt_min_depth
            else "0/0"
            if ad == 0 and dp >= homo_alt_min_depth
            else None
        )
        if gt is not None:
            records.append((chrom, pos, ref, alt, gt, ad, dp))
    if not records:
        raise ValueError("no usable germline genotypes after pooled AF/OTH filters")
    records.sort(key=lambda r: (chromosome_key(r[0]), r[1]))
    present = sorted({r[0] for r in records}, key=chromosome_key)
    with Path(destination).open("w") as handle:
        handle.write("##fileformat=VCFv4.2\n")
        for chrom in present:
            handle.write(f"##contig=<ID={chrom}>\n")
        handle.write(
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
            '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths">\n'
            '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="UMI depth">\n'
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tBULK\n"
        )
        for chrom, pos, ref, alt, gt, ad, dp in records:
            handle.write(
                f"{chrom}\t{pos}\t.\t{ref}\t{alt}\t.\tPASS\t.\tGT:AD:DP\t{gt}:{dp - ad},{ad}:{dp}\n"
            )
    return present, len(records)


def phased_sites_with_source(path):
    """Read phased heterozygous genotypes, GP weights, and GP confidence provenance.

    Haplotype assignments carry no per-site phase confidence. Phase switches are
    modelled downstream using genetic distance and observed allele evidence.
    """
    sites = {}
    coordinates = set()
    fmt_cache = {}
    for fields in vcf_records(path):
        if len(fields) != 10:
            raise ValueError("phased VCF must contain exactly one donor sample")
        key = variant_key(fields)
        if len(key[2]) != 1 or len(key[3]) != 1:
            continue
        fmt = fields[8]
        indices = fmt_cache.get(fmt)
        if indices is None:
            cols = fmt.split(":")
            gt_idx = cols.index("GT") if "GT" in cols else None
            gp_idx = cols.index("GP") if "GP" in cols else None
            indices = (gt_idx, gp_idx)
            fmt_cache[fmt] = indices
        else:
            gt_idx, gp_idx = indices
        sample = fields[9].split(":")
        gt = sample[gt_idx] if gt_idx is not None and gt_idx < len(sample) else None
        if gt not in ("0|1", "1|0"):
            continue
        coord = key[:2]
        if coord in coordinates:
            raise ValueError(f"duplicate phased SNP coordinate: {coord}")
        coordinates.add(coord)
        gp = sample[gp_idx] if gp_idx is not None and gp_idx < len(sample) else "."
        has_gp = gp != "."
        het = float(gp.split(",")[1]) if has_gp else 1.0
        if not np.isfinite(het) or not 0 <= het <= 1:
            raise ValueError(f"invalid SNP probabilities: {key}")
        sites[key] = (gt, het, "GP" if has_gp else "assumed_heterozygous")
    if not sites:
        raise ValueError("phasing produced no biallelic heterozygous SNPs")
    return sites


def phased_sites(path):
    """Read phased heterozygous genotypes and optional GP heterozygosity weights.

    Haplotype assignments carry no per-site phase confidence. Phase switches are
    modelled downstream using genetic distance and observed allele evidence.
    """
    return {
        key: (gt, het) for key, (gt, het, _) in phased_sites_with_source(path).items()
    }


def matrix_file(directory, name):
    for suffix in (".mtx", ".mtx.gz"):
        path = Path(directory) / (name + suffix)
        if path.is_file():
            return path
    raise FileNotFoundError(f"missing {name}.mtx[.gz] in {directory}")


def read_counts(path):
    matrix = csr_matrix(mmread(path, spmatrix=False))
    matrix.sum_duplicates()
    if (
        np.any(~np.isfinite(matrix.data))
        or np.any(matrix.data < 0)
        or np.any(matrix.data != np.floor(matrix.data))
    ):
        raise ValueError(f"non-integer or negative allele counts: {path}")
    return matrix.astype(np.int64)


def export_alleles(
    directory,
    phased_vcf,
    output,
    selected_cells,
    chromosomes,
    *,
    measured=None,
    derivation=None,
    _audit=None,
    _phased_sites=None,
):
    """Materialize a derived view while retaining measurements independently."""
    from .measured_alleles import MeasuredAlleles

    if measured is None:
        measured = MeasuredAlleles.from_cellsnp(directory, cell_ids=selected_cells)
    if derivation is None:
        derivation, _audit = measured._derive_with_audit(
            phased_vcf, chromosomes=chromosomes, _phased_sites=_phased_sites
        )
    elif _audit is None:
        _, _, _audit = unique_count_rows(measured.records, chromosomes)
    nnz = derivation._write_alleles_and_count(measured, output)
    return dict(
        phased_count_loci=len(derivation.source_rows),
        nonzero_cell_locus_pairs=nnz,
        snp_selection=_audit,
    )
