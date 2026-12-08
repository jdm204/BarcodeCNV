"""Human GRCh38 genome coordinates, contig normalisation, and interval primitives.

This is a dependency-free leaf module (stdlib + NumPy only) shared by ``io``,
``prep``, ``calling``, ``grouping``, ``cells``, and ``plotting`` so coordinate
conventions, PAR/chrY boundaries, mitochondrial predicates, and gene-ID
normalisation have a single authoritative source of truth.
"""

from __future__ import annotations

import re

import numpy as np

# ---------------------------------------------------------------------------
# Contig / chromosome normalisation & predicates
# ---------------------------------------------------------------------------

MITOCHONDRIAL_CHROMOSOMES: tuple[str, ...] = ("chrM", "chrMT", "M", "MT")

_ENSEMBL_VERSION_RE = re.compile(r"^(ENS[A-Z]*G[0-9]+)\.[0-9]+(_PAR_Y)?$")
_CHR_PREFIX_RE = re.compile(r"^chr", re.IGNORECASE)


def _bare_chromosome(value) -> str:
    bare = _CHR_PREFIX_RE.sub("", str(value).strip())
    upper = bare.upper()
    if upper in ("M", "MT"):
        return "MT"
    if upper in ("X", "Y"):
        return upper
    return bare


def normalize_chromosome(value) -> str:
    """Canonicalise contig labels to ``chr1..chr22``, ``chrX``, ``chrY``, ``chrMT``."""
    return "chr" + _bare_chromosome(value)


def chromosome_key(value) -> tuple[int, str]:
    """Natural genomic sort key (1..22, X, Y, MT, other)."""
    bare = _bare_chromosome(value)
    return (
        int(bare) if bare.isdigit() else {"X": 23, "Y": 24, "MT": 25}.get(bare, 26),
        bare,
    )


def is_mitochondrial(chrom) -> bool:
    return _bare_chromosome(chrom) == "MT"


def is_chrx(chrom) -> bool:
    return _bare_chromosome(chrom) == "X"


def is_chry(chrom) -> bool:
    return _bare_chromosome(chrom) == "Y"


def is_sex_chromosome(chrom) -> bool:
    return _bare_chromosome(chrom) in ("X", "Y")


# ---------------------------------------------------------------------------
# Ensembl gene identifier normalisation
# ---------------------------------------------------------------------------


def canonical_gene(value) -> str:
    """Strip numeric version suffixes from Ensembl gene IDs, preserving _PAR_Y and literal symbols."""
    return _ENSEMBL_VERSION_RE.sub(r"\1\2", str(value))


def canonical_genes(values) -> list[str]:
    out = [canonical_gene(v) for v in values]
    if len(set(out)) != len(out):
        raise ValueError("gene IDs ambiguous after removing version suffixes")
    return out


# ---------------------------------------------------------------------------
# GRCh38 primary lengths, centromeres, and sex-chromosome partitions
# ---------------------------------------------------------------------------

# GRCh38 primary chromosome lengths (UCSC hg38), matching the resource FASTA index.
GRCH38_CHROM_LENGTHS: dict[str, int] = dict(
    zip(
        [*[f"chr{i}" for i in range(1, 23)], "chrX", "chrY", "chrM", "chrMT"],
        [
            248_956_422,
            242_193_529,
            198_295_559,
            190_214_555,
            181_538_259,
            170_805_979,
            159_345_973,
            145_138_636,
            138_394_717,
            133_797_422,
            135_086_622,
            133_275_309,
            114_364_328,
            107_043_718,
            101_991_189,
            90_338_345,
            83_257_441,
            80_373_285,
            58_617_616,
            64_444_167,
            46_709_983,
            50_818_468,
            156_040_895,
            57_227_415,
            16_569,
            16_569,
        ],
    )
)
GRCH38_LENGTHS = GRCH38_CHROM_LENGTHS

# GRCh38 cytoband centromere intervals (annotation boundaries, not inferred breakpoints).
HG38_CENTROMERES: tuple[tuple[str, int, int], ...] = (
    ("chr1", 121_700_000, 125_100_000),
    ("chr2", 91_800_000, 96_000_000),
    ("chr3", 87_800_000, 94_000_000),
    ("chr4", 48_200_000, 51_800_000),
    ("chr5", 46_100_000, 51_400_000),
    ("chr6", 58_500_000, 62_600_000),
    ("chr7", 58_100_000, 62_100_000),
    ("chr8", 43_200_000, 47_200_000),
    ("chr9", 42_200_000, 45_500_000),
    ("chr10", 38_000_000, 41_600_000),
    ("chr11", 51_000_000, 55_800_000),
    ("chr12", 33_200_000, 37_800_000),
    ("chr13", 16_500_000, 18_900_000),
    ("chr14", 16_100_000, 18_200_000),
    ("chr15", 17_500_000, 20_500_000),
    ("chr16", 35_300_000, 38_400_000),
    ("chr17", 22_700_000, 27_400_000),
    ("chr18", 15_400_000, 21_500_000),
    ("chr19", 24_200_000, 28_100_000),
    ("chr20", 25_700_000, 30_400_000),
    ("chr21", 10_900_000, 13_000_000),
    ("chr22", 13_700_000, 17_400_000),
    ("chrX", 58_100_000, 63_800_000),
    ("chrY", 10_300_000, 10_600_000),
)
HG38_CENTROMERE_MAP: dict[str, tuple[int, int]] = {
    c: (lo, hi) for c, lo, hi in HG38_CENTROMERES
}

# GRCh38 pseudoautosomal boundaries on chrX (1-based coordinates) and chrY centromere.
HG38_PAR1_END: int = 2_781_479
HG38_PAR2_START: int = 155_701_383
HG38_CHRY_CENTROMERE_START: int = 10_300_000
# 1-based closed non-PAR complement passed to bcftools/Beagle for fixed-ploidy chrX phasing.
HG38_CHRX_NONPAR_REGION: str = f"chrX:{HG38_PAR1_END + 1}-{HG38_PAR2_START - 1}"


def sex_region_kind(chrom: str, start: float, end: float) -> str:
    """Classify an interval into autosome / chrX_{PAR1,nonPAR,PAR2} / chrY{p,q} / chrM."""
    mid = 0.5 * (float(start) + float(end))
    if is_chrx(chrom):
        if mid <= HG38_PAR1_END:
            return "chrX_PAR1"
        if mid >= HG38_PAR2_START:
            return "chrX_PAR2"
        return "chrX_nonPAR"
    if is_chry(chrom):
        return "chrYp" if mid < HG38_CHRY_CENTROMERE_START else "chrYq"
    if is_mitochondrial(chrom):
        return "chrM"
    return "autosome"


def is_chrx_nonpar_position(chrom: str, pos: float) -> bool:
    """True for coordinates inside chrX non-PAR (or anywhere on chrY)."""
    if is_chry(chrom):
        return True
    if is_chrx(chrom):
        p = float(pos)
        return HG38_PAR1_END < p < HG38_PAR2_START
    return False


def mask_sex_nonpar_het(het, grid_chrom, loci) -> np.ndarray:
    """Zero heterozygosity weights on chrX_nonPAR and chrY loci (keep PAR1/PAR2).

    Prevents clonal X-chromosome inactivation (in XX) and hemizygous paralog/
    somatic SNP artifacts (in XY/X0) from entering phased-allele likelihoods,
    while preserving full dual allele evidence on diploid XCI-escaping PAR1/PAR2.
    """
    arr = np.array(het, dtype=np.float64, copy=True)
    if len(arr) == 0 or loci is None or len(loci.marker) == 0:
        return arr
    chroms = np.asarray(grid_chrom)[loci.marker]
    pos = np.asarray(loci.position, dtype=np.float64)
    is_y = (chroms == "chrY") | (chroms == "Y")
    is_x = (chroms == "chrX") | (chroms == "X")
    is_x_nonpar = is_x & (pos > HG38_PAR1_END) & (pos < HG38_PAR2_START)
    arr[is_y | is_x_nonpar] = 0.0
    return arr


# ---------------------------------------------------------------------------
# Pure-NumPy interval / gene-island locus grouping
# ---------------------------------------------------------------------------


def locus_unit_spans(
    positions, chrom: str, islands: dict | None, *, flank_bp: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Partition sorted SNP ``positions`` on ``chrom`` into contiguous gene-island spans."""
    if len(positions) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if islands is None or chrom not in islands or not len(islands[chrom][0]):
        return np.arange(len(positions), dtype=np.int64), np.arange(
            1, len(positions) + 1, dtype=np.int64
        )
    starts, ends = islands[chrom]
    idx = np.searchsorted(starts, positions, side="right") - 1
    inside = (idx >= 0) & (positions <= ends[np.maximum(idx, 0)])
    unit = 2 * idx + (~inside)
    flank = max(0, int(flank_bp))
    if flank > 0 and np.any(~inside):
        out = np.flatnonzero(~inside)
        pos_out = positions[out]
        left_idx = idx[out]
        right_idx = left_idx + 1
        d_left = np.where(
            left_idx >= 0,
            pos_out - ends[np.maximum(left_idx, 0)],
            np.iinfo(np.int64).max,
        )
        d_right = np.where(
            right_idx < len(starts),
            starts[np.minimum(right_idx, len(starts) - 1)] - pos_out,
            np.iinfo(np.int64).max,
        )
        attach_left = (d_left <= flank) & (d_left <= d_right)
        attach_right = (d_right <= flank) & (d_right < d_left)
        unit[out[attach_left]] = 2 * left_idx[attach_left]
        unit[out[attach_right]] = 2 * right_idx[attach_right]
    bounds = np.r_[0, np.flatnonzero(np.diff(unit)) + 1, len(positions)]
    return bounds[:-1].astype(np.int64), bounds[1:].astype(np.int64)
