"""Genome build specifications, contig normalisation, and interval primitives.

This is a dependency-free leaf module (stdlib + NumPy only) shared by ``io``,
``prep``, ``calling``, ``grouping``, ``cells``, and ``plotting`` so every
genome-specific fact — chromosome lengths, autosomes, centromeres, sex
chromosome PAR / chrY boundaries, sex markers, biological caveats, bundled
paralog tables, and dual-mode support — has a single authoritative source of
truth in :class:`GenomeSpec`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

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
    """Canonicalise contig labels to ``chr<N>``, ``chrX``, ``chrY``, ``chrMT``."""
    return "chr" + _bare_chromosome(value)


def chromosome_key(value) -> tuple[int, str]:
    """Natural genomic sort key (numeric autosomes, X, Y, MT, other)."""
    bare = _bare_chromosome(value)
    return (
        int(bare)
        if bare.isdigit()
        else {"X": 1001, "Y": 1002, "MT": 1003}.get(bare, 1004),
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
# Genome specification & registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClonalCaveatRule:
    """Genome-specific biological caveat attached to matching clonal HMM segments."""

    chromosome: str
    message: str
    start: int | None = None
    end: int | None = None
    counts_only_ref_free: bool = False

    def matches(
        self, chrom: str, start: int, end: int, *, counts_only_ref_free: bool = False
    ) -> bool:
        if self.counts_only_ref_free and not counts_only_ref_free:
            return False
        if normalize_chromosome(chrom) != normalize_chromosome(self.chromosome):
            return False
        if self.start is not None and int(end) < self.start:
            return False
        if self.end is not None and int(start) > self.end:
            return False
        return True


@dataclass(frozen=True)
class GenomeSpec:
    """Authoritative specification for a supported reference genome build."""

    name: str
    aliases: tuple[str, ...]
    species: str
    default_annotation: str
    autosomes: tuple[str, ...]
    chrom_lengths: Mapping[str, int]
    centromeres: tuple[tuple[str, int, int], ...]
    par_regions: tuple[tuple[str, int, int], ...]
    chry_centromere_start: int | None
    xist_ensembl: str
    xist_symbol: str
    chry_yp_markers: Mapping[str, str]
    chry_yq_markers: Mapping[str, str]
    supports_dual: bool = True
    bundled_paralogs: tuple[str, str | None, str | None] | None = None
    clonal_caveats: tuple[ClonalCaveatRule, ...] = ()
    par_y_arms: Mapping[str, str] = MappingProxyType({})

    @property
    def bare_autosomes(self) -> tuple[str, ...]:
        return tuple(_bare_chromosome(c) for c in self.autosomes)

    @property
    def primary_chromosomes(self) -> tuple[str, ...]:
        return (*self.autosomes, "chrX", "chrY")

    @property
    def dual_chromosomes(self) -> tuple[str, ...]:
        return (*self.autosomes, "chrX")

    @property
    def bare_dual_chromosomes(self) -> tuple[str, ...]:
        return (*self.bare_autosomes, "X")

    @property
    def centromere_map(self) -> dict[str, tuple[int, int]]:
        return {c: (lo, hi) for c, lo, hi in self.centromeres}

    @property
    def xist_keys(self) -> frozenset[str]:
        return frozenset((self.xist_ensembl, self.xist_symbol))

    @property
    def chry_markers(self) -> dict[str, str]:
        return {**self.chry_yp_markers, **self.chry_yq_markers}

    @property
    def yp_keys(self) -> frozenset[str]:
        return frozenset(self.chry_yp_markers.keys()) | frozenset(
            self.chry_yp_markers.values()
        )

    @property
    def yq_keys(self) -> frozenset[str]:
        return frozenset(self.chry_yq_markers.keys()) | frozenset(
            self.chry_yq_markers.values()
        )

    def chrx_nonpar_bounds(self) -> tuple[int, int]:
        """Return 1-based closed ``(start, end)`` of the primary non-PAR region on chrX."""
        x_len = int(self.chrom_lengths.get("chrX", 0))
        lo = 1
        hi = x_len
        for _, p_start, p_end in sorted(self.par_regions, key=lambda r: r[1]):
            if p_start <= 1:
                lo = max(lo, int(p_end) + 1)
            elif x_len > 0 and p_end >= x_len - 1:
                hi = min(hi, int(p_start) - 1)
            else:
                # Distal PAR near end of chrX when end coordinate is slightly below chrom length
                if x_len > 0 and p_start > x_len // 2:
                    hi = min(hi, int(p_start) - 1)
                else:
                    lo = max(lo, int(p_end) + 1)
        return lo, hi

    def chrx_nonpar_region(self) -> str:
        """1-based closed ``chrX:start-end`` string for non-PAR phasing."""
        lo, hi = self.chrx_nonpar_bounds()
        return f"chrX:{lo}-{hi}"

    def sex_region_kind(self, chrom: str, start: float, end: float) -> str:
        """Classify an interval into autosome / chrX_{PAR*,nonPAR} / chrY{p,q} / chrM."""
        mid = 0.5 * (float(start) + float(end))
        if is_chrx(chrom):
            for label, lo, hi in self.par_regions:
                if lo <= mid <= hi:
                    return label
            return "chrX_nonPAR"
        if is_chry(chrom):
            if self.chry_centromere_start is None:
                return "chrYq"
            return "chrYp" if mid < self.chry_centromere_start else "chrYq"
        if is_mitochondrial(chrom):
            return "chrM"
        return "autosome"

    def sex_reference_arm(self, chrom: str, start: float, end: float) -> str | None:
        """Return ``'yp'`` or ``'yq'`` when an interval anchors to a Y-intact barcode subset."""
        kind = self.sex_region_kind(chrom, start, end)
        if kind == "chrYp":
            return "yp"
        if kind == "chrYq":
            return "yq"
        if kind in self.par_y_arms:
            return self.par_y_arms[kind]
        if is_chrx(chrom) and kind != "chrX_nonPAR":
            if self.chry_centromere_start is None:
                return "yq"
            return "yp" if kind.endswith("PAR1") else "yq"
        return None

    def is_chrx_nonpar_position(self, chrom: str, pos: float) -> bool:
        """True for coordinates inside chrX non-PAR (or anywhere on chrY)."""
        if is_chry(chrom):
            return True
        if is_chrx(chrom):
            p = float(pos)
            for _, lo, hi in self.par_regions:
                if lo <= p <= hi:
                    return False
            return True
        return False

    def sex_block_zones(self, chrom: str, mids: np.ndarray) -> np.ndarray | None:
        """Return integer partition zone per marker midpoint on chrX/chrY (or None)."""
        arr = np.asarray(mids, dtype=np.float64)
        if is_chrx(chrom):
            if not self.par_regions:
                return None
            zones = np.zeros(len(arr), dtype=np.int8)
            for idx, (_, lo, hi) in enumerate(self.par_regions, start=1):
                zones = np.where((arr >= lo) & (arr <= hi), idx, zones)
            return zones
        if is_chry(chrom):
            if self.chry_centromere_start is None:
                return None
            return (arr >= self.chry_centromere_start).astype(np.int8)
        return None

    def mask_sex_nonpar_het(self, het, grid_chrom, loci) -> np.ndarray:
        """Zero heterozygosity weights on chrX_nonPAR and chrY loci (keep PAR)."""
        arr = np.array(het, dtype=np.float64, copy=True)
        if len(arr) == 0 or loci is None or len(loci.marker) == 0:
            return arr
        chroms = np.asarray(grid_chrom)[loci.marker]
        pos = np.asarray(loci.position, dtype=np.float64)
        is_y = (chroms == "chrY") | (chroms == "Y")
        is_x = (chroms == "chrX") | (chroms == "X")
        in_par = np.zeros(len(pos), dtype=bool)
        for _, lo, hi in self.par_regions:
            in_par |= (pos >= lo) & (pos <= hi)
        is_x_nonpar = is_x & (~in_par)
        arr[is_y | is_x_nonpar] = 0.0
        return arr

    def segment_caveats(
        self, chrom: str, start: int, end: int, *, counts_only_ref_free: bool = False
    ) -> list[str]:
        """Return genome-specific biological caveat messages for ``(chrom, start, end)``."""
        return [
            rule.message
            for rule in self.clonal_caveats
            if rule.matches(
                chrom, start, end, counts_only_ref_free=counts_only_ref_free
            )
        ]


# ---------------------------------------------------------------------------
# Built-in GRCh38 (hg38) specification
# ---------------------------------------------------------------------------

_HG38_AUTOSOMES: tuple[str, ...] = tuple(f"chr{i}" for i in range(1, 23))

_HG38_CHROM_LENGTHS: dict[str, int] = dict(
    zip(
        [*_HG38_AUTOSOMES, "chrX", "chrY", "chrM", "chrMT"],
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

_HG38_CENTROMERES: tuple[tuple[str, int, int], ...] = (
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

HG38_SPEC = GenomeSpec(
    name="hg38",
    aliases=("grch38", "hg38"),
    species="human",
    default_annotation="GENCODE v44",
    autosomes=_HG38_AUTOSOMES,
    chrom_lengths=MappingProxyType(_HG38_CHROM_LENGTHS),
    centromeres=_HG38_CENTROMERES,
    par_regions=(
        ("chrX_PAR1", 0, 2_781_479),
        ("chrX_PAR2", 155_701_383, 156_040_895),
    ),
    chry_centromere_start=10_300_000,
    xist_ensembl="ENSG00000229807",
    xist_symbol="XIST",
    chry_yp_markers=MappingProxyType(
        {
            "ENSG00000129824": "RPS4Y1",
            "ENSG00000067646": "ZFY",
        }
    ),
    chry_yq_markers=MappingProxyType(
        {
            "ENSG00000114374": "USP9Y",
            "ENSG00000067048": "DDX3Y",
            "ENSG00000183878": "UTY",
            "ENSG00000154620": "TMSB4Y",
            "ENSG00000165246": "NLGN4Y",
            "ENSG00000012817": "KDM5D",
            "ENSG00000198692": "EIF1AY",
            "ENSG00000131002": "TXLNGY",
        }
    ),
    supports_dual=True,
    bundled_paralogs=(
        "human_tandem_paralogs_hg38.tsv.gz",
        "human_high_id_paralogs_hg38.tsv.gz",
        "human_coregulated_clusters_hg38.tsv.gz",
    ),
    clonal_caveats=(
        ClonalCaveatRule(
            chromosome="chr19",
            start=40_000_000,
            end=59_000_000,
            message="overlaps chr19q KRAB-ZNF cluster (expression baseline can shift without CNA)",
        ),
        ClonalCaveatRule(
            chromosome="chr22",
            counts_only_ref_free=True,
            message="chr22 is gene/housekeeping-rich (reference-free expression detection can inflate apparent dosage without CNA)",
        ),
    ),
    par_y_arms=MappingProxyType({"chrX_PAR1": "yp", "chrX_PAR2": "yq"}),
)

# ---------------------------------------------------------------------------
# Built-in GRCm39 (mm39) and GRCm38 (mm10) specifications (counts-only)
# ---------------------------------------------------------------------------

_MOUSE_AUTOSOMES: tuple[str, ...] = tuple(f"chr{i}" for i in range(1, 20))

_MOUSE_CHRY_MARKERS: Mapping[str, str] = MappingProxyType(
    {
        "ENSMUSG00000053211": "Zfy1",
        "ENSMUSG00000056673": "Kdm5d",
        "ENSMUSG00000069049": "Eif2s3y",
        "ENSMUSG00000068457": "Uty",
        "ENSMUSG00000069045": "Ddx3y",
        "ENSMUSG00000069044": "Usp9y",
        "ENSMUSG00000000103": "Zfy2",
    }
)

_MM39_CHROM_LENGTHS: dict[str, int] = dict(
    zip(
        [*_MOUSE_AUTOSOMES, "chrX", "chrY", "chrM", "chrMT"],
        (
            195_154_279,
            181_755_017,
            159_745_316,
            156_860_686,
            151_758_149,
            149_588_044,
            144_995_196,
            130_127_694,
            124_359_700,
            130_530_862,
            121_973_369,
            120_092_757,
            120_883_175,
            125_139_656,
            104_073_951,
            98_008_968,
            95_294_699,
            90_720_763,
            61_420_004,
            169_476_592,
            91_455_967,
            16_299,
            16_299,
        ),
        strict=True,
    )
)

_MM10_CHROM_LENGTHS: dict[str, int] = dict(
    zip(
        [*_MOUSE_AUTOSOMES, "chrX", "chrY", "chrM", "chrMT"],
        (
            195_471_971,
            182_113_224,
            160_039_680,
            156_508_116,
            151_834_684,
            149_736_546,
            145_441_459,
            129_401_213,
            124_595_110,
            130_694_993,
            122_082_543,
            120_129_022,
            120_421_639,
            124_902_244,
            104_043_685,
            98_207_768,
            94_987_271,
            90_702_639,
            61_431_566,
            171_031_299,
            91_744_698,
            16_299,
            16_299,
        ),
        strict=True,
    )
)

_MOUSE_BUNDLED_PARALOGS: tuple[str, str | None, str | None] = (
    "mouse_tandem_paralogs.tsv.gz",
    None,
    "mouse_coregulated_clusters.tsv.gz",
)

MM39_SPEC = GenomeSpec(
    name="mm39",
    aliases=("grcm39", "mm39"),
    species="mouse",
    default_annotation="GENCODE M39",
    autosomes=_MOUSE_AUTOSOMES,
    chrom_lengths=MappingProxyType(_MM39_CHROM_LENGTHS),
    centromeres=(),
    par_regions=(("chrX_PAR", 168_752_755, 169_376_592),),
    chry_centromere_start=None,
    xist_ensembl="ENSMUSG00000086503",
    xist_symbol="Xist",
    chry_yp_markers=MappingProxyType({}),
    chry_yq_markers=_MOUSE_CHRY_MARKERS,
    supports_dual=False,
    bundled_paralogs=_MOUSE_BUNDLED_PARALOGS,
    clonal_caveats=(),
    par_y_arms=MappingProxyType({"chrX_PAR": "yq"}),
)

MM10_SPEC = GenomeSpec(
    name="mm10",
    aliases=("grcm38", "mm10"),
    species="mouse",
    default_annotation="GENCODE M25",
    autosomes=_MOUSE_AUTOSOMES,
    chrom_lengths=MappingProxyType(_MM10_CHROM_LENGTHS),
    centromeres=(),
    par_regions=(("chrX_PAR", 169_969_759, 170_931_299),),
    chry_centromere_start=None,
    xist_ensembl="ENSMUSG00000086503",
    xist_symbol="Xist",
    chry_yp_markers=MappingProxyType({}),
    chry_yq_markers=_MOUSE_CHRY_MARKERS,
    supports_dual=False,
    bundled_paralogs=_MOUSE_BUNDLED_PARALOGS,
    clonal_caveats=(),
    par_y_arms=MappingProxyType({"chrX_PAR": "yq"}),
)

DEFAULT_GENOME: str = HG38_SPEC.name
# The native scheduler embeds a fixed contig and centromere table.
NATIVE_COUNTER_GENOME: str = HG38_SPEC.name

# Known aliases for builds not currently registered in GENOME_REGISTRY so
# resource-compatibility checks still canonicalise build labels consistently.
# Aliases for registered builds are derived directly from GenomeSpec.aliases.
_UNREGISTERED_BUILD_ALIASES: dict[str, str] = {
    "grch37": "hg19",
    "hg19": "hg19",
}

_REGISTRY: dict[str, GenomeSpec] = {
    HG38_SPEC.name: HG38_SPEC,
    MM39_SPEC.name: MM39_SPEC,
    MM10_SPEC.name: MM10_SPEC,
}
GENOME_REGISTRY: Mapping[str, GenomeSpec] = MappingProxyType(_REGISTRY)


def canonical_genome_build(name: str) -> str:
    """Normalise common genome build aliases (e.g. ``GRCh38`` -> ``hg38``)."""
    s = str(name).strip()
    low = s.lower()
    for canon, spec in _REGISTRY.items():
        if low == canon.lower() or any(low == a.lower() for a in spec.aliases):
            return canon
    return _UNREGISTERED_BUILD_ALIASES.get(low, s)


_PLINK_MAP_BUILD_RE = re.compile(r"^plink\.(?:chr)?[^.]+\.([^.]+)\.map$")


def extract_plink_map_build(filename: str) -> str | None:
    """Extract the build label from a PLINK map filename (e.g. ``GRCh38``), or None."""
    m = _PLINK_MAP_BUILD_RE.match(str(filename))
    return m.group(1) if m is not None else None


def build_matches_genome(build_token: str, genome: str | GenomeSpec) -> bool:
    """True when a filename build token matches ``genome`` or one of its aliases."""
    spec = genome if isinstance(genome, GenomeSpec) else None
    target_build = spec.name if spec is not None else canonical_genome_build(genome)
    if spec is None and is_supported_genome(genome):
        spec = get_genome(genome)
    tok_low = str(build_token).strip().lower()
    if spec is not None:
        valid_tokens = {spec.name.lower(), *(a.lower() for a in spec.aliases)}
    else:
        valid_tokens = {target_build.lower(), str(genome).strip().lower()}
    return (
        tok_low in valid_tokens or canonical_genome_build(build_token) == target_build
    )


def supported_genomes(*, dual_only: bool = False) -> tuple[str, ...]:
    """Return canonical names of all registered genome builds."""
    return tuple(
        name
        for name, spec in _REGISTRY.items()
        if (not dual_only or spec.supports_dual)
    )


def is_supported_genome(genome: str | GenomeSpec, *, dual_only: bool = False) -> bool:
    """Return True when ``genome`` resolves to a registered genome specification."""
    if isinstance(genome, GenomeSpec):
        return (not dual_only) or genome.supports_dual
    spec = _REGISTRY.get(canonical_genome_build(genome))
    return spec is not None and ((not dual_only) or spec.supports_dual)


def get_genome(
    genome: str | GenomeSpec | None = None, *, dual_only: bool = False
) -> GenomeSpec:
    """Resolve a genome build name or alias to its :class:`GenomeSpec`."""
    if genome is None:
        return _REGISTRY[DEFAULT_GENOME]
    if isinstance(genome, GenomeSpec):
        if dual_only and not genome.supports_dual:
            raise ValueError(
                f"genome {genome.name!r} does not support dual (BAM + allele) evidence"
            )
        return genome
    canon = canonical_genome_build(genome)
    spec = _REGISTRY.get(canon)
    if spec is None:
        supported = ", ".join(supported_genomes(dual_only=dual_only))
        raise ValueError(
            f"unsupported genome {genome!r}; currently supported: {supported}"
        )
    if dual_only and not spec.supports_dual:
        supported = ", ".join(supported_genomes(dual_only=True))
        raise ValueError(
            f"genome {canon!r} is counts-only and does not support dual evidence; "
            f"dual-capable genomes: {supported}"
        )
    return spec


# ---------------------------------------------------------------------------
# Backwards-compatible GRCh38 constants (derived strictly from HG38_SPEC)
# ---------------------------------------------------------------------------

GRCH38_CHROM_LENGTHS: dict[str, int] = dict(HG38_SPEC.chrom_lengths)
GRCH38_LENGTHS = GRCH38_CHROM_LENGTHS
HG38_CENTROMERES: tuple[tuple[str, int, int], ...] = HG38_SPEC.centromeres
HG38_CENTROMERE_MAP: dict[str, tuple[int, int]] = HG38_SPEC.centromere_map
HG38_PAR1_END: int = HG38_SPEC.par_regions[0][2]
HG38_PAR2_START: int = HG38_SPEC.par_regions[1][1]
HG38_CHRY_CENTROMERE_START: int = int(HG38_SPEC.chry_centromere_start or 0)
HG38_CHRX_NONPAR_REGION: str = HG38_SPEC.chrx_nonpar_region()


def sex_region_kind(
    chrom: str, start: float, end: float, *, genome: str | GenomeSpec = DEFAULT_GENOME
) -> str:
    """Classify an interval into autosome / chrX_{PAR*,nonPAR} / chrY{p,q} / chrM."""
    return get_genome(genome).sex_region_kind(chrom, start, end)


def is_chrx_nonpar_position(
    chrom: str, pos: float, *, genome: str | GenomeSpec = DEFAULT_GENOME
) -> bool:
    """True for coordinates inside chrX non-PAR (or anywhere on chrY)."""
    return get_genome(genome).is_chrx_nonpar_position(chrom, pos)


def mask_sex_nonpar_het(
    het, grid_chrom, loci, *, genome: str | GenomeSpec = DEFAULT_GENOME
) -> np.ndarray:
    """Zero heterozygosity weights on chrX_nonPAR and chrY loci (keep PAR)."""
    return get_genome(genome).mask_sex_nonpar_het(het, grid_chrom, loci)


# ---------------------------------------------------------------------------
# Pure-NumPy interval / gene-island locus grouping
# ---------------------------------------------------------------------------


def locus_unit_spans(
    positions,
    chrom: str,
    islands: dict | None,
    *,
    flank_bp: int = 0,
    last_positions=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Partition sorted SNP ``positions`` on ``chrom`` into contiguous gene-island spans."""
    if len(positions) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if islands is None or chrom not in islands or not len(islands[chrom][0]):
        return np.arange(len(positions), dtype=np.int64), np.arange(
            1, len(positions) + 1, dtype=np.int64
        )
    unit = _locus_units(positions, *islands[chrom], flank_bp)
    # A marker containing SNPs from two islands links both in the marker HMM.
    last = (
        unit
        if last_positions is None
        else _locus_units(last_positions, *islands[chrom], flank_bp)
    )
    bounds = np.r_[0, np.flatnonzero(last[:-1] != unit[1:]) + 1, len(positions)]
    return bounds[:-1].astype(np.int64), bounds[1:].astype(np.int64)


def _locus_units(positions, starts, ends, flank_bp):
    """Even indices identify islands, odd indices identify intervening gaps."""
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
    return unit


ALLELE_FLANK_BP = 25_000


def allele_intervals(starts, ends, positions, *, flank_bp=ALLELE_FLANK_BP):
    """Extend peripheral genes to nearby SNPs and append unannotated SNP clusters.

    Return original row indices (-1 for a gap cluster), starts and ends.
    Overlapping genes share a cut-placement island but retain distinct membership
    for omission tests. Only genes on an island's outer edge inherit its flank.
    """
    pos = np.unique(np.asarray(positions, dtype=np.int64))
    starts, ends = np.asarray(starts, dtype=np.int64), np.asarray(ends, dtype=np.int64)
    rows = np.flatnonzero(ends >= starts)
    rows = rows[np.argsort(starts[rows], kind="stable")]
    left, right = starts[rows], ends[rows]
    if len(rows):
        running = np.maximum.accumulate(right)
        first = np.r_[True, left[1:] > running[:-1]]
        group = np.cumsum(first) - 1
        lo, hi = left[first], running[np.r_[first[1:], True]]
        units = _locus_units(pos, lo, hi, flank_bp)
        genic = units % 2 == 0
        owner = units[genic] // 2
        expanded_lo, expanded_hi = lo.copy(), hi.copy()
        np.minimum.at(expanded_lo, owner, pos[genic])
        np.maximum.at(expanded_hi, owner, pos[genic])
        left = np.where(left == lo[group], expanded_lo[group], left)
        right = np.where(right == hi[group], expanded_hi[group], right)
        gaps, gap_id = pos[~genic], units[~genic]
    else:
        gaps, gap_id = pos, np.zeros_like(pos)
    if not len(gaps):
        return rows, left, right
    # Even two nearby unassigned SNPs must stay apart across a gene.
    split = (np.diff(gap_id) != 0) | (np.diff(gaps) > flank_bp)
    gap_left, gap_right = gaps[np.r_[True, split]], gaps[np.r_[split, True]]
    return (
        np.r_[rows, np.full(len(gap_left), -1)],
        np.r_[left, gap_left],
        np.r_[right, gap_right],
    )
