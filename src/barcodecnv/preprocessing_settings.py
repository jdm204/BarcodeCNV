"""Explicit allele preparation conventions shared by Python and CLI entry points."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class AllelePreparationOptions:
    cell_tag: str = "CB"
    umi_tag: str = "UB"
    cellsnp_min_count: int = 2
    cellsnp_min_mapq: int = 20
    cellsnp_min_length: int = 30
    cellsnp_include_flags: int = 0
    cellsnp_exclude_flags: int = 772
    cellsnp_min_maf: float = 0.0
    pooled_min_het_af: float = 0.1
    pooled_homo_alt_min_depth: int = 10
    pooled_max_other: int = 0

    def __post_init__(self):
        for name in ("cell_tag", "umi_tag"):
            if not isinstance(getattr(self, name), str) or not re.fullmatch(
                r"[A-Za-z][A-Za-z0-9]", getattr(self, name)
            ):
                raise ValueError(f"{name} must be a two-character SAM tag")
        for name in (
            "cellsnp_min_count",
            "cellsnp_min_mapq",
            "cellsnp_min_length",
            "cellsnp_include_flags",
            "cellsnp_exclude_flags",
            "pooled_homo_alt_min_depth",
            "pooled_max_other",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name, maximum in (
            ("cellsnp_min_maf", 0.5),
            ("pooled_min_het_af", 0.5),
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0 <= value <= maximum
            ):
                raise ValueError(f"{name} must be finite and between 0 and {maximum}")
        if self.pooled_min_het_af == 0:
            raise ValueError(
                "pooled_min_het_af must be positive to exclude homozygotes"
            )
