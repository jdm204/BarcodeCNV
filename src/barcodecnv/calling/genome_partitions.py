"""Backwards-compatible re-exports of GRCh38 partition coordinates from ``barcodecnv.genome``."""

from ..genome import (
    HG38_CENTROMERES,
    HG38_CHRY_CENTROMERE_START,
    HG38_PAR1_END,
    HG38_PAR2_START,
)

__all__ = [
    "HG38_CENTROMERES",
    "HG38_CHRY_CENTROMERE_START",
    "HG38_PAR1_END",
    "HG38_PAR2_START",
]
