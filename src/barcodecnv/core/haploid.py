"""Pure haploid sex-chromosome copy-number mappings and canonical GRCh38 markers."""

from __future__ import annotations

import numpy as np

from .cn_states import parse_total_cn as _raw_total_cn_from_label
from .genome import sex_region_kind

# Canonical non-PAR human sex-chromosome markers (GRCh38 Ensembl IDs & symbols).
XIST_ENSEMBL = "ENSG00000229807"
XIST_SYMBOL = "XIST"

CHRY_YP_MARKERS: dict[str, str] = {
    "ENSG00000129824": "RPS4Y1",
    "ENSG00000067646": "ZFY",
}
CHRY_YQ_MARKERS: dict[str, str] = {
    "ENSG00000114374": "USP9Y",
    "ENSG00000067048": "DDX3Y",
    "ENSG00000183878": "UTY",
    "ENSG00000154620": "TMSB4Y",
    "ENSG00000165246": "NLGN4Y",
    "ENSG00000012817": "KDM5D",
    "ENSG00000198692": "EIF1AY",
    "ENSG00000131002": "TXLNGY",
}
CHRY_MARKERS: dict[str, str] = {**CHRY_YP_MARKERS, **CHRY_YQ_MARKERS}
_YP_KEYS = frozenset(CHRY_YP_MARKERS.keys()) | frozenset(CHRY_YP_MARKERS.values())
_YQ_KEYS = frozenset(CHRY_YQ_MARKERS.keys()) | frozenset(CHRY_YQ_MARKERS.values())
_XIST_KEYS = frozenset((XIST_ENSEMBL, XIST_SYMBOL))

VALID_SEX_OPTIONS = ("auto", "male", "female")


def is_haploid_sex_region(
    chrom: str,
    start: float,
    end: float,
    karyotype: str | None,
    *,
    baseline_ploidy: int = 2,
) -> bool:
    """True when an interval has native haploid (1N) baseline copy number."""
    if int(baseline_ploidy) != 2 or not karyotype:
        return False
    kind = sex_region_kind(chrom, start, end)
    if kind in ("chrYp", "chrYq"):
        return karyotype == "XY"
    if kind == "chrX_nonPAR":
        return karyotype in ("XY", "X0")
    return False


def haploid_physical_cn(raw_total_cn: int, *, baseline_ploidy: int = 2) -> int:
    """Single source of truth mapping a 2N-catalogue total CN to haploid (1N) CN.

    Under a 2N baseline:
    - raw CN 0 or 1 -> physical CN 0 (complete loss on a 1N chromosome)
    - raw CN 2      -> physical CN 1 (intact 1N baseline)
    - raw CN 3      -> physical CN 2 (single extra copy, 2x haploid baseline)
    - raw CN >= 4   -> physical CN 3 (3+ copies, 3x haploid baseline)

    Emission folds, reported haploid state labels, expected physical copy
    numbers, and posterior mass aggregation all derive from this mapping.
    """
    raw = int(raw_total_cn)
    if int(baseline_ploidy) != 2:
        return raw
    if raw <= 1:
        return 0
    return min(raw - 1, 3)


def haploid_state_physical_cns(states, *, baseline_ploidy: int = 2) -> np.ndarray:
    """Physical copy-number vector aligned to ``model.states`` on haploid regions."""
    return np.array(
        [
            haploid_physical_cn(int(s.total_cn), baseline_ploidy=baseline_ploidy)
            for s in states
        ],
        dtype=np.float64,
    )


def format_haploid_state_label(raw_label: str, *, baseline_ploidy: int = 2) -> str:
    """Map a 2N-relative state label (e.g. '2', '1+1', '0', '3', '4') to haploid 1N CN."""
    total = _raw_total_cn_from_label(raw_label)
    return str(haploid_physical_cn(total, baseline_ploidy=baseline_ploidy))


def haploid_depth_folds(diploid_folds, *, baseline_ploidy: int = 2) -> np.ndarray:
    """Map 2N-relative depth folds to physical haploid (1N) depth folds.

    Derived directly from ``haploid_physical_cn`` so physical copy number,
    expected expression dosage, expected CN tables, and reported haploid labels
    are 1-to-1 consistent across every counts and haplotype catalogue:
    physical CN 0 receives fold ``0.05``; CN 1 receives ``1.0``; CN 2 receives
    ``2.0``; and CN 3 (raw CN >= 4) receives ``3.0``.
    """
    f = np.asarray(diploid_folds, dtype=np.float64)
    if int(baseline_ploidy) != 2:
        return f.copy()
    out = np.empty_like(f)
    for i, val in enumerate(f):
        raw_cn = 0 if val < 0.25 else int(round(float(val) * 2.0))
        phys = haploid_physical_cn(raw_cn, baseline_ploidy=2)
        out[i] = 0.05 if phys <= 0 else float(phys)
    return out


def aggregate_haploid_posterior(
    probs: np.ndarray, raw_labels, *, baseline_ploidy: int = 2
) -> tuple[str, float, dict[str, float]]:
    """Sum posterior probability mass over internal states sharing a haploid CN label."""
    p = np.asarray(probs, dtype=np.float64)
    grouped: dict[str, float] = {}
    for val, raw in zip(p, raw_labels):
        lbl = format_haploid_state_label(raw, baseline_ploidy=baseline_ploidy)
        grouped[lbl] = grouped.get(lbl, 0.0) + float(val)
    best_label = max(grouped, key=lambda k: grouped[k])
    return best_label, float(grouped[best_label]), grouped
