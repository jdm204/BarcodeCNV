"""Donor sex inference, GRCh38 PAR/chrY partitioning, and XCI/haploid helpers.

Handles the three biological sex-chromosome regimes in human scRNA-seq:
- ``XY`` (male with chrY present in at least one barcode cluster): chrX is
  split into PAR1, non-PAR, and PAR2; chrY is split into Yp and Yq and kept
  on the clone tree; chrX_nonPAR phased alleles are masked; under cohort
  self-reference (or sex-mismatched external references), Yp+PAR1 and Yq+PAR2
  are anchored to their respective Y-arm-intact barcode subsets so majority
  loss of Y (or Yp+PAR1 deletion) is never inverted into a false gain.
- ``XX`` (female with XIST expression): chrY is omitted from segmentation and
  tree inference; chrX_nonPAR phased alleles are masked to prevent clonal XCI
  from creating false CN-LOH splits, while PAR1/PAR2 retain full dual evidence.
- ``X0`` (100% clonal LOY male or Xi-loss female): chrY is omitted from
  segmentation/tree; chrX_nonPAR is counts-only and haploid.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from ..calling.genome_partitions import (
    HG38_CHRY_CENTROMERE_START,
    HG38_PAR1_END,
    HG38_PAR2_START,
)

LOG = logging.getLogger(__name__)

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


def _norm_chrom(chrom: str) -> str:
    c = str(chrom).strip()
    if c in ("X", "chrX"):
        return "chrX"
    if c in ("Y", "chrY"):
        return "chrY"
    if c in ("M", "MT", "chrM", "chrMT"):
        return "chrM"
    return c


def _strip_gene_version(gene_id: str) -> str:
    s = str(gene_id)
    if s.endswith("_PAR_Y"):
        return s
    return s.split(".", 1)[0]


def sex_region_kind(chrom: str, start: float, end: float) -> str:
    """Classify an interval into autosome / chrX_{PAR1,nonPAR,PAR2} / chrY{p,q}."""
    c = _norm_chrom(chrom)
    mid = 0.5 * (float(start) + float(end))
    if c == "chrX":
        if mid <= HG38_PAR1_END:
            return "chrX_PAR1"
        if mid >= HG38_PAR2_START:
            return "chrX_PAR2"
        return "chrX_nonPAR"
    if c == "chrY":
        if mid < HG38_CHRY_CENTROMERE_START:
            return "chrYp"
        return "chrYq"
    if c == "chrM":
        return "chrM"
    return "autosome"


def is_chrx_nonpar_position(chrom: str, pos: float) -> bool:
    """True for coordinates inside chrX non-PAR (or anywhere on chrY)."""
    c = _norm_chrom(chrom)
    if c == "chrY":
        return True
    if c == "chrX":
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


def _raw_total_cn_from_label(raw_label: str) -> int:
    """Parse an unordered state label (e.g. '2', '1+1', '2+1') into total CN."""
    s = str(raw_label).strip()
    if "+" in s:
        return sum(int(v) for v in s.split("+"))
    return int(s)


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


@dataclass(frozen=True)
class SexInference:
    """Donor sex karyotype and chrY-arm intact barcode summary."""

    karyotype: str  # "XX", "XY", "X0", or "unknown"
    y_present: bool
    xist_present: bool
    sex_option: str
    yp_intact_barcodes: tuple[str, ...]
    yq_intact_barcodes: tuple[str, ...]
    n_barcodes: int
    xist_median_cpm: float
    y_marker_median_cpm: float
    y_marker_q90_cpm: float
    y_marker_max_cpm: float
    used_canonical_y_markers: bool
    xist_gene_present: bool
    y_genes_present: bool = True

    def to_dict(self) -> dict:
        return {
            "karyotype": self.karyotype,
            "y_present": bool(self.y_present),
            "xist_present": bool(self.xist_present),
            "sex_option": self.sex_option,
            "yp_intact_barcodes": list(self.yp_intact_barcodes),
            "yq_intact_barcodes": list(self.yq_intact_barcodes),
            "n_yp_intact": len(self.yp_intact_barcodes),
            "n_yq_intact": len(self.yq_intact_barcodes),
            "n_barcodes": int(self.n_barcodes),
            "xist_median_cpm": round(float(self.xist_median_cpm), 2),
            "y_marker_median_cpm": round(float(self.y_marker_median_cpm), 2),
            "y_marker_q90_cpm": round(float(self.y_marker_q90_cpm), 2),
            "y_marker_max_cpm": round(float(self.y_marker_max_cpm), 2),
            "used_canonical_y_markers": bool(self.used_canonical_y_markers),
            "xist_gene_present": bool(self.xist_gene_present),
            "y_genes_present": bool(self.y_genes_present),
        }

    @classmethod
    def from_dict(cls, data: dict) -> SexInference:
        return cls(
            karyotype=str(data["karyotype"]),
            y_present=bool(data["y_present"]),
            xist_present=bool(data["xist_present"]),
            sex_option=str(data.get("sex_option", "auto")),
            yp_intact_barcodes=tuple(data.get("yp_intact_barcodes", ())),
            yq_intact_barcodes=tuple(data.get("yq_intact_barcodes", ())),
            n_barcodes=int(data.get("n_barcodes", 0)),
            xist_median_cpm=float(data.get("xist_median_cpm", 0.0)),
            y_marker_median_cpm=float(data.get("y_marker_median_cpm", 0.0)),
            y_marker_q90_cpm=float(data.get("y_marker_q90_cpm", 0.0)),
            y_marker_max_cpm=float(data.get("y_marker_max_cpm", 0.0)),
            used_canonical_y_markers=bool(data.get("used_canonical_y_markers", True)),
            xist_gene_present=bool(data.get("xist_gene_present", False)),
            y_genes_present=bool(data.get("y_genes_present", True)),
        )


def _upper_mode_intact_mask(
    arm_cpm: np.ndarray,
    *,
    min_cpm: float = 30.0,
    min_barcodes: int = 2,
    rel_floor: float = 0.35,
) -> np.ndarray:
    """Identify barcodes in the upper expressed (intact) mode for a chrY arm."""
    n = len(arm_cpm)
    if n == 0:
        return np.zeros(0, dtype=bool)
    expressed = arm_cpm >= float(min_cpm)
    req = min(int(min_barcodes), n) if n >= 2 else 1
    if int(expressed.sum()) < req:
        return np.zeros(n, dtype=bool)
    hi = float(np.quantile(arm_cpm[expressed], 0.90))
    thresh = max(float(min_cpm), float(rel_floor) * hi)
    mask = arm_cpm >= thresh
    if int(mask.sum()) < req:
        return expressed
    return mask


def _barcode_subset_cpm(bundle, gene_indices):
    """Aggregate sparse expression ONLY for ``gene_indices`` to active barcode CPM.

    Avoids materializing a dense ``B x G`` matrix (which would exceed 1 GB at
    large cohort sizes) by slicing the handful of sex-marker rows before
    barcode aggregation.
    """
    n_genes = len(bundle.gene_ids)
    n_cells = len(bundle.cell_ids)
    uniq_bcs = list(bundle.barcodes)
    n_bc = len(uniq_bcs)
    idx = np.asarray(gene_indices, dtype=np.int64)
    if n_bc == 0 or n_genes == 0 or n_cells == 0:
        return (
            np.zeros((0, len(idx)), dtype=np.float64),
            [],
            np.zeros(0, dtype=np.float64),
        )

    mem = np.asarray(bundle.membership, dtype=np.int64)
    valid = (mem >= 0) & (mem < n_bc)
    if not np.any(valid):
        return (
            np.zeros((0, len(idx)), dtype=np.float64),
            [],
            np.zeros(0, dtype=np.float64),
        )

    sel = np.flatnonzero(valid)
    agg = csr_matrix(
        (np.ones(len(sel), dtype=np.float64), (mem[sel], sel)),
        shape=(n_bc, n_cells),
    )
    libs = np.asarray(agg @ np.asarray(bundle.libraries, dtype=np.float64)).ravel()
    active = libs > 0
    if not np.any(active):
        return (
            np.zeros((0, len(idx)), dtype=np.float64),
            [],
            np.zeros(0, dtype=np.float64),
        )
    active_ix = np.flatnonzero(active)
    active_bcs = [uniq_bcs[i] for i in active_ix]
    active_libs = libs[active_ix]
    if len(idx) == 0:
        return np.zeros((len(active_ix), 0), dtype=np.float64), active_bcs, active_libs
    sub_expr = bundle.expression.tocsr()[idx, :]
    counts = (agg[active_ix, :] @ sub_expr.T).toarray()
    cpm = counts / active_libs[:, None] * 1e6
    return cpm, active_bcs, active_libs


def infer_donor_sex(source, *, sex: str = "auto") -> SexInference:
    """Infer donor sex karyotype (XX / XY / X0 / unknown) and Y-intact barcodes."""
    if sex not in VALID_SEX_OPTIONS:
        raise ValueError(f"sex must be one of {VALID_SEX_OPTIONS}, got {sex!r}")

    from ..io.bundle import CellBundle
    from ..io.evidence import PreparedEvidence

    if isinstance(source, PreparedEvidence):
        bundle = source.bundle
    elif isinstance(source, CellBundle):
        bundle = source
    else:
        raise TypeError("infer_donor_sex requires PreparedEvidence or CellBundle")

    chroms = np.asarray(bundle.grid.chrom)[bundle.gene_markers]
    starts = (
        np.asarray(bundle.gene_starts, dtype=np.float64)
        if bundle.gene_starts is not None
        else np.asarray(bundle.grid.start, dtype=np.float64)[bundle.gene_markers]
    )
    ends = (
        np.asarray(bundle.gene_ends, dtype=np.float64)
        if bundle.gene_ends is not None
        else np.asarray(bundle.grid.end, dtype=np.float64)[bundle.gene_markers]
    )
    mids = 0.5 * (starts + ends)
    norm_ids = [_strip_gene_version(g) for g in bundle.gene_ids]

    has_chrx = any(_norm_chrom(c) == "chrX" for c in chroms)
    has_chry = any(_norm_chrom(c) == "chrY" for c in chroms)

    xist_idx = [i for i, gid in enumerate(norm_ids) if gid in _XIST_KEYS]
    yp_idx = [i for i, gid in enumerate(norm_ids) if gid in _YP_KEYS]
    yq_idx = [i for i, gid in enumerate(norm_ids) if gid in _YQ_KEYS]
    used_canonical = bool(yp_idx or yq_idx)

    # Synthetic fixtures without GRCh38 Ensembl IDs or HGNC Y symbols fall back
    # to all non-_PAR_Y genes on chrY partitioned at the chrY centromere.
    if not used_canonical and has_chry:
        for i, (c, gid) in enumerate(zip(chroms, norm_ids)):
            if _norm_chrom(c) == "chrY" and not gid.endswith("_PAR_Y"):
                if mids[i] < HG38_CHRY_CENTROMERE_START:
                    yp_idx.append(i)
                else:
                    yq_idx.append(i)

    marker_idx = xist_idx + yp_idx + yq_idx
    cpm_sub, active_bcs, _ = _barcode_subset_cpm(bundle, marker_idx)
    n_bc = len(active_bcs)
    if n_bc == 0:
        return SexInference(
            karyotype="unknown",
            y_present=False,
            xist_present=False,
            sex_option=sex,
            yp_intact_barcodes=(),
            yq_intact_barcodes=(),
            n_barcodes=0,
            xist_median_cpm=0.0,
            y_marker_median_cpm=0.0,
            y_marker_q90_cpm=0.0,
            y_marker_max_cpm=0.0,
            used_canonical_y_markers=False,
            xist_gene_present=bool(xist_idx),
            y_genes_present=bool(yp_idx or yq_idx),
        )

    n_xist = len(xist_idx)
    n_yp = len(yp_idx)
    n_yq = len(yq_idx)
    xist_cpm = cpm_sub[:, :n_xist].sum(axis=1) if n_xist else np.zeros(n_bc)
    yp_cpm = cpm_sub[:, n_xist : n_xist + n_yp].sum(axis=1) if n_yp else np.zeros(n_bc)
    yq_cpm = (
        cpm_sub[:, n_xist + n_yp : n_xist + n_yp + n_yq].sum(axis=1)
        if n_yq
        else np.zeros(n_bc)
    )
    y_cpm = yp_cpm + yq_cpm
    ym_sub = cpm_sub[:, n_xist : n_xist + n_yp + n_yq]
    n_ym = n_yp + n_yq

    if n_ym:
        n_markers_expr = (ym_sub >= 10.0).sum(axis=1)
        min_markers_req = 2 if n_ym >= 2 else 1
        y_pos_bc = (y_cpm >= 50.0) & (
            (n_markers_expr >= min_markers_req)
            | (y_cpm >= 200.0)  # single dominant marker like RPS4Y1 if others filtered
        )
        min_y_bcs = 1 if n_bc < 4 else max(2, int(np.ceil(0.02 * n_bc)))
        y_detected = int(y_pos_bc.sum()) >= min_y_bcs
    else:
        y_detected = False

    xist_detected = bool(
        xist_idx
        and (
            float(np.quantile(xist_cpm, 0.75)) >= 10.0
            or int((xist_cpm >= 20.0).sum()) >= min(2, n_bc)
        )
    )

    y_genes_present = bool(n_ym > 0)
    if sex == "female":
        y_present = False
        karyotype = "XX"
    elif sex == "male":
        y_present = bool(y_detected)
        karyotype = "XY" if y_present else "X0"
    else:
        y_present = bool(y_detected)
        if y_present:
            karyotype = "XY"
        elif xist_detected:
            karyotype = "XX"
        elif has_chrx and bool(xist_idx) and y_genes_present:
            # Both XIST and chrY markers were assayed and both are absent -> clonal LOY / X0
            karyotype = "X0"
        else:
            karyotype = "unknown"

    if y_present:
        min_arm_bcs = 1 if n_bc < 4 else 2
        yp_mask = _upper_mode_intact_mask(
            yp_cpm, min_cpm=30.0, min_barcodes=min_arm_bcs
        )
        yq_mask = _upper_mode_intact_mask(
            yq_cpm, min_cpm=30.0, min_barcodes=min_arm_bcs
        )
        yp_intact = tuple(active_bcs[i] for i in np.flatnonzero(yp_mask))
        yq_intact = tuple(active_bcs[i] for i in np.flatnonzero(yq_mask))
    else:
        yp_intact = ()
        yq_intact = ()

    return SexInference(
        karyotype=karyotype,
        y_present=y_present,
        xist_present=xist_detected,
        sex_option=sex,
        yp_intact_barcodes=yp_intact,
        yq_intact_barcodes=yq_intact,
        n_barcodes=n_bc,
        xist_median_cpm=float(np.median(xist_cpm)),
        y_marker_median_cpm=float(np.median(y_cpm)),
        y_marker_q90_cpm=float(np.quantile(y_cpm, 0.90)),
        y_marker_max_cpm=float(np.max(y_cpm)),
        used_canonical_y_markers=used_canonical,
        xist_gene_present=bool(xist_idx),
        y_genes_present=y_genes_present,
    )


def resolve_sex_info(prepared, *, sex: str = "auto") -> SexInference:
    """Return cached provenance sex info when compatible, else infer from bundle."""
    if sex not in VALID_SEX_OPTIONS:
        raise ValueError(f"sex must be one of {VALID_SEX_OPTIONS}, got {sex!r}")
    prov = getattr(prepared, "provenance", None) or {}
    cached = prov.get("sex")
    if isinstance(cached, dict) and (sex == "auto" or cached.get("sex_option") == sex):
        try:
            return SexInference.from_dict(cached)
        except (KeyError, TypeError, ValueError):
            pass
    return infer_donor_sex(prepared, sex=sex)


def anchor_external_chry_reference(prepared, sex_info: SexInference):
    """Patch chrYp/chrYq fractions when an external reference is sex-mismatched.

    A female (XX) or mixed-sex external reference has near-zero or half-strength
    chrY expression while its PAR1/PAR2 expression is already diploid (X+X == X+Y).
    When ``sex_info.y_present`` is True, this anchors chrYp and chrYq gene
    fractions to the Yp-intact and Yq-intact barcode subsets whenever the
    external reference deviates by >4x from the intact male chrY level.
    """
    from dataclasses import replace

    from ..io.evidence import PreparedDualEvidence

    if not sex_info.y_present:
        return prepared, False
    counts = prepared.counts if isinstance(prepared, PreparedDualEvidence) else prepared
    bundle = counts.bundle
    ref = np.array(bundle.reference_fractions, dtype=np.float64, copy=True)
    if float(ref.sum()) <= 0:
        return prepared, False

    chroms = np.asarray(bundle.grid.chrom)[bundle.gene_markers]
    starts = (
        np.asarray(bundle.gene_starts, dtype=np.float64)
        if bundle.gene_starts is not None
        else np.asarray(bundle.grid.start, dtype=np.float64)[bundle.gene_markers]
    )
    ends = (
        np.asarray(bundle.gene_ends, dtype=np.float64)
        if bundle.gene_ends is not None
        else np.asarray(bundle.grid.end, dtype=np.float64)[bundle.gene_markers]
    )
    mids = 0.5 * (starts + ends)
    is_chry = np.array([_norm_chrom(c) == "chrY" for c in chroms], dtype=bool)
    y_gene_idx = np.flatnonzero(is_chry)
    if len(y_gene_idx) == 0:
        return prepared, False

    cpm_y, active_bcs, active_libs = _barcode_subset_cpm(bundle, y_gene_idx)
    if len(active_bcs) == 0:
        return prepared, False
    bc_to_row = {bc: i for i, bc in enumerate(active_bcs)}

    n_genes = len(bundle.gene_ids)
    # Reconstruct exact counts on chrY subset only (B_active x n_y_genes)
    y_counts_bc = cpm_y * (active_libs[:, None] / 1e6)
    total_cnt_y = y_counts_bc.sum(axis=0)
    y_mids = mids[y_gene_idx]

    pseudocount = 0.05
    patched_arms = []
    for arm_name, intact_bcs, local_mask in (
        ("chrYp", sex_info.yp_intact_barcodes, y_mids < HG38_CHRY_CENTROMERE_START),
        ("chrYq", sex_info.yq_intact_barcodes, y_mids >= HG38_CHRY_CENTROMERE_START),
    ):
        if not intact_bcs or not np.any(local_mask):
            continue
        rows = [bc_to_row[b] for b in intact_bcs if b in bc_to_row]
        if not rows:
            continue
        intact_cpm = float(cpm_y[rows][:, local_mask].sum(axis=1).mean())
        arm_global = y_gene_idx[local_mask]
        ext_cpm = float(ref[arm_global].sum() * 1e6)
        if intact_cpm < 30.0:
            continue
        if ext_cpm >= 0.25 * intact_cpm and ext_cpm <= 4.0 * intact_cpm:
            continue
        frac_sum = np.zeros(int(local_mask.sum()), dtype=np.float64)
        for r_i in rows:
            lib_b = float(active_libs[r_i])
            frac_sum += (y_counts_bc[r_i, local_mask] + pseudocount) / (
                lib_b + pseudocount * n_genes
            )
        arm_vals = np.where(total_cnt_y[local_mask] > 0, frac_sum / len(rows), 0.0)
        ref[arm_global] = arm_vals
        patched_arms.append(arm_name)

    if not patched_arms:
        return prepared, False

    tot = float(ref.sum())
    if tot > 1.0:
        ref /= tot
    LOG.info(
        "Anchored sex-mismatched external reference on %s using Y-intact barcodes",
        ", ".join(patched_arms),
    )
    new_counts = replace(counts, bundle=replace(bundle, reference_fractions=ref))
    if isinstance(prepared, PreparedDualEvidence):
        return (
            PreparedDualEvidence(
                new_counts,
                prepared.alleles,
                provenance=prepared.provenance,
                output_directory=prepared.output_directory,
                ploidy=prepared.ploidy,
                measured_alleles=prepared.measured_alleles,
                allele_derivation=prepared.allele_derivation,
            ),
            True,
        )
    return new_counts, True
