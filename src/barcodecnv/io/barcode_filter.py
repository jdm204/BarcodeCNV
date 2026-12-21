"""Lineage label rules shared by aligned expression inputs."""

from collections import Counter

import numpy as np
import pandas as pd

BARCODE_SENTINELS = frozenset({"na", "nan", "none", "null", "n/a"})


def normalize_na_barcodes(na_barcodes) -> tuple[frozenset[str], bool]:
    """Return ``(skip_set, allow_sentinels)`` for ``na_barcodes``."""
    if na_barcodes is None:
        return frozenset(), False
    if isinstance(na_barcodes, str):
        if not na_barcodes:
            raise ValueError("na_barcodes entries must be nonempty strings")
        return frozenset({na_barcodes}), False
    items: list[str] = []
    for val in na_barcodes:
        if not isinstance(val, str) or not val:
            raise ValueError("na_barcodes entries must be nonempty strings")
        items.append(val)
    if not items:
        return frozenset(), True
    return frozenset(items), False


def validate_barcode_sentinels(barcodes, *, allow_sentinels: bool) -> None:
    """Reject accidental R/Python NA sentinel strings unless explicitly allowed or skipped."""
    if allow_sentinels:
        return
    counts = Counter(
        label
        for label in barcodes
        if isinstance(label, str) and label.strip().lower() in BARCODE_SENTINELS
    )
    if counts:
        bad, n = counts.most_common(1)[0]
        raise ValueError(
            f"barcode label {bad!r} ({n} cells) looks like a missing-value sentinel "
            f"(e.g. from R/Seurat export); pass --na-barcodes {bad} "
            f"(or na_barcodes=[{bad!r}]) to skip those cells, or na_barcodes=() "
            "to keep literal sentinel strings"
        )


def validate_min_barcode_cells(min_barcode_cells: int) -> int:
    """Validate the minimum-cells-per-barcode filter threshold."""
    if (
        isinstance(min_barcode_cells, bool)
        or not isinstance(min_barcode_cells, int)
        or min_barcode_cells < 1
    ):
        raise ValueError("min_barcode_cells must be a positive integer")
    return int(min_barcode_cells)


def filter_aligned_barcodes(
    labels: pd.DataFrame,
    selected: np.ndarray,
    *,
    min_barcode_cells: int,
    allow_sentinels: bool,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, int]]:
    """Keep labels and matrix indices in lockstep after format-specific NA handling."""
    if "barcode" not in labels:
        return labels, selected, {}
    validate_barcode_sentinels(labels["barcode"], allow_sentinels=allow_sentinels)
    if min_barcode_cells == 1:
        return labels, selected, {}

    counts = labels["barcode"].value_counts()
    small = counts < min_barcode_cells
    if small.all():
        largest = int(counts.max()) if len(counts) else 0
        raise ValueError(
            f"no barcodes have at least min_barcode_cells={min_barcode_cells} "
            f"cells (largest barcode has {largest})"
        )
    keep = labels["barcode"].isin(counts.index[~small]).to_numpy()
    stats = dict(
        min_barcode_cells=min_barcode_cells,
        dropped_small_barcodes=int(small.sum()),
        dropped_small_barcode_cells=int((~keep).sum()),
    )
    return labels.loc[keep].reset_index(drop=True), selected[keep], stats
