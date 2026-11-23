"""Barcode sides for RBL1 regional contrasts, with repeatability on a new cell split."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


def plot_rbl1(root, results):
    first, second = [
        pd.read_csv(root / run / "rbl1-dual/contrasts.tsv", sep="\t")
        for run in ("replicated", "second-split")
    ]
    labels = pd.read_csv(
        results
        / "rbl1-preferred-region-union-20261116/preferred_barcode_partition.tsv",
        sep="\t",
    ).sort_values(["clone", "barcode_alias"])
    barcodes = list(labels.lineage_barcode)

    def sides(r):
        lower, higher = set(json.loads(r.lower)), set(json.loads(r.higher))
        return np.array([int(b in higher) - int(b in lower) for b in barcodes])

    rows = []
    dots = []
    names = []
    for row in first.itertuples():
        base = sides(row)
        repeat = second[
            (second.segment == row.segment) & (second.evidence == row.evidence)
        ]
        repeat_sides = [sides(r) for r in repeat.itertuples()]
        # A repeated side alone does not prove that its original contrast repeats;
        # require at least one of the original opposite partners to repeat too.
        robust = np.zeros(len(base), bool)
        for other in repeat_sides:
            matches = (base == other) & (base != 0)
            if set(base[matches]) == {-1, 1}:
                robust |= matches
        rows.append(base)
        dots.append(robust)
        names.append(
            f"{row.chromosome}  {row.start / 1e6:.2f}–{row.end / 1e6:.2f}   {row.evidence}"
            + (
                {"lower_singleton": "  ↓1", "higher_singleton": "  ↑1"}.get(
                    row.proposal, ""
                )
            )
        )
    if not rows:
        return
    fig, ax = plt.subplots(
        figsize=(9, max(5, len(rows) * 0.33 + 2.5)), layout="constrained"
    )
    colors = ["#3277a5", "#e9edef", "#cb583c"]
    ax.imshow(
        rows,
        aspect="auto",
        interpolation="nearest",
        cmap=ListedColormap(colors),
        vmin=-1,
        vmax=1,
    )
    y, x = np.where(dots)
    ax.scatter(x, y, s=7, color="#17232c", linewidths=0)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_xticks(
        range(len(barcodes)), labels.barcode_alias, rotation=55, ha="right", fontsize=9
    )
    ax.set_xticks(np.arange(len(barcodes) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(names) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=0.6)
    ax.tick_params(axis="both", which="both", length=0)
    top = ax.secondary_xaxis("top")
    indices = [
        np.flatnonzero(labels.clone.to_numpy() == g) for g in labels.clone.unique()
    ]
    top.set_xticks([i.mean() for i in indices], labels.clone.unique())
    top.tick_params(length=0)
    for i in indices[1:]:
        ax.axvline(i[0] - 0.5, color="#394950", linewidth=1.2)
    ax.set_xlabel("Lineage barcodes ordered by the reviewed groups for display")
    ax.set_title(
        "RBL1 dual regional contrasts\n", loc="left", weight="bold", fontsize=15
    )
    ax.legend(
        handles=[
            Patch(color=color, label=label)
            for color, label in zip(colors, ("Lower", "Unresolved", "Higher"))
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncols=3,
        frameon=False,
    )
    fig.savefig(root / "rbl1-contrast-matrix.png", dpi=145)
    plt.close(fig)
