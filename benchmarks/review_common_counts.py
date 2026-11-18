"""Plot both relative expression tracks and gene-level counts around a common-CN fit."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.sparse import csr_matrix

from barcodecnv import api
from barcodecnv.smoothing import infercnv_smoothing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    meta = json.loads((args.audit / "summary.json").read_text())
    source = Path(meta["source"])
    run = json.loads((source / "summary.json").read_text())
    b = api.load_prepared(
        next(Path(k) for k in run["input_sha256"] if k.endswith("prepared.h5"))
    ).bundle
    with np.load(args.audit / "common-state.npz") as fit:
        ix, cuts = fit["marker_indices"], fit["cuts"]
    gaps = [
        (int(b.grid.end[ix[c - 1]]), int(b.grid.start[ix[c]] - 1)) for c in cuts[1:-1]
    ]
    chromosome, lo, hi = run["region"]
    pad = (hi - lo) * 0.42
    bounds = np.array([lo - pad, hi + pad]) / 1e6
    chrom = np.array(b.grid.chrom)[b.gene_markers]
    pos = (b.grid.start[b.gene_markers] + b.grid.end[b.gene_markers]) / 2e6
    groups = (
        pd.read_csv(
            Path(run["input_run"]) / "event_filters-clone_profile/groups-labelled.tsv",
            sep="\t",
        )
        .set_index("barcode")
        .loc[list(b.barcodes)]
    )
    order = np.lexsort((groups.barcode_alias, groups.clone))
    rows = [f"{groups.clone.iloc[i]}  {groups.barcode_alias.iloc[i]}" for i in order]
    pool = csr_matrix(
        (np.ones(len(b.cell_ids)), (np.arange(len(b.cell_ids)), b.membership)),
        shape=(len(b.cell_ids), len(b.barcodes)),
    )
    counts = (b.expression @ pool).toarray()
    library = np.asarray(b.libraries @ pool).ravel()
    visible = (chrom == chromosome) & (pos >= bounds[0]) & (pos <= bounds[1])
    anchored = b.reference_fractions > 0
    observed = counts.sum(1) > 0
    cmap = LinearSegmentedColormap.from_list(
        "relative", ["#406da0", "#fbfaf6", "#b5473e"]
    )
    fig = plt.figure(figsize=(9, 9.4), layout="constrained")
    gs = fig.add_gridspec(
        4, 2, width_ratios=[1, 0.028], height_ratios=[1, 1, 0.65, 0.12]
    )
    axes = []
    for j, (ref, use, title) in enumerate(
        [
            (
                b.reference_fractions,
                anchored,
                "Expression relative to external reference",
            ),
            (
                np.median(counts / library, axis=1),
                np.ones(len(pos), bool),
                "Expression relative to the barcode cohort",
            ),
        ]
    ):
        scaled = ref[use] * np.median(counts[use].sum(0)) / ref[use].sum()
        smoothed = infercnv_smoothing(
            counts[use], chrom[use], reference=scaled, window_length=11
        )
        take = (visible & observed)[use]
        x = pos[use][take]
        edges = np.r_[
            x[0] - (x[1] - x[0]) / 2, (x[:-1] + x[1:]) / 2, x[-1] + (x[-1] - x[-2]) / 2
        ]
        ax = fig.add_subplot(gs[j, 0])
        axes.append(ax)
        m = ax.pcolormesh(
            edges,
            np.arange(len(rows) + 1),
            smoothed[take][:, order].T,
            cmap=cmap,
            vmin=-1.3,
            vmax=1.3,
            rasterized=True,
        )
        ax.set_yticks(np.arange(len(rows)) + 0.5, rows, fontsize=7.5)
        ax.set_ylim(len(rows), 0)
        ax.tick_params(axis="x", labelbottom=False)
        for y in (
            np.flatnonzero(np.diff(pd.factorize(groups.clone.to_numpy()[order])[0])) + 1
        ):
            ax.axhline(y, color="#505252", linewidth=0.55, alpha=0.7)
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
        cb = fig.colorbar(m, cax=fig.add_subplot(gs[j, 1]), ticks=[-1, 0, 1])
        cb.set_label("smoothed log₂", fontsize=8)
    ax = fig.add_subplot(gs[2, 0])
    axes.append(ax)
    raw = counts.sum(1)
    expected = (
        b.libraries.sum() * b.reference_fractions * np.exp(run["calibration"]["mu"])
    )
    take = visible & anchored
    values = np.log2((raw[take] + 0.5) / (expected[take] + 0.5))
    ax.scatter(pos[take], values, s=13, alpha=0.65, color="#334b5d", linewidth=0)
    ax.axhline(0, color="#858179", lw=0.75)
    ax.set_title(
        "Pooled counts relative to reference, one dot per reference-backed gene",
        loc="left",
        fontsize=10,
        weight="bold",
    )
    ax.set_ylabel("log₂ ratio")
    ax.set_xlabel(f"{chromosome} position (Mb)")
    ax.grid(axis="y", alpha=0.12)
    for ax in axes:
        ax.set_xlim(bounds)
        for limit in (lo / 1e6, hi / 1e6):
            ax.axvline(limit, color="#797670", ls=":", lw=1.2)
        for i, (a, z) in enumerate(gaps):
            ax.axvspan(a / 1e6, z / 1e6, color="#008d8b", alpha=0.14)
            ax.axvline((a + z) / 2e6, color="#007576", ls="--", lw=1.25)
            if ax == axes[0]:
                ax.text(
                    (a + z) / 2e6,
                    0.985,
                    str(i + 1),
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="top",
                    fontsize=9,
                    weight="bold",
                    color="white",
                    bbox=dict(facecolor="#007576", edgecolor="none", pad=2),
                )
    note = fig.add_subplot(gs[3, :])
    note.axis("off")
    note.text(
        0,
        0.7,
        "Teal bands span the marker gaps. Dotted lines mark the fitted window. Heatmaps use 11-gene triangular smoothing.",
        fontsize=8.4,
    )
    fig.suptitle(
        f"RBL1   |   {chromosome} candidate breakpoints", fontsize=16, weight="bold"
    )
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "chr11-review.png", dpi=150)
    with (args.out / "breakpoints.tsv").open("w") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["cut", "gap_start", "gap_end"])
        writer.writerows((i + 1, *g) for i, g in enumerate(gaps))
    plt.close(fig)


if __name__ == "__main__":
    main()
