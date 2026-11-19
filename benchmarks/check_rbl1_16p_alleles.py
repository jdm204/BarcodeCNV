"""Check the first chr16p counts breakpoint against measured alleles reserved from both fits."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from barcodecnv import api


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("prepared_dual", type=Path)
    args.add_argument("reviewed_barcodes", type=Path)
    args.add_argument("compared_gaps", type=Path)
    args.add_argument("out", type=Path)
    config = args.parse_args()
    out = config.out
    out.mkdir(parents=True, exist_ok=False)
    bundle = api.load_prepared(config.prepared_dual).bundle
    labels = pd.read_csv(config.reviewed_barcodes, sep="\t")
    clones = labels[["barcode", "clone"]].drop_duplicates().set_index("barcode").clone
    g2 = np.array([clones[b] == "G2" for b in bundle.barcode_labels])
    gaps = pd.read_csv(config.compared_gaps, sep="\t")
    old, new = [
        gaps[gaps.source == method].sort_values("gap_start").iloc[0]
        for method in ("catalogue", "native")
    ]
    width = new.gap_start - old.gap_end
    assert width > 0
    regions = (
        ("left", old.gap_start - width, old.gap_start),
        ("disputed", old.gap_end, new.gap_start),
        ("right", new.gap_end, new.gap_end + width),
    )
    positions = bundle.loci.position
    chrom = np.asarray(bundle.grid.chrom)[bundle.loci.marker]
    rows = []
    for zone, left, right in regions:
        sites = np.flatnonzero(
            (chrom == "chr16") & (positions > left) & (positions <= right)
        )
        data = pd.DataFrame(
            dict(zone=zone, position=positions[sites], heterozygosity=bundle.het[sites])
        )
        for group, mask in (("G2", g2), ("other", ~g2)):
            a, b = [
                np.asarray(x.tocsr()[sites][:, mask].sum(axis=1)).ravel()
                for x in (bundle.h1, bundle.h2)
            ]
            data[group + "_h1"] = a
            data[group + "_h2"] = b
            depth = a + b
            # Probability of different haplotypes for two distinct reads at this SNP.
            data[group + "_diversity"] = (
                2 * a * b / np.where(depth >= 2, depth * (depth - 1), np.nan)
            )
        rows.append(data)
    sites = pd.concat(rows, ignore_index=True)
    sites.to_csv(out / "measured-sites.tsv", index=False, sep="\t")
    for zone, d in sites.dropna().groupby("zone", sort=False):
        d = d[d.heterozygosity > 0]
        if len(d):
            print(
                zone,
                len(d),
                d.G2_h1.sum() + d.G2_h2.sum(),
                np.average(
                    d[["G2_diversity", "other_diversity"]],
                    axis=0,
                    weights=d.heterozygosity,
                ),
            )

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 4.7), layout="constrained")
    for axis, group, name in zip(
        axes,
        ("G2", "other"),
        ("Reviewed G2 · 5 barcodes", "Other 12 barcodes"),
        strict=True,
    ):
        d = sites.dropna().loc[lambda x: x.heterozygosity > 0]
        depth = d[group + "_h1"] + d[group + "_h2"]
        minor = np.minimum(d[group + "_h1"], d[group + "_h2"]) / depth
        axis.axvspan(old.gap_end / 1e6, new.gap_start / 1e6, color="#f0f1f4")
        axis.axvline(
            (old.gap_start + old.gap_end) / 2e6, linestyle="--", color="#bc641a"
        )
        axis.axvline((new.gap_start + new.gap_end) / 2e6, color="#00796b")
        axis.scatter(
            d.position / 1e6,
            minor,
            s=8 + 8 * np.sqrt(depth),
            alpha=0.58,
            marker="o",
            linewidths=0.35,
            edgecolors="white",
            color="#30445d",
            clip_on=False,
        )
        axis.set_ylim(-0.05, 0.56)
        axis.set_yticks([0, 0.25, 0.5])
        axis.set_title(name, loc="left", fontsize=11)
        axis.spines[["right", "top"]].set_visible(False)
    axes[-1].set_xlabel("Chromosome 16 position (Mb)")
    axes[0].legend(
        handles=[
            Line2D([], [], linestyle="--", color="#bc641a", label="Pre-branch counts"),
            Line2D([], [], color="#00796b", label="Rethink counts"),
        ],
        loc="upper left",
        bbox_to_anchor=(0, 1.48),
        ncol=2,
        frameon=False,
    )
    fig.supylabel("Minor haplotype read fraction", fontsize=10)
    fig.savefig(out / "measured-alleles.png", dpi=170)


if __name__ == "__main__":
    main()
