"""Regional likelihood information, kept distinct from posterior certainty."""

import numpy as np

from .style import styled


@styled(grid=False)
def plot_informativeness(evidence, *, calls=None, groups=None):
    import matplotlib.pyplot as plt

    order = np.arange(len(evidence.barcodes))
    labels = list(evidence.barcodes)
    boundaries = []
    if calls is not None:
        from .genomic_plot import call_row_order, order_barcodes_by_group

        barcodes = calls.barcodes
        short_ids = calls.barcode_ids
        cells = calls.barcode_cell_counts
        if groups is None or not np.any(groups):
            order = call_row_order(calls, mask=calls.assessed)
            labels = [f"{bid} ({n})" for bid, n in zip(short_ids, cells)]
        else:
            order, boundaries = order_barcodes_by_group(groups, cells, barcodes)
            labels = [
                f"{'U' if g == 0 else 'G' + str(g)} | {bid} ({n})"
                for g, bid, n in zip(groups, short_ids, cells)
            ]
    regions = len(evidence.chromosomes)
    fig, ax = plt.subplots(
        figsize=(max(9, regions * 0.38), max(3, len(order) * 0.23 + 2)),
        layout="constrained",
    )
    ax.set_title(
        "Regional data informativeness\n"
        "Conditional on the likelihood model, reference and state catalogue"
    )
    if not regions or not len(order):
        ax.text(0.5, 0.5, "No assessed intervals", ha="center", transform=ax.transAxes)
        ax.set_axis_off()
        return fig
    im = ax.imshow(
        evidence.informativeness[order], aspect="auto", cmap="cividis", vmin=0, vmax=1
    )
    ax.set_yticks(range(len(order)), np.asarray(labels)[order], fontsize=8)
    ax.set_xticks(
        range(regions),
        [
            f"R{i + 1:03d} {c}:{a / 1e6:.1f}–{z / 1e6:.1f} Mb"
            for i, (c, a, z) in enumerate(
                zip(evidence.chromosomes, evidence.starts, evidence.ends)
            )
        ],
        rotation=90,
        fontsize=8,
    )
    for y in boundaries:
        ax.axhline(y, color="black", lw=0.4)
    fig.colorbar(
        im,
        ax=ax,
        label="0: states indistinguishable · 1: likelihood concentrated",
        shrink=0.7,
    )
    return fig
