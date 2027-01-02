"""Regional likelihood information, kept distinct from posterior certainty."""

import numpy as np

from .style import styled


@styled(grid=False)
def plot_informativeness(evidence, *, calls=None, groups=None, posteriors=None):
    import matplotlib.pyplot as plt

    order = np.arange(len(evidence.barcodes))
    labels = list(evidence.barcodes)
    boundaries = []
    if calls is not None:
        from .genomic_plot import call_row_order, order_barcodes_by_group

        barcodes = calls.barcodes
        if tuple(evidence.barcodes) != tuple(barcodes):
            raise ValueError(
                "evidence and calls barcodes disagree in plot_informativeness"
            )
        if groups is not None and len(groups) != len(barcodes):
            raise ValueError(
                "groups length must match barcode count in plot_informativeness"
            )
        short_ids = calls.barcode_ids
        cells = calls.barcode_cell_counts
        if groups is None or not np.any(groups):
            order = call_row_order(calls, mask=calls.assessed, posteriors=posteriors)
            labels = [f"{bid} ({n})" for bid, n in zip(short_ids, cells)]
        else:
            order, boundaries = order_barcodes_by_group(groups, cells, barcodes)
            labels = [
                f"{'U' if g == 0 else 'G' + str(g)} | {bid} ({n})"
                for g, bid, n in zip(groups, short_ids, cells)
            ]
    regions = len(evidence.chromosomes)
    from .genomic_plot import barcode_panel_height, label_barcode_axis

    fig, ax = plt.subplots(
        figsize=(
            min(28.0, max(9.0, regions * 0.38)),
            barcode_panel_height(
                len(order), per_row=0.23, min_height=3.0, max_height=14.0, pad=2.0
            ),
        ),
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
    if calls is not None and len(order) > 60:
        eff_groups = (
            np.zeros(len(calls.barcodes), int) if groups is None else np.asarray(groups)
        )
        label_barcode_axis(
            ax,
            order,
            eff_groups,
            calls.barcode_ids,
            calls.barcode_cell_counts,
            fontsize=8,
        )
    elif len(order) > 60:
        step = max(1, len(order) // 20)
        ticks = list(range(0, len(order), step))
        ax.set_yticks(ticks, [labels[order[t]] for t in ticks], fontsize=8)
    else:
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
