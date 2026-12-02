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
        from .genomic_plot import call_row_order

        b = calls.prepared.bundle
        cells = np.bincount(b.membership, minlength=len(b.barcodes))
        if groups is None or not np.any(groups):
            order = call_row_order(calls, mask=calls.assessed)
            labels = [f"{bc} ({n})" for bc, n in zip(b.barcodes, cells)]
        else:
            gorder = sorted(set(groups) - {0}, key=lambda g: (-sum(groups == g), g))
            if 0 in groups:
                gorder.append(0)
            order = np.array(
                [
                    i
                    for g in gorder
                    for i in sorted(
                        np.flatnonzero(groups == g),
                        key=lambda i: (-cells[i], b.barcodes[i]),
                    )
                ]
            )
            labels = [
                f"{'U' if g == 0 else 'G' + str(g)} | {bc} ({n})"
                for g, bc, n in zip(groups, b.barcodes, cells)
            ]
            boundaries = np.cumsum([sum(groups == g) for g in gorder])[:-1] - 0.5
    regions = len(evidence.chromosomes)
    fig, ax = plt.subplots(
        figsize=(max(9, regions * 0.38), max(3, len(order) * 0.23 + 2)),
        layout="constrained",
    )
    ax.set_title(
        "Regional data informativeness · not posterior confidence\n"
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
