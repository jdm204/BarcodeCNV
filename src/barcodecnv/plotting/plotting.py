"""Production figures use observed data and fitted summaries, never CN truth."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb

from .style import styled

COLORS = ("#43a58e", "#ec861b", "#3e70b7", "#a454a0", "#8c6d31")


def _cn_colors(probabilities):
    """Use the same class colours and probability saturation at both levels."""
    p = np.asarray(probabilities, dtype=float)
    n_classes = p.shape[-1]
    palette = np.asarray([to_rgb(c) for c in COLORS])
    colors = palette[p.argmax(-1) % len(palette)]
    if n_classes <= 1:
        alpha = np.ones(p.shape[:-1], dtype=float)
    else:
        alpha = np.clip((p.max(-1) - 1.0 / n_classes) / (1.0 - 1.0 / n_classes), 0, 1)
    return 1 - alpha[:, :, None] * (1 - colors)


def _symmetric_limits(values, *, mask=None, quantile=None):
    """Centre signed data on zero, optionally using a robust quantile over masked columns."""
    arr = np.asarray(values, dtype=float)
    if mask is not None:
        arr = arr[..., np.asarray(mask, dtype=bool)]
    finite = arr[np.isfinite(arr)]
    if not finite.size:
        limit = 0.0
    elif quantile is not None:
        limit = float(np.quantile(np.abs(finite), quantile))
    else:
        limit = float(np.max(np.abs(finite)))
    # Matplotlib needs a nonzero range for empty or uniformly zero panels.
    limit = limit or 1.0
    return dict(vmin=-limit, vmax=limit)


def _finish(fig, path, **options):
    """Return an open figure for notebooks; close only figures saved by this call."""
    if path is not None:
        try:
            fig.savefig(path, dpi=220, **options)
        finally:
            plt.close(fig)
    return fig


@styled(grid=True)
def plot_signal(result, path=None):
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    null = result.null_scores
    finite_null = (
        np.asarray(null[:, 0], dtype=float)[np.isfinite(null[:, 0])]
        if len(null)
        else np.empty(0, dtype=float)
    )
    if len(finite_null):
        ax.hist(
            finite_null,
            bins=min(30, max(5, int(np.sqrt(len(finite_null))))),
            color="#8ba8bd",
            label="Shuffled cell–barcode labels",
        )
        if np.isfinite(result.scores.joint):
            ax.axvline(
                result.scores.joint,
                color="#b54236",
                linewidth=2,
                label="Observed labels",
            )
        ax.set_title(
            f"Barcode-associated regional signal: permutation p = {result.pvalue:.4g}"
        )
        ax.legend(fontsize=9)
    else:
        ax.text(
            0.5,
            0.5,
            "Not assessable: fewer than two lineage barcodes",
            ha="center",
            va="center",
            transform=ax.transAxes,
            wrap=True,
        )
    ax.set(xlabel="Regional count statistic", ylabel="Permutations")
    return _finish(fig, path)
