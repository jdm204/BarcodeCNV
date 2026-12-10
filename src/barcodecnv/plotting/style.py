"""Shared Matplotlib style ("Editorial Lato") for BarcodeCNV figures.

Uses ``matplotlib.rc_context`` so package plotting functions never mutate a
caller's global ``rcParams`` unless ``apply_style()`` is invoked explicitly.
"""

from __future__ import annotations

import functools
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, TypeVar

import matplotlib

_F = TypeVar("_F", bound=Callable[..., Any])

CN_STATE_COLORS: dict[str, str] = {
    "0+0": "#053061",
    "0": "#053061",
    "1+0": "#2166ac",
    "1": "#2166ac",
    "loss": "#2166ac",
    "2+0": "#762a83",
    "3+0": "#9970ab",
    "1+1": "#d9d9d9",
    "2": "#d9d9d9",
    "neutral": "#d9d9d9",
    "2+1": "#ef8a62",
    "3": "#ef8a62",
    "gain": "#ef8a62",
    "2+2": "#f4a582",
    "3+1": "#b2182b",
    "4": "#b2182b",
    "4+1": "#67001f",
    "3+2": "#d6604d",
    "6": "#8c243b",
    "amp": "#8c243b",
}

CN_STATE_COLORS_MUTED: dict[str, str] = {
    **CN_STATE_COLORS,
    "1+1": "#64748B",
    "2": "#64748B",
    "neutral": "#64748B",
    "2+1": "#E07A5F",
    "3": "#E07A5F",
    "gain": "#E07A5F",
}

DISCRETE_CN_COLORS: dict[int, str] = {
    0: "#252525",
    1: "#5794c6",
    2: "#f0f1f4",
    3: "#f4c68a",
    4: "#e58c58",
    5: "#c84b40",
    6: "#8c243b",
}
UNASSESSED_CN_COLOR: str = "#E2E6EC"
LOH_FILL_COLOR: str = "#ddd0ee"
LOH_EDGE_COLOR: str = "#542788"


def discrete_cn_color(total_cn: int | None) -> str:
    """Map an integer total copy number (or ``None``) to its canonical hex colour."""
    if total_cn is None or total_cn < 0:
        return UNASSESSED_CN_COLOR
    return DISCRETE_CN_COLORS.get(min(int(total_cn), 6), DISCRETE_CN_COLORS[6])


def discrete_cn_colors_list(max_cn: int = 6) -> list:
    """Ordered colour list for discrete CN 0..max_cn (monotonically darker red for CN >= 7)."""
    import numpy as np

    n_max = max(6, int(max_cn))
    colors: list = [DISCRETE_CN_COLORS[i] for i in range(7)]
    extra = n_max - 6
    if extra > 0:
        dark_start = np.array([0x61, 0x12, 0x29], dtype=float) / 255.0
        dark_end = np.array([0x2A, 0x05, 0x11], dtype=float) / 255.0
        for t in np.linspace(0.0, 1.0, extra):
            rgb = dark_start * (1.0 - t) + dark_end * t
            colors.append(tuple(float(c) for c in rgb))
    return colors


def segment_chromosome_offsets(df, *, gap: float = 1.5e7):
    """Compute cumulative display offsets and centres for a segment DataFrame."""
    chroms = list(dict.fromkeys(df["chromosome"]))
    offsets: dict[str, float] = {}
    centers: list[tuple[str, float]] = []
    cursor = 0.0
    for ch in chroms:
        span = float(df.loc[df["chromosome"] == ch, "end"].max())
        offsets[ch] = cursor
        centers.append((ch, cursor + 0.5 * span))
        cursor += span + gap
    return chroms, offsets, centers


EDITORIAL_LATO_RC: dict[str, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": [
        "Lato",
        "Liberation Sans",
        "Helvetica",
        "Arial",
        "DejaVu Sans",
    ],
    "mathtext.fontset": "stixsans",
    "font.size": 9.0,
    "text.color": "#1C2129",
    "figure.facecolor": "#FFFFFF",
    "figure.edgecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#4B5563",
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": "#1C2129",
    "axes.labelsize": 9.0,
    "axes.labelpad": 5.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 8.0,
    "axes.axisbelow": True,
    "axes.grid": False,
    "axes.grid.axis": "y",
    "grid.color": "#E2E6EC",
    "grid.linewidth": 0.5,
    "grid.linestyle": "--",
    "xtick.color": "#64748B",
    "ytick.color": "#64748B",
    "xtick.labelcolor": "#475569",
    "ytick.labelcolor": "#475569",
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.pad": 4.0,
    "ytick.major.pad": 4.0,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.frameon": False,
    "legend.fontsize": 8.0,
    "legend.handlelength": 1.35,
    "legend.handletextpad": 0.45,
    "lines.linewidth": 1.7,
    "lines.markersize": 4.6,
    "patch.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "#FFFFFF",
    "savefig.edgecolor": "#FFFFFF",
}


def _resolved_rc(
    overrides: dict[str, Any] | None = None,
    *,
    grid: bool = False,
) -> dict[str, Any]:
    rc = dict(EDITORIAL_LATO_RC)
    if grid:
        rc["axes.grid"] = True
        rc["ytick.major.size"] = 0.0
        rc["ytick.major.width"] = 0.0
    if overrides:
        rc.update(overrides)
    return rc


@contextmanager
def plot_style(
    overrides: dict[str, Any] | None = None,
    *,
    grid: bool = False,
) -> Iterator[None]:
    """Temporarily apply the Editorial Lato Matplotlib style."""
    with matplotlib.rc_context(_resolved_rc(overrides, grid=grid)):
        yield


def apply_style(
    overrides: dict[str, Any] | None = None,
    *,
    grid: bool = True,
) -> None:
    """Apply the Editorial Lato Matplotlib style globally to ``matplotlib.rcParams``."""
    matplotlib.rcParams.update(_resolved_rc(overrides, grid=grid))


def styled(
    overrides: dict[str, Any] | None = None,
    *,
    grid: bool = False,
) -> Callable[[_F], _F]:
    """Decorate a plotting function so it renders under ``plot_style``."""

    def decorator(fn: _F) -> _F:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            plt_mod = sys.modules.get("matplotlib.pyplot")
            before = set(plt_mod.get_fignums()) if plt_mod is not None else set()
            try:
                with plot_style(overrides, grid=grid):
                    return fn(*args, **kwargs)
            except BaseException:
                plt_after = sys.modules.get("matplotlib.pyplot")
                if plt_after is not None:
                    for num in set(plt_after.get_fignums()) - before:
                        plt_after.close(num)
                raise

        return wrapper  # type: ignore[return-value]

    return decorator
