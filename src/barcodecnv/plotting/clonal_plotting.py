"""Plotting helpers for genome-wide clonal HMM segments and composed clone tracks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.cn_states import parse_cn_state
from .style import (
    CN_STATE_COLORS_MUTED,
    DISCRETE_CN_COLORS,
    LOH_EDGE_COLOR,
    LOH_FILL_COLOR,
    UNASSESSED_CN_COLOR,
    discrete_cn_color,
    plot_style,
    segment_chromosome_offsets,
)


def plot_clonal_profile(profile):
    """Plot genome-wide clonal HMM segments (dosage and dual het-site track)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    with plot_style(grid=True):
        df = profile.segments
        if df.empty:
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.text(
                0.5,
                0.5,
                "No active genes available for clonal HMM",
                ha="center",
                va="center",
            )
            ax.axis("off")
            return fig

        dual = profile.kind == "dual"
        nrows = 2 if dual else 1
        fig, axes = plt.subplots(
            nrows,
            1,
            figsize=(15, 3.2 * nrows + 0.8),
            sharex=True,
            layout="constrained",
        )
        axes = np.atleast_1d(axes)

        chroms, offsets, centers = segment_chromosome_offsets(df)
        colors = CN_STATE_COLORS_MUTED
        chrom_spans = {
            ch: (
                offsets[ch],
                offsets[ch] + float(df.loc[df["chromosome"] == ch, "end"].max()),
            )
            for ch in chroms
        }
        for ax in axes:
            for idx_c, ch in enumerate(chroms):
                if idx_c % 2 == 1:
                    lo_c, hi_c = chrom_spans[ch]
                    ax.axvspan(lo_c, hi_c, color="#F8FAFC", zorder=0)
            for ch in chroms[1:]:
                ax.axvline(offsets[ch] - 7.5e6, color="#E2E8F0", lw=0.7, zorder=1)

        ax0 = axes[0]
        ax0.axhline(1.0, color="#94A3B8", lw=0.9, ls="--", zorder=1)
        seen_states: dict[str, str] = {}
        for row in df.itertuples():
            x0 = offsets[row.chromosome] + float(row.start)
            x1 = offsets[row.chromosome] + float(row.end)
            is_base = bool(row.is_baseline)
            col = "#64748B" if is_base else colors.get(str(row.state), "#334155")
            lbl = f"{row.state} (baseline)" if is_base else str(row.state)
            seen_states.setdefault(lbl, col)
            ax0.hlines(row.obs_dosage, x0, x1, colors=col, lw=3.0, zorder=3)
            ax0.hlines(
                row.expected_fold,
                x0,
                x1,
                colors=col,
                lw=1.1,
                linestyles=":",
                alpha=0.85,
                zorder=2,
            )
        ref_mode = profile.metadata.get("reference_mode", "reference_free").replace(
            "_", " "
        )
        ax0.set_ylabel("Clonal dosage ratio\n(NB-detection / shrunk ref)")
        ploidy_lbl = (
            f"assumed baseline {profile.ploidy:.0f}N (counts-only; unverified without alleles)"
            if (not dual and not np.isclose(profile.ploidy, 2.0))
            else f"baseline {profile.ploidy:.0f}N"
        )
        ax0.set_title(
            f"Clonal HMM segments · {profile.kind} · {ref_mode} · {ploidy_lbl}",
            loc="left",
        )
        ymax = max(2.2, float(np.nanmax(df["obs_dosage"])) * 1.12)
        ax0.set_ylim(0.0, ymax)

        if dual:
            ax1 = axes[1]
            use_callable = (
                "callable_het_rate" in df.columns
                and df["callable_het_rate"].notna().any()
            )
            for row in df.itertuples():
                x0 = offsets[row.chromosome] + float(row.start)
                x1 = offsets[row.chromosome] + float(row.end)
                val = (
                    getattr(row, "callable_het_rate", float("nan"))
                    if use_callable
                    else row.het_gene_fraction
                )
                if np.isfinite(val):
                    col = (
                        "#64748B"
                        if row.is_baseline
                        else colors.get(str(row.state), "#334155")
                    )
                    ax1.hlines(val, x0, x1, colors=col, lw=3.0, zorder=3)
            ax1.set_ylabel(
                "Callable-site het rate"
                if use_callable
                else "Het-SNP active-gene fraction"
            )
            ax1.set_title(
                "Allelic heterozygosity track",
                loc="left",
            )
            ax1.set_ylim(-0.04, 1.04)

        x_hi = max(hi for _, hi in chrom_spans.values())
        axes[-1].set_xlim(-5e6, x_hi + 5e6)
        axes[-1].set_xticks(
            [c[1] for c in centers],
            [c[0].replace("chr", "") for c in centers],
        )
        axes[-1].set_xlabel("Chromosome")

        handles = [
            Patch(facecolor=col, edgecolor="none", label=lbl)
            for lbl, col in seen_states.items()
        ]
        handles.extend(
            [
                Line2D([], [], color="#334155", lw=3.0, label="Observed dosage"),
                Line2D(
                    [],
                    [],
                    color="#334155",
                    lw=1.2,
                    ls=":",
                    label="Expected fold",
                ),
            ]
        )
        fig.legend(
            handles=handles,
            loc="outside lower center",
            ncol=min(len(handles), 6),
            frameon=False,
        )
        return fig


def plot_composed_clone_states(result):
    """Plot composed clone × genome state tracks (clonal + subclonal)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    with plot_style(grid=False):
        df = result.composed
        if df.empty:
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.text(0.5, 0.5, "No clone state calls to plot", ha="center", va="center")
            ax.axis("off")
            return fig

        cn_colors = DISCRETE_CN_COLORS
        unassessed_color = UNASSESSED_CN_COLOR
        b0 = int(round(result.ploidy))

        groups = sorted(df["group"].unique().tolist())
        chroms, offsets, centers = segment_chromosome_offsets(df)
        chrom_spans = {
            ch: (
                offsets[ch],
                offsets[ch] + float(df.loc[df["chromosome"] == ch, "end"].max()),
            )
            for ch in chroms
        }
        member_counts = (
            df.groupby("group")["members"].first().to_dict()
            if "members" in df.columns
            else {}
        )

        fig, ax = plt.subplots(
            figsize=(16, max(3.2, 0.62 * len(groups) + 1.8)),
            layout="constrained",
        )
        ax.set_facecolor("#FAFBFC")

        seen_cns: set[int] = set()
        has_loh = False
        has_subclonal = False
        has_unassessed = False

        for y_idx, g in enumerate(groups):
            sub = df[df["group"] == g]
            for row in sub.itertuples():
                x0 = offsets[row.chromosome] + float(row.start)
                x1 = offsets[row.chromosome] + float(row.end)
                width = max(x1 - x0, 1.0)
                tot_cn, is_loh = parse_cn_state(row.state, baseline_ploidy=b0)
                if tot_cn is None:
                    col = unassessed_color
                    has_unassessed = True
                else:
                    seen_cns.add(min(tot_cn, 6))
                    col = discrete_cn_color(tot_cn)
                diverges = (
                    row.call_source == "subclonal"
                    and pd.notna(row.state)
                    and (
                        pd.isna(row.clonal_background)
                        or str(row.state) != str(row.clonal_background)
                    )
                )
                if diverges:
                    has_subclonal = True
                ax.add_patch(
                    Rectangle(
                        (x0, y_idx - 0.38),
                        width,
                        0.76,
                        facecolor=col,
                        edgecolor="#1C2129" if diverges else "none",
                        linewidth=0.8 if diverges else 0.0,
                        zorder=3 if diverges else 2,
                    )
                )
                if is_loh:
                    has_loh = True
                    ax.add_patch(
                        Rectangle(
                            (x0, y_idx - 0.38),
                            width,
                            0.76,
                            facecolor=LOH_FILL_COLOR if tot_cn == 2 else "none",
                            edgecolor=LOH_EDGE_COLOR,
                            hatch="////",
                            linewidth=0.0,
                            alpha=0.8 if tot_cn == 2 else 0.65,
                            zorder=4,
                        )
                    )

        for ch in chroms[1:]:
            ax.axvline(offsets[ch] - 7.5e6, color="#CBD5E1", lw=0.7, zorder=1)
        for y_sep in range(len(groups) - 1):
            ax.axhline(y_sep + 0.5, color="#FFFFFF", lw=1.2, zorder=5)

        y_labels = []
        for g in groups:
            m = member_counts.get(g)
            if m is not None and pd.notna(m):
                m_i = int(m)
                y_labels.append(f"Clone {g} · {m_i} barcode{'s' if m_i != 1 else ''}")
            else:
                y_labels.append(f"Clone {g}")
        ax.set_yticks(range(len(groups)), y_labels)
        ax.set_ylim(len(groups) - 0.5, -0.5)
        x_hi = max(hi for _, hi in chrom_spans.values())
        ax.set_xlim(-5e6, x_hi + 5e6)
        ax.set_xticks(
            [c[1] for c in centers],
            [c[0].replace("chr", "") for c in centers],
        )
        ax.set_xlabel("Chromosome")
        ref_mode = result.clonal_profile.metadata.get(
            "reference_mode", "reference_free"
        ).replace("_", " ")
        ploidy_lbl = (
            f"assumed {result.ploidy:.0f}N (counts-only)"
            if (result.kind == "counts" and not np.isclose(result.ploidy, 2.0))
            else f"{result.ploidy:.0f}N"
        )
        ax.set_title(
            f"Clone copy-number states (clonal + subclonal) · {result.kind} · {ref_mode} · {ploidy_lbl}",
            loc="left",
        )

        handles = []
        for cn in sorted(seen_cns):
            lbl = f"CN {cn}+" if cn == 6 else f"CN {cn}"
            handles.append(
                Patch(
                    facecolor=cn_colors[cn],
                    edgecolor="#94A3B8" if cn == 2 else "none",
                    linewidth=0.5 if cn == 2 else 0.0,
                    label=lbl,
                )
            )
        if has_loh:
            handles.append(
                Patch(
                    facecolor=LOH_FILL_COLOR,
                    edgecolor=LOH_EDGE_COLOR,
                    hatch="////",
                    label="LOH (minor = 0, CN ≥ 2)",
                )
            )
        if has_subclonal:
            handles.append(
                Patch(
                    facecolor="white",
                    edgecolor="#1C2129",
                    linewidth=0.9,
                    label="Subclonal divergence",
                )
            )
        if has_unassessed:
            handles.append(
                Patch(
                    facecolor=unassessed_color,
                    edgecolor="none",
                    label="Unassessed",
                )
            )
        if handles:
            fig.legend(
                handles=handles,
                loc="outside lower center",
                ncol=min(len(handles), 8),
                frameon=False,
            )
        return fig
