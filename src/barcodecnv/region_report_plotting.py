"""Multi-page Matplotlib rendering for materialized regional report tables."""

import numpy as np


def _page(report, title, n=1):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(n, 1, figsize=(11.7, 8.3), squeeze=False)
    fig.subplots_adjust(left=0.23, right=0.91, bottom=0.19, top=0.86, hspace=0.55)
    m = report.metadata
    fig.suptitle(
        f"{title}\n{m['chromosome']}:{m['start']:,}-{m['end']:,} · {m['genome']}",
        fontsize=14,
    )
    fig.text(
        0.03,
        0.025,
        "0-based half-open coordinates · "
        + m["source_stage"]
        + " · "
        + (
            "ROI hierarchical row order"
            if m.get("regional_ordering")
            else (
                "ROI call-based row order"
                if m.get("barcode_order") == "regional calls"
                else "evidence and saved analysis"
            )
        ),
        fontsize=8,
    )
    return fig, axes[:, 0]


def _barcode_rows(ax, barcodes, *, show_groups=True):
    labels = barcodes.label.tolist()
    if show_groups and "group" in barcodes:
        groups = barcodes.group.to_numpy()
        labels = [f"{label} · G{group}" for label, group in zip(labels, groups)]
        for boundary in np.flatnonzero(groups[1:] != groups[:-1]) + 0.5:
            ax.axhline(boundary, color="#555555", lw=0.7)
    ax.set_yticks(np.arange(len(barcodes)), labels, fontsize=8)


def _heat(ax, report, table, value, title, *, vmin=None, vmax=None, cmap="PuOr_r"):
    import matplotlib.pyplot as plt

    m = report.metadata
    b = report.tables["barcodes"]
    order = b.barcode.tolist()
    if table.empty:
        ax.text(
            0.5,
            0.5,
            "No observations in this view",
            ha="center",
            transform=ax.transAxes,
        )
        ax.set_title(title)
        return
    starts = np.sort(table.start.unique())
    values = (
        table.pivot(index="barcode", columns="start", values=value)
        .reindex(index=order, columns=starts)
        .to_numpy(float)
    )
    edges = np.r_[starts, table.end.max()] / 1e6
    artist = ax.pcolormesh(
        edges,
        np.arange(len(order) + 1) - 0.5,
        np.ma.masked_invalid(values),
        cmap=plt.get_cmap(cmap).with_extremes(bad="#dddddd"),
        vmin=vmin,
        vmax=vmax,
        rasterized=True,
    )
    ax.set_ylim(len(order) - 0.5, -0.5)
    _barcode_rows(ax, b, show_groups=m.get("row_order") == "group")
    for x in [m["start"], m["end"]]:
        ax.axvline(x / 1e6, color="#b2182b", ls="--", lw=1.2)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(f"{m['chromosome']} position (Mb)")
    cb = ax.figure.colorbar(artist, ax=ax, pad=0.015, shrink=0.8)
    if value == "phased_fraction":
        cb.set_ticks(
            [0, 0.25, 1 / 3, 0.5, 2 / 3, 0.75, 1],
            labels=["0", "1/4", "1/3", "1/2", "2/3", "3/4", "1"],
        )


def figures(report):
    """Yield independent figures; the caller owns their lifetime."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    t = report.tables
    m = report.metadata
    b = t["barcodes"]
    B = len(b)
    fig, axes = _page(report, "Expression evidence and coverage", 2)
    smooth = t["smoothed_expression"]
    ax = axes[0]
    if smooth.empty:
        ax.text(
            0.5,
            0.5,
            "No expressed genes in this view",
            ha="center",
            transform=ax.transAxes,
        )
    else:
        genes = (
            smooth[["gene", "position"]]
            .drop_duplicates()
            .sort_values("position", kind="stable")
        )
        values = smooth.pivot(
            index="barcode", columns="gene", values="smoothed_log2"
        ).reindex(index=b.barcode, columns=genes.gene)
        positions = genes.position.to_numpy()
        edges = (
            np.r_[m["view_start"], (positions[:-1] + positions[1:]) / 2, m["view_end"]]
            / 1e6
        )
        artist = ax.pcolormesh(
            edges,
            np.arange(B + 1) - 0.5,
            np.ma.masked_invalid(values.to_numpy()),
            cmap=plt.get_cmap("PuOr_r").with_extremes(bad="#dddddd"),
            vmin=-1,
            vmax=1,
            rasterized=True,
        )
        ax.set_ylim(B - 0.5, -0.5)
        _barcode_rows(ax, b, show_groups=m.get("row_order") == "group")
        fig.colorbar(artist, ax=ax, pad=0.015, shrink=0.8)
    ax.set_title(
        "Cohort-relative expression · inferCNV-like 101-gene smoothing", fontsize=11
    )
    ax.set_xlabel(f"{m['chromosome']} position (Mb)")
    for x in [m["start"], m["end"]]:
        ax.axvline(x / 1e6, color="#b2182b", ls="--", lw=1.2)
    x = t["expression_bins"].copy()
    x["log10_count"] = np.log10(1 + x["count"])
    _heat(
        axes[1],
        report,
        x,
        "log10_count",
        "Coverage · log10(1 + counts)",
        vmin=0,
        cmap="viridis",
    )
    fig.text(
        0.23,
        0.075,
        "Dashed lines: requested region. Grey: unavailable, not neutral. Relative expression is not a CN call.",
        fontsize=8,
    )
    yield fig

    if "allele_bins" in t:
        from .hf_plotting import hf_colormap

        fig, axes = _page(report, "Allele evidence and coverage", 2)
        _heat(
            axes[0],
            report,
            t["allele_bins"],
            "phased_fraction",
            f"Phase-oriented HF · {m['hf_palette']} allele-ratio colours",
            vmin=0,
            vmax=1,
            cmap=hf_colormap(m["hf_palette"]),
        )
        a = t["allele_bins"].copy()
        a["log10_depth"] = np.log10(1 + a.observations)
        _heat(
            axes[1],
            report,
            a,
            "log10_depth",
            "Allele coverage · log10(1 + observations)",
            vmin=0,
            cmap="viridis",
        )
        fig.text(
            0.03,
            0.075,
            f"HF uses saved phase and heterozygosity weights; grey = unavailable phase or <{m['min_allele_observations']} effective observations.\nOrientation is local to discovery windows. Colour anchors show fractions, not CN assignments; raw coverage includes all sites.",
            fontsize=8,
        )
        yield fig

    genes = t["genes"]
    roi = genes[genes.in_roi & (genes.total_counts > 0)].copy()
    top = (
        roi.assign(rank=roi.contrast_contribution.abs())
        .sort_values(["rank", "total_counts"], ascending=False, na_position="last")
        .head(m["top_genes"])
        .sort_values(["start", "end", "gene"], kind="stable")
    )
    fig, axes = _page(report, "Individual-gene expression within the requested region")
    if top.empty:
        for ax in axes:
            ax.text(
                0.5,
                0.5,
                "No expressed genes in the requested region",
                ha="center",
                transform=ax.transAxes,
            )
    else:
        ax = axes[0]
        positions = np.arange(len(top))
        expr = (
            t["gene_expression"]
            .pivot(index="barcode", columns="gene", values="log2_relative")
            .reindex(index=b.barcode, columns=top.gene)
        )
        artist = ax.imshow(
            expr,
            aspect="auto",
            cmap=plt.get_cmap("PuOr_r").with_extremes(bad="#dddddd"),
            vmin=-2,
            vmax=2,
        )
        ax.set_xticks(
            positions,
            top.gene_name.fillna(top.gene).astype(str),
            rotation=60,
            ha="right",
            fontsize=7,
        )
        _barcode_rows(ax, b, show_groups=m.get("row_order") == "group")
        ax.set_title(
            "Selected genes in genomic order · log2 expression / cohort exposure",
            fontsize=11,
        )
        fig.colorbar(artist, ax=ax, pad=0.015, shrink=0.8)
    fig.subplots_adjust(hspace=0.9, bottom=0.2)
    fig.text(
        0.03,
        0.08,
        "Unsmoothed expression; not CN calls. A selected gene subset, not a complete genomic track.\nColumns are in genomic order with equal widths, not proportional genomic distances; full gene tables are exportable.",
        fontsize=8,
    )
    yield fig

    fig, axes = _page(report, "Gene removal sensitivity", 2)
    removal = t["gene_removal"]
    if not removal.empty:
        pivot = removal.pivot(
            index="barcode", columns="removed_genes", values="log2_relative"
        ).reindex(index=b.barcode)
        artist = axes[0].imshow(
            pivot,
            aspect="auto",
            cmap=plt.get_cmap("PuOr_r").with_extremes(bad="#dddddd"),
            vmin=-1.5,
            vmax=1.5,
        )
        axes[0].set_xticks(
            np.arange(len(pivot.columns)), [f"Remove {k}" for k in pivot.columns]
        )
        _barcode_rows(axes[0], b, show_groups=m.get("row_order") == "group")
        fig.colorbar(artist, ax=axes[0], pad=0.015, shrink=0.8)
        axes[0].set_title(
            "ROI log2 relative expression after cumulative gene removal", fontsize=11
        )
    else:
        axes[0].text(
            0.5,
            0.5,
            "No measured gene contrast",
            ha="center",
            transform=axes[0].transAxes,
        )
    if not top.empty:
        axes[1].bar(np.arange(len(top)), top.leave_one_gene_retention, color="#2878a0")
        axes[1].axhline(1, color="#b2182b", ls="--", lw=1.2)
        axes[1].set_xticks(
            np.arange(len(top)),
            top.gene_name.fillna(top.gene).astype(str),
            rotation=60,
            ha="right",
            fontsize=7,
        )
        axes[1].set_ylabel("Pattern retention")
        axes[1].set_title(
            "Remove each displayed gene separately; retain original ROI pattern",
            fontsize=11,
        )
    fig.subplots_adjust(bottom=0.2)
    fig.text(
        0.03,
        0.08,
        "Removal order: descending absolute contribution. Whole-assay libraries stay fixed; cohort exposure is recomputed.\nRetention: 1 = preserved; 0 = no projection; negative = reversed. Undefined values are omitted. Same-data diagnostics, not validation.",
        fontsize=8,
    )
    yield fig

    if "candidates" in t:
        candidates = t["candidates"]
        cols = [
            c
            for c in [
                "region_id",
                "start",
                "end",
                "expression_score",
                "hf_score",
                "expression_spatial_cosine",
                "selected",
            ]
            if c in candidates
        ]
        for offset in range(0, max(len(candidates), 1), 14):
            fig, axes = _page(report, "Available candidate assessment", 1)
            ax = axes[0]
            ax.axis("off")
            if candidates.empty:
                ax.text(0.5, 0.5, "No saved candidate overlaps this view", ha="center")
            else:
                frame = candidates.iloc[offset : offset + 14][cols].copy()
                for c in ["start", "end"]:
                    frame[c] = frame[c].map(lambda x: f"{x / 1e6:.2f} Mb")
                for c in ["expression_score", "hf_score", "expression_spatial_cosine"]:
                    if c in frame:
                        frame[c] = frame[c].map(
                            lambda x: f"{x:.2f}" if np.isfinite(x) else "unavailable"
                        )
                labels = {
                    "expression_score": "Expression\nscore",
                    "hf_score": "HF\nscore",
                    "expression_spatial_cosine": "Spatial\ncosine",
                    "region_id": "Candidate",
                }
                tab = ax.table(
                    cellText=frame.astype(str).values,
                    colLabels=[labels.get(c, c) for c in cols],
                    loc="center",
                    cellLoc="center",
                )
                tab.auto_set_font_size(False)
                tab.set_fontsize(8)
                tab.scale(1.15, 2)
            fig.text(
                0.03,
                0.075,
                "Saved candidates keep their original coordinates. Overlap does not imply evidence for the entire requested region.\nScores are diagnostics, not probabilities. Full metrics are available in the exported candidate table.",
                fontsize=8,
            )
            yield fig

    if "candidates" in t and "expression_remove_top1_retention" in t["candidates"]:
        exact = t["candidates"].loc[
            (t["candidates"].start == m["start"]) & (t["candidates"].end == m["end"])
        ]
        names = t["genes"].set_index("gene").gene_name.to_dict()
        for candidate in exact.itertuples():
            fig, axes = _page(report, "Held-out gene-removal sensitivity")
            ax = axes[0]
            ax.axis("off")
            rows = []
            for k in (1, 2, 3):
                for direction in ("ab", "ba"):
                    prefix = f"expression_remove_top{k}"
                    genes = getattr(candidate, f"{prefix}_genes_{direction}")
                    genes = (
                        ", ".join(names.get(g, g) for g in genes.split(";"))
                        if isinstance(genes, str)
                        else "unavailable"
                    )
                    retention = getattr(candidate, f"{prefix}_retention_{direction}")
                    rows.append(
                        [
                            str(k),
                            direction.upper(),
                            genes,
                            f"{retention:.1%}"
                            if np.isfinite(retention)
                            else "undefined",
                        ]
                    )
            tab = ax.table(
                cellText=rows,
                colLabels=[
                    "Genes removed",
                    "Train → test",
                    "Training-ranked genes",
                    "Held-out retention",
                ],
                colWidths=[0.15, 0.15, 0.48, 0.22],
                loc="center",
                cellLoc="center",
            )
            tab.auto_set_font_size(False)
            tab.set_fontsize(9)
            tab.scale(1.1, 2.4)
            ax.set_title(
                f"{candidate.region_id}: exact requested candidate · frozen expression contrast",
                fontsize=11,
            )
            fig.text(
                0.03,
                0.09,
                "Genes ranked by individual deletion in training cells, then deleted together in held-out cells.\nA/B are cell halves; libraries, learned pattern and global centring stay fixed. Negative retention means reversal.\nThis differs from the pooled, same-data removal page. Consult saved selection metadata for which diagnostics were applied.",
                fontsize=8,
            )
            yield fig

    if "calls" in t:
        fig, axes = _page(report, "Available copy-number calls", 1)
        ax = axes[0]
        frame = t["calls"]
        if frame.empty:
            ax.text(
                0.5,
                0.5,
                "No called interval overlaps this view",
                ha="center",
                transform=ax.transAxes,
            )
        else:
            index = {bc: i for i, bc in enumerate(b.barcode)}
            vertices = []
            values = []
            for r in frame.itertuples():
                y = index[r.barcode]
                a = max(r.start, m["view_start"]) / 1e6
                z = min(r.end, m["view_end"]) / 1e6
                vertices.append(
                    [(a, y - 0.45), (z, y - 0.45), (z, y + 0.45), (a, y + 0.45)]
                )
                values.append(r.total_cn)
                if z - a > (m["view_end"] - m["view_start"]) / 1e6 / 15:
                    ax.text(
                        (a + z) / 2,
                        y,
                        f"{r.state}\n{r.state_probability:.2f}",
                        ha="center",
                        va="center",
                        fontsize=6,
                    )
            from matplotlib.patches import Patch

            from .cn_plotting import _palette

            unique = sorted(set(values))
            if max(unique) <= 6:
                colors = dict(
                    zip(
                        unique,
                        _palette([(int(v), 0) for v in unique], "cn_allele_symbols"),
                    )
                )
            else:
                colors = {v: plt.get_cmap("coolwarm")(v / max(unique)) for v in unique}
            artist = PolyCollection(
                vertices,
                facecolors=[colors[v] for v in values],
                edgecolors="none",
                rasterized=True,
            )
            ax.add_collection(artist)
            ax.legend(
                handles=[Patch(facecolor=colors[v], label=f"CN{v:g}") for v in unique],
                loc="upper right",
                fontsize=8,
            )
        ax.set_xlim(m["view_start"] / 1e6, m["view_end"] / 1e6)
        ax.set_ylim(B - 0.5, -0.5)
        _barcode_rows(ax, b, show_groups=m.get("row_order") == "group")
        ax.set_xlabel(f"{m['chromosome']} position (Mb)")
        for x in [m["start"], m["end"]]:
            ax.axvline(x / 1e6, color="#b2182b", ls="--", lw=1.2)
        fig.text(
            0.03,
            0.075,
            "Blank spans are unassessed, not diploid. Labels: fitted state and regional mean posterior where space permits.\nHaplotype ordering is local. Calling intervals are not base-pair-precise breakpoints.",
            fontsize=8,
        )
        yield fig
