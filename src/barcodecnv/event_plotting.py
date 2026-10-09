"""Event diagnostic plots; selection is supplied explicitly, never inferred here."""

import numpy as np
import pandas as pd


def _numeric(frame, metric):
    if metric not in frame or not pd.api.types.is_numeric_dtype(frame[metric]):
        raise ValueError("metric must name a numeric diagnostic")


def plot_metrics(
    assessment, selected=(), *, x="expression_score", y="hf_score", ranked=False
):
    import matplotlib.pyplot as plt

    frame = assessment.metrics_table()
    _numeric(frame, x)
    if not ranked:
        _numeric(frame, y)
    frame = frame.dropna(subset=[x] if ranked else [x, y])
    if ranked:
        frame = frame.sort_values(x, ascending=False)
    chosen = frame.region_id.isin(selected).to_numpy()
    xx = np.arange(1, len(frame) + 1) if ranked else frame[x].to_numpy()
    yy = frame[x].to_numpy() if ranked else frame[y].to_numpy()
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    if ranked:
        ax.plot(xx, yy, color="0.8", lw=0.8, zorder=0)
    for mask, label, color, marker in [
        (~chosen, "Other candidates", "#777777", "o"),
        (chosen, "Selected", "#D55E00", "D"),
    ]:
        ax.scatter(xx[mask], yy[mask], label=label, color=color, marker=marker, s=35)
    for i in np.flatnonzero(chosen):
        row = frame.iloc[i]
        ax.annotate(
            row.region_id,
            (xx[i], yy[i]),
            xytext=(4, 5),
            textcoords="offset points",
            fontsize=8,
        )
    ax.axhline(0, color="0.7", lw=0.7)
    ax.set_yscale("symlog", linthresh=10 if ranked or "score" in y else 0.1)
    if not ranked:
        ax.set_xscale("symlog", linthresh=10 if "score" in x else 0.1)
    ax.set(
        xlabel="Candidate rank" if ranked else x.replace("_", " "),
        ylabel=(x if ranked else y).replace("_", " "),
    )
    missing = len(assessment.metrics) - len(frame)
    ax.set_title(
        f"Event diagnostics · {missing} unavailable rows omitted · not probabilities"
    )
    ax.margins(y=0.16)
    ax.legend()
    return fig


def plot_region(
    assessment,
    region_id,
    selected=(),
    *,
    flank_bp=None,
    barcode_labels=None,
    hf_palette="signed",
):
    """Observed expression/HF with identical barcode order and marked ROI.

    Expression uses the established 101-gene smoothing on the full chromosome
    before cropping; the ROI cannot create a smoothing boundary. HF uses the
    saved discovery windows and phase, and unavailable phase/depth stays missing.
    """
    import matplotlib.pyplot as plt
    from scipy.sparse import csr_matrix

    from .hf_plotting import hf_colormap
    from .plotting import _symmetric_limits
    from .smoothing import infercnv_smoothing

    hf_cmap = hf_colormap(hf_palette)
    frame = assessment.metrics
    match = frame[frame.region_id == region_id]
    if len(match) != 1:
        raise ValueError("region_id must identify one assessed candidate")
    r = match.iloc[0]
    if flank_bp is None:
        flank_bp = max(5_000_000, int((r.end - r.start) / 2))
    if (
        isinstance(flank_bp, bool)
        or not isinstance(flank_bp, (int, np.integer))
        or flank_bp < 0
    ):
        raise ValueError("flank_bp must be a nonnegative integer")
    b = assessment.discovery.prepared.bundle
    if barcode_labels is not None and set(barcode_labels) != set(b.barcodes):
        raise ValueError("barcode_labels must map every barcode exactly once")
    labels = {bc: bc for bc in b.barcodes} if barcode_labels is None else barcode_labels
    chrom = np.asarray(b.grid.chrom)
    pos = (b.grid.start.astype(float) + b.grid.end) / 2
    lo, hi = max(0, r.start - flank_bp), r.end + flank_bp
    cells = np.bincount(b.membership, minlength=len(b.barcodes))
    pool = csr_matrix(
        (np.ones(len(b.cell_ids)), (np.arange(len(b.cell_ids)), b.membership)),
        shape=(len(b.cell_ids), len(b.barcodes)),
    )
    counts = (b.expression @ pool).toarray()
    lib = np.asarray(b.libraries @ pool).ravel()
    gene_chrom = chrom[b.gene_markers]
    gene_pos = pos[b.gene_markers]
    visible = (gene_chrom == r.chrom) & (gene_pos >= lo) & (gene_pos < hi)
    if not visible.any():
        raise ValueError("region and flanks have no expression markers")

    def smooth(reference):
        if reference.sum() <= 0 or np.any(counts.sum(0) <= 0):
            return np.full(counts.shape, np.nan)
        reference = reference * np.median(counts.sum(0)) / reference.sum()
        return infercnv_smoothing(
            counts, gene_chrom, reference=reference, window_length=101
        )

    reference = np.median(counts / lib[None, :], axis=1)
    panels = [("Self-centred expression · 101-gene smoothing", smooth(reference))]
    from .genomic_plot import expression_row_order

    order = expression_row_order(panels[0][1].T, b.grid, b.gene_markers)
    if b.reference_fractions.sum() > 0:
        panels.append(
            (
                "Reference-relative expression · 101-gene smoothing",
                smooth(b.reference_fractions),
            )
        )
    dual = assessment.kind == "dual"
    fig, axes = plt.subplots(
        len(panels) + int(dual),
        1,
        figsize=(13, max(3.5, 0.23 * len(order)) * (len(panels) + int(dual))),
        squeeze=False,
        layout="constrained",
    )
    axes = axes[:, 0]
    cmap = plt.get_cmap("PuOr_r").with_extremes(bad="#dddddd")
    # Midpoint edges preserve genomic distance, including data outside the ROI.
    gp = gene_pos[visible]
    edges = np.r_[lo, (gp[:-1] + gp[1:]) / 2, hi] / 1e6
    for ax, (title, values) in zip(axes, panels):
        v = values[visible][:, order].T
        im = ax.pcolormesh(
            edges, np.arange(len(order) + 1) - 0.5, v, cmap=cmap, **_symmetric_limits(v)
        )
        fig.colorbar(im, ax=ax, label="log₂ relative expression", pad=0.01)
        ax.set_title(title, loc="left")
    if dual:
        ax = axes[-1]
        ax.set_facecolor("#dddddd")
        phase = assessment.discovery.shared_phase
        windows = assessment.discovery.windows
        if phase is not None:
            ha = (b.h1 @ pool).toarray()
            hb = (b.h2 @ pool).toarray()
            weight = b.het * np.isfinite(phase)
            ph = np.nan_to_num(phase, nan=0.5)
            numerator = (ha * ph[:, None] + hb * (1 - ph[:, None])) * weight[:, None]
            denominator = (ha + hb) * weight[:, None]
            lp, lc = pos[b.loci.marker], chrom[b.loci.marker]
            im = None
            for w in windows[
                (windows.chrom == r.chrom) & (windows.start < hi) & (windows.end > lo)
            ].itertuples():
                ix = (lc == w.chrom) & (lp >= w.start) & (lp < w.end)
                n, a = denominator[ix].sum(0), numerator[ix].sum(0)
                v = np.divide(
                    a,
                    n,
                    out=np.full(len(n), np.nan),
                    where=n
                    >= assessment.metadata.get("options", {}).get("min_alleles", 10),
                )
                im = ax.pcolormesh(
                    np.array([max(lo, w.start), min(hi, w.end)]) / 1e6,
                    np.arange(len(order) + 1) - 0.5,
                    v[order, None],
                    cmap=hf_cmap,
                    vmin=0,
                    vmax=1,
                )
            if im is not None:
                fig.colorbar(im, ax=ax, label="Phased HF = H1 / (H1 + H2)", pad=0.01)
        ax.set_title(
            "Phase-oriented HF · grey = insufficient observations / unavailable phase",
            loc="left",
        )
    for ax in axes:
        for boundary in [r.start, r.end]:
            ax.axvline(boundary / 1e6, color="black", linestyle="--", linewidth=0.9)
        ax.set_xlim(lo / 1e6, hi / 1e6)
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_yticks(
            range(len(order)),
            [f"{labels[b.barcodes[i]]} ({cells[i]} cells)" for i in order],
            fontsize=8,
        )
        ax.set_xlabel(f"{r.chrom} position (Mb) · dashed lines bound the candidate ROI")
    status = "selected" if region_id in selected else "candidate"
    fig.suptitle(
        f"{region_id} · {r.chrom}:{r.start / 1e6:g}–{r.end / 1e6:g} Mb · {status}\nAll {len(order)} barcodes, whole-genome expression hierarchical order in every panel; no groups inferred",
        fontsize=13,
    )
    return fig


def plot_diagnostics(
    assessment,
    selected=(),
    *,
    kind,
    channel="expression",
    region_ids=None,
    representatives=True,
):
    """Named event controls; permutation envelopes are not confidence intervals."""
    import matplotlib.pyplot as plt

    if channel not in {"expression", "hf"}:
        raise ValueError("channel must be expression or hf")
    if channel == "hf" and assessment.kind != "dual":
        raise ValueError("HF diagnostics require dual evidence")
    frame = assessment.metrics_table()
    if region_ids is not None:
        ids = tuple(region_ids)
        if (
            isinstance(region_ids, str)
            or len(set(ids)) != len(ids)
            or not set(ids) <= set(frame.region_id)
        ):
            raise ValueError("region_ids must be unique known candidate IDs")
        frame = frame.set_index("region_id").loc[list(ids)].reset_index()
    elif representatives:
        families = assessment.metadata.get("extent_families")
        if families is not None:
            ids = {f["representative"] for f in families} | set(selected)
            frame = frame[frame.region_id.isin(ids)]
    channels = ["expression"] + (["hf"] if assessment.kind == "dual" else [])
    n = (
        len(channels) + int(assessment.kind == "dual")
        if kind == "predictive"
        else len(channels)
        if kind == "shuffle"
        else (3 if channel == "expression" else 2)
    )
    fig, axes = plt.subplots(
        1, n, figsize=(6 * n, 5.3), squeeze=False, layout="constrained"
    )
    axes = axes[0]

    def highlight(ax, rows, x, y):
        chosen = rows.region_id.isin(selected).to_numpy()
        for mask, color, marker, label in [
            (~chosen, "#777777", "o", "Other candidates"),
            (chosen, "#D55E00", "D", "Selected"),
        ]:
            ax.scatter(
                np.asarray(x)[mask],
                np.asarray(y)[mask],
                c=color,
                marker=marker,
                s=30,
                label=label,
                zorder=4,
            )
        for i in np.flatnonzero(chosen & np.isfinite(y)):
            ax.annotate(
                rows.iloc[i].region_id,
                (x[i], y[i]),
                xytext=(4, 5),
                textcoords="offset points",
                fontsize=8,
            )

    def score_axis(ax, label="Predictive score gain"):
        ax.set_yscale("symlog", linthresh=10)
        ax.axhline(0, color="0.6", lw=0.7)
        ax.set_ylabel(label + " (natural-log units)")
        ax.margins(y=0.2)

    if kind == "predictive":
        for ax, ch in zip(
            axes, channels + (["joint"] if assessment.kind == "dual" else [])
        ):
            metric = ch + "_score"
            rows = frame.dropna(subset=[metric]).sort_values(metric, ascending=False)
            x = np.arange(1, len(rows) + 1)
            y = rows[metric].to_numpy()
            ax.plot(x, y, color="0.75", lw=0.8)
            highlight(ax, rows, x, y)
            score_axis(ax)
            ax.set(
                title={
                    "expression": "Expression",
                    "hf": "HF",
                    "joint": "Expression + HF",
                }[ch]
                + f" · {len(frame) - len(rows)} unavailable",
                xlabel="Candidate rank within this score",
            )
        axes[0].legend(fontsize=8)
        title = "Whole-event predictive evidence · joint score is not an average of channels"
    elif kind == "shuffle":
        for ax, ch in zip(axes, channels):
            prefix = "" if ch == "expression" else "hf_"
            cols = [
                prefix + v for v in ("shuffle_drop", "shuffle_drop_q05", "shuffle_q05")
            ]
            rows = frame.dropna(subset=cols).sort_values(cols[0], ascending=False)
            x = np.arange(1, len(rows) + 1)
            median = rows[cols[0]].to_numpy()
            low = rows[cols[1]].to_numpy()
            high = (rows[ch + "_score"] - rows[cols[2]]).to_numpy()
            ax.fill_between(
                x, low, high, color="#0072B2", alpha=0.16, label="5–95% shuffle range"
            )
            ax.plot(x, median, color="#0072B2", lw=1)
            highlight(ax, rows, x, median)
            score_axis(ax, "Score loss after shuffling")
            ax.set(
                title=f"{ch.capitalize()} · {len(frame) - len(rows)} unavailable",
                xlabel="Candidate rank by median score loss",
            )
            ax.legend(fontsize=8)
        title = "How much evidence is lost when barcode identities are shuffled?"
    elif kind == "controls":
        rows = frame.dropna(subset=[channel + "_score"]).sort_values(
            channel + "_score", ascending=False
        )
        x = np.arange(1, len(rows) + 1)
        if channel == "expression":
            ax = axes[0]
            for metric, color, style, label in [
                ("expression_score", "#0072B2", "-", "One pattern across event"),
                (
                    "separate_bin_expression_score",
                    "#D55E00",
                    "--",
                    "Separate pattern per bin",
                ),
            ]:
                ordered = frame.dropna(subset=[metric]).sort_values(
                    metric, ascending=False
                )
                xx = np.arange(1, len(ordered) + 1)
                ax.plot(xx, ordered[metric], style, color=color, label=label)
                chosen = ordered.region_id.isin(selected)
                ax.scatter(
                    xx[chosen],
                    ordered.loc[chosen, metric],
                    marker="D",
                    color=color,
                    edgecolors="black",
                    s=30,
                )
            score_axis(ax)
            ax.set(
                title="Same counts; different event models",
                xlabel="Rank within each score · diamonds = selected",
            )
            ax.legend(fontsize=8)
        ax = axes[-2]
        prefix = "" if channel == "expression" else "hf_"
        observed = rows[channel + "_score"].to_numpy()
        shuffled = rows[prefix + "shuffle_median"].to_numpy()
        ax.plot(
            x,
            observed,
            "o-",
            color="#0072B2",
            ms=3,
            label="Barcode identities preserved",
        )
        ax.plot(
            x,
            shuffled,
            "x--",
            color="#D55E00",
            ms=4,
            label="Shuffled within each bin (median)",
        )
        ax.fill_between(
            x,
            rows[prefix + "shuffle_q05"].to_numpy(),
            rows[prefix + "shuffle_q95"].to_numpy(),
            color="#D55E00",
            alpha=0.15,
            label="5–95% shuffle range",
        )
        chosen = rows.region_id.isin(selected).to_numpy()
        ax.scatter(
            x[chosen],
            observed[chosen],
            marker="D",
            facecolors="none",
            edgecolors="black",
            s=70,
            label="Selected",
        )
        for i in np.flatnonzero(chosen):
            ax.annotate(
                rows.iloc[i].region_id,
                (x[i], observed[i]),
                xytext=(4, 5),
                textcoords="offset points",
                fontsize=8,
            )
        score_axis(ax)
        ax.set(
            title="Does the same barcode pattern matter?",
            xlabel=f"Same candidate order · {np.isnan(shuffled).sum()} shuffle checks unavailable",
        )
        ax.legend(fontsize=8)
        if region_ids is not None:
            ax.set_xticks(
                x,
                [
                    f"{r.region_id} {r.chrom}:{r.start / 1e6:g}–{r.end / 1e6:g}"
                    for r in rows.itertuples()
                ],
                rotation=60,
                ha="right",
                fontsize=8,
            )
        ax = axes[-1]
        valid = frame.dropna(subset=[channel + "_score", channel + "_spatial_cosine"])
        chosen = valid.region_id.isin(selected).to_numpy()
        for mask, color, marker, label in [
            (~chosen, "#777777", "o", "Other candidates"),
            (chosen, "#D55E00", "D", "Selected"),
        ]:
            ax.scatter(
                valid.loc[mask, channel + "_spatial_cosine"],
                valid.loc[mask, channel + "_score"],
                s=25 + 2 * valid.loc[mask, "length_mb"],
                color=color,
                marker=marker,
                alpha=0.7,
                label=label,
            )
        for r in (valid if region_ids is not None else valid[chosen]).itertuples():
            ax.annotate(
                r.region_id,
                (
                    getattr(r, channel + "_spatial_cosine"),
                    getattr(r, channel + "_score"),
                ),
                xytext=(4, 5),
                textcoords="offset points",
                fontsize=8,
            )
        score_axis(ax)
        ax.set(
            title="Broad extents can contain a local signal",
            xlabel="Agreement of bins with event pattern\nMarker area = 25 + 2 × event length in Mb",
        )
        ax.legend(fontsize=8)
        title = f"{channel.capitalize()} event controls · same observations, contrasting pattern assumptions"
    else:
        plt.close(fig)
        raise ValueError("unknown diagnostic plot")
    scope = (
        "explicit candidate subset"
        if region_ids is not None
        else "representative extents + selected events"
        if representatives
        else "all candidate extents"
    )
    fig.suptitle(
        title
        + "\n"
        + scope
        + " · diagnostic scores, not probabilities; shuffle ranges are not confidence intervals",
        fontsize=11,
    )
    return fig
