"""Stage-aware regional evidence reports; no implicit fitting or selection."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .evidence import PreparedEvidence
from .loading import read_gene_coordinates


def _source(source):
    from .event_evidence import EventEvidenceResult, EventSelectionResult
    from .stages import (
        CloneGroupingResult,
        RegionalCallResult,
        SubclonalDiscoveryResult,
    )

    grouping = source if isinstance(source, CloneGroupingResult) else None
    selection = grouping.selection if grouping is not None else None
    calls = grouping.calls if grouping is not None else None
    if isinstance(source, RegionalCallResult):
        calls = source
    if isinstance(source, EventSelectionResult):
        selection = source
    assessment = selection.assessment if selection is not None else None
    if isinstance(source, EventEvidenceResult):
        assessment = source
    discovery = calls.discovery if calls is not None else None
    if assessment is not None:
        discovery = assessment.discovery
    if isinstance(source, SubclonalDiscoveryResult):
        discovery = source
    prepared = discovery.prepared if discovery is not None else source
    if not isinstance(prepared, PreparedEvidence):
        raise TypeError("region_report requires prepared evidence or an analysis stage")
    return prepared, discovery, assessment, selection, calls, grouping


def _annotation(genes, genome):
    from .resource_set import Resources

    if genes is None:
        return None
    if isinstance(genes, Resources):

        def canonical(x):
            return "hg38" if x in ("hg38", "GRCh38") else x

        if canonical(genes.genome) != canonical(genome):
            raise ValueError("annotation and evidence genomes disagree")
        genes = genes.genes
    a = read_gene_coordinates(genes).copy()
    if not {"start", "end"} <= set(a):
        raise ValueError("report annotation requires full 1-based gene start/end spans")
    for c in ("start", "end"):
        x = pd.to_numeric(a[c], errors="raise").to_numpy(float)
        if not np.isfinite(x).all() or (x < 1).any() or (x != np.floor(x)).any():
            raise ValueError("annotation coordinates must be positive integers")
        a[c] = x.astype(np.int64)
    if (a.end < a.start).any():
        raise ValueError("annotation end precedes start")
    if "gene_name" not in a:
        a["gene_name"] = a.get("gene_symbol", a.gene)
    return a


def _region(query, bundle, annotation):
    if isinstance(query, str):
        m = re.fullmatch(r"([^:]+):([\d,]+)-([\d,]+)", query)
        if m:
            query = (m[1], int(m[2].replace(",", "")), int(m[3].replace(",", "")))
        elif annotation is not None:
            hits = annotation[
                (annotation.gene == query) | (annotation.gene_name == query)
            ]
            hits = hits.drop_duplicates(["gene", "chromosome", "start", "end"])
            if len(hits) != 1:
                raise ValueError(
                    "gene query must resolve to exactly one annotated locus"
                )
            r = hits.iloc[0]
            query = (r.chromosome, int(r.start) - 1, int(r.end))
        elif query in bundle.gene_ids:
            i = bundle.gene_ids.index(query)
            k = bundle.gene_markers[i]
            query = (
                bundle.grid.chrom[k],
                int(bundle.grid.start[k]) - 1,
                int(bundle.grid.end[k]),
            )
        else:
            raise ValueError(
                "gene symbols require genes= annotation; or supply chr:start-end"
            )
    if not isinstance(query, (tuple, list)) or len(query) != 3:
        raise ValueError("region must be a gene or (chromosome, start, end)")
    chrom, start, end = query
    if (
        not isinstance(chrom, str)
        or not chrom
        or any(
            isinstance(v, bool) or not isinstance(v, (int, np.integer))
            for v in (start, end)
        )
        or not 0 <= start < end
    ):
        raise ValueError("region coordinates must be 0-based half-open integers")
    return chrom, int(start), int(end)


def _log_relative(counts, libraries):
    exposure = counts.sum(axis=-1, keepdims=True) / libraries.sum() * libraries
    values = np.log2((counts + 0.5) / (exposure + 0.5))
    return np.where(counts.sum(axis=-1, keepdims=True) > 0, values, np.nan)


def _gene_influence(counts, libraries):
    """Exact additive rate-contrast contributions, plus frozen-pattern deletion."""
    rates = counts / libraries * 1e6
    centered = rates - rates.mean(axis=1, keepdims=True)
    total = counts.sum(axis=0)
    contrast = centered.sum(axis=0)
    energy = contrast @ contrast
    contribution = (
        centered @ contrast / energy if energy > 1e-20 else np.full(len(counts), np.nan)
    )
    baseline = _log_relative(total, libraries)
    pattern = baseline - np.mean(baseline)
    norm = pattern @ pattern
    reduced = _log_relative(total[None, :] - counts, libraries)
    retention = (
        reduced @ pattern / norm
        if np.isfinite(norm) and norm > 1e-20
        else np.full(len(counts), np.nan)
    )
    delta = np.sqrt(np.mean((reduced - baseline) ** 2, axis=1))
    return contribution, retention, delta


@dataclass
class RegionReport:
    """Materialized report tables and metadata, independent of live analysis objects.

    ``figures()`` yields caller-owned Matplotlib figures. ``save_pdf`` closes only
    its own figures; ``save_tables`` writes the complete evidence, not just plots'
    top-gene subset. Reporting never calls discovery, selection or CN fitting.
    """

    metadata: dict
    tables: dict[str, pd.DataFrame]

    def figures(self):
        from .region_report_plotting import figures

        return figures(self)

    def save_pdf(self, path):
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with PdfPages(path, metadata={"Title": self.metadata["title"]}) as pdf:
            for page, fig in enumerate(self.figures(), 1):
                try:
                    fig.text(0.96, 0.025, str(page), ha="right", fontsize=8)
                    pdf.savefig(fig)
                finally:
                    plt.close(fig)
        return path

    def save_tables(self, out):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        for name, frame in self.tables.items():
            frame.to_csv(out / f"{name}.tsv", sep="\t", index=False)
        (out / "report.json").write_text(
            json.dumps(self.metadata, indent=2, allow_nan=False) + "\n"
        )
        return out

    def save_html(self, path):
        """Write a self-contained report with embedded plots and gene diagnostics."""
        import base64
        from html import escape
        from io import BytesIO

        import matplotlib.pyplot as plt

        title = escape(self.metadata["title"])
        parts = [
            '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="color-scheme" content="light dark">',
            f"<title>{title}</title><style>"
            ":root{color-scheme:light dark;--bg:#ffffff;--fg:#172033;--head:#e8eef5;--stripe:#f3f6fa;--border:#b8c3d1}"
            "@media(prefers-color-scheme:dark){:root{--bg:#121923;--fg:#edf2f8;--head:#283547;--stripe:#1d2837;--border:#53647c}}"
            "html,body{background:var(--bg);color:var(--fg)}"
            "body{max-width:1200px;margin:32px auto;padding:0 20px;font:16px/1.5 system-ui}"
            "img{width:100%;background:#fff}"
            "table{border-collapse:collapse;font-size:13px;background:var(--bg);color:var(--fg)}"
            "td,th{padding:7px 10px;border-bottom:1px solid var(--border);color:var(--fg);background:var(--bg)}"
            "th{background:var(--head);position:sticky;top:0}"
            "tbody tr:nth-child(even) td{background:var(--stripe)}"
            ".table{overflow:auto;max-height:70vh;border:1px solid var(--border)}"
            "pre{white-space:pre-wrap;overflow-wrap:anywhere;color:var(--fg);background:var(--stripe)}"
            "</style>",
            f"<h1>{title}</h1>",
            "<p>Observed evidence with optional saved assessment and calls. "
            "No analysis stages are fitted by this report.</p>",
        ]
        for i, fig in enumerate(self.figures(), 1):
            try:
                fig.text(0.96, 0.025, str(i), ha="right", fontsize=8)
                stream = BytesIO()
                fig.savefig(stream, format="png", dpi=150)
                encoded = base64.b64encode(stream.getvalue()).decode("ascii")
                parts.append(
                    f'<img alt="Report page {i}" src="data:image/png;base64,{encoded}">'
                )
            finally:
                plt.close(fig)
        gene_table = self.tables["genes"]
        parts.append(
            '<h2>ROI gene diagnostics</h2><p>Removal diagnostics apply only to genes inside the requested region. Flanking genes are listed separately below. Undefined values are shown as “unavailable”.</p><div class="table">'
        )
        parts.append(
            gene_table.loc[gene_table.in_roi].to_html(
                index=False, escape=True, na_rep="unavailable"
            )
        )
        parts.append("</div>")
        flank = gene_table.loc[~gene_table.in_roi]
        if not flank.empty:
            parts.append(
                '<h2>Flanking genes: coverage only</h2><p>These genes are outside the requested region and are not included in ROI removal diagnostics.</p><div class="table">'
            )
            parts.append(
                flank[
                    [
                        "gene",
                        "gene_name",
                        "start",
                        "end",
                        "total_counts",
                        "reference_fraction",
                    ]
                ].to_html(index=False, escape=True, na_rep="unavailable")
            )
            parts.append("</div>")
        parts.append("<h2>Report settings and definitions</h2><pre>")
        parts.append(escape(json.dumps(self.metadata, indent=2, allow_nan=False)))
        parts.append("</pre>")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(parts))
        return path


def region_report(
    source,
    region,
    *,
    genes=None,
    flank_bp=5_000_000,
    bin_bp=1_000_000,
    top_genes=25,
    barcode_labels=None,
    hf_palette="symmetric",
    min_allele_observations=10,
    row_order="auto",
):
    """Inspect a locus from prepared evidence or any completed analysis stage.

    ``region`` is a 0-based half-open (chromosome, start, end), a matching
    ``chr:start-end`` string, or a gene ID/symbol. Symbol lookup needs ``genes``
    (DataFrame, GTF, or Resources); annotation coordinates are 1-based inclusive.
    Without annotation, a stored gene ID resolves to its prepared marker span.

    Evidence is pooled by lineage barcode using unchanged whole-assay libraries.
    Contribution fractions decompose the ROI's centered counts-per-million
    contrast across barcodes; they can be negative and sum to one when defined.
    They are descriptive expression influence, not CN likelihood contributions.
    Deletion diagnostics use a fixed full-ROI log2 pattern and are not held out.
    No inferred calls are manufactured for unassessed positions.
    ``row_order="region"`` hierarchically orders ROI per-gene log2 expression
    profiles without assigning groups. ``"auto"`` orders by saved ROI calls when
    available, otherwise input order. ``"group"`` uses saved global groups;
    ``"input"`` always retains input order.
    """
    from .hf_plotting import hf_colormap

    hf_colormap(hf_palette)  # Validate even for counts-only reports.
    prepared, discovery, assessment, selection, calls, grouping = _source(source)
    for key, value, minimum in [
        ("flank_bp", flank_bp, 0),
        ("bin_bp", bin_bp, 1),
        ("top_genes", top_genes, 1),
        ("min_allele_observations", min_allele_observations, 1),
    ]:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < minimum
        ):
            raise ValueError(f"{key} must be an integer >= {minimum}")
    b = prepared.bundle
    annotation = _annotation(genes, prepared.genome)
    chrom, start, end = _region(region, b, annotation)
    if chrom not in b.grid.chrom:
        raise ValueError("chromosome is absent from prepared evidence")
    lo, hi = max(0, start - flank_bp), end + flank_bp
    if (hi - lo) / bin_bp > 10000:
        raise ValueError("too many display bins; increase bin_bp")
    labels = (
        dict(zip(b.barcodes, b.barcodes))
        if barcode_labels is None
        else dict(barcode_labels)
    )
    if set(labels) != set(b.barcodes) or any(
        not isinstance(v, str) for v in labels.values()
    ):
        raise ValueError("barcode_labels must map every barcode to a string")
    B = len(b.barcodes)
    if row_order not in ("auto", "region", "input", "group"):
        raise ValueError('row_order must be "auto", "region", "group", or "input"')
    pool = csr_matrix(
        (np.ones(len(b.cell_ids)), (np.arange(len(b.cell_ids)), b.membership)),
        shape=(len(b.cell_ids), B),
    )
    library = np.asarray(b.libraries @ pool).ravel()
    markers = b.gene_markers
    gc = np.asarray(b.grid.chrom)[markers]
    gs, ge = b.grid.start[markers] - 1, b.grid.end[markers]
    visible = (gc == chrom) & (gs < hi) & (ge > lo)
    ix = np.flatnonzero(visible)
    counts = (b.expression[ix] @ pool).toarray()
    roi = (gs[ix] < end) & (ge[ix] > start)
    table = pd.DataFrame(
        {
            "gene": np.asarray(b.gene_ids)[ix],
            "start": gs[ix],
            "end": ge[ix],
            "in_roi": roi,
            "total_counts": counts.sum(1),
            "reference_fraction": b.reference_fractions[ix],
        }
    )
    names = (
        {} if annotation is None else annotation.set_index("gene").gene_name.to_dict()
    )
    table["gene_name"] = [names.get(g, g) for g in table.gene]
    table["contrast_contribution"] = np.nan
    table["leave_one_gene_retention"] = np.nan
    table["leave_one_gene_delta_rms"] = np.nan
    if roi.any():
        contribution, retention, delta = _gene_influence(counts[roi], library)
        table.loc[roi, "contrast_contribution"] = contribution
        table.loc[roi, "leave_one_gene_retention"] = retention
        table.loc[roi, "leave_one_gene_delta_rms"] = delta
    total = counts[roi].sum(0)
    table["roi_count_fraction"] = np.where(
        roi, table.total_counts / max(total.sum(), 1), np.nan
    )
    gene_values = _log_relative(counts, library)
    gene_rows = pd.DataFrame(
        {
            "gene": np.repeat(table.gene.to_numpy(), B),
            "barcode": np.tile(b.barcodes, len(ix)),
            "count": counts.ravel(),
            "log2_relative": gene_values.ravel(),
        }
    )
    barcodes = pd.DataFrame(
        {
            "barcode": b.barcodes,
            "label": [labels[x] for x in b.barcodes],
            "cells": np.bincount(b.membership, minlength=B),
            "library": library,
            "roi_counts": total,
            "roi_log2_relative": _log_relative(total, library),
        }
    )
    if row_order == "group" and grouping is None:
        raise ValueError("group ordering requires saved global groups")
    if grouping is not None:
        barcodes["group"] = grouping.groups
        if row_order == "group":
            barcodes = barcodes.sort_values("group", kind="stable").reset_index(
                drop=True
            )
    if row_order == "auto" and calls is not None:
        from .genomic_plot import call_row_order

        mask = (
            calls.assessed
            & (np.asarray(b.grid.chrom) == chrom)
            & (b.grid.start - 1 < end)
            & (b.grid.end > start)
        )
        order = call_row_order(calls, mask=mask)
        barcodes = barcodes.iloc[order].reset_index(drop=True)
    ordering_metadata = None
    if row_order == "region":
        from .genomic_plot import hierarchical_row_order

        features = gene_values[roi & (counts.sum(axis=1) > 0)].T
        features = features[:, np.isfinite(features).all(axis=0)]
        if features.shape[1] == 0:
            raise ValueError(
                "regional ordering requires measured expression in the ROI"
            )
        order = hierarchical_row_order(features)
        barcodes = barcodes.iloc[order].reset_index(drop=True)
        ordering_metadata = {
            "genes": int(features.shape[1]),
            "method": "Average-linkage Euclidean clustering of ROI per-gene log2 expression/cohort exposure; equal gene weights, no per-gene variance scaling; optimal leaf order, no tree cut or group assignments.",
            "scope": "Display order only. Whole-assay libraries retained; flanks, HF and saved calls/groups excluded from clustering. Identical profiles retain input order.",
        }
    edges = np.arange(lo, hi, bin_bp, dtype=np.int64)
    stops = np.minimum(edges + bin_bp, hi)
    gp = (gs[ix] + ge[ix]) / 2
    rows = []
    for a, z in zip(edges, stops):
        mask = (gp >= a) & (gp < z)
        cc = counts[mask].sum(0)
        values = _log_relative(cc, library)
        for j, bc in enumerate(b.barcodes):
            rows.append(
                (
                    a,
                    z,
                    bc,
                    int(cc[j]),
                    int(np.count_nonzero(counts[mask].sum(1))),
                    values[j],
                )
            )
    bins = pd.DataFrame(
        rows,
        columns=[
            "start",
            "end",
            "barcode",
            "count",
            "expressed_genes",
            "log2_relative",
        ],
    )
    tables = {
        "barcodes": barcodes,
        "genes": table,
        "gene_expression": gene_rows,
        "expression_bins": bins,
    }
    # Smooth genome-wide before cropping: neither the ROI nor its flanks may
    # introduce artificial smoothing boundaries or change global centring.
    from .smoothing import infercnv_smoothing

    full_counts = (b.expression @ pool).toarray()
    expressed = full_counts.sum(axis=1) > 0
    smooth = np.full(full_counts.shape, np.nan)
    if np.all(library > 0) and np.all(full_counts.sum(axis=0) > 0):
        reference = np.median(full_counts / library[None, :], axis=1)
        if reference.sum() > 0:
            reference *= np.median(full_counts.sum(axis=0)) / reference.sum()
            smooth = infercnv_smoothing(
                full_counts, gc, reference=reference, window_length=101
            )
    si = np.flatnonzero(visible & expressed)
    tables["smoothed_expression"] = pd.DataFrame(
        {
            "gene": np.repeat(np.asarray(b.gene_ids)[si], B),
            "position": np.repeat((gs[si] + ge[si]) / 2, B),
            "barcode": np.tile(b.barcodes, len(si)),
            "smoothed_log2": smooth[si].ravel(),
        }
    )
    # Exclude the top 1/2/5/10 contributors without refitting a scientific model.
    ranked = np.flatnonzero(roi & (table.total_counts.to_numpy() > 0))
    ranked = ranked[
        np.argsort(
            -np.nan_to_num(
                np.abs(table.contrast_contribution.to_numpy()[ranked]), nan=-1
            )
        )
    ]
    removed_rows = []
    for k in sorted({0, 1, 2, 5, 10} & set(range(len(ranked) + 1))):
        cc = total - counts[ranked[:k]].sum(0)
        vv = _log_relative(cc, library)
        for j, bc in enumerate(b.barcodes):
            removed_rows.append((k, bc, int(cc[j]), vv[j]))
    tables["gene_removal"] = pd.DataFrame(
        removed_rows,
        columns=["removed_genes", "barcode", "remaining_counts", "log2_relative"],
    )
    if prepared.kind == "dual":
        lm = b.loci.marker
        lc = np.asarray(b.grid.chrom)[lm]
        lp = b.loci.position - 1
        li = np.flatnonzero((lc == chrom) & (lp >= lo) & (lp < hi))
        h1 = (b.h1[li] @ pool).toarray()
        h2 = (b.h2[li] @ pool).toarray()
        depth = h1 + h2
        fraction = np.divide(h1, depth, out=np.full(h1.shape, np.nan), where=depth > 0)
        tables["allele_sites"] = pd.DataFrame(
            {
                "position": np.repeat(lp[li], B),
                "barcode": np.tile(b.barcodes, len(li)),
                "h1": h1.ravel(),
                "h2": h2.ravel(),
                "h1_fraction": fraction.ravel(),
                "het_weight": np.repeat(b.het[li], B),
            }
        )
        phase = getattr(discovery, "shared_phase", None)
        ph = np.full(len(li), np.nan) if phase is None else np.asarray(phase)[li]
        weight = b.het[li] * np.isfinite(ph)
        oriented = (
            h1 * np.nan_to_num(ph, nan=0.5)[:, None]
            + h2 * (1 - np.nan_to_num(ph, nan=0.5))[:, None]
        ) * weight[:, None]
        effective_depth = depth * weight[:, None]
        # Never pool across saved discovery windows with independent orientation.
        cuts = np.r_[edges, hi]
        if discovery is not None and not discovery.windows.empty:
            windows = discovery.windows
            windows = windows[
                (windows.chrom == chrom) & (windows.start < hi) & (windows.end > lo)
            ]
            cuts = np.unique(
                np.r_[
                    cuts, np.clip(windows.start, lo, hi), np.clip(windows.end, lo, hi)
                ]
            )
        rows = []
        for a, z in zip(cuts[:-1], cuts[1:]):
            mask = (lp[li] >= a) & (lp[li] < z)
            for j, bc in enumerate(b.barcodes):
                n = depth[mask, j].sum()
                effective = effective_depth[mask, j].sum()
                numerator = oriented[mask, j].sum()
                rows.append(
                    (
                        a,
                        z,
                        bc,
                        int(n),
                        int(np.count_nonzero(depth[mask, j])),
                        effective,
                        numerator,
                        numerator / effective
                        if effective >= min_allele_observations
                        else np.nan,
                    )
                )
        tables["allele_bins"] = pd.DataFrame(
            rows,
            columns=[
                "start",
                "end",
                "barcode",
                "observations",
                "covered_sites",
                "effective_observations",
                "phased_h1",
                "phased_fraction",
            ],
        )
        tables["allele_sites"]["shared_phase_probability"] = np.repeat(ph, B)
    if discovery is not None:
        candidates = discovery.regions_table().rename(columns={"chromosome": "chrom"})
        if assessment is not None:
            candidates = assessment.metrics_table()
        if selection is not None:
            candidates["selected"] = candidates.region_id.isin(selection.region_ids)
        tables["candidates"] = candidates[
            (candidates.chrom == chrom)
            & (candidates.start < hi)
            & (candidates.end > lo)
        ].copy()
    if calls is not None:
        ci = np.flatnonzero(
            (np.asarray(b.grid.chrom) == chrom)
            & (b.grid.start - 1 < hi)
            & (b.grid.end > lo)
            & calls.assessed
        )
        rows = []
        evidence = calls.state_evidence
        spans = (
            [
                (a, z)
                for a, z in zip(evidence.marker_starts, evidence.marker_stops)
                if b.grid.chrom[a] == chrom
                and b.grid.start[a] - 1 < hi
                and b.grid.end[z - 1] > lo
            ]
            if evidence is not None
            else [(k, k + 1) for k in ci]
        )
        for j, bc in enumerate(b.barcodes):
            for a, z in spans:
                p = calls.probabilities[j, a:z].mean(axis=0)
                # Sum homolog permutations before choosing a displayed state.
                labels = [
                    f"{max(s.h1, s.h2)}+{min(s.h1, s.h2)}"
                    if calls.kind == "dual"
                    else str(s.total_cn)
                    for s in calls.model.states
                ]
                states = list(dict.fromkeys(labels))
                probability = np.array(
                    [p[np.array(labels) == label].sum() for label in states]
                )
                winner = int(probability.argmax())
                state = calls.model.states[labels.index(states[winner])]
                rows.append(
                    (
                        bc,
                        int(b.grid.start[a]) - 1,
                        int(b.grid.end[z - 1]),
                        states[winner],
                        float(state.total_cn),
                        float(probability[winner]),
                    )
                )
        tables["calls"] = pd.DataFrame(
            rows,
            columns=[
                "barcode",
                "start",
                "end",
                "state",
                "total_cn",
                "state_probability",
            ],
        )
    metadata = {
        "title": f"Regional evidence: {region}",
        "genome": prepared.genome,
        "chromosome": chrom,
        "start": start,
        "end": end,
        "view_start": lo,
        "view_end": hi,
        "coordinates": "0-based half-open; prepared marker spans used for expression inclusion",
        "kind": prepared.kind,
        "source_stage": type(source).__name__,
        "bin_bp": int(bin_bp),
        "expression_display": "InferCNV-like 101-gene triangular smoothing, cohort-median reference; genome-wide normalization and centring before cropping, smoothing within chromosomes. All-zero genes excluded. Raw binned counts retained for coverage and export.",
        "top_genes": int(top_genes),
        "has_calls": calls is not None,
        "has_assessment": assessment is not None,
        "has_selection": selection is not None,
        "has_grouping": grouping is not None,
        "row_order": row_order,
        "barcode_order": "regional hierarchical order"
        if row_order == "region"
        else (
            "regional calls"
            if calls is not None and row_order == "auto"
            else ("group (stable within group)" if row_order == "group" else "input")
        ),
        "regional_ordering": ordering_metadata,
        "annotation_supplied": annotation is not None,
        "gene_influence": "Descriptive centered CPM projection; signed fractions sum to 1 when defined. Deletions use the same data, not held-out validation or CN likelihoods.",
        "hf_palette": hf_palette,
        "min_allele_observations": int(min_allele_observations),
        "allele_display": "Saved shared-phase-oriented H1/(H1+H2), weighted by heterozygosity; bins split at discovery window boundaries. Missing phase or insufficient effective observations remain unavailable. With preprocessing alone, raw site counts and allele coverage remain available; no phase-oriented pooled HF is invented.",
    }
    return RegionReport(metadata, tables)
