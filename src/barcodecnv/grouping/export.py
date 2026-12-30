"""Filesystem output for a fitted grouping. Scientific decisions stay on the result."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..io.fs import atomic_json as _json
from ..stage_io import write_snapshot
from .report_page import write_report

if TYPE_CHECKING:
    from .grouping_result import CloneGroupingResult, DerivedStates


@dataclass(frozen=True)
class PlotOptions:
    cn_palette: str
    cn_opacity: str
    regions_only: bool
    region_plots: bool


def _summary_metadata(grouping, out, *, snapshot):
    """Keep one full copy of fitted diagnostics and link to it from the summary."""
    compact = grouping._export_metadata()
    details = {
        key: compact.pop(key)
        for key in ("drift_posterior", "drift_floors", "shared_phase")
        if key in compact
    }
    if not details:
        return compact, {"status": "unavailable"}

    path = "snapshot" if snapshot else "diagnostics.json"
    if not snapshot:
        _json(out / path, details, indent=None)
    manifest = {"path": path}
    if "drift_posterior" in details:
        manifest["drift_posterior"] = {"chromosomes": len(details["drift_posterior"])}
    if "drift_floors" in details:
        manifest["drift_floors"] = {"chromosomes": len(details["drift_floors"])}
    if "shared_phase" in details:
        manifest["shared_phase"] = {
            "segments": len(details["shared_phase"]["segment_indices"])
        }
    return compact, manifest


def _skipped(reason):
    return {"status": "skipped", "reason": reason or "unavailable"}


def _write_table(out, name, table, **details):
    path = f"{name}.tsv"
    table.to_csv(out / path, sep="\t", index=False)
    return {"status": "written", "path": path, **details}


def _write_clonal_segments(out, states):
    profile = states.clonal_profile
    if profile is None:
        return _skipped(states.clonal_skip_reason)
    return _write_table(
        out,
        "clonal_segments",
        profile.table(),
        ploidy=float(profile.ploidy),
        ploidy_source=profile.metadata.get("ploidy_source", "user_specified"),
        reference_mode=profile.metadata.get("reference_mode", "reference_free"),
    )


def _write_gene_tables(out, grouping, genes, composed, gene_states):
    from ..output import composed_gene_states

    skipped = _skipped("not_requested")
    if grouping.calls.prepared is None and genes is None:
        missing = _skipped("prepared_evidence_not_attached")
        return missing, missing if gene_states else skipped
    table, source = grouping._build_region_genes(
        genes=genes, composed=composed, allow_resolve=False
    )
    regions = _write_table(
        out,
        "region_genes",
        table,
        source=source,
        n_rows=len(table),
        n_regions=int(table["region_id"].nunique()) if not table.empty else 0,
    )

    if not gene_states:
        return regions, skipped
    if composed is None:
        return regions, _skipped("composed_states_unavailable")

    # Stream one clone at a time to avoid materialising all clone × gene rows.
    path = out / "clone_gene_states.tsv"
    states = composed.table()
    n_rows = 0
    with path.open("w", encoding="utf-8", newline="") as handle:
        composed_gene_states(states.iloc[:0], table.iloc[:0]).to_csv(
            handle, sep="\t", index=False
        )
        for _, clone in states.groupby("group", sort=False):
            rows = composed_gene_states(clone, table)
            rows.to_csv(handle, sep="\t", index=False, header=False)
            n_rows += len(rows)
    return regions, {"status": "written", "path": path.name, "n_rows": n_rows}


def _write_states(out, grouping, states: DerivedStates, genes, gene_states):
    """Write the primary and supporting state tables once, retaining region order for plots."""
    clonal = _write_clonal_segments(out, states)
    report = grouping._group_report()
    regions = []
    table = None
    if states.subclonal_states is None or not np.any(grouping.groups > 0):
        subclonal = _skipped("no_assigned_barcodes")
    else:
        full = states.subclonal_states.table()
        regions = states.subclonal_states.subclonal_region_ids()
        if regions:
            table = report.annotate_states(
                full[full["region_id"].isin(set(regions))].reset_index(drop=True)
            )
            subclonal = _write_table(
                out, "subclonal_states", table, n_regions=len(regions)
            )
        else:
            subclonal = _skipped("no_subclonal_regions")

    composed = states.composed
    primary = (
        _write_table(out, "clone_states", composed.table())
        if composed is not None
        else _skipped(states.composed_skip_reason)
    )
    mapping, calls = _write_gene_tables(out, grouping, genes, composed, gene_states)
    return {
        "clone_states": primary,
        "subclonal_states": subclonal,
        "reporting": report.summary(table),
        "clonal_segments": clonal,
        "region_genes": mapping,
        "clone_gene_states": calls,
    }, regions


def _write_snapshot(out, grouping, states: DerivedStates):
    """Reuse the fit unless export resolved additional states."""
    if (
        states.clonal_profile is not grouping.clonal_profile
        or states.subclonal_states is not grouping.subclonal_states
        or states.composed is not grouping.composed_clone_states
    ):
        grouping = replace(
            grouping,
            clonal_profile=states.clonal_profile,
            subclonal_states=states.subclonal_states,
            composed_clone_states=states.composed,
        )
    write_snapshot(grouping, out / "snapshot", "grouping")
    return {"status": "written", "path": "snapshot"}


def _write_plots(
    out, grouping, states: DerivedStates, style: PlotOptions, regions, has_tree
):
    import matplotlib.pyplot as plt

    out.mkdir(exist_ok=True)

    figures = {}

    def save(name, figure):
        try:
            figure.savefig(out / f"{name}.png", dpi=170)
            figure.savefig(out / f"{name}.pdf")
            figures[name] = {
                "status": "written",
                "paths": [f"plots/{name}.{ext}" for ext in ("png", "pdf")],
            }
        finally:
            plt.close(figure)

    profile = states.clonal_profile
    sub = states.subclonal_states
    save(
        "calls_genome_unpooled",
        grouping.plot_summary(
            cn_palette=style.cn_palette,
            cn_opacity=style.cn_opacity,
            regions_only=style.regions_only,
        ),
    )
    if grouping.calls.prepared is not None:
        save(
            "signals",
            grouping.plot_signals(
                regions_only=style.regions_only, clonal_profile=profile
            ),
        )
    else:
        figures["signals"] = _skipped("prepared_evidence_not_attached")
    if np.any(grouping.groups > 0):
        from ..plotting.stage_plotting import plot_pooled_barcode_calls

        save(
            "calls_genome_pooled",
            plot_pooled_barcode_calls(
                grouping, composed=states.composed, subclonal_states=sub
            ),
        )
    else:
        figures["calls_genome_pooled"] = _skipped("no_assigned_barcodes")
    if profile is not None:
        save("clonal_segments", profile.plot())
    else:
        figures["clonal_segments"] = _skipped(states.clonal_skip_reason)
    if sub is not None:
        save("subclonal_states", sub.plot(layout="genome"))
        save("subclonal_states_regions", sub.plot(layout="regions"))
    else:
        for name in ("subclonal_states", "subclonal_states_regions"):
            figures[name] = _skipped("no_assigned_barcodes")
    if states.composed is not None:
        save("clone_states", states.composed.plot())
    else:
        figures["clone_states"] = _skipped(states.composed_skip_reason)
    if has_tree:
        save("tree", grouping.plot_tree(clone_states=sub))
    else:
        figures["tree"] = _skipped("no_tree_edges")

    if not style.region_plots:
        figures["regions"] = _skipped("not_requested")
    elif not regions:
        figures["regions"] = _skipped("no_subclonal_regions")
    elif grouping.calls.prepared is None:
        figures["regions"] = _skipped("prepared_evidence_not_attached")
    else:
        from ..plotting.region_detail_plotting import save_subclonal_region_plots

        written = save_subclonal_region_plots(
            grouping, out / "regions", regions, subclonal_states=sub
        )

        figures["regions"] = {
            "status": "written",
            "path": "plots/regions",
            "n_regions": len(written),
        }
    return {"status": "written", "figures": figures}


def save_grouping(
    grouping: CloneGroupingResult,
    out,
    *,
    genes,
    gene_states,
    snapshot,
    segmentation,
    plots,
    style: PlotOptions,
) -> Path:
    """Write the summary last so it describes only completed exports."""
    from ..plotting.cn_plotting import validate_cn_opacity, validate_cn_palette

    if style.region_plots and not plots:
        raise ValueError("region_plots requires plots=True")
    validate_cn_palette(grouping.calls, style.cn_palette)
    validate_cn_opacity(style.cn_opacity)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)

    segmentation_status = _skipped("not_requested")
    if segmentation:
        grouping.calls.save(
            out / "segmentation", write_informativeness=False, snapshot=False
        )
        segmentation_status = {"status": "written", "path": "segmentation"}
    assignments = grouping.groups_table()
    groups = _write_table(out, "groups", assignments)
    info = _write_table(out, "informativeness", grouping.informativeness_table())
    if "shared_phase" in grouping.metadata:
        phase = _write_table(out, "phase_edges", grouping.phase_edges_table())
    else:
        phase = _skipped("shared_phase_unavailable")
    edges = grouping.tree_edges_table()
    tree_status = (
        _skipped("no_tree_edges")
        if edges.empty
        else _write_table(out, "tree_edges", edges)
    )

    states = grouping._resolve_derived_states(genes=genes)
    tables, regions = _write_states(out, grouping, states, genes, gene_states)
    plotting = _skipped("not_requested")
    if plots:
        plotting = _write_plots(
            out / "plots", grouping, states, style, regions, not edges.empty
        )
    snapshot_status = (
        _write_snapshot(out, grouping, states)
        if snapshot
        else _skipped("not_requested")
    )
    metadata, diagnostics = _summary_metadata(grouping, out, snapshot=snapshot)
    files = [
        path.relative_to(out).as_posix() for path in out.rglob("*") if path.is_file()
    ]
    summary = {
        "kind": grouping.kind,
        "method": grouping.method,
        "metadata": metadata,
        "diagnostics": diagnostics,
        "files": sorted([*files, "summary.json", "index.html"]),
        "groups": groups,
        "informativeness": info,
        "phase_edges": phase,
        **tables,
        "tree_edges": tree_status,
        "segmentation": segmentation_status,
        "snapshot": snapshot_status,
        "plotting": {**asdict(style), **plotting},
    }
    write_report(out / "index.html", summary, assignments)
    _json(out / "summary.json", summary)
    return out
