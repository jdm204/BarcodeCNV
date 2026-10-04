"""Flat CN exports; no fitting, grouping, or filesystem policy decisions."""

import gzip

import numpy as np
import pandas as pd

from .model import HaplotypeCNModel1


def _probability_columns(p, prefix="", *, model=HaplotypeCNModel1()):
    return {
        prefix + "call": np.asarray(model.class_names)[p.argmax(-1)],
        **{prefix + "p_" + name: p[:, i] for i, name in enumerate(model.class_names)},
    }


def _write_frames(path, frames, empty_columns):
    with gzip.open(path, "wt") as handle:
        first = True
        for frame in frames:
            frame.to_csv(handle, index=False, header=first)
            first = False
        if first:
            pd.DataFrame(columns=empty_columns).to_csv(handle, index=False)


def collect_frames(frames, columns):
    """Materialize fresh tables for Python; disk exports stream the same frames."""
    frames = list(frames)
    return (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=columns)
    )


def _indices(values, selected, name):
    if selected is None:
        return range(len(values))
    matches = np.flatnonzero(np.asarray(values) == selected)
    if not len(matches):
        raise ValueError(f"unknown {name}: {selected!r}")
    return matches


def _genes(bundle):
    markers = bundle.gene_markers
    return dict(
        gene=bundle.gene_ids,
        chromosome=np.asarray(bundle.grid.chrom)[markers],
        start=bundle.grid.start[markers],
        end=bundle.grid.end[markers],
    )


def barcode_cn_frames(
    bundle,
    probabilities,
    labels,
    *,
    barcode=None,
    model=HaplotypeCNModel1(),
    copy_probabilities=None,
):
    markers = bundle.gene_markers
    genes = _genes(bundle)
    base = list(genes)
    state_columns = list(
        _probability_columns(np.zeros((0, len(model.class_names))), model=model)
    )
    if copy_probabilities is not None:
        state_columns += [
            "map_copy_number",
            *[f"p_cn_{cn}" for cn in model.copy_numbers],
        ]
    indices = _indices(bundle.barcodes, barcode, "barcode")

    def barcode_frames():
        for i in indices:
            barcode = bundle.barcodes[i]
            yield pd.DataFrame(
                dict(
                    barcode=barcode,
                    group=int(labels[i]),
                    baseline_ploidy=model.baseline_ploidy,
                    **genes,
                    **_probability_columns(probabilities[i, markers], model=model),
                    **(
                        {
                            "map_copy_number": np.asarray(model.copy_numbers)[
                                copy_probabilities[i, markers].argmax(-1)
                            ],
                            **{
                                f"p_cn_{cn}": copy_probabilities[i, markers, j]
                                for j, cn in enumerate(model.copy_numbers)
                            },
                        }
                        if copy_probabilities is not None
                        else {}
                    ),
                )
            )

    return barcode_frames(), [
        "barcode",
        "group",
        "baseline_ploidy",
    ] + base + state_columns


def group_cn_frames(bundle, calls, *, group=None):
    markers = bundle.gene_markers
    genes = _genes(bundle)
    base = list(genes)
    state_columns = list(
        _probability_columns(
            np.zeros((0, len(calls.model.class_names))), model=calls.model
        )
    )
    indices = _indices(calls.groups, group, "group")
    metrics = (
        "uncertain_cell_fraction",
        "consensus_conflict_cell_fraction",
        "pooled_conflict_cell_fraction",
    )
    group_columns = ["group", "cells", "barcodes", "baseline_ploidy"] + base
    for prefix in ("consensus_", "pooled_"):
        group_columns += [prefix + c for c in state_columns]
    group_columns += list(metrics)

    def group_frames():
        for i in indices:
            group = calls.groups[i]
            yield pd.DataFrame(
                dict(
                    group=group,
                    cells=calls.cells[i],
                    barcodes=calls.barcodes[i],
                    baseline_ploidy=calls.model.baseline_ploidy,
                    **genes,
                    **_probability_columns(
                        calls.consensus[i, markers], "consensus_", model=calls.model
                    ),
                    **_probability_columns(
                        calls.pooled[i, markers], "pooled_", model=calls.model
                    ),
                    **{name: getattr(calls, name)[i, markers] for name in metrics},
                )
            )

    return group_frames(), group_columns


def group_segment_frames(bundle, calls, *, group=None):
    grid = bundle.grid
    indices = _indices(calls.groups, group, "group")
    segment_columns = [
        "group",
        "chromosome",
        "start",
        "end",
        "markers",
        "call",
        "baseline_ploidy",
        "mean_state_probability",
        "min_state_probability",
        "mean_uncertain_cell_fraction",
        "mean_pooled_conflict_cell_fraction",
    ]

    def segment_frames():
        chrom = np.asarray(grid.chrom)
        for i in indices:
            group = calls.groups[i]
            states = calls.pooled[i].argmax(-1)
            breaks = np.r_[
                0,
                np.flatnonzero((states[1:] != states[:-1]) | (chrom[1:] != chrom[:-1]))
                + 1,
                len(grid),
            ]
            rows = []
            for start, stop in zip(breaks[:-1], breaks[1:]):
                p = calls.pooled[i, start:stop, states[start]]
                rows.append(
                    dict(
                        group=group,
                        chromosome=chrom[start],
                        start=grid.start[start],
                        end=grid.end[stop - 1],
                        markers=stop - start,
                        call=calls.model.class_names[states[start]],
                        baseline_ploidy=calls.model.baseline_ploidy,
                        mean_state_probability=p.mean(),
                        min_state_probability=p.min(),
                        mean_uncertain_cell_fraction=calls.uncertain_cell_fraction[
                            i, start:stop
                        ].mean(),
                        mean_pooled_conflict_cell_fraction=calls.pooled_conflict_cell_fraction[
                            i, start:stop
                        ].mean(),
                    )
                )
            yield pd.DataFrame(rows, columns=segment_columns)

    return segment_frames(), segment_columns


def write_cn_tables(
    out, bundle, probabilities, labels, calls, *, copy_probabilities=None
):
    """Stream the same labelled tables exposed by Python results to disk."""
    for name, (frames, columns) in (
        (
            "barcode_cn_genes",
            barcode_cn_frames(
                bundle,
                probabilities,
                labels,
                model=calls.model,
                copy_probabilities=copy_probabilities,
            ),
        ),
        ("group_cn_genes", group_cn_frames(bundle, calls)),
        ("group_cn_segments", group_segment_frames(bundle, calls)),
    ):
        _write_frames(out / f"{name}.csv.gz", frames, columns)
