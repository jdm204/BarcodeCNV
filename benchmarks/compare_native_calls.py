"""Compare an archived native boundary fit with the earlier catalogue on the same assay.

Use only completed fits. A segment core runs from its first to its last observed
marker. Report an assay gene in an internal breakpoint gap as unresolved.
Barcode MAP calls collapse phase-equivalent states and retain posterior support.
All coordinates refer to the prepared grid rather than full annotated gene spans.
"""

import argparse
import json
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from validate_joint_grouping import digest

from barcodecnv import api
from barcodecnv.gene_annotation import gene_spans
from barcodecnv.region_states import _state_configuration_groups


def partition(tag, ix, cuts, probabilities, grid, model, barcodes):
    ix, cuts = np.asarray(ix), np.asarray(cuts)
    if (
        ix.ndim != 1
        or cuts.ndim != 1
        or len(cuts) < 2
        or not np.issubdtype(ix.dtype, np.integer)
        or not np.issubdtype(cuts.dtype, np.integer)
        or len(ix) == 0
        or ix[0] < 0
        or ix[-1] >= len(grid)
        or cuts[0] != 0
        or cuts[-1] != len(ix)
        or np.any(np.diff(ix) <= 0)
        or np.any(np.diff(cuts) <= 0)
    ):
        raise ValueError(f"invalid marker partition in {tag}")
    if probabilities.shape != (len(barcodes), len(ix), len(model.states)):
        raise ValueError(f"posterior axes differ in {tag}")
    if grid.chrom[ix[0]] != grid.chrom[ix[-1]]:
        raise ValueError(f"domain crosses chromosomes in {tag}")
    labels, groups = _state_configuration_groups(model, model.evidence_kind == "dual")
    totals = np.array([s.total_cn for s in model.states])
    segments, states, gaps = [], [], []
    for j, (a, z) in enumerate(zip(cuts, cuts[1:]), 1):
        name = f"{tag}.S{j:03d}"
        left, right = ix[a], ix[z - 1]
        segments.append((left, right, name))
        p = probabilities[:, a]
        np.testing.assert_allclose(probabilities[:, a:z] - p[:, None], 0, atol=1e-9)
        collapsed = np.stack([p[:, g].sum(axis=1) for g in groups], axis=1)
        np.testing.assert_allclose(collapsed.sum(axis=1), 1, atol=1e-8, rtol=0)
        best = collapsed.argmax(axis=1)
        for i, barcode in enumerate(barcodes):
            states.append(
                dict(
                    segment=name,
                    barcode=barcode,
                    state=labels[best[i]],
                    support=collapsed[i, best[i]],
                    expected_total_cn=p[i] @ totals,
                )
            )
        if a:
            gaps.append((int(grid.end[ix[a - 1]]), int(grid.start[left] - 1)))
    return segments, states, gaps


def core_labels(markers, segments, *, ends=None):
    ends = markers if ends is None else ends
    labels = np.full(len(markers), "", dtype=object)
    for left, right, name in segments:
        keep = (markers >= left) & (ends <= right)
        if np.any(labels[keep] != ""):
            raise ValueError("overlapping segment cores")
        labels[keep] = name
    return labels


def cut_rows(source, gaps, other_gaps, support):
    for a, z in gaps:
        comparable = [(lo, hi) for lo, hi in support if lo <= a and z <= hi]
        others = [
            (left, right)
            for left, right in other_gaps
            if any(lo <= left and right <= hi for lo, hi in comparable)
        ]

        def distance(gap, start=a, end=z):
            return max(0, start - gap[1], gap[0] - end)

        near = (
            min(others, key=lambda g: (distance(g), abs(sum(g) - (a + z)), g))
            if others
            else None
        )
        yield dict(
            source=source,
            gap_start=a,
            gap_end=z,
            within_other_assessment=bool(comparable),
            nearest_start=near[0] if near else None,
            nearest_end=near[1] if near else None,
            separation_bp=distance(near) if near else None,
        )


def full_span_comparison(annotation, grid, chrom, lo, hi, native, catalogue, old_spans):
    g = gene_spans(annotation)
    g = g.loc[(g.chromosome == chrom) & (g.start - 1 < hi) & (g.end > lo)].copy()
    g.rename(columns={"start": "gene_start", "end": "gene_end"}, inplace=True)
    g.gene_start -= 1
    inside_old = np.zeros(len(g), bool)
    for a, z in old_spans:
        inside_old |= (g.gene_start >= a) & (g.gene_end <= z)
    g["within_both_assessments"] = (
        inside_old & (g.gene_start >= lo) & (g.gene_end <= hi)
    )
    for name, segments in (
        ("native_segment", native),
        ("catalogue_segment", catalogue),
    ):
        cores = [(grid.start[a] - 1, grid.end[z], label) for a, z, label in segments]
        g[name] = core_labels(
            g.gene_start.to_numpy(), cores, ends=g.gene_end.to_numpy()
        )
    return g


def compare(domain, out, *, annotation=None):
    meta = json.loads((domain / "summary.json").read_text())
    if (
        meta["status"] != "complete"
        or not meta["converged"]
        or not meta["search"]
        or "partition_column" in meta
    ):
        raise ValueError(
            "comparison needs completed, converged, unlabelled boundary discovery"
        )
    run = Path(meta["input_run"])
    inputs = {}
    for name, expected in meta["input_sha256"].items():
        if digest(name) != expected:
            raise ValueError(f"input changed: {name}")
        inputs[name] = expected
    prepared = api.load_prepared(next(k for k in inputs if k.endswith("/prepared.h5")))
    bundle = prepared.bundle
    with (run / "worker-meta.pkl").open("rb") as stream:
        worker = pickle.load(stream)
    model = worker["model"]
    if tuple(worker["data"].group_ids) != bundle.barcodes:
        raise ValueError("historical and native barcode axes disagree")
    grid = bundle.grid
    archived_grid = worker["data"].grid
    for field in ("chrom", "start", "end"):
        np.testing.assert_array_equal(
            getattr(grid, field), getattr(archived_grid, field)
        )
    with np.load(domain / "posterior.npz") as file:
        ix = file["marker_indices"]
        new, new_states, new_gaps = partition(
            "native", ix, file["cuts"], file["cn"], grid, model, bundle.barcodes
        )
    chrom = grid.chrom[ix[0]]
    lo, hi = int(grid.start[ix[0]] - 1), int(grid.end[ix[-1]])
    old, old_states, old_gaps, old_spans, old_markers = [], [], [], [], []
    assessments = []
    table = pd.read_csv(run / "domains.tsv", sep="\t")
    for d in table.itertuples():
        if d.chrom != chrom or not (d.start < hi and lo < d.end):
            continue
        base = run / "blocks" / d.name
        complete = json.loads((base / "complete.json").read_text())
        assessments.append(
            dict(
                block=d.name,
                start=d.start,
                end=d.end,
                converged=complete["converged"],
                selected_strengths_converged=complete.get(
                    "selected_strengths_converged"
                ),
            )
        )
        for name in ("arrays.npz", "partition.json", "complete.json"):
            inputs[str(base / name)] = digest(base / name)
        cuts = json.loads((base / "partition.json").read_text())["cuts"]
        with np.load(base / "arrays.npz") as file:
            prior_ix = file["ix"]
            seg, states, gaps = partition(
                d.name, prior_ix, cuts, file["posterior"], grid, model, bundle.barcodes
            )
        old.extend(seg)
        old_states.extend(states)
        old_markers.extend(prior_ix)
        old_gaps.extend((a, z) for a, z in gaps if lo <= a and z <= hi)
        old_spans.append(
            (int(grid.start[prior_ix[0]] - 1), int(grid.end[prior_ix[-1]]))
        )
    all_markers = np.asarray(bundle.gene_markers)
    select = (
        (all_markers >= ix[0])
        & (all_markers <= ix[-1])
        & (np.array(grid.chrom)[all_markers] == chrom)
    )
    markers = all_markers[select]
    genes = pd.DataFrame(
        dict(
            gene=np.asarray(bundle.gene_ids)[select],
            chromosome=chrom,
            marker=markers,
            marker_start=grid.start[markers] - 1,
            marker_end=grid.end[markers],
            native_segment=core_labels(markers, new),
            catalogue_segment=core_labels(markers, old),
            marker_in_native_grid=np.isin(markers, ix),
            marker_in_catalogue_grid=np.isin(markers, old_markers),
        )
    )
    both = (genes.native_segment != "") & (genes.catalogue_segment != "")
    pairs = (
        genes[both]
        .groupby(["native_segment", "catalogue_segment"])
        .size()
        .rename("genes")
        .reset_index()
    )
    cols = ["segment", "barcode", "state", "support", "expected_total_cn"]
    states = pd.DataFrame(new_states + old_states, columns=cols)
    by_pair = pairs.merge(
        states.rename(columns={"segment": "native_segment"}), on="native_segment"
    ).merge(
        states.rename(columns={"segment": "catalogue_segment"}),
        on=["catalogue_segment", "barcode"],
        suffixes=("_native", "_catalogue"),
    )
    changed = by_pair.state_native != by_pair.state_catalogue
    cut_cols = [
        "source",
        "gap_start",
        "gap_end",
        "within_other_assessment",
        "nearest_start",
        "nearest_end",
        "separation_bp",
    ]
    cut_table = pd.DataFrame(
        [
            *cut_rows("native", new_gaps, old_gaps, old_spans),
            *cut_rows("catalogue", old_gaps, new_gaps, old_spans),
        ],
        columns=cut_cols,
    )
    for path in (
        domain / "summary.json",
        domain / "posterior.npz",
        run / "domains.tsv",
    ):
        inputs[str(path)] = digest(path)
    summary = dict(
        native=str(domain.resolve()),
        catalogue=str(run),
        catalogue_assessments=assessments,
        chromosome=chrom,
        start=lo,
        end=hi,
        native_internal_cuts=len(new_gaps),
        catalogue_internal_cuts_in_span=len(old_gaps),
        assay_genes=len(genes),
        genes_in_both_segment_cores=int(both.sum()),
        barcodes=len(bundle.barcodes),
        comparable_gene_barcode_calls=int(by_pair.genes.sum()),
        different_map_calls=int(by_pair.loc[changed, "genes"].sum()),
        different_map_calls_both_support_90=int(
            by_pair.loc[
                changed
                & (by_pair.support_native >= 0.9)
                & (by_pair.support_catalogue >= 0.9),
                "genes",
            ].sum()
        ),
        input_sha256=inputs,
    )
    annotations = None
    if annotation is not None:
        inputs[str(annotation.resolve())] = digest(annotation)
        annotations = full_span_comparison(
            annotation, grid, chrom, lo, hi, new, old, old_spans
        )
        common = annotations[annotations.within_both_assessments]
        resolved = common.native_segment != ""
        previous = common.catalogue_segment != ""
        summary["full_gene_spans"] = dict(
            in_both_assessments=len(common),
            both_resolved=int((resolved & previous).sum()),
            newly_resolved=int((resolved & ~previous).sum()),
            newly_unresolved=int((~resolved & previous).sum()),
            neither_resolved=int((~resolved & ~previous).sum()),
        )
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / "comparison"
        dest.mkdir()
        for name, frame in [
            ("genes", genes),
            ("segment-states", states),
            ("state-comparison", by_pair),
            ("breakpoints", cut_table),
        ]:
            frame.to_csv(dest / (name + ".tsv"), sep="\t", index=False)
        if annotations is not None:
            annotations.to_csv(dest / "annotated-genes.tsv", sep="\t", index=False)
        (dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        dest.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--annotation",
        type=Path,
        help="compare entire annotated gene spans on common assessment extents",
    )
    args = parser.parse_args()
    compare(args.domain, args.out, annotation=args.annotation)
