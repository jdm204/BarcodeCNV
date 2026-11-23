"""Cell-level expression and phased allele summaries on fixed joint-cut segments."""

import numpy as np
import pandas as pd

from barcodecnv.bundle import read_bundle


def _gene_islands(annotation):
    """Keep all overlapping genes together so one ASE gene cannot span both panels."""
    islands = {}
    for chrom, table in annotation.groupby("chromosome"):
        starts, ends = [], []
        for a, z in (
            table[["gene_start", "gene_end"]]
            .drop_duplicates()
            .sort_values("gene_start")
            .itertuples(index=False, name=None)
        ):
            if ends and a <= ends[-1]:
                ends[-1] = max(ends[-1], z)
            else:
                starts.append(a)
                ends.append(z)
        islands[chrom] = np.array(starts), np.array(ends)
    return islands


def _panels(positions, mass, islands):
    starts, ends = islands
    gene = np.searchsorted(starts, positions, side="right") - 1
    inside = (
        (gene >= 0) & (positions <= ends[np.maximum(0, gene)])
        if len(ends)
        else np.zeros(len(gene), bool)
    )
    blocks = np.where(inside, gene, -1 - positions // 100_000)
    _, inverse = np.unique(blocks, return_inverse=True)
    weight = np.bincount(inverse, weights=mass)
    assigned = np.zeros(len(weight), int)
    loads = np.zeros(2)
    for i in np.argsort(-weight, kind="stable"):
        side = loads.argmin()
        assigned[i] = side
        loads[side] += weight[i]
    return assigned[inverse]


def load_evidence(archive, annotation):
    bundle = read_bundle(archive / "result/prepared.h5")
    segments = pd.read_csv(archive / "result/segments.tsv", sep="\t")
    annotation = pd.read_csv(
        annotation, sep="\t", usecols=["chromosome", "gene_start", "gene_end"]
    )
    islands = _gene_islands(annotation)
    libraries = bundle.libraries
    pos = (bundle.grid.start + bundle.grid.end) // 2
    expression = bundle.expression.tocsr()
    expr_total = np.asarray(expression.sum(axis=1)).ravel()
    data = []
    if (archive / "phase-initial.npy").exists():
        allele1, allele2 = bundle.h1.tocsr(), bundle.h2.tocsr()
        coverage = allele1 + allele2
        reads = np.asarray(coverage.sum(axis=1)).ravel()
        fraction = (np.asarray(allele1.sum(axis=1)).ravel() + 0.5) / (reads + 1)
        phase = np.exp(
            np.load(archive / "phase-initial.npy", mmap_mode="r")[bundle.loci.marker]
        )
        orientation = phase[:, 0] - phase[:, 1]
    for seg in segments.itertuples():
        # Same marker axis as discovery, including neutral markers inside the span.
        ix = np.fromstring(
            seg.marker_indices.strip("()").rstrip(","), dtype=int, sep=","
        )
        for channel in ("expression", "HF"):
            if channel == "HF" and not (archive / "phase-initial.npy").exists():
                continue
            marker = (
                bundle.gene_markers if channel == "expression" else bundle.loci.marker
            )
            ids = np.arange(
                np.searchsorted(marker, ix[0]),
                np.searchsorted(marker, ix[-1], side="right"),
            )
            mass = expr_total if channel == "expression" else reads
            informative = (
                bundle.reference_fractions[ids] > 0
                if channel == "expression"
                else np.isfinite(orientation[ids])
                & (bundle.het[ids] > 0)
                & (np.abs(orientation[ids]) > 0)
            )
            ids = ids[(mass[ids] > 0) & informative]
            if len(ids) < 2:
                continue
            cap = np.median(mass[ids])
            weights = np.minimum(1.0, cap / mass[ids])
            panels = _panels(
                pos[marker[ids]],
                mass[ids] * weights,
                islands.get(seg.chromosome, (np.array([]), np.array([]))),
            )
            if len(set(panels)) < 2:
                continue
            residual, info = [], []
            for half in (0, 1):
                take, w = ids[panels == half], weights[panels == half]
                if channel == "expression":
                    expected = libraries * (w @ mass[take]) / libraries.sum()
                    observed = np.asarray(w @ expression[take]).ravel()
                    residual.append(observed - expected)
                    info.append(expected)
                else:
                    sign = orientation[take] * bundle.het[take]
                    delta = (w * sign) @ allele1[take] - (
                        w * sign * fraction[take]
                    ) @ coverage[take]
                    residual.append(np.asarray(delta).ravel())
                    info.append(np.asarray((w * sign**2) @ coverage[take]).ravel())
            data.append(
                (
                    dict(
                        segment=seg.segment_id,
                        chromosome=seg.chromosome,
                        start=seg.start,
                        end=seg.end,
                        evidence=channel,
                        features=len(ids),
                    ),
                    residual,
                    info,
                )
            )
    if not data:
        raise ValueError("no segment has two measured, disjoint feature panels")
    meta, residual, info = zip(*data)
    return bundle, pd.DataFrame(meta), np.asarray(residual), np.asarray(info)


def cell_scores(residual, info):
    """Bound cell leverage and estimate channel-specific dispersion without lineage labels."""
    typical = np.ma.median(np.ma.masked_less_equal(info, 0), axis=-1).filled(1.0)[
        ..., None
    ]
    precision = info / (1 + info / typical)
    value = np.divide(residual, info, out=np.zeros_like(residual), where=info > 0)
    # Use the identical transformed measurements in observations and null cohorts.
    scale = np.sqrt(
        np.sum(precision * value**2, axis=-1, keepdims=True)
        / np.maximum((precision > 0).sum(axis=-1, keepdims=True), 1)
    )
    precision = np.divide(
        precision, scale**2, out=np.zeros_like(precision), where=scale > 0
    )
    return value * precision, precision
