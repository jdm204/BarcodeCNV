"""Measure expression and oriented molecules per cell and overlapping gene block on frozen intervals."""

import argparse
import bisect
import json
import re
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import pandas as pd
from evidence import _gene_islands
from run import write_json
from scipy.sparse import csc_matrix, csr_matrix


def marker_units(positions, spans):
    starts, ends = spans
    parent = np.searchsorted(starts, positions, side="right") - 1
    inside = (
        (parent >= 0) & (positions <= ends[parent])
        if len(ends)
        else np.zeros(len(positions), bool)
    )
    # Same conservative 100 kb unassigned-locus units as the original regional review.
    units = -(positions // 100_000 + 1)
    units[inside] = starts[parent[inside]]
    return units


def alleles_in_alignment(start, cigar, seq, qual, positions, bases):
    query = 0
    for length, op in re.findall(r"(\d+)([MIDNSHP=X])", cigar):
        length = int(length)
        if op in "M=X":
            for k in range(
                bisect.bisect_left(positions, start),
                bisect.bisect_left(positions, start + length),
            ):
                pos = positions[k]
                q = query + pos - start
                if qual == "*" or ord(qual[q]) - 33 < 20:
                    continue
                base = seq[q]
                if base in bases[pos]:
                    yield pos, bases[pos].index(base)
        if op in "MDN=X":
            start += length
        if op in "MIS=X":
            query += length


def molecule_counts(bam, chrom, bases, units, cell_index, site_only):
    positions = sorted(bases)
    observations = {}
    if positions:
        with tempfile.NamedTemporaryFile(mode="w") as bed:
            for pos in positions:
                print(chrom, pos - 1, pos, sep="\t", file=bed)
            bed.flush()
            with subprocess.Popen(
                [
                    "samtools",
                    "view",
                    "-M",
                    "-L",
                    bed.name,
                    "-F",
                    "772",
                    "-q",
                    "20",
                    str(bam),
                ],
                stdout=subprocess.PIPE,
                text=True,
            ) as proc:
                for line in proc.stdout:
                    row = line.rstrip().split("\t")
                    tags = {
                        v[:2]: v[5:]
                        for v in row[11:]
                        if v.startswith(("CB:Z:", "UB:Z:"))
                    }
                    cell = cell_index.get(tags.get("CB"))
                    if cell is None or "UB" not in tags:
                        continue
                    for pos, allele in alleles_in_alignment(
                        int(row[3]), row[5], row[9], row[10], positions, bases
                    ):
                        key = (cell, tags["UB"])
                        unit, votes, first = observations.get(key, (units[pos], 0, pos))
                        # Ambiguous cross-unit molecules cannot contribute to both panels.
                        if unit != units[pos]:
                            observations[key] = (None, 3, min(pos, first))
                        elif not site_only or pos == first:
                            observations[key] = (
                                unit,
                                votes | (1 << allele),
                                min(pos, first),
                            )
                        elif pos < first:
                            observations[key] = (unit, 1 << allele, pos)
                if proc.wait():
                    raise RuntimeError("samtools failed on " + chrom)
    site_index = {pos: i for i, pos in enumerate(positions)}
    depth = np.zeros((len(cell_index), len(positions)), int)
    hap = np.zeros_like(depth)
    for (cell, _), (_, votes, first) in observations.items():
        if votes in (1, 2):
            site = site_index[first]
            depth[cell, site] += 1
            hap[cell, site] += votes == 1
    return hap, depth, sum(v == 3 for _, v, _ in observations.values())


def prepare(out, results, site_only=False):
    t = perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    archive = results / "rbl1-genome-include-dual-20261117"
    earlier = results / "block-deletion-20261120/rbl1-dual/block-deletion.tsv"
    edges = pd.read_csv(earlier, sep="\t").query("survives")
    segments = pd.read_csv(archive / "result/segments.tsv", sep="\t")
    segments = segments[segments.segment_id.isin(edges.segment)]
    ann = pd.read_csv(
        results / "baseline-gates-20261119/rbl1-dual-calls/genes-by-region.tsv.gz",
        sep="\t",
    )
    spans = _gene_islands(ann)
    source = Path(json.loads((archive / "prepared.json").read_text())["source"])
    phase = None if site_only else np.load(source / "discovery/shared_phase.npy")
    with h5py.File(archive / "result/prepared.h5") as f:
        reads = f["counts/expression"]
        shape = tuple(reads["shape"][:])
        ptr = reads["indptr"][:]
        counts = (csr_matrix if len(ptr) == shape[0] + 1 else csc_matrix)(
            (reads["data"][:], reads["indices"][:], ptr), shape=shape
        ).tocsr()
        cell_index = {b: i for i, b in enumerate(f["cells/id"].asstr()[:])}
        bam = json.loads(f["preparation_provenance"][()])["arguments"]["bam"]
        grid_start = f["grid/start"][:]
        grid_end = f["grid/end"][:]
        chrom = f["grid/chrom"].asstr()[:]
        gene_marker = f["genes/marker"][:]
        gene_position = (grid_start[gene_marker] + grid_end[gene_marker]) // 2
        good_genes = f["genes/reference_fraction"][:] > 0
        snp_marker = f["snps/marker"][:]
        pos = f["snps/position"][:]
        valid = f["snps/het"][:] > 0
        if phase is not None:
            valid &= abs(phase - 0.5) >= 0.4
        records = json.loads(bytes(f["allele_evidence/records"][:]))
        source_row = f["allele_evidence/derived/source_rows"][:]
        alt_h1 = f["allele_evidence/derived/h1_is_alt"][:]
        np.savez_compressed(
            out / "cells.npz",
            barcodes=f["cells/barcode"].asstr()[:].astype(str),
            library=f["cells/library"][:],
        )
        inventory = []
        for seg in segments.itertuples():
            name = seg.chromosome
            markers = np.fromstring(
                seg.marker_indices.strip("()").rstrip(","), sep=",", dtype=int
            )
            genes = np.flatnonzero(
                good_genes & (gene_marker >= markers[0]) & (gene_marker <= markers[-1])
            )
            snps = np.flatnonzero(
                valid & (snp_marker >= markers[0]) & (snp_marker <= markers[-1])
            )
            gi = marker_units(gene_position[genes], spans[name])
            si = marker_units(pos[snps], spans[name])
            unit_ids = np.unique(np.r_[gi, si])
            units = np.searchsorted(unit_ids, si)
            grouping = csr_matrix(
                (
                    np.ones(len(genes)),
                    (np.searchsorted(unit_ids, gi), np.arange(len(genes))),
                ),
                shape=(len(unit_ids), len(genes)),
            )
            expression = (grouping @ counts[genes]).T.toarray()
            bases = {}
            for v in snps:
                row = records[source_row[v]]
                assert int(row[1]) == pos[v] and chrom[snp_marker[v]] == name
                ref, alt = row[3:5]
                bases[pos[v]] = (
                    (alt, ref)
                    if phase is not None and bool(alt_h1[v]) == (phase[v] >= 0.5)
                    else (ref, alt)
                )
            hap, depth, conflicts = molecule_counts(
                bam, name, bases, dict(zip(pos[snps], units)), cell_index, site_only
            )
            np.savez_compressed(
                out / (seg.segment_id + ".npz"),
                expression=expression,
                hap=hap,
                depth=depth,
                site_units=units,
                positions=pos[snps],
                units=unit_ids,
            )
            inventory.append(
                dict(
                    segment=seg.segment_id,
                    chromosome=name,
                    genes=len(genes),
                    sites=len(snps),
                    molecules=int(depth.sum()),
                    discordant=conflicts,
                )
            )
            print(seg.segment_id, len(snps), int(depth.sum()), flush=True)
    write_json(
        out / "inventory.json",
        dict(seconds=perf_counter() - t, site_only=site_only, regions=inventory),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--results", type=Path, default=Path("benchmarks/results"))
    p.add_argument(
        "--site-only",
        action="store_true",
        help="Count reference/alternate alleles at one representative site per molecule, without using CNA phase.",
    )
    args = p.parse_args()
    prepare(args.out, args.results, args.site_only)
