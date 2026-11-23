"""Export same-read SNP observations for one region of a saved dual preparation.

The gzipped JSONL header describes the variants and filtering. Each following
row is [cell, UMI, patterns]. A pattern is a list of [site index, allele]
observed together on one alignment (0=REF, 1=ALT). Patterns within a row can
overlap, disagree, or be disjoint. They are not independent molecule counts.
"""

import argparse
import gzip
import json
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from molecule_contrast import alleles_in_alignment


def collect_patterns(lines, variants, cells):
    positions = [v[0] for v in variants]
    bases = {pos: (ref, alt) for pos, ref, alt, _ in variants}
    index = {pos: i for i, pos in enumerate(positions)}
    reads = defaultdict(set)
    for line in lines:
        fields = line.rstrip("\n").split("\t")
        tags = {t[:2]: t[5:] for t in fields[11:] if t.startswith(("CB:Z:", "UB:Z:"))}
        cell, umi = tags.get("CB"), tags.get("UB")
        if cell not in cells or not umi:
            continue
        hits = alleles_in_alignment(
            int(fields[3]), fields[5], fields[9], fields[10], positions, bases
        )
        pattern = tuple((index[pos], allele) for pos, allele in hits)
        if pattern:
            reads[cell, umi].add(pattern)
    return reads


def export(prepared, chrom, start, end, output, bam=None):
    if start < 1 or end < start:
        raise ValueError("interval must be 1-based inclusive")
    with h5py.File(prepared) as src:
        cells = set(src["cells/id"].asstr()[:])
        provenance = json.loads(src["preparation_provenance"][()])
        bam = bam or provenance["arguments"]["bam"]
        snps = src["snps"]
        pos = snps["position"][:]
        chroms = src["grid/chrom"][:][snps["marker"][:]]
        chosen = np.flatnonzero(
            (chroms == chrom.encode())
            & (pos >= start)
            & (pos <= end)
            & (snps["het"][:] > 0)
        )
        rows = src["allele_evidence/derived/source_rows"][:]
        records = json.loads(bytes(src["allele_evidence/records"][:]))
        variants = sorted(
            (int(pos[i]), *records[rows[i]][3:5], int(rows[i])) for i in chosen
        )
    if not variants:
        raise ValueError("no eligible SNPs in the requested region")
    if len({v[0] for v in variants}) != len(variants):
        raise ValueError("ambiguous SNP coordinates")
    with tempfile.NamedTemporaryFile(mode="w") as bed:
        for p, ref, alt, _ in variants:
            if len(ref) != 1 or len(alt) != 1 or ref == alt:
                raise ValueError(f"expected biallelic SNP at {chrom}:{p}")
            print(chrom, p - 1, p, sep="\t", file=bed)
        bed.flush()
        command = [
            "samtools",
            "view",
            "-M",
            "-L",
            bed.name,
            "-F",
            "2820",
            "-q",
            "20",
            str(bam),
        ]
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as proc:
            reads = collect_patterns(proc.stdout, variants, cells)
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, command)
    header = dict(
        schema="same-read-patterns-v1",
        bam=str(bam),
        prepared=str(prepared),
        chromosome=chrom,
        interval_1based_inclusive=[start, end],
        variant_columns=["pos1", "ref", "alt", "measured_source_row"],
        variants=variants,
        min_mapq=20,
        min_baseq=20,
        exclude_flags=2820,
        cell_tag="CB",
        umi_tag="UB",
    )
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        with gzip.open(name, "wt") as out:
            print(json.dumps(header), file=out)
            for (cell, umi), patterns in sorted(reads.items()):
                print(
                    json.dumps([cell, umi, sorted(patterns)], separators=(",", ":")),
                    file=out,
                )
        name.replace(output)
    finally:
        name.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("chrom")
    parser.add_argument("start", type=int, help="first included base, one-based")
    parser.add_argument("end", type=int, help="last included base, one-based")
    parser.add_argument("output", type=Path)
    parser.add_argument("--bam", type=Path)
    export(**vars(parser.parse_args()))
