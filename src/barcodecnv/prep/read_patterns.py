"""Physical SNP observations carried by individual RNA alignments.

Each record is [chromosome, cell, corrected UMI, GX tag, patterns]. Each
distinct pattern was observed together on one alignment. Its pairs are
[retained site index, allele], with REF=0 and ALT=1. Keep conflicts and
disjoint patterns explicit. In particular a recycled UMI without a gene tag
does not phase disconnected observations. Mate links are not inferred.
"""

import gzip
import hashlib
import io
import json
from itertools import compress

import numpy as np

SCHEMA = "same-alignment-v2"


def catalogue_digest(records):
    digest = hashlib.sha256()
    for r in records:
        digest.update(("\t".join([r[0], r[1], r[3], r[4]]) + "\n").encode())
    return digest.hexdigest()


def cell_digest(cells):
    return hashlib.sha256(
        json.dumps(sorted(cells), separators=(",", ":")).encode()
    ).hexdigest()


def _unpack(chrom, samples, starts, columns, hits, tags):
    # Boundary values descend from a new molecule (3) to a new gene (2),
    # a new alignment (1) or another observation on that alignment (0).
    record = None
    tags = iter(tags)
    for start, col, hit in zip(
        starts.tolist(), columns.tolist(), hits.tolist(), strict=True
    ):
        if start >= 2:
            if record is not None:
                yield record
            umi, gene = next(tags).decode("ascii").split("\t")
            record = [chrom, samples[col], umi, gene, []]
        if start:
            record[4].append([])
        record[4][-1].append([hit >> 1, hit & 1])
    if record is not None:
        yield record


def pattern_blocks(payload, cells, n_rows, eligible=None):
    """Yield (chromosome, skipped catalogue entries, records) in stored order.

    A whole (chromosome, cell, UMI) group can be skipped if none of its
    observations are eligible. Never filter individual reads or genes here:
    even an ineligible site can affect how a reused UMI is split.
    """
    with gzip.open(io.BytesIO(payload), "rb") as stream:
        header = json.loads(stream.readline())
        if header.get("schema") != SCHEMA:
            raise ValueError("unsupported physical read evidence")
        samples = sorted(cells)
        if eligible is not None:
            selected = np.zeros(n_rows, dtype=bool)
            selected[list(eligible)] = True
        pending = set(header["chromosomes"])
        for line in iter(stream.readline, b""):
            chrom, size, nbytes = line.decode("ascii").split()
            n, tag_bytes = int(size), int(nbytes)
            if chrom not in pending or n < 0 or tag_bytes < 0:
                raise ValueError("invalid native pattern block header")
            pending.remove(chrom)
            starts = np.frombuffer(stream.read(n), dtype="u1", count=n)
            cols = np.frombuffer(stream.read(4 * n), dtype="<u4", count=n)
            hits = np.frombuffer(stream.read(4 * n), dtype="<u4", count=n)
            raw = stream.read(tag_bytes)
            genes = starts >= 2
            if (
                len(raw) != tag_bytes
                or raw.count(b"\n") != np.count_nonzero(genes)
                or (n and starts[0] != 3)
                or np.any(starts > 3)
                or np.any((cols[1:] != cols[:-1]) & (starts[1:] != 3))
                or np.any(cols >= len(samples))
                or np.any(hits >> 1 >= n_rows)
            ):
                raise ValueError("invalid native read pattern block")
            if not n:
                continue
            skipped = 0
            tags = raw.splitlines()
            if eligible is not None:
                first = np.flatnonzero(starts == 3)
                active = np.logical_or.reduceat(selected[hits >> 1], first)
                keep = np.repeat(active, np.diff(np.append(first, n)))
                keep_tags = keep[genes]
                skipped = len(tags) - int(keep_tags.sum())
                tags = compress(tags, keep_tags.tobytes())
                starts, cols, hits = starts[keep], cols[keep], hits[keep]
            yield chrom, skipped, _unpack(chrom, samples, starts, cols, hits, tags)
        if pending:
            raise ValueError("missing native pattern blocks")


def iter_patterns(payload, cells, n_rows):
    for _, _, records in pattern_blocks(payload, cells, n_rows):
        yield from records


def validate_catalogue(payload, records, cells):
    with gzip.open(io.BytesIO(payload), "rb") as stream:
        header = json.loads(stream.readline())
    if header.get("schema") != SCHEMA:
        raise ValueError("unsupported physical evidence schema. Recount from the BAM.")
    if header.get("catalogue_sha256") != catalogue_digest(records) or header.get(
        "cells_sha256"
    ) != cell_digest(cells):
        raise ValueError("physical evidence cell set or catalogue mismatch")
