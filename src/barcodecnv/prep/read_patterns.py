"""Physical SNP observations carried by individual RNA alignments.

Each record is [chromosome, cell, corrected UMI, GX tag, patterns]. Each
distinct pattern was observed together on one alignment. Its pairs are
[original cellSNP row, allele], with REF=0 and ALT=1. Keep conflicts and
disjoint patterns explicit. In particular a recycled UMI without a gene tag
does not phase disconnected observations. Mate links are not inferred.
"""

import bisect
import gzip
import hashlib
import io
import json
import multiprocessing
import re
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from ..io.loading import chromosome
from .preprocessing_io import unique_count_rows, variant_key, vcf_records

FILENAME = "barcodecnv.read-patterns.jsonl.gz"
SCHEMA = "same-alignment-v1"
CIGAR = re.compile(r"(\d+)([MIDNSHP=X])")


def catalogue_digest(records):
    digest = hashlib.sha256()
    for r in records:
        digest.update(("\t".join([r[0], r[1], r[3], r[4]]) + "\n").encode())
    return digest.hexdigest()


def cell_digest(cells):
    return hashlib.sha256(
        json.dumps(sorted(cells), separators=(",", ":")).encode()
    ).hexdigest()


def alleles_in_alignment(start, cigar, seq, qual, positions, bases):
    if qual == "*" or seq == "*" or not positions or start > positions[-1]:
        return
    max_pos = positions[-1]
    query = 0
    for length, op in CIGAR.findall(cigar):
        if start > max_pos:
            break
        length = int(length)
        if op in "M=X":
            for j in range(
                bisect.bisect_left(positions, start),
                bisect.bisect_left(positions, start + length),
            ):
                pos = positions[j]
                q = query + pos - start
                if ord(qual[q]) >= 53:
                    base = seq[q].upper()
                    alleles = bases[pos]
                    if base == alleles[0]:
                        yield pos, 0
                    elif len(alleles) > 1 and base == alleles[1]:
                        yield pos, 1
                    elif base in alleles:
                        yield pos, alleles.index(base)
        if op in "MDN=X":
            start += length
        if op in "MIS=X":
            query += length


def build_pattern_meta(records, cells, chromosomes, options):
    flags = options.cellsnp_exclude_flags | 0x904
    return dict(
        schema=SCHEMA,
        catalogue_sha256=catalogue_digest(records),
        cells_sha256=cell_digest(cells),
        chromosomes=sorted(chromosomes),
        cell_tag=options.cell_tag,
        umi_tag=options.umi_tag,
        min_baseq=20,
        min_mapq=options.cellsnp_min_mapq,
        min_length=int(getattr(options, "cellsnp_min_length", 0)),
        count_orphan=bool(getattr(options, "cellsnp_count_orphan", True)),
        exclude_flags=flags,
        include_flags=options.cellsnp_include_flags,
    )


def _scan_chrom_worker(task):
    (
        chrom,
        contig,
        positions,
        bases,
        pos_to_idx,
        bam_str,
        samtools,
        flags,
        min_mapq,
        min_len,
        count_orphan,
        include_flags,
        cell_tag,
        umi_tag,
        cell_set,
        tag_file_str,
        use_cell_tag_filter,
    ) = task
    max_pos = positions[-1]
    cell_prefix = f"{cell_tag}:Z:" if cell_tag else None
    umi_prefix = f"{umi_tag}:Z:" if umi_tag else None
    cell_prefix_len = len(cell_prefix) if cell_prefix is not None else 0
    umi_prefix_len = len(umi_prefix) if umi_prefix is not None else 0
    patterns = defaultdict(set)
    with tempfile.NamedTemporaryFile(mode="w") as bed:
        for pos in positions:
            print(contig, pos - 1, pos, sep="\t", file=bed)
        bed.flush()
        args = [
            samtools,
            "view",
            "-M",
            "-L",
            bed.name,
            "-q",
            str(min_mapq),
            "-F",
            str(flags),
        ]
        if use_cell_tag_filter and tag_file_str is not None:
            args.extend(["-D", f"{cell_tag}:{tag_file_str}"])
        if include_flags:
            args.extend(["--rf", str(include_flags)])
        with subprocess.Popen(
            [*args, bam_str], stdout=subprocess.PIPE, text=True
        ) as proc:
            for line in proc.stdout:
                fields = line.rstrip("\r\n").split("\t")
                seq = fields[9]
                if seq == "*" or fields[10] == "*":
                    continue
                if min_len > 0 and len(seq) < min_len:
                    continue
                if not count_orphan:
                    sam_flag = int(fields[1])
                    if (sam_flag & 0x1) and not (sam_flag & 0x2):
                        continue
                start = int(fields[3])
                if start > max_pos:
                    continue
                cell = umi = None
                gx = ""
                for tag in fields[11:]:
                    if cell_prefix is not None and tag.startswith(cell_prefix):
                        cell = tag[cell_prefix_len:]
                    if umi_prefix is not None and tag.startswith(umi_prefix):
                        umi = tag[umi_prefix_len:]
                    if tag.startswith("GX:Z:"):
                        gx = tag[5:]
                if cell not in cell_set or not umi:
                    continue
                pattern = tuple(
                    (pos_to_idx[pos], allele)
                    for pos, allele in alleles_in_alignment(
                        start,
                        fields[5],
                        seq,
                        fields[10],
                        positions,
                        bases,
                    )
                )
                if pattern:
                    patterns[cell, umi, gx].add(pattern)
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, proc.args)
    return chrom, [
        (cell, umi, gx, sorted(value))
        for (cell, umi, gx), value in sorted(patterns.items())
    ]


def _scan_chrom_lines(task):
    chrom, entries = _scan_chrom_worker(task)
    return [
        json.dumps([chrom, cell, umi, gx, value], separators=(",", ":"))
        for cell, umi, gx, value in entries
    ]


def scan_chromosome_patterns(
    chrom,
    contig,
    chrom_records,
    bam,
    cells,
    options,
    samtools,
    *,
    cell_file=None,
    bam_is_prefiltered=False,
    pool=None,
):
    """Collect physical alignment patterns for a single chromosome's variants."""
    rows, _, _ = unique_count_rows(chrom_records, {chrom})
    if not rows:
        return []
    loci = {}
    for i in rows:
        rec_chrom, pos, ref, alt = variant_key(chrom_records[i])
        if rec_chrom == chrom:
            loci[pos] = (i, (ref.upper(), alt.upper()))
    positions = sorted(loci)
    bases = {p: loci[p][1] for p in positions}
    pos_to_idx = {p: loci[p][0] for p in positions}
    flags = options.cellsnp_exclude_flags | 0x904
    min_len = int(getattr(options, "cellsnp_min_length", 0))
    count_orphan = bool(getattr(options, "cellsnp_count_orphan", True))
    cell_set = set(cells)
    use_cell_tag_filter = bool(options.cell_tag and cell_set) and not bam_is_prefiltered

    with ExitStack() as stack:
        tag_file = Path(cell_file) if cell_file is not None else None
        if use_cell_tag_filter and tag_file is None:
            tmp_cells = stack.enter_context(tempfile.NamedTemporaryFile(mode="w"))
            for cell in sorted(cell_set):
                print(cell, file=tmp_cells)
            tmp_cells.flush()
            tag_file = Path(tmp_cells.name)
        task = (
            chrom,
            contig,
            positions,
            bases,
            pos_to_idx,
            str(bam),
            samtools,
            flags,
            options.cellsnp_min_mapq,
            min_len,
            count_orphan,
            options.cellsnp_include_flags,
            options.cell_tag,
            options.umi_tag,
            cell_set,
            str(tag_file) if tag_file is not None else None,
            use_cell_tag_filter,
        )
        if pool is not None:
            _, entries = pool.submit(_scan_chrom_worker, task).result()
        else:
            _, entries = _scan_chrom_worker(task)
    return entries


def write_merged_patterns(
    target,
    records,
    cells,
    chromosomes,
    options,
    chrom_entries,
):
    """Write ``same-alignment-v1`` patterns from per-chromosome local entries."""
    meta = build_pattern_meta(records, cells, chromosomes, options)
    with (
        open(target, "wb") as raw,
        gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, compresslevel=3, mtime=0
        ) as gz,
        io.TextIOWrapper(gz) as output,
    ):
        print(json.dumps(meta), file=output)
        for chrom, row_offset, entries in chrom_entries:
            for cell, umi, gx, patterns in entries:
                shifted = [
                    [[idx + row_offset, allele] for idx, allele in pattern]
                    for pattern in patterns
                ]
                print(
                    json.dumps([chrom, cell, umi, gx, shifted], separators=(",", ":")),
                    file=output,
                )


def write_patterns(
    target,
    bam,
    records,
    cells,
    chromosomes,
    options,
    samtools,
    *,
    cell_file=None,
    threads=1,
    bam_is_prefiltered=False,
):
    """Collect all unambiguous measured biallelic SNPs, before donor phasing."""
    rows, _, _ = unique_count_rows(records, set(chromosomes))
    sites = defaultdict(dict)
    for i in rows:
        chrom, pos, ref, alt = variant_key(records[i])
        sites[chrom][pos] = (i, (ref.upper(), alt.upper()))
    header = subprocess.check_output([samtools, "view", "-H", str(bam)], text=True)
    contigs = {}
    for line in header.splitlines():
        if line.startswith("@SQ\t"):
            name = next(tag[3:] for tag in line.split("\t") if tag.startswith("SN:"))
            key = chromosome(name)
            if key in sites:
                if key in contigs:
                    raise ValueError(f"ambiguous BAM contig alias for {key}")
                contigs[key] = name
    missing = set(sites) - set(contigs)
    if missing:
        raise ValueError(f"measured chromosomes missing from BAM: {sorted(missing)}")
    # Ignore supplementary alignments even when they pass cellSNP count filters.
    flags = options.cellsnp_exclude_flags | 0x904
    meta = build_pattern_meta(records, cells, chromosomes, options)
    use_cell_tag_filter = bool(options.cell_tag and cells) and not bam_is_prefiltered
    cell_set = set(cells)
    min_len = int(getattr(options, "cellsnp_min_length", 0))
    count_orphan = bool(getattr(options, "cellsnp_count_orphan", True))
    items = list(sites.items())

    with ExitStack() as stack:
        tag_file = Path(cell_file) if cell_file is not None else None
        if use_cell_tag_filter and tag_file is None:
            tmp_cells = stack.enter_context(tempfile.NamedTemporaryFile(mode="w"))
            for cell in sorted(cell_set):
                print(cell, file=tmp_cells)
            tmp_cells.flush()
            tag_file = Path(tmp_cells.name)

        tasks = []
        tag_file_str = str(tag_file) if tag_file is not None else None
        bam_str = str(bam)
        for chrom, loci in items:
            positions = sorted(loci)
            bases = {p: loci[p][1] for p in positions}
            pos_to_idx = {p: loci[p][0] for p in positions}
            tasks.append(
                (
                    chrom,
                    contigs[chrom],
                    positions,
                    bases,
                    pos_to_idx,
                    bam_str,
                    samtools,
                    flags,
                    options.cellsnp_min_mapq,
                    min_len,
                    count_orphan,
                    options.cellsnp_include_flags,
                    options.cell_tag,
                    options.umi_tag,
                    cell_set,
                    tag_file_str,
                    use_cell_tag_filter,
                )
            )

        raw = stack.enter_context(open(target, "wb"))
        gz = stack.enter_context(
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=3, mtime=0)
        )
        output = stack.enter_context(io.TextIOWrapper(gz))
        print(json.dumps(meta), file=output)
        workers = max(1, min(int(threads), len(tasks))) if tasks else 1
        if workers > 1:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
                for lines in pool.map(_scan_chrom_lines, tasks):
                    for line in lines:
                        print(line, file=output)
        else:
            for task in tasks:
                for line in _scan_chrom_lines(task):
                    print(line, file=output)


def collect_counted_patterns(
    target,
    bam,
    cell_file,
    chromosomes,
    options,
    samtools,
    *,
    threads=1,
    bam_is_prefiltered=False,
):
    records = tuple(vcf_records(target / "cellSNP.base.vcf.gz"))
    cells = set(Path(cell_file).read_text().splitlines())
    write_patterns(
        target / FILENAME,
        bam,
        records,
        cells,
        chromosomes,
        options,
        samtools,
        cell_file=cell_file,
        threads=threads,
        bam_is_prefiltered=bam_is_prefiltered,
    )


def iter_patterns(payload):
    """Yield records from the owned gzip stream, leaving the variant axis intact."""
    with gzip.open(io.BytesIO(payload), "rt") as stream:
        header = json.loads(next(stream))
        if header.get("schema") != SCHEMA:
            raise ValueError("unsupported physical read evidence")
        for line in stream:
            yield json.loads(line)


def validate_catalogue(payload, records, cells):
    with gzip.open(io.BytesIO(payload), "rt") as stream:
        header = json.loads(stream.readline())
    if (
        header.get("schema") != SCHEMA
        or header.get("catalogue_sha256") != catalogue_digest(records)
        or header.get("cells_sha256") != cell_digest(cells)
    ):
        raise ValueError("physical evidence cell set, catalogue or schema mismatch")
