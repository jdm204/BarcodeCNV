"""Shared cellSNP invocation for labelled and unlabelled cell evidence."""

import gzip
import itertools
import re
import shutil
import struct
import subprocess
import threading
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..io.loading import chromosome
from .preprocessing_io import matrix_file, open_text, vcf_records

# Pre-filter BAMs >= 100 MB to selected cell barcodes & target chromosomes before
# cellSNP and read-pattern scanning; skips overhead on tiny synthetic/test BAMs.
PREFILTER_MIN_BAM_BYTES = 100_000_000


def _resolve_bam_contigs(
    samtools, bam_path, chromosomes
) -> list[tuple[str, str]] | None:
    """Resolve canonical chromosomes to BAM ``@SQ`` contig names in requested order."""
    if not samtools:
        return None
    try:
        header = subprocess.check_output(
            [samtools, "view", "-H", str(bam_path)], text=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    wanted = {chromosome(c) for c in chromosomes}
    contigs = {}
    for line in header.splitlines():
        if line.startswith("@SQ\t"):
            name = next(
                (tag[3:] for tag in line.split("\t") if tag.startswith("SN:")), None
            )
            if name is None:
                continue
            key = chromosome(name)
            if key in wanted:
                if key in contigs:
                    return None
                contigs[key] = name
    ordered = [
        (chromosome(c), contigs[chromosome(c)])
        for c in chromosomes
        if chromosome(c) in contigs
    ]
    return ordered or None


def _prefilter_bam_contigs(
    run,
    out_bam: Path,
    out_bai: Path,
    *,
    bam_path: Path,
    cell_file,
    contigs: list[str],
    threads: int,
    options,
) -> tuple[Path, Path]:
    args = [
        "samtools",
        "view",
        "-@",
        max(1, int(threads)),
        "-b",
        "--output-fmt-option",
        "level=1",
        "-D",
        f"{options.cell_tag}:{cell_file}",
        "-q",
        options.cellsnp_min_mapq,
        "-F",
        options.cellsnp_exclude_flags,
        "--write-index",
        "-o",
        f"{out_bam}##idx##{out_bai}",
    ]
    if options.cellsnp_include_flags:
        args.extend(["--rf", options.cellsnp_include_flags])
    args.extend([bam_path, *contigs])
    run(*args)
    return out_bam, out_bai


def _prefilter_bam(
    run,
    work,
    *,
    bam,
    cell_file,
    chromosomes,
    threads,
    options,
    min_bam_bytes=None,
):
    """Stream selected cells and chromosomes into a fast-BGZF indexed temp BAM.

    Returns ``(subset_bam, subset_bai)`` or ``(None, None)`` when pre-filtering
    is skipped (tiny BAM, missing cell tag, or unresolved contigs).
    """
    threshold = PREFILTER_MIN_BAM_BYTES if min_bam_bytes is None else min_bam_bytes
    bam_path = Path(bam)
    if (
        not bam_path.is_file()
        or bam_path.stat().st_size < threshold
        or not options.cell_tag
    ):
        return None, None
    samtools = getattr(run, "tools", {}).get("samtools")
    ordered_pairs = _resolve_bam_contigs(samtools, bam_path, chromosomes)
    if not ordered_pairs:
        return None, None

    sub_bam = Path(work) / "_prefiltered.bam"
    sub_bai = Path(work) / "_prefiltered.bam.bai"
    return _prefilter_bam_contigs(
        run,
        sub_bam,
        sub_bai,
        bam_path=bam_path,
        cell_file=cell_file,
        contigs=[contig for _, contig in ordered_pairs],
        threads=threads,
        options=options,
    )


def _run_cellsnp_command(
    run, *, counting_bam, cell_file, target, sites, threads, options
):
    run(
        "cellsnp-lite",
        "-s",
        counting_bam,
        "-b",
        cell_file,
        "-O",
        target,
        "-R",
        sites,
        "-p",
        max(1, int(threads)),
        "--minMAF",
        options.cellsnp_min_maf,
        "--minCOUNT",
        options.cellsnp_min_count,
        "--minMAPQ",
        options.cellsnp_min_mapq,
        "--minLEN",
        options.cellsnp_min_length,
        "--inclFLAG",
        options.cellsnp_include_flags,
        "--exclFLAG",
        options.cellsnp_exclude_flags,
        "--maxDEPTH",
        options.cellsnp_max_depth,
        *(["--countORPHAN"] if options.cellsnp_count_orphan else []),
        "--gzip",
        "--cellTAG",
        options.cell_tag,
        "--UMItag",
        options.umi_tag,
    )


_BGZF_MAX_BLOCK_SIZE = 65280
_BGZF_EOF_BLOCK = (
    b"\x1f\x8b\x08\x04\x00\x00\x00\x00\x00\xff\x06\x00\x42\x43\x02\x00"
    b"\x1b\x00\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00"
)


def _bgzf_block(chunk: bytes) -> bytes:
    comp = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
    cdata = comp.compress(chunk) + comp.flush()
    bsize = len(cdata) + 25
    header = struct.pack("<BBBBIBBHBBHH", 31, 139, 8, 4, 0, 0, 255, 6, 66, 67, 2, bsize)
    trailer = struct.pack(
        "<II", zlib.crc32(chunk) & 0xFFFFFFFF, len(chunk) & 0xFFFFFFFF
    )
    return header + cdata + trailer


def _write_bgzf_lines(destination: Path, lines) -> None:
    """Write lines into a valid BGZF-framed ``.gz`` file compatible with bcftools/tabix."""
    buf = bytearray()
    with open(destination, "wb") as handle:
        for line in lines:
            buf.extend(line.encode("utf-8"))
            while len(buf) >= _BGZF_MAX_BLOCK_SIZE:
                chunk = bytes(buf[:_BGZF_MAX_BLOCK_SIZE])
                del buf[:_BGZF_MAX_BLOCK_SIZE]
                handle.write(_bgzf_block(chunk))
        if buf:
            handle.write(_bgzf_block(bytes(buf)))
        handle.write(_BGZF_EOF_BLOCK)


def _merge_mtx_files(mtx_paths, row_counts, n_cells, destination, *, col_maps=None):
    """Stream-merge per-chromosome MatrixMarket coordinate files."""
    if col_maps is None:
        col_maps = [None] * len(mtx_paths)
    header_comments = None
    total_rows = sum(row_counts)
    total_cols = n_cells
    total_nnz = 0
    needs_symmetry_expand = False

    for path, expected_rows in zip(mtx_paths, row_counts, strict=True):
        with open_text(path) as handle:
            comments = []
            for line in handle:
                if line.startswith("%"):
                    comments.append(line)
                    if line.startswith("%%MatrixMarket"):
                        tokens = line.lower().split()
                        if len(tokens) >= 5 and tokens[4] != "general":
                            needs_symmetry_expand = True
                else:
                    parts = line.split()
                    if len(parts) != 3:
                        raise ValueError(f"malformed MatrixMarket header in {path}")
                    rows, cols, nnz = int(parts[0]), int(parts[1]), int(parts[2])
                    if rows != expected_rows:
                        raise ValueError(
                            f"MatrixMarket row count mismatch in {path}: expected {expected_rows}, got {rows}"
                        )
                    if cols != n_cells:
                        raise ValueError(
                            f"MatrixMarket column count mismatch in {path}: expected {n_cells}, got {cols}"
                        )
                    total_nnz += nnz
                    if header_comments is None:
                        header_comments = comments
                    break

    if needs_symmetry_expand and mtx_paths:
        from scipy.io import mmread, mmwrite
        from scipy.sparse import csr_matrix, vstack

        blocks = []
        for path, col_map in zip(mtx_paths, col_maps, strict=True):
            block = csr_matrix(mmread(path, spmatrix=False))
            if col_map is not None:
                inv_perm = [0] * n_cells
                for old_1, new_1 in enumerate(col_map[1:], start=1):
                    inv_perm[new_1 - 1] = old_1 - 1
                block = block[:, inv_perm]
            blocks.append(block)
        merged = vstack(blocks, format="coo")
        with gzip.open(destination, "wb") as dst:
            mmwrite(dst, merged, symmetry="general")
        return

    if header_comments is None:
        header_comments = [
            "%%MatrixMarket matrix coordinate integer general\n",
            "%\n",
        ]

    with gzip.open(destination, "wt") as out:
        for line in header_comments:
            out.write(line)
        out.write(f"{total_rows} {total_cols} {total_nnz}\n")
        row_offset = 0
        for path, n_rows, col_map in zip(mtx_paths, row_counts, col_maps, strict=True):
            with open_text(path) as handle:
                for line in handle:
                    if not line.startswith("%"):
                        break
                if row_offset == 0 and col_map is None:
                    shutil.copyfileobj(handle, out)
                else:
                    for line in handle:
                        stripped = line.strip()
                        if not stripped:
                            continue
                        r_str, c_str, val_str = stripped.split(None, 2)
                        c_idx = int(c_str)
                        if col_map is not None:
                            c_idx = col_map[c_idx]
                        out.write(f"{int(r_str) + row_offset} {c_idx} {val_str}\n")
            row_offset += n_rows


def _merge_cellsnp_outputs(
    chrom_results, target, cell_file, chromosomes, options, *, fallback_vcf
):
    from .read_patterns import FILENAME as PATTERN_FILENAME
    from .read_patterns import write_merged_patterns

    requested_cells = Path(cell_file).read_text().splitlines()
    requested_set = set(requested_cells)
    if len(requested_set) != len(requested_cells):
        raise ValueError("cellSNP cell_file contains duplicate cell barcodes")

    shard_samples_list = []
    for _chrom, chr_dir, _ in chrom_results:
        samples = (chr_dir / "cellSNP.samples.tsv").read_text().splitlines()
        if len(set(samples)) != len(samples) or set(samples) != requested_set:
            raise ValueError(
                f"cellSNP shard sample IDs in {chr_dir} do not match requested cell barcodes"
            )
        shard_samples_list.append(samples)

    output_samples = shard_samples_list[0] if shard_samples_list else requested_cells
    out_idx = {cell: idx + 1 for idx, cell in enumerate(output_samples)}
    col_maps = [
        None if samples == output_samples else [0, *(out_idx[cell] for cell in samples)]
        for samples in shard_samples_list
    ]
    (target / "cellSNP.samples.tsv").write_text(
        ("\n".join(output_samples) + "\n") if output_samples else ""
    )

    header_lines = []
    merged_records = []
    row_offsets = []
    row_counts = []
    offset = 0
    for _chrom, chr_dir, _ in chrom_results:
        vcf_path = chr_dir / "cellSNP.base.vcf.gz"
        local_count = 0
        take_headers = not header_lines
        with open_text(vcf_path) as handle:
            for line in handle:
                if line.startswith("#"):
                    if take_headers:
                        header_lines.append(line)
                else:
                    merged_records.append(tuple(line.rstrip("\r\n").split("\t")))
                    local_count += 1
        row_offsets.append(offset)
        row_counts.append(local_count)
        offset += local_count

    if not header_lines:
        with open_text(fallback_vcf) as handle:
            for line in handle:
                if line.startswith("#CHROM"):
                    header_lines.append(
                        "\t".join(line.rstrip("\r\n").split("\t")[:8]) + "\n"
                    )
                    break
                if line.startswith("##"):
                    header_lines.append(line)
        if not header_lines:
            header_lines = [
                "##fileformat=VCFv4.2\n",
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n",
            ]

    _write_bgzf_lines(
        target / "cellSNP.base.vcf.gz",
        itertools.chain(
            header_lines, ("\t".join(rec) + "\n" for rec in merged_records)
        ),
    )

    n_cells = len(output_samples)
    for tag in ("AD", "DP"):
        paths = [
            matrix_file(chr_dir, f"cellSNP.tag.{tag}")
            for _, chr_dir, _ in chrom_results
        ]
        _merge_mtx_files(
            paths,
            row_counts,
            n_cells,
            target / f"cellSNP.tag.{tag}.mtx.gz",
            col_maps=col_maps,
        )

    oth_paths = []
    for _, chr_dir, _ in chrom_results:
        try:
            oth_paths.append(matrix_file(chr_dir, "cellSNP.tag.OTH"))
        except FileNotFoundError:
            oth_paths = []
            break
    if len(oth_paths) == len(chrom_results) and chrom_results:
        _merge_mtx_files(
            oth_paths,
            row_counts,
            n_cells,
            target / "cellSNP.tag.OTH.mtx.gz",
            col_maps=col_maps,
        )

    chrom_shards = [
        (chrom, row_offset, shard_path)
        for (chrom, _, shard_path), row_offset in zip(chrom_results, row_offsets)
    ]
    write_merged_patterns(
        target / PATTERN_FILENAME,
        tuple(merged_records),
        requested_set,
        chromosomes,
        options,
        chrom_shards,
    )


def _sites_contigs_by_chrom(bcftools, sites) -> dict[str, list[str]]:
    output = subprocess.check_output([bcftools, "index", "-s", str(sites)], text=True)
    by_chrom: dict[str, list[str]] = defaultdict(list)
    for line in output.splitlines():
        if not line.strip():
            continue
        fields = line.split("\t")
        contig = fields[0]
        count = int(fields[2])
        if count > 0:
            by_chrom[chromosome(contig)].append(contig)
    return dict(by_chrom)


def _ensure_contig_headers(
    run, work: Path, sites: Path, chromosomes
) -> tuple[Path, Path | None]:
    """Ensure every contig in ``sites`` has a ``##contig`` header so ``bcftools sort`` succeeds."""
    header_lines: list[str] = []
    declared: set[str] = set()
    with open_text(sites) as handle:
        for line in handle:
            if not line.startswith("#"):
                break
            header_lines.append(line)
            if line.startswith("##contig=<"):
                m = re.search(r"ID=([^,>]+)", line)
                if m:
                    declared.add(m.group(1))
            if line.startswith("#CHROM"):
                break

    wanted = {c.removeprefix("chr") for c in chromosomes}
    declared_canon = {c.removeprefix("chr") for c in declared}
    if wanted <= declared_canon:
        return sites, None

    extra_contigs: list[str] = []
    seen_extra: set[str] = set()
    with open_text(sites) as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            contig = line.split("\t", 1)[0]
            if contig and contig not in declared and contig not in seen_extra:
                seen_extra.add(contig)
                extra_contigs.append(contig)
    if not extra_contigs:
        return sites, None

    hdr_path = work / "_sites_header.vcf"
    reheaded = work / "_sites_reheaded.vcf.gz"
    out_header: list[str] = []
    inserted = False
    contig_lines = [f"##contig=<ID={c}>\n" for c in extra_contigs]
    for line in header_lines:
        if line.startswith("#CHROM") and not inserted:
            out_header.extend(contig_lines)
            inserted = True
        out_header.append(line)
    if not inserted:
        out_header.extend(contig_lines)
    hdr_path.write_text("".join(out_header))
    try:
        run("bcftools", "reheader", "-h", hdr_path, "-o", reheaded, sites)
    finally:
        hdr_path.unlink(missing_ok=True)
    return reheaded, reheaded


def _sort_and_index_sites(
    run, work: Path, sites: Path, chromosomes, threads: int
) -> None:
    """Coordinate-sort filtered SNP sites before tabix indexing."""
    sort_dir = work / "_bcftools_sort"
    sort_dir.mkdir(exist_ok=True)
    sorted_sites = work / "_sites.sorted.vcf.gz"
    reheaded: Path | None = None
    try:
        sort_input, reheaded = _ensure_contig_headers(run, work, sites, chromosomes)
        run(
            "bcftools",
            "sort",
            "-T",
            sort_dir / "chunk",
            "-Oz",
            "-o",
            sorted_sites,
            sort_input,
        )
        sorted_sites.replace(sites)
    finally:
        if reheaded is not None:
            reheaded.unlink(missing_ok=True)
        sorted_sites.unlink(missing_ok=True)
        shutil.rmtree(sort_dir, ignore_errors=True)
    run("bcftools", "index", "-t", "--threads", max(1, int(threads)), sites)


def _count_alleles_pipelined(
    run,
    work,
    target,
    sites,
    *,
    bam_path: Path,
    cell_file,
    chromosomes,
    ordered_pairs: list[tuple[str, str]],
    threads: int,
    options,
):
    from .read_patterns import scan_chromosome_patterns

    _sort_and_index_sites(run, Path(work), Path(sites), chromosomes, threads)
    sites_by_chrom = _sites_contigs_by_chrom(run.tools["bcftools"], sites)
    contig_by_chrom = dict(ordered_pairs)
    active_items = [
        (chrom, contig_by_chrom[chrom], vcf_contigs)
        for chrom, vcf_contigs in sites_by_chrom.items()
        if chrom in contig_by_chrom
    ]
    if not active_items:
        _merge_cellsnp_outputs(
            [], target, cell_file, chromosomes, options, fallback_vcf=sites
        )
        return

    cells = set(Path(cell_file).read_text().splitlines())
    samtools = run.tools["samtools"]
    n_threads = max(1, int(threads))
    samtools_threads = min(2, n_threads)
    consumer_workers = min(2, max(1, n_threads // 4), len(active_items))
    cellsnp_threads = max(1, n_threads // consumer_workers)
    sem = threading.BoundedSemaphore(consumer_workers + 1)

    chrom_root = Path(work) / "_chrom_counting"
    chrom_root.mkdir()
    use_subprocess = consumer_workers > 1
    try:
        with ThreadPoolExecutor(max_workers=consumer_workers) as c_pool:
            futures = []

            def _consume_chrom(
                chrom, bam_contig, vcf_contigs, chr_work, chr_bam, chr_bai
            ):
                try:
                    chr_sites = chr_work / "sites.vcf.gz"
                    run(
                        "bcftools",
                        "view",
                        "-r",
                        ",".join(vcf_contigs),
                        "-Oz",
                        "-o",
                        chr_sites,
                        sites,
                    )
                    chr_target = chr_work / "cellsnp"
                    chr_target.mkdir()
                    _run_cellsnp_command(
                        run,
                        counting_bam=chr_bam,
                        cell_file=cell_file,
                        target=chr_target,
                        sites=chr_sites,
                        threads=cellsnp_threads,
                        options=options,
                    )
                    chrom_records = tuple(
                        vcf_records(chr_target / "cellSNP.base.vcf.gz")
                    )
                    shard_path = scan_chromosome_patterns(
                        chrom,
                        bam_contig,
                        chrom_records,
                        chr_bam,
                        cells,
                        options,
                        samtools,
                        cell_file=cell_file,
                        bam_is_prefiltered=True,
                        shard_path=chr_work / "patterns.jsonl.gz",
                        use_subprocess=use_subprocess,
                    )
                    return chrom, chr_target, shard_path
                finally:
                    chr_bam.unlink(missing_ok=True)
                    chr_bai.unlink(missing_ok=True)
                    sem.release()

            for chrom, bam_contig, vcf_contigs in active_items:
                for fut in futures:
                    if fut.done():
                        fut.result()
                chr_work = chrom_root / chrom
                chr_work.mkdir()
                chr_bam = chr_work / "_prefiltered.bam"
                chr_bai = chr_work / "_prefiltered.bam.bai"
                sem.acquire()
                released = False
                try:
                    _prefilter_bam_contigs(
                        run,
                        chr_bam,
                        chr_bai,
                        bam_path=bam_path,
                        cell_file=cell_file,
                        contigs=[bam_contig],
                        threads=samtools_threads,
                        options=options,
                    )
                    futures.append(
                        c_pool.submit(
                            _consume_chrom,
                            chrom,
                            bam_contig,
                            vcf_contigs,
                            chr_work,
                            chr_bam,
                            chr_bai,
                        )
                    )
                    released = True
                finally:
                    if not released:
                        chr_bam.unlink(missing_ok=True)
                        chr_bai.unlink(missing_ok=True)
                        sem.release()

            results = [fut.result() for fut in futures]
            _merge_cellsnp_outputs(
                results, target, cell_file, chromosomes, options, fallback_vcf=sites
            )
    finally:
        shutil.rmtree(chrom_root, ignore_errors=True)


def count_alleles(run, work, *, bam, cell_file, snp_vcf, chromosomes, threads, options):
    sites = work / "sites.vcf.gz"
    targets = ",".join([*chromosomes, *(c.removeprefix("chr") for c in chromosomes)])
    run(
        "bcftools",
        "view",
        "--threads",
        max(1, int(threads)),
        "-t",
        targets,
        "-m2",
        "-M2",
        "-v",
        "snps",
        "-Oz",
        "-o",
        sites,
        snp_vcf,
    )
    target = work / "cellsnp"
    target.mkdir()
    bam_path = Path(bam)
    tools = getattr(run, "tools", {})
    ordered_pairs = (
        _resolve_bam_contigs(tools.get("samtools"), bam_path, chromosomes)
        if (
            bam_path.is_file()
            and bam_path.stat().st_size >= PREFILTER_MIN_BAM_BYTES
            and bool(options.cell_tag)
            and "samtools" in tools
            and "bcftools" in tools
        )
        else None
    )
    if ordered_pairs is not None and len(ordered_pairs) >= 2:
        _count_alleles_pipelined(
            run,
            work,
            target,
            sites,
            bam_path=bam_path,
            cell_file=cell_file,
            chromosomes=chromosomes,
            ordered_pairs=ordered_pairs,
            threads=threads,
            options=options,
        )
        return

    sub_bam, sub_bai = _prefilter_bam(
        run,
        work,
        bam=bam,
        cell_file=cell_file,
        chromosomes=chromosomes,
        threads=threads,
        options=options,
    )
    counting_bam = sub_bam if sub_bam is not None else bam
    try:
        _run_cellsnp_command(
            run,
            counting_bam=counting_bam,
            cell_file=cell_file,
            target=target,
            sites=sites,
            threads=threads,
            options=options,
        )
        from .read_patterns import collect_counted_patterns

        collect_counted_patterns(
            target,
            counting_bam,
            cell_file,
            chromosomes,
            options,
            run.tools["samtools"],
            threads=threads,
            bam_is_prefiltered=(sub_bam is not None),
        )
    finally:
        if sub_bam is not None:
            sub_bam.unlink(missing_ok=True)
        if sub_bai is not None:
            sub_bai.unlink(missing_ok=True)
