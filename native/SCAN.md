# Parallel BAM scans on Watermelon

These historical experiments informed the current scheduling policy.
The [current benchmark](BENCHMARK.md) includes final output compression.

## Shared Rust worker pool

The [hg38 counter](README.md#direct-grch38-run) puts 41 scans on a
single queue, ordered by chromosome mapped-read count from the BAM index.
The two arms share the chromosome SNP panel. Each scan uses its own BAM
reader. The first arm to finish saves its result and releases the worker.
The last arm to finish assembles and writes the chromosome. A one-worker
run uses the same queue and never waits for an unstarted arm.

[Three rotating rounds per sample](benchmarks/pool.jsonl) with 14 slots,
including physical patterns and chromosome writes, excluding genome merge
and verification. Paired jobs reserve two slots until both arms finish.
Times are median seconds with ranges.

| Sample | Paired, busiest three | Paired, all 18 eligible | Shared pool, all 18 eligible | Median pool peak RSS |
|---|---:|---:|---:|---:|
| Day 0 | 4.78 (4.37–5.75) | 6.08 (5.03–6.68) | 4.42 (4.40–6.03) | 0.67 GiB |
| Day 3 | 11.11 (10.82–12.24) | 13.63 (13.19–14.06) | 11.90 (10.77–12.81) | 2.22 GiB |

For the same 18 splits, the shared queue reduced median elapsed time by
27% and 13%. The busiest-three and shared-pool ranges overlap. System
load varied during these trials, so compare within this table. All 18 runs
matched the six unsplit Rust files on every chromosome byte for byte.

## Does splitting chr19 help?

Yes. Splitting at the GRCh38 centromere midpoint (26,150,000) reduced
chr19 wall time by **34% on Day 0** and **29% on Day 3**. Both arms include
their share of the centromere. No alignments spanned this boundary in either
sample. These are [three-run medians](benchmarks/chr19.jsonl) in seconds,
with the counter restricted to cores 3 and 4 and using one or two scan workers.

| Sample | Read starts before midpoint | Whole | Centromere | Read median | Median start, zero-based |
|---|---:|---:|---:|---:|---:|
| Day 0 | 37.2% of 12,791,245 | 3.99 | 2.64 | 2.27 | 41,861,209 |
| Day 3 | 35.3% of 24,783,773 | 9.28 | 6.57 | 5.75 | 41,869,158 |

Read medians give a better balance for chr19 alone. Finding one exactly
requires a separate pass, excluded from the timings. The two samples are
from the same study. Other BAMs can have very different distributions.

## All 23 chromosomes on Day 3

Splitting chr19 at the centromere saved 17% of the full scan time.
Chr11 then finished last. Splitting the three busiest chromosomes at
their centromeres saved 22% against the unsplit baseline. The ranges
overlap across split strategies and all five schedules slowed down in
the third round. These [three-run comparisons](benchmarks/splits.jsonl)
support splitting the busiest chromosomes, with little evidence that
more precise boundaries justify an extra scan.

| Strategy | Median wall | Range | Median CPU | Last to finish |
|---|---:|---:|---:|---|
| Whole chromosomes | 11.33 s | 11.03–12.72 s | 98.95 s | chr19 |
| Centromere on chr19 | 9.35 s | 9.34–10.13 s | 99.37 s | chr11 |
| Read median on chr19 | 9.85 s | 9.65–10.74 s | 99.76 s | chr11 |
| Centromeres on three | 8.79 s | 8.76–10.68 s | 98.76 s | chr8 |
| Read medians on three | 9.26 s | 8.64–10.37 s | 99.82 s | chr8 |
| BAI estimates on three (follow-up) | 9.94 s | 9.11–9.96 s | 113.21 s | chr10, chr8 |

Each scan includes SNP panel loading, UMI counting, pattern extraction,
sorting and writing all six files per chromosome. The final genome merge
and verification are outside the timer. Inputs were warm, outputs were on
tmpfs, and builds used the ordinary Cargo release profile with libdeflate.
The scheduler starts chromosomes in descending mapped-read count, charging
two of the 14 slots for a split chromosome until its files are complete.
The three busiest were chr19, chr11 and chr1. Linux schedules the threads
across six performance cores and eight efficiency cores. Small differences
between schedules may reflect core placement and background load.

The centromere cuts come from BarcodeCNV's GRCh38 map. The read medians
were measured offline. A separate follow-up used the BAI linear index to
find the 16,384-base window nearest halfway through each chromosome's
compressed bytes. Computing those three estimates took about 10 ms once
the index was cached. The estimate for chr19 was 42,254,336. The index
can be coarse around highly expressed loci. Planning is outside the timer.

## How many chromosomes should we split?

For this comparison, eligible chromosomes are chr1–22 and chrX excluding
the five acrocentric autosomes (13, 14, 15, 21 and 22). Every split uses
the GRCh38 centromere midpoint. The three busiest eligible chromosomes by
mapped-read count were chr19, chr11 and chr1 in both samples.

[Three new rounds](benchmarks/arms.jsonl) per sample, with 14 worker slots
and the same scan timing and verification rules as above. The times are
medians, in seconds. Each round rotates the order of the three schedules.

| Sample | Whole chromosomes | Busiest three split | All 18 eligible split |
|---|---:|---:|---:|
| Day 0 | 4.60 | 3.50 | 4.21 |
| Day 3 | 10.96 | 8.77 | 10.83 |

Both slots stay reserved while the longer arm finishes and one worker
writes the chromosome. With many paired jobs this delays other chromosomes.
On Day 3, chr8 finished last in all six split trials. Its median start time
went from 4.42 s when splitting three chromosomes to 6.89 s when splitting
18. Median CPU time actually fell slightly, from 98.4 to 96.4 CPU seconds.

A separate Day 3 scheduling experiment used a temporary build that signalled
completion after each interval scan. The driver returned one slot to the
queue after the first signal and held the other until the process exited.
Splitting three took 9.06 s (8.59–9.61 s) and splitting 18 took 8.65 s
(8.54–9.03 s). The ranges overlap. Freeing workers promptly makes a
general arm split competitive, though these trials show no clear advantage
over splitting the busiest few. The `release3` and `release18` rows in
the log record this experiment. The paired baseline retains both slots.

## Why parallelize the scan?

[Single-core medians](benchmarks/bam-scan.jsonl) for chr19, in seconds.
Each column is the total time for a separate pass.

| Sample | Cached compressed bytes | BGZF to bytes | BAM records | Indexed records |
|---|---:|---:|---:|---:|
| Day 0 | 0.052 | 2.363 | 2.571 | 2.702 |
| Day 3 | 0.102 | 4.692 | 5.095 | 5.352 |

On Day 3 the BGZF path alone took 88% of the indexed reader's time.
Decoding records added about 0.40 s and the indexed reader added another
0.26 s. The differences include copying, call overhead and bookkeeping.
They estimate the incremental costs. Counting, sorting and writing add
further work on top of an indexed scan.

The [probe](examples/bam_scan.rs) first collects start coordinates and
warms the input. It then reverses pass order on alternating rounds. HTSlib
reads the same uncompressed span via `bgzf_read`, `bam_read1` and the indexed
Rust reader, asserting matching virtual offsets. All three omit the first
record to establish the starting offset. The raw file read approximates the
span using compressed block starts and excludes the final partial block.
The JSON `bytes` field describes the uncompressed comparison span.

## Correctness across boundaries

HTSlib retrieves overlapping reads for each half-open interval. A SNP
belongs to exactly one worker, which sees all its reads in BAM order
and preserves first-observation UMI ties. Only the worker owning the read
start keeps its physical pattern. That worker visits the entire alignment,
including exons across any number of boundaries. Workers return chromosome
site indices. Rows concatenate in genomic order, then pattern projection,
sorting and deduplication run once for the whole chromosome.

The [synthetic comparison](check_counts.py) places 4,000 overlapping
alignments around the chr1 centromere cut and checks the retained sites
and cell counts against cellSNP-lite. The [integration test](tests/arms.rs)
checks a splice crossing the chr19 cut and conflicting UMI observations.

An earlier stress test placed six cuts at the last SNP of frequent multi-SNP
patterns on Day 3 chr19. A total of 80,944 patterns crossed at least one
cut. All six chromosome files matched the unsplit result after decompression.

## Reproduce the reader measurements

Set `bam` to the indexed sample BAM. This probe is a Cargo example.

```sh
cargo build --release --locked --manifest-path native/Cargo.toml --example bam_scan
taskset -c 4 native/target/release/examples/bam_scan "$bam" chr19 26150000 3
```
