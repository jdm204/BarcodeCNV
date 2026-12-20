# Watermelon counting benchmark

## Native binary checkpoint versus cellSNP-compatible output

Both runs used the same Rust BAM counter, release settings, 12 workers,
warm local inputs, an indexed panel and local temporary storage. The old
writer produced Matrix Market counts and JSON Lines patterns. The new
[writer](MERGE.md) shares sparse indices across count layers and stores
alignment boundaries alongside the observations.

| Sample | Checkpoint | Count + load | Molecule collapse | Size |
|---|---|---:|---:|---:|
| Day 0 | Old | 4.00 s | 4.32 s | 31.7 MiB |
| Day 0 | Native | 3.90 s | 0.70 s | 24.2 MiB |
| Day 3 | Old | 9.38 s | 19.66 s | 144.7 MiB |
| Day 3 | Native | 8.76 s | 3.35 s | 109.8 MiB |

Count plus load is the median of [three trials](benchmarks/layout.jsonl)
including Python loading in the requested cell order. Molecule collapse
was timed once per format and sample using the same archived phase calls.
It excludes phase inference and derivation. Both haplotype matrices,
physical links and audit statistics matched exactly. These are stage
timings on one machine. Small differences in count time may reflect load.

Run the current writer from the repository root with the local Watermelon
inputs, archived checkpoints and [release build](README.md#build-and-run).
The driver verifies the decoded records outside the timer and compares
a digest of both molecule matrices, physical links and audit statistics with
the release01 reference on every round.

```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python native/bench_counts.py --jobs 12 --rounds 3
```

The remaining experiments predate the binary checkpoint and refer to
the old six-file output.

## Direct output versus chromosome files

Two [alternating rounds](benchmarks/direct.jsonl) per sample with 14 workers.
`direct` calls `bcnv-allele-counter run`. The `pool` baseline uses the same
counter and worker pool to write chromosome files, followed by the file-based
`merge`. Wall times include final compression and publication. Both paths
matched all six archived checkpoint files after decompression on every run.

| Sample | Path | Round 1 | Round 2 | Peak counter RSS |
|---|---|---:|---:|---:|
| Day 0 | Direct | 6.77 s | 4.80 s | 0.61–0.63 GiB |
| Day 0 | File-based | 6.81 s | 6.74 s | 0.45–0.47 GiB |
| Day 3 | Direct | 13.10 s | 11.83 s | 1.96–1.98 GiB |
| Day 3 | File-based | 14.60 s | 12.61 s | 1.27–1.30 GiB |

Inputs were warmed and output was on local tmpfs. Background load varied.
The timing sample is small and does not measure a cluster filesystem.
A separate Day 0 trace of file opens and renames confirmed that the direct
path created only six final files, then renamed their directory into place.
The direct writer holds all chromosomes' sparse results until row offsets
are known. Its memory use grows with the input.

The [BAM scan experiments](SCAN.md) measure parallel intervals within a
chromosome, including centromere splits, and profile BGZF decompression.
Those trials exclude the final merge.

## Shared worker pool with the Rust merge

The `pool` workload ran one counting process with seven
workers, then the Rust merge with seven workers. A [validation run](benchmarks/pool-merge.jsonl)
on each sample checked all 115 chromosome count files and all six final
files against the saved references after decompression. Both passed.

## Parallel Rust merge

The native count and [merge](MERGE.md) pipeline finished faster in each
of three rounds on each sample. Ratios of median full wall times against
the C++ and cellSNP-lite runs in the same experiment were **1.41× on Day 0**
and **2.50× on Day 3**. Both paths produced all six files.

| Sample | Pipeline | Median total | Range | Median CPU time |
|---|---|---:|---:|---:|
| Day 0 | Rust | 10.47 s | 10.08–10.77 s | 52.76 s |
| Day 0 | C++ and cellSNP-lite | 14.76 s | 12.30–17.26 s | 74.16 s |
| Day 3 | Rust | 25.45 s | 24.24–27.78 s | 133.02 s |
| Day 3 | C++ and cellSNP-lite | 63.70 s | 63.66–64.18 s | 321.59 s |

| Sample | Rust scan with patterns | Rust merge | Merge share of total | Merge peak RSS |
|---|---:|---:|---:|---:|
| Day 0 | 9.85 s | 0.655 s | 6.3% | 9.72 MiB |
| Day 3 | 22.89 s | 2.556 s | 10.0% | 9.79 MiB |

The merge rewrites and compresses chromosome data in parallel. Median
merge times in the earlier Python
experiment were 17.14 s and 80.72 s. Those timings came from a different
run with different machine load. For a direct comparison of full pipelines,
use the rerun C++ figures above. Input pages were warmed, outputs went to
tmpfs, and load was high during the follow-up. Performance on other machines
or disk-backed work directories can differ.

All 12 [follow-up trials](benchmarks/native-merge.jsonl) passed 1,380
chromosome file checks and 72 final file checks after decompression. The
synthetic differential test also compared the two merges and loaded the
Rust result through BarcodeCNV's MeasuredAlleles API. Tabix indexed the
merged VCFs for both samples and retrieved the example SNP in the guide.

## Earlier runs with the Python merge

Rust produced the per-chromosome count files faster in every round. The
C++ and cellSNP-lite prototype finished the full job sooner in every round.
The Python merge used 72% of Rust's median Day 0 wall time and 80% on Day 3.

All 18 trials passed verification. The 2,070 chromosome file comparisons and
72 merged file comparisons matched the saved references byte for byte after
decompression. The [individual trials](benchmarks/watermelon.jsonl) include
CPU time, memory and system load.

### Wall time

Medians and full observed ranges in seconds, three runs per row. System load
increased across rounds. Treat the ratios as estimates for these workloads.

| Sample | Workload | First stage | Final stage | Total | Total range | CPU seconds |
|---|---|---:|---:|---:|---:|---:|
| Day 0 | Rust counts | 5.68 | — | 5.68 | 5.13–10.18 | 37.88 |
| Day 0 | Rust with patterns | 6.65 | 17.14 | 23.79 | 21.44–30.15 | 60.76 |
| Day 0 | C++ and cellSNP-lite | 11.60 | 1.27 | 12.87 | 8.58–15.52 | 73.26 |
| Day 3 | Rust counts | 16.19 | — | 16.19 | 10.35–17.36 | 94.69 |
| Day 3 | Rust with patterns | 20.64 | 80.72 | 101.36 | 82.30–105.12 | 201.09 |
| Day 3 | C++ and cellSNP-lite | 44.22 | 7.83 | 52.74 | 34.91–65.95 | 303.20 |

Each column is a separate median. For example, the median C++ final stage
and median C++ total on Day 3 occurred in different trials.

### Cost of the Python merge

For equivalent per-chromosome counts, the ratios of median C++ to Rust
wall time were 2.04× and 2.73×. For the complete outputs, Rust with the Python
merge took 1.85× and 1.92× as long as the C++ prototype despite using 17%
and 34% less CPU time respectively.

| Python merge component | Day 0 | Day 3 |
|---|---:|---:|
| Matrix Market files | 8.59 s | 36.96 s |
| Physical pattern JSON | 8.28 s | 43.02 s |
| Total including VCF and bookkeeping | 17.14 s | 80.72 s |
| Time available to tie the C++ median at the current Rust scan time | 6.22 s | 32.10 s |

Both matrix and pattern assembly need work. On each sample, either component
alone took longer than the entire merge could take to tie the C++ median.
This motivated the [parallel Rust merge](MERGE.md) measured separately above.

### Rust memory

Medians of the maximum peak resident set size per trial, in MiB.

| Sample | Largest worker, counts | Largest worker, with patterns | Python coordinator, with merge |
|---|---:|---:|---:|
| Day 0 | 30.9 | 84.2 | 296.9 |
| Day 3 | 67.8 | 308.3 | 387.9 |

## Method

The benchmark covers the counting stage from indexed inputs to allele counts
and physical read patterns. It excludes Python startup, resource preparation,
checkpoint hashing, verification, and downstream inference.

Each trial uses the original Watermelon BAM, the release01 cells and the
13,058,978-site GRCh38 panel. Seven workers take chromosomes 1–22 and X in
descending order of mapped reads. The merge follows canonical chromosome order.

| Workload | First stage | Final stage |
|---|---|---|
| Rust counts | Native UMI counting, VCF, samples and three sparse matrices per chromosome | None |
| Rust with patterns | Same scan plus physical pattern extraction and compressed chromosome shards | Existing BarcodeCNV Python merge |
| C++ and cellSNP-lite | C++ sparse filter, intermediate BAM and index, cellSNP-lite 1.2.3 | C++ pattern extraction and row offsets, Python assembly |

For the earlier benchmark, compare the first and third workloads at the end of the first stage to isolate
the cost of producing the same chromosome count files. Compare the second and
third workloads through the final stage to assess what a user would wait for.
Only the Rust workload with patterns pays for the current Python merge.

In the follow-up trials, the `native` workload uses the same Rust scan with
patterns and called the standalone merger with seven threads. The `cpp` workload
reruns the C++ and cellSNP-lite prototype. Both produce the same six final
files. The timer includes the standalone merge process and its temporary
files. Validation and removal of the full trial directory come afterwards.

The machine has an Intel Core Ultra 5 235 with 14 cores. Rust uses the locked
release build with HTSlib 1.19.1. The C++ tools and cellSNP-lite use HTSlib
1.24. The benchmark reads the inputs once before timing, uses temporary
directories on tmpfs and runs one workload at a time. It rotates the order
across three rounds. CPU affinity and filesystem cache residency are
uncontrolled. Every trial runs in a fresh Python process.
