# How chromosome results become one dataset

The last worker for each chromosome joins its arms in genomic order, projects
read patterns to retained sites, sorts them and removes duplicates. All
results stay in memory until the writer has the row offsets.

The writer visits chromosomes in canonical order, writes the BGZF
`sites.vcf.gz`, updates the catalogue digest and records each chromosome's
starting row. The worker pool then encodes each chromosome into two gzip
members in parallel. The writer appends the members in order to their
respective files and publishes the directory with one rename.

## Private checkpoint layout

Both binary streams start with a gzip member containing one JSON line.
Each following member holds one chromosome, including empty chromosomes.
Block headers are tab-separated ASCII lines. All array indices are zero-based.
Integers in the binary arrays are little-endian unsigned 32-bit values
except for the single-byte boundary markers.

- `counts.bin.gz` uses `sparse-counts-v1`. The header lists sorted cell IDs
  and the total row count. Each block starts with the number of rows and
  occupied site-cell pairs. An array of row lengths follows, then four
  arrays with one entry per pair for the cell index, REF, ALT and other
  counts. The three layers share their row and cell indices.
- `patterns.bin.gz` uses `same-alignment-v2`. The header records the cell
  and catalogue digests, chromosomes and read filters. Each block starts
  with the chromosome, observation count and tag byte count. Three arrays
  follow with one value per observation. They hold a boundary marker, a
  cell index and twice the global site index plus the allele (REF 0, ALT 1).
  A marker of 3 begins a new cell-UMI group, 2 a new gene within a group,
  1 another alignment and 0 another base on the current alignment. Each
  marker of 3 or 2 has one corresponding tab-separated UMI and GX line
  in the trailing tag data.

Python can use the site indices and group boundaries to skip entire groups
without eligible sites before creating Python objects. It keeps all genes
and alignments of every contributing group so that UMI reuse and conflicts
are resolved using the same evidence as before.

## Watermelon Day 0 example

Chromosome 1 retained 12,510 SNPs. The first SNP on chromosome 2 is at
position 38,938, with reference A and alternate C. Its local row 0 becomes
global row 12,510. In the count stream this follows from concatenating
the rows. In the pattern stream the writer adds 12,510 before packing the
allele, giving 25,020 for REF and 25,021 for ALT. The genomic coordinate,
cell and counts stay unchanged.
