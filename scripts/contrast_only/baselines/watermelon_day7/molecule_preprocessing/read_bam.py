from pathlib import Path

from barcodecnv.preprocessing_io import vcf_records
from barcodecnv.preprocessing_settings import AlleleCountingOptions
from barcodecnv.read_patterns import validate_catalogue, write_patterns

d = Path(__file__).resolve().parent
p = d.parents[2] / "trytobeateyes/watermelon-day7/preprocessing"
bam = Path(
    "/home/jdm204/proj/BarcodeCNV/results/datasets/watermelon_pc9/day7/outs/possorted_genome_bam.bam"
)
records = tuple(vcf_records(p / "cellsnp/cellSNP.base.vcf.gz"))
cells = set((p / "cellsnp/cellSNP.samples.tsv").read_text().splitlines())
assert (
    cells == set((p / "cell_barcodes.txt").read_text().splitlines())
    and len(cells) == 861
)
chroms = [f"chr{i}" for i in range(1, 23)]
target = d / "barcodecnv.read-patterns.jsonl.gz"
tmp = d / "patterns.partial.gz"
if not target.exists():
    write_patterns(
        tmp,
        bam,
        records,
        cells,
        chroms,
        AlleleCountingOptions(physical_phasing=True),
        "/usr/bin/samtools",
    )
    validate_catalogue(tmp.read_bytes(), records, cells)
    tmp.rename(target)
print(
    "validated physical catalogue",
    len(records),
    "sites,",
    len(cells),
    "cells",
    flush=True,
)
