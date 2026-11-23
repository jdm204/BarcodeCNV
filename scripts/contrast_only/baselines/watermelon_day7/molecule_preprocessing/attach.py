# ruff: noqa: E402 -- configure the isolated worker imports before loading the model.
import sys
from dataclasses import replace
from pathlib import Path

d = Path(__file__).resolve().parent
sys.path.insert(0, str(d / "source"))
import numpy as np

from barcodecnv import api
from barcodecnv.measured_alleles import MeasuredAlleles
from barcodecnv.preprocessing_io import variant_key

p = d.parents[2] / "trytobeateyes/watermelon-day7/preprocessing"
prep = api.load_prepared(
    d.parent / "watermelon-genome-unified-dual-20261117/result/prepared.h5"
)
m = MeasuredAlleles.from_cellsnp(p / "cellsnp", cell_ids=prep.bundle.cell_ids)
der = m.derive(p / "phased.vcf.gz")
# Subset the derived catalogue to precisely the sites used in historical Watermelon.
keys = [variant_key(m.records[i]) for i in der.source_rows]
index = {(chrom, pos): i for i, (chrom, pos, ref, alt) in enumerate(keys)}
a = prep.alleles
take = np.array([index[key] for key in zip(a.chromosomes, a.positions)])
der = replace(
    der,
    source_rows=der.source_rows[take],
    h1_is_alt=der.h1_is_alt[take],
    het=der.het[take],
    het_source=tuple(der.het_source[i] for i in take),
)
print(
    "catalogue length", len(der.source_rows), "watermelon SNPs", len(take), flush=True
)
# PreparedDualEvidence validates alleles, coordinates, orientation, counts and cell order.
target = d / "barcodecnv.read-patterns.jsonl.gz"
from time import sleep

while not target.exists():
    sleep(5)
m = replace(m, read_patterns=target.read_bytes())
full = replace(prep, measured_alleles=m, allele_derivation=der)
full.write(d / "matched-sites.h5")
print(
    "Validated historical site-level matrix, phased calls, and physical catalogue",
    flush=True,
)
