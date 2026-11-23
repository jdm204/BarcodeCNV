# ruff: noqa: E402 -- configure the isolated worker imports before loading the model.
import json
import sys
from pathlib import Path

import h5py
import pandas as pd

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parents[2] / "scripts/contrast_only"))
from check_dual_baseline import score_candidates
from dual_omissions import main

d = out / (sys.argv[1] if len(sys.argv) > 1 else "dual")
ref = pd.read_csv(
    out.parent
    / "watermelon-genome-unified-dual-20261117/event_filters-genomic_profile/groups-labelled.tsv",
    sep="\t",
)
with h5py.File(d / "result/prepared.h5") as h:
    barcodes = sorted(set(h["cells/barcode"].asstr()[:]))
labels = (
    ref.set_index("barcode")
    .loc[barcodes, ["barcode_alias"]]
    .rename(columns={"barcode_alias": "alias"})
)
labels.to_csv(d / "membership-comparison.tsv", sep="\t")
labels[[]].to_csv(d / "groups.tsv", sep="\t")
annotation = out.parents[2] / ".preprocessing/resources/genes"
if not (d / "omission-checks.json").exists():
    checks = main(d, d, annotation, False)
    (d / "omission-checks.json").write_text(json.dumps(checks))
aliases, table, tests = score_candidates(d, d, annotation)
table.to_csv(d / "contrasts.tsv", sep="\t", index=False)
tests.to_csv(d / "flanks.tsv", sep="\t", index=False)
print(table.groupby(["route", "accepted"]).size(), flush=True)
