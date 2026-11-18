# Load the archived inference package after selecting its source directory.
# ruff: noqa: E402
"""Check the same label-free grouping objective from an all-barcodes-together start."""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here / "code/src"), str(here / "code/benchmarks")]
from validate_joint_grouping import restore_domain

from barcodecnv import api
from barcodecnv.cohort_partition import fit_joint_clones
from barcodecnv.segment_frequencies import _relax_frequencies

previous = json.loads((here / "grouping/summary.json").read_text())
assert previous["converged"]
inputs = [Path(f) for f in previous["domains"]]
meta = json.loads((inputs[0] / "summary.json").read_text())
prepared = api.load_prepared(
    next(k for k in meta["input_sha256"] if k.endswith("/discovery/prepared.h5"))
)
data = prepared.bundle.prepared()
with (Path(meta["input_run"]) / "worker-meta.pkl").open("rb") as f:
    model = pickle.load(f)["model"]
fits, annotations = [], {}
for d in inputs:
    m = json.loads((d / "summary.json").read_text())
    w, p, r = restore_domain(d, m, prepared, model, annotations, data=data)
    common = w.with_partition(np.ones(len(data.group_ids), int))._restore(p)
    q, profile, _, ok = _relax_frequencies(
        common,
        p.phase_chains,
        p.cuts,
        p.profiled_frequencies,
        r,
        p.redraw_strength,
        p.reset_prior,
        200,
        1e-7,
    )
    if not ok:
        raise RuntimeError(f"common initialization failed at {d.name}")
    fits.append((w, q, profile.resets))
result = fit_joint_clones(fits, api.CloneProfileOptions(**previous["options"]))
assigned = pd.DataFrame(dict(barcode=data.group_ids, group=result["groups"]))
assigned.to_csv(here / "common-start-groups.tsv", sep="\t", index=False)
summary = dict(
    score=result["score"],
    barcode_start=previous["score"],
    converged=result["converged"],
    history=result["history"],
)
(here / "common-start.json").write_text(
    json.dumps(summary, indent=2, default=lambda x: x.item()) + "\n"
)
ref = pd.read_csv(
    here.parents[1]
    / "rbl1-preferred-region-union-20261116/preferred_barcode_partition.tsv",
    sep="\t",
)
print(
    pd.crosstab(
        assigned.group,
        ref.set_index("lineage_barcode").loc[assigned.barcode, "clone"].to_numpy(),
    )
)
print(summary["score"], summary["barcode_start"], result["converged"], flush=True)
