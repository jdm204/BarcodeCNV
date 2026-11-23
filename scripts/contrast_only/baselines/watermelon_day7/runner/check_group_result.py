# ruff: noqa: E402 -- configure the isolated worker imports before loading the model.
"""Verify the saved partition against the unaccelerated log-space genomic objective."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

d = Path(__file__).resolve().parent
mode = sys.argv[1]
a = (
    d.parent
    / {
        "counts": "watermelon-genome-counts-20261122",
        "dual": "watermelon-genome-unified-dual-20261117",
        "molecule": "watermelon-molecule-dual-20261122",
    }[mode]
)
sys.path.insert(0, str(a))
import group
from barcodecnv.grouping_genomic import genomic_inputs

from barcodecnv import api

if mode == "molecule":
    import apply_physical

    apply_physical.install()
r = api.load_result(a / "result")
view = group.BoundaryGroupingView(r, group.build_evidence(r))
o = d / mode / "genomic"
fit = json.loads((o / "raw-fit.json").read_text())
options = api.GenomicProfileOptions(**fit["options"])
scorer, _ = genomic_inputs(view, view.region_mask("all"), options)
z = np.asarray(fit["groups"])
assert list(r.barcodes) == list(pd.read_csv(o / "groups.tsv", sep="\t").barcode)
value = sum(
    scorer.score_members(np.flatnonzero(z == j))
    + options.size_prior_weight * gammaln((z == j).sum())
    + np.log(options.alpha)
    for j in np.unique(z)
)
err = float(value - fit["metadata"]["objective"])
assert abs(err) < 1e-6 and all(
    z[i] != z[j] for i, j in fit["metadata"]["incompatible_pairs"]
)
(o / "verification.json").write_text(
    json.dumps(
        dict(
            reference_log_space_objective=value,
            score_difference=err,
            incompatibilities_verified=len(fit["metadata"]["incompatible_pairs"]),
        ),
        indent=2,
    )
)
print("Verified", mode, err, flush=True)
