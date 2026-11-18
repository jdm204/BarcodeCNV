"""Replay regional group discovery from the archived calibration and raw input."""

import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from barcodecnv import DepthOptions, api
from barcodecnv.model import Parameters
from barcodecnv.software_identity import software_identity
from barcodecnv.workspaces import DepthParameters

root = Path(__file__).resolve().parent
archive = root.parent / sys.argv[1]
grouping = json.loads((archive / "summary.json").read_text())
assert grouping["converged"] and len(grouping["domains"]) == 1
domain = Path(grouping["domains"][0])
meta = json.loads((domain / "summary.json").read_text())
for name, expected in meta["input_sha256"].items():
    with Path(name).open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == expected
prepared = next(p for p in meta["input_sha256"] if p.endswith("prepared.h5"))
with (Path(meta["input_run"]) / "worker-meta.pkl").open("rb") as f:
    model = pickle.load(f)["model"]
args = meta["arguments"]
_, chrom, left, right = args[:4]
pars = Parameters if model.evidence_kind == "dual" else DepthParameters
start, cpu = time.monotonic(), time.process_time()
result = api.infer_cohort(
    prepared,
    parameters=pars(**meta["calibration"]),
    model=model,
    regions=[(chrom, int(left), int(right))],
    options=api.SharedBoundaryOptions(search_threads=1, focal_candidates=12),
    depth_options=DepthOptions(**meta["depth_options"]),
    redraw_strength=meta["redraw_strength"],
    ase_probability=meta.get("ase_probability", 0),
    ase_annotation=args[args.index("--ase-annotation") + 1]
    if "--ase-annotation" in args
    else None,
    grouping_options=api.CloneProfileOptions(**grouping["options"]),
)
[(work, post, resets)] = result.domains
expected = pd.read_csv(archive / "groups.tsv", sep="\t").set_index("barcode").group
observed = result.memberships.set_index("barcode").group.loc[expected.index]


def pairs(groups):
    z = groups.to_numpy()
    return (z[:, None] == z) & (z > 0)


assert result.converged
np.testing.assert_array_equal(observed == 0, expected == 0)
np.testing.assert_array_equal(pairs(observed), pairs(expected))
with np.load(domain / "posterior.npz") as old:
    np.testing.assert_array_equal(work.marker_indices, old["marker_indices"])
    np.testing.assert_array_equal(post.cuts, old["cuts"])
with np.load(archive / "domain-1.npz") as old:
    delta = {
        k: float(np.max(np.abs(v - old[k]), initial=0))
        for k, v in dict(
            cn=post.barcode_probabilities,
            phase=post.phase_probabilities,
            resets=resets,
            profiled_frequencies=post.profiled_frequencies,
        ).items()
    }
result.memberships.to_csv(root / (archive.name + ".tsv"), sep="\t", index=False)
summary = dict(
    software=software_identity(),
    archive=str(archive),
    domain=str(domain),
    frozen_inputs=meta["input_sha256"],
    markers=len(work.marker_indices),
    barcodes=len(observed),
    groups=observed[observed > 0].nunique(),
    cuts=list(map(int, post.cuts)),
    matched_membership=True,
    initializations=result.initializations,
    score=result.score,
    archived_score=grouping["score"],
    max_abs_difference=delta,
    seconds=time.monotonic() - start,
    cpu=time.process_time() - cpu,
)
(root / (archive.name + ".json")).write_text(json.dumps(summary, indent=2) + "\n")
print(summary["groups"], delta, result.score - grouping["score"], flush=True)
