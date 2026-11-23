"""Apply the public clone-state and peer-borrowing APIs to fixed Watermelon calls."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from barcodecnv import api
from barcodecnv.region_states import RegionStateEvidence
from barcodecnv.stages import CountsCloneGroupingResult, DualCloneGroupingResult

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "control",
    type=Path,
    help="Watermelon control directory alongside the three input archives",
)
parser.add_argument("mode", choices=("counts", "dual", "molecule"))
parser.add_argument("design", choices=("reviewed-four", "fitted"))
parser.add_argument(
    "output", type=Path, help="new directory for the per-barcode and clone tables"
)
args = parser.parse_args()
base = args.control.resolve()
mode, design = args.mode, args.design
dest = args.output
dest.mkdir(parents=True, exist_ok=False)
arch = (
    base.parent
    / {
        "counts": "watermelon-genome-counts-20261122",
        "dual": "watermelon-genome-unified-dual-20261117",
        "molecule": "watermelon-molecule-dual-20261122",
    }[mode]
)
calls = api.load_result(arch / "result")
labels = tuple(
    dict.fromkeys(
        str(s.total_cn) if mode == "counts" else f"{max(s.h1, s.h2)}+{min(s.h1, s.h2)}"
        for s in calls.model.states
    )
)
seg = calls.segments
checks = json.loads((arch / "adapter-checks.json").read_text())
assert checks["all_segments_verified"] and checks["segments"] == len(seg)
x = np.load(arch / "region-evidence.npz")["likelihoods"]
e = RegionStateEvidence(
    barcodes=calls.barcodes,
    state_labels=labels,
    chromosomes=tuple(seg.chromosome),
    starts=seg.start.to_numpy(),
    ends=seg.end.to_numpy(),
    marker_starts=[s[0] for s in seg.marker_indices],
    marker_stops=[s[-1] + 1 for s in seg.marker_indices],
    log_likelihoods=x,
)
calls = replace(calls, state_evidence=e)
lookup = (
    pd.read_csv(base / "membership-comparison.tsv", sep="\t")
    .set_index("barcode")
    .loc[list(calls.barcodes)]
)
if design == "reviewed-four":
    groups = (
        lookup["counts"].map({1: 1, 2: 2, 3: 2, 4: 4, 6: 6}).fillna(0).to_numpy(int)
    )
    support = np.full(len(groups), np.nan)
    method = "reviewed_counts_groups"
    opts = {"min_membership_support": None}
else:
    fit = base / mode / "genomic"
    raw = json.loads((fit / "raw-fit.json").read_text())
    assert tuple(raw["metadata"]["diagnostic_barcode_order"]) == tuple(calls.barcodes)
    groups = (
        pd.read_csv(fit / "groups.tsv", sep="\t")
        .set_index("barcode")
        .loc[list(calls.barcodes), "group"]
        .to_numpy()
    )
    np.testing.assert_array_equal(groups, raw["groups"])
    support = np.asarray(raw["metadata"]["assigned_conditional_probability"])
    opts = {}
    method = "genomic_profile"
typ = CountsCloneGroupingResult if mode == "counts" else DualCloneGroupingResult
grouping = typ(calls=calls, groups=groups, support=support, method=method, metadata={})
pooled = grouping.call_clone_states()
borrow = grouping.borrow_clone_states(**opts)
peers = borrow.table()
clones = pooled.table()
members = pooled.members_table()
alias = lookup.barcode_alias.to_dict()
peers["barcode_alias"] = peers.barcode.map(alias)
members["barcode_alias"] = members.barcode.map(alias)
peers["original_confident"] = peers.original_support >= 0.9
peers["final_confident"] = peers.final_support >= 0.9
gm = dict(zip(calls.barcodes, groups))
for t, fn in [
    (peers, "peer-calls"),
    (clones, "clone-states"),
    (members, "member-conflicts"),
]:
    t.to_csv(dest / (fn + ".tsv"), sep="\t", index=False)
grouping.groups_table().assign(barcode_alias=lambda v: v.barcode.map(alias)).to_csv(
    dest / "groups.tsv", sep="\t", index=False
)
ind = calls.assignments.copy()
ind["group"] = ind.barcode.map(gm)
ind = ind[ind.group > 0].copy()
in_carrier_group = ind.groupby(["event_id", "group"]).status.transform(
    lambda v: (v == "present").any()
)
ind.loc[in_carrier_group].groupby(["event_id", "group", "status"]).size().unstack(
    fill_value=0
).to_csv(dest / "original-event-status-by-group.tsv", sep="\t")
p = peers[peers.group > 0].copy()
mapped = members[members.group > 0]
summary = dict(
    mode=mode,
    partition=design,
    barcodes=int((groups > 0).sum()),
    unplaced=int((groups == 0).sum()),
    segments=len(seg),
    groups=int(len(set(groups) - {0})),
    label_order=list(labels),
    original_status_among_carrier_groups=ind.loc[in_carrier_group, "status"]
    .value_counts()
    .to_dict(),
    total_barcode_segments=len(p),
    original_confident=int(p.original_confident.sum()),
    final_confident=int(p.final_confident.sum()),
    newly_confident=int((p.final_confident & ~p.original_confident).sum()),
    borrowed=int(p.applied.sum()),
    confident_state_reversed=int(
        (
            p.original_confident
            & p.final_confident
            & (p.original_state != p.final_state)
        ).sum()
    ),
    changed=int(p.state_changed.sum()),
    strong_local_opposition=int((p.log_bf_against_peer >= np.log(10)).sum()),
    conflicts=int(mapped.conflict.sum()),
    informative_tests=int(mapped.leave_one_out_split_log_bf.notna().sum()),
    confident_clone_segments=int((clones.conditional_support >= 0.9).sum()),
    clone_segments=len(clones),
    options=borrow.options,
)
assert not (peers.loc[peers.group == 0, "applied"]).any()
assert not (
    p.applied
    & (~p.local_opposition_passed | ~p.peer_count_passed | ~p.membership_passed)
).any()
assert len(peers) == len(calls.barcodes) * len(seg)
(dest / "summary.json").write_text(
    json.dumps(summary, indent=2, default=lambda v: v.item())
)
print(mode, design, summary, flush=True)
