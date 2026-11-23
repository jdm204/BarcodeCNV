"""Identify which channel independently supports a proposed baseline-clone refinement."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from validate_joint_omission import designs, shuffles, test_design, unit_scores


def channel_diagnostics(root, reps):
    plan = pd.read_csv(root / "joint-omission.tsv", sep="\t").query(
        "method == 'baseline_refinement'"
    )
    data = root / "site-evidence"
    cells = np.load(data / "cells.npz")
    labels = cells["barcodes"]
    lib = cells["library"]
    ids = sorted(set(labels))
    records = []
    for (first, rest), group in plan.groupby(["first", "others"]):
        others = rest.split(",")
        selected = np.flatnonzero(np.isin(labels, [first, *others]))
        focus = (labels[selected] == first).astype(float)
        strata = np.array_split(
            np.argsort(lib[selected], kind="stable"),
            max(1, min(8, len(selected) // 12)),
        )
        rng = np.random.default_rng(
            [7401, ids.index(first), *(ids.index(k) for k in others)]
        )
        perms = shuffles(strata, focus, reps, rng)
        for row in group.itertuples():
            with np.load(data / (row.segment + ".npz")) as s:
                x, h = unit_scores(
                    s["expression"][selected],
                    s["hap"][selected],
                    s["depth"][selected],
                    s["site_units"],
                    lib[selected],
                )
            rna, af, joint, active = designs(x, h, focus, strata)
            channels = {"joint": joint}
            for name, idx in [("RNA", 0), ("HF", 1)]:
                # Designs have unit permutation variance on every available channel.
                w = np.zeros_like(joint)
                w[:, idx, idx] = 1
                channels[name] = w
            for name, w in channels.items():
                p = test_design(rna, af, w, perms, focus)
                records.append(
                    dict(
                        segment=row.segment,
                        focal=row.focal,
                        comparators=row.comparators,
                        channel=name,
                        p_full=p[0],
                        p_worst=p.max(),
                    )
                )
    pd.DataFrame(records).to_csv(
        root / "refinement-channels.tsv", sep="\t", index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--permutations", type=int, default=65535)
    args = parser.parse_args()
    channel_diagnostics(args.out, args.permutations)
