"""Score each possible relocation of one fitted boundary with gene scales profiled.

Keep segment CN/phase distributions, phase weights, ASE, transitions and clone
membership fixed. Conditional on these factors, the optimal gene-scale term is
its variational log normalizer. Moving a cut affects only markers transferred
between the two adjacent segments. Report the change in this conditional bound.
"""

import argparse
from pathlib import Path

import pandas as pd

from barcodecnv import api
from barcodecnv.reference_edges import reference_edge_profiles

COLUMNS = (
    "cut_number",
    "source_gap",
    "candidate_gap",
    "right_marker",
    "conditional_bound_change",
)


def profile_edges(work, post):
    rows = [
        dict(
            cut_number=j,
            source_gap=post.cuts[j],
            candidate_gap=g,
            right_marker=int(work.marker_indices[g]),
            conditional_bound_change=gain,
        )
        for j, gaps, changes in reference_edge_profiles(work, post)
        for g, gain in zip(gaps, changes, strict=True)
    ]
    return pd.DataFrame(rows, columns=COLUMNS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    fit = api.load_result(args.native)
    tables = [
        profile_edges(w, p).assign(domain=i) for i, (w, p, _) in enumerate(fit.domains)
    ]
    result = (
        pd.concat(tables, ignore_index=True)
        if tables
        else pd.DataFrame(columns=(*COLUMNS, "domain"))
    )
    result.to_csv(args.out, sep="\t", mode="x", index=False)
