"""Score each possible relocation of one fitted boundary with gene scales profiled.

Keep segment CN/phase distributions, phase weights, ASE, transitions and clone
membership fixed. Conditional on these factors, the optimal gene-scale term is
its variational log normalizer. Moving a cut affects only markers transferred
between the two adjacent segments. Report the change in this conditional bound.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from barcodecnv import api

COLUMNS = (
    "cut_number",
    "source_gap",
    "candidate_gap",
    "right_marker",
    "conditional_bound_change",
)


def profile_edges(work, post):
    w = work._restore(post)
    ref = w.reference
    n = len(w.marker_indices)
    members = post.barcode_to_clone or tuple(range(ref.depth.shape[0]))
    genes = [[] for _ in range(n)]
    for g in ref.genes:
        genes[ref.local[int(ref.depth.markers[g])]].append(g)
    states = [
        np.stack([chain.probabilities for chain in chains])[list(members)]
        for chains in post.cn_chains
    ]
    allele = [
        np.einsum("bmks,ms->bmk", w._component_emission(i), phase.probabilities)
        for i, phase in enumerate(post.phase_chains)
    ]
    rows = []
    for j, (left, cut, right) in enumerate(
        zip(post.cuts, post.cuts[1:], post.cuts[2:])
    ):
        # Endpoints cannot be relocated onto another boundary.
        difference = np.zeros(right - left)
        for i, mass in enumerate(post.component_weights):
            if not mass:
                continue
            a, b = states[i][:, j], states[i][:, j + 1]
            difference += mass * np.einsum("bk,bmk->m", a - b, allele[i][:, left:right])
            for k in range(left + 1, right - 1):
                for gene in genes[k]:
                    _, first = ref.gene_update(gene, a)
                    _, second = ref.gene_update(gene, b)
                    difference[k - left] += mass * (
                        first.log_normalizer - second.log_normalizer
                    )
        # In cumulative[g-left], exactly the markers strictly left of g went to the left state.
        cumulative = np.r_[0.0, np.cumsum(difference)]
        for g in range(left + 1, right):
            rows.append(
                dict(
                    cut_number=j + 1,
                    source_gap=cut,
                    candidate_gap=g,
                    right_marker=int(w.marker_indices[g]),
                    conditional_bound_change=cumulative[g - left]
                    - cumulative[cut - left],
                )
            )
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
