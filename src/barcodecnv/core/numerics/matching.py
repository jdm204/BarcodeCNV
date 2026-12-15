"""Maximum-cardinality, minimum-distance breakpoint matching."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def match_cuts(rna_coords, al_coords, merge_window_bp):
    """Return matched RNA-to-allele coordinates, omitting unmatched cuts."""
    n_rna, n_al = len(rna_coords), len(al_coords)
    if not n_al or not n_rna:
        return {}
    k_max = min(n_rna, n_al)
    scale = float(merge_window_bp + 1)
    unmatch_cost = float(k_max + 1)
    forbidden_cost = float((k_max + 2) * (k_max + 1))
    cost = np.full((n_rna, n_al + n_rna), forbidden_cost, dtype=np.float64)
    for i, r_bp in enumerate(rna_coords):
        for j, a_bp in enumerate(al_coords):
            dist = abs(r_bp - a_bp)
            if dist <= merge_window_bp:
                cost[i, j] = float(dist) / scale
        cost[i, n_al + i] = unmatch_cost
    row_ind, col_ind = linear_sum_assignment(cost)
    return {rna_coords[i]: al_coords[j] for i, j in zip(row_ind, col_ind) if j < n_al}
