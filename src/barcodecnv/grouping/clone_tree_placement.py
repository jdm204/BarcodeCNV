"""Tree edge summaries, bipartition clades, and leave-one-out clade placement."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from .partition_fit import TreeFit

_TREE_EDGE_COLUMNS = [
    "parent",
    "child",
    "parent_is_observed",
    "child_is_observed",
    "expected_events",
    "reset_probability",
]


def build_tree_edges_df(fit: TreeFit) -> pd.DataFrame:
    """Convert zero-based postorder to one-based report IDs exactly once."""
    if fit.messages is None:
        return pd.DataFrame([], columns=_TREE_EDGE_COLUMNS)
    e_p, e_c = fit.messages.parents, fit.messages.children
    k_observed = fit.n_groups
    rows = [
        dict(
            parent=int(e_p[i]) + 1,
            child=int(e_c[i]) + 1,
            parent_is_observed=bool(int(e_p[i]) < k_observed),
            child_is_observed=bool(int(e_c[i]) < k_observed),
            expected_events=float(fit.expected_events[i]),
            reset_probability=float(fit.reset_probabilities[i]),
        )
        for i in range(len(e_p))
    ]
    return pd.DataFrame(rows, columns=_TREE_EDGE_COLUMNS)


def build_tree_adj(edges, n_nodes: int) -> dict[int, set[int]]:
    """Build undirected adjacency sets on 0-based tree nodes."""
    adj: dict[int, set[int]] = {i: set() for i in range(n_nodes)}
    for u, v in edges:
        adj[int(u)].add(int(v))
        adj[int(v)].add(int(u))
    return adj


def tree_edge_component(adj: dict[int, set[int]], start: int, blocked: int) -> set[int]:
    """Return all nodes reachable from ``start`` without crossing edge ``(start, blocked)``."""
    comp = {start}
    stack = [start]
    while stack:
        cur = stack.pop()
        for nb in adj[cur]:
            if (cur == start and nb == blocked) or (cur == blocked and nb == start):
                continue
            if nb not in comp:
                comp.add(nb)
                stack.append(nb)
    return comp


def single_clone_placements(barcodes) -> pd.DataFrame:
    """Canonical placements DataFrame when the fitted cohort has a single clone."""
    b_count = len(barcodes)
    return pd.DataFrame(
        dict(
            barcode=list(barcodes),
            fit_group=[1] * b_count,
            group=pd.array([1] * b_count, dtype="Int64"),
            credible_groups=[(1,) for _ in range(b_count)],
            clade=[(1,) for _ in range(b_count)],
            log_margin=[np.nan] * b_count,
            clade_log_margin=[np.nan] * b_count,
            status=["assigned"] * b_count,
            is_singleton=[b_count == 1] * b_count,
        )
    )


def _tree_bipartition_clades(edges, k: int, n_nodes: int) -> list[tuple[int, ...]]:
    """Return every strict nontrivial bipartition side (1-based clone IDs) of the tree."""
    if k <= 2:
        return []
    adj = build_tree_adj(edges, n_nodes)
    clades: set[tuple[int, ...]] = set()
    for u_cut, v_cut in edges:
        comp = tree_edge_component(adj, int(v_cut), int(u_cut))
        side_a = tuple(sorted(c + 1 for c in comp if c < k))
        side_b = tuple(sorted(c + 1 for c in range(k) if (c + 1) not in side_a))
        for side in (side_a, side_b):
            if 1 < len(side) < k:
                clades.add(side)
    return sorted(clades, key=lambda cl: (len(cl), cl))


def _resolve_barcode_clade_placement(
    barcode,
    c_own: int,
    is_singleton: bool,
    scores: np.ndarray,
    k: int,
    log_odds: float,
    tree_clades: list[tuple[int, ...]],
) -> dict:
    """Classify one barcode into a leaf clone, tightest supported clade, or abstention."""
    best_c = int(np.argmax(scores))
    other_scores = np.delete(scores, best_c)
    second_score = float(np.max(other_scores))
    margin = float(scores[best_c] - second_score)
    leaf_mass_margin = float(scores[best_c] - logsumexp(other_scores))
    credible = tuple(
        int(c + 1) for c in range(k) if (scores[best_c] - scores[c]) <= log_odds
    )

    # Unified evidence standard across single leaves (|A|=1) and clades (|A|>=2):
    # min(Delta_mass, Delta_BF) >= log_odds. For |A|=1 this reduces to
    # Delta_mass = scores[best_c] - logsumexp(scores[others]).
    if leaf_mass_margin >= log_odds:
        return dict(
            barcode=barcode,
            fit_group=c_own + 1,
            group=best_c + 1,
            credible_groups=credible,
            clade=(best_c + 1,),
            log_margin=margin,
            clade_log_margin=leaf_mass_margin,
            status="assigned",
            is_singleton=is_singleton,
        )

    required = set(credible) if len(credible) > 1 else {best_c + 1}
    qualifying = []
    best_fallback = None
    for cl in tree_clades:
        if not required.issubset(cl):
            continue
        in_clade = [c for c in range(k) if (c + 1) in cl]
        outside = [c for c in range(k) if (c + 1) not in cl]
        log_post_odds = float(logsumexp(scores[in_clade]) - logsumexp(scores[outside]))
        log_bf = float(log_post_odds - np.log(len(in_clade) / len(outside)))
        c_margin = min(log_post_odds, log_bf)
        if best_fallback is None or (len(cl), -c_margin) < (
            len(best_fallback[0]),
            -best_fallback[1],
        ):
            best_fallback = (cl, c_margin)
        if c_margin >= log_odds:
            qualifying.append((len(cl), -c_margin, cl, c_margin))

    if qualifying:
        qualifying.sort()
        _, _, min_clade, clade_margin = qualifying[0]
        return dict(
            barcode=barcode,
            fit_group=c_own + 1,
            group=pd.NA,
            credible_groups=credible,
            clade=min_clade,
            log_margin=margin,
            clade_log_margin=clade_margin,
            status="clade",
            is_singleton=is_singleton,
        )

    return dict(
        barcode=barcode,
        fit_group=c_own + 1,
        group=pd.NA,
        credible_groups=credible,
        clade=credible,
        log_margin=margin,
        clade_log_margin=(best_fallback[1] if best_fallback is not None else np.nan),
        status="abstained",
        is_singleton=is_singleton,
    )
