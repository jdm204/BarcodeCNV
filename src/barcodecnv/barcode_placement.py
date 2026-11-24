"""Conditional barcode placement after grouping by accepted regional contrasts."""

from dataclasses import dataclass
from itertools import combinations
from time import monotonic

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from .constraint_coloring import color_constraints, coloring_witness
from .region_states import RegionStateEvidence
from .shared_boundary_result import SharedBoundaryResult
from .stages import (
    CloneGroupingResult,
    CountsCloneGroupingResult,
    DualCloneGroupingResult,
)


@dataclass(frozen=True)
class BarcodePlacementResult:
    """One row per barcode, with original graph options and a nullable final group.

    Comparisons give signed natural log predictive margins for ambiguous barcodes.
    Panels list zero-based region indices in the supplied regional evidence.
    Group identifiers are the constraint coloring's one-based labels. A boundary
    result also supplies a standard grouping for clone calling and persistence.
    """

    placements: pd.DataFrame
    comparisons: pd.DataFrame
    panels: pd.DataFrame
    minimum_groups: int
    grouping: CloneGroupingResult | None


def _separation_graph(names, contrasts):
    if not isinstance(contrasts, pd.DataFrame) or not {"barcode1", "barcode2"} <= set(
        contrasts
    ):
        raise ValueError("contrasts must be a table with barcode1 and barcode2 columns")
    if "accepted" in contrasts:
        accepted = contrasts["accepted"]
        if accepted.isna().any() or not pd.api.types.is_bool_dtype(accepted):
            raise ValueError("accepted must be a boolean column without missing values")
        contrasts = contrasts.loc[accepted]
    lookup = {name: i for i, name in enumerate(names)}
    if len(lookup) != len(names):
        raise ValueError("evidence barcode identifiers must be unique")
    graph = [set() for _ in names]
    for a, b in contrasts[["barcode1", "barcode2"]].itertuples(index=False, name=None):
        if a not in lookup or b not in lookup or a == b:
            raise ValueError(f"invalid separation pair {a!r}, {b!r}")
        i, j = lookup[a], lookup[b]
        graph[i].add(j)
        graph[j].add(i)
    return graph


def place_constraint_barcodes(
    calls: SharedBoundaryResult | RegionStateEvidence,
    contrasts: pd.DataFrame,
    *,
    region_odds: float = 10.0,
    placement_odds: float = 10.0,
    search_seconds: float = 30.0,
) -> BarcodePlacementResult:
    """Color the accepted separation graph, then place ambiguous barcodes.

    Supply contrasts with barcode1 and barcode2 identifier columns. A boolean
    accepted column is honored when present. Only graph-unique barcodes build
    profiles. Per clone pair, compare independent versus shared uniform-prior
    regional genotypes, then sum predictive log ratios over distinguishing
    regions. Require a win over every permitted alternative. Proposals take
    effect together only when the full graph admits an extension. An incomplete
    initial coloring raises TimeoutError; an unverified proposal batch abstains.
    """
    for name, value, lower in (
        ("region_odds", region_odds, 1),
        ("placement_odds", placement_odds, 1),
        ("search_seconds", search_seconds, 0),
    ):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
            or value <= lower
        ):
            raise ValueError(f"{name} must be finite and greater than {lower}")
    if isinstance(calls, SharedBoundaryResult):
        evidence = calls.assess_regions()
    elif isinstance(calls, RegionStateEvidence):
        evidence = calls
    else:
        raise TypeError("calls must be a SharedBoundaryResult or RegionStateEvidence")
    names = evidence.barcodes
    graph = _separation_graph(names, contrasts)
    fit = color_constraints(graph, seconds=search_seconds)
    if not fit["certified"] or not fit["complete"]:
        raise TimeoutError(
            "minimum grouping and all allowed memberships must be certified"
        )
    options = [tuple(p) for p in fit["possible"]]
    fixed = {i: p[0] for i, p in enumerate(options) if len(p) == 1}
    profiles = {}
    x = evidence.log_likelihoods
    # Remove barcode-specific constants before accumulating evidence.
    x = x - x.max(axis=-1, keepdims=True)
    for group in sorted(set(fixed.values())):
        profiles[group] = x[[i for i, g in fixed.items() if g == group]].sum(0)
    panels = {}
    panel_rows = []
    posterior = {
        g: np.where(np.isfinite(s.max(axis=1, keepdims=True)), s, 0.0)
        for g, s in profiles.items()
    }
    posterior = {
        g: s - logsumexp(s, axis=1, keepdims=True) for g, s in posterior.items()
    }
    wanted = sorted(
        {pair for opts in options for pair in combinations(sorted(opts), 2)}
    )
    for a, b in wanted:
        if a not in profiles or b not in profiles:
            continue
        u, v = profiles[a], profiles[b]
        valid = np.isfinite(u.max(1)) & np.isfinite(v.max(1))
        good = np.flatnonzero(valid)
        strength = (
            logsumexp(u[good], axis=1)
            + logsumexp(v[good], axis=1)
            - logsumexp(u[good] + v[good], axis=1)
            - np.log(x.shape[-1])
        )
        regions = good[strength > np.log(region_odds)]
        panels[a, b] = regions
        panel_rows.append((a, b, tuple(regions.tolist())))
    pair_rows = []
    proposals = {}
    margins = np.full(len(names), np.nan)
    statuses = ["anchor" if i in fixed else "unresolved" for i in range(len(names))]
    for i, opts in enumerate(options):
        if len(opts) < 2 or any(g not in profiles for g in opts):
            continue
        wins = {g: np.inf for g in opts}
        for a, b in combinations(sorted(opts), 2):
            regions = panels[a, b]
            pa = logsumexp(x[i, regions] + posterior[a][regions], axis=1)
            pb = logsumexp(x[i, regions] + posterior[b][regions], axis=1)
            # A query impossible under both groups is uninformative there.
            use = np.isfinite(pa) | np.isfinite(pb)
            delta = pa[use] - pb[use]
            # Contradictory exact exclusions supply no finite ordering.
            score = (
                0.0
                if np.isposinf(delta).any() and np.isneginf(delta).any()
                else float(delta.sum())
            )
            pair_rows.append((names[i], a, b, score))
            wins[a] = min(wins[a], score)
            wins[b] = min(wins[b], -score)
        best = max(wins, key=wins.get)
        margins[i] = wins[best]
        if margins[i] > np.log(placement_odds):
            proposals[i] = best
    placed = dict(fixed)
    if proposals:
        try:
            extension = coloring_witness(
                graph,
                {i: g - 1 for i, g in (fixed | proposals).items()},
                fit["minimum"],
                monotonic() + search_seconds,
            )
            status = "joint_conflict" if extension is None else "placed"
        except TimeoutError:
            status = "joint_timeout"
        if status == "placed":
            placed.update(proposals)
        for i in proposals:
            statuses[i] = status
    groups = np.array([placed.get(i, 0) for i in range(len(names))], dtype=int)
    grouping = None
    if isinstance(calls, SharedBoundaryResult):
        cls = (
            CountsCloneGroupingResult
            if calls.kind == "counts"
            else DualCloneGroupingResult
        )
        grouping = cls(
            calls=calls,
            groups=groups,
            method="constraint_placement",
            support=np.full(len(groups), np.nan),
            metadata={
                "region_odds": region_odds,
                "placement_odds": placement_odds,
                "minimum_groups": fit["minimum"],
                "allowed_groups": options,
                "placement_status": statuses,
                "support_kind": "unavailable",
            },
        )
    return BarcodePlacementResult(
        pd.DataFrame(
            dict(
                barcode=names,
                allowed_groups=options,
                group=pd.array(
                    [placed.get(i) for i in range(len(names))], dtype="Int64"
                ),
                status=statuses,
                log_margin=margins,
            )
        ),
        pd.DataFrame(
            pair_rows, columns=["barcode", "group_a", "group_b", "log_predictive_ratio"]
        ),
        pd.DataFrame(panel_rows, columns=["group_a", "group_b", "region_indices"]),
        fit["minimum"],
        grouping,
    )
