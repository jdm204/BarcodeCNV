"""WGEC tree splitting with empirical singleton contrast calibration."""

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from .clone_calling import _split_tree as original_split


def member_scores(members, distances, cells):
    if len(members) < 3:
        return []
    return [
        np.average(
            distances[i, [j for j in members if j != i]],
            axis=0,
            weights=cells[[j for j in members if j != i]],
        )
        for i in members
    ]


def split(distances, cells, *, separation=0.25, proposal=None, search_threshold=0.0):
    n = len(cells)
    if n < 2:
        return np.zeros(n, int), []
    proposal = distances.mean(2) if proposal is None else proposal
    pilot, _ = original_split(
        distances, cells, separation=separation, proposal=proposal
    )
    tree = linkage(squareform(proposal, checks=False), method="average")
    members = {i: [i] for i in range(n)}
    desc = {i: False for i in range(n)}
    records = {}

    def average(a, b=None):
        pairs = (
            [(i, j) for i in a for j in b]
            if b is not None
            else [(i, j) for k, i in enumerate(a) for j in a[:k]]
        )
        return np.average(
            [distances[i, j] for i, j in pairs],
            axis=0,
            weights=[cells[i] * cells[j] for i, j in pairs],
        )

    for off, row in enumerate(tree):
        node = n + off
        left, right = map(int, row[:2])
        a, b = members[left], members[right]
        members[node] = a + b
        source = "ordinary_split"
        lower = relative = None
        accepted = False
        between = average(a, b)
        if min(len(a), len(b)) >= 2:
            baseline = (average(a) + average(b)) / 2
        else:
            sibling = a if len(a) > len(b) else b
            scores = member_scores(sibling, distances, cells)
            source = "sibling"
            if not scores:
                excluded = set(a + b)
                scores = []
                source = "pilot_other_groups"
                for g in set(pilot) - {0}:
                    scores.extend(
                        member_scores(
                            [
                                int(i)
                                for i in np.flatnonzero(pilot == g)
                                if i not in excluded
                            ],
                            distances,
                            cells,
                        )
                    )
            baseline = np.quantile(scores, 0.95, axis=0) if scores else None
            if baseline is None:
                source = "unavailable"
        if baseline is not None:
            delta = between - baseline
            lower = float(np.quantile(delta, 0.05))
            relative = float(delta.mean() / max(between.mean(), np.finfo(float).eps))
            accepted = (
                lower > (search_threshold if min(len(a), len(b)) == 1 else 0)
                and relative >= separation
            )
        records[node] = dict(
            node=node,
            left=left,
            right=right,
            members=a + b,
            sizes=[len(a), len(b)],
            lower95=lower,
            relative=relative,
            accepted=accepted,
            visited=False,
            calibration_source=source,
        )
        desc[node] = accepted or desc[left] or desc[right]
    z = np.zeros(n, int)
    counter = 0

    def visit(node):
        nonlocal counter
        if node < n:
            counter += 1
            z[node] = counter
            return
        rec = records[node]
        rec["visited"] = True
        children = [rec["left"], rec["right"]]
        if rec["accepted"]:
            for child in children:
                visit(child)
        elif desc[node]:
            for child in children:
                if desc[child]:
                    visit(child)
        else:
            counter += 1
            z[members[node]] = counter

    visit(2 * n - 2)
    return z, list(records.values())
