"""Minimum groups compatible with separation constraints, including ambiguous placements."""

import time

import numpy as np


def partition(sides, n, seconds=30):
    """Each signed barcode vector is one contrast. Zero means abstain."""
    graph = [set() for _ in range(n)]
    for row in sides:
        row = np.asarray(row)
        if row.shape != (n,) or not np.isin(row, (-1, 0, 1)).all():
            raise ValueError("one ternary assignment per barcode is required")
        left, right = np.flatnonzero(row < 0), np.flatnonzero(row > 0)
        for i in left:
            graph[i].update(right)
        for i in right:
            graph[i].update(left)
    vertices = set(range(n))
    if not any(graph):
        return dict(
            minimum=1 if n else 0,
            upper=1 if n else 0,
            edges=0,
            anchors=[],
            possible=[[] for _ in graph],
            certified=True,
            complete=True,
        )
    # A clique gives real, mutually incompatible anchors and a lower bound.
    clique = []
    for v in sorted(vertices, key=lambda i: (-len(graph[i]), i)):
        selected, candidates = [v], graph[v].copy()
        while candidates:
            w = max(
                candidates,
                key=lambda i: (len(graph[i] & candidates), len(graph[i]), -i),
            )
            selected.append(w)
            candidates &= graph[w]
        if len(selected) > len(clique):
            clique = selected
    anchors = sorted(clique)
    start = {v: i for i, v in enumerate(anchors)}

    def options(v, colors, k):
        return set(range(k)) - {colors[w] for w in graph[v] if w in colors}

    def next_vertex(colors):
        return max(
            vertices - colors.keys(),
            key=lambda i: (
                len({colors[w] for w in graph[i] if w in colors}),
                len(graph[i]),
                -i,
            ),
        )

    greedy = start.copy()
    while len(greedy) < n:
        v = next_vertex(greedy)
        greedy[v] = min(options(v, greedy, max(greedy.values()) + 2))
    upper = max(greedy.values()) + 1
    deadline = time.monotonic() + seconds

    def solve(colors, k):
        if time.monotonic() > deadline:
            raise TimeoutError
        if len(colors) == n:
            return colors
        v = next_vertex(colors)
        # Unused colors are interchangeable.
        for c in sorted(options(v, colors, k)):
            result = solve({**colors, v: c}, k)
            if result is not None:
                return result
            if c not in colors.values():
                break
        return None

    lower = len(anchors)
    result = dict(edges=sum(map(len, graph)) // 2, anchors=anchors, upper=upper)
    try:
        while lower < upper:
            if solve(start, lower) is not None:
                break
            lower += 1
    except TimeoutError:
        return dict(
            **result,
            minimum=None,
            lower=lower,
            possible=[[] for _ in graph],
            certified=False,
            complete=False,
        )
    result.update(minimum=lower, upper=lower, certified=True, complete=True)
    possible = []
    for v in range(n):
        choices = []
        for c in sorted(options(v, start, lower)):
            if v in start and c != start[v]:
                continue
            try:
                feasible = solve({**start, v: c}, lower) is not None
            except TimeoutError:
                # Retain every untested choice; a timeout cannot force membership.
                feasible = True
                result["complete"] = False
            if feasible:
                choices.append(c + 1)
        possible.append(choices)
    return dict(**result, possible=possible)
