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
    return color_constraints(graph, seconds=seconds)


def coloring_witness(graph, fixed, k, deadline):
    """Find an extension of fixed labels, including vertices still unassigned."""
    if any(fixed[v] == fixed.get(w) for v in fixed for w in graph[v]):
        return None
    stack = [fixed]
    while stack:
        if time.monotonic() > deadline:
            raise TimeoutError("constraint coloring exceeded its time budget")
        colors = stack.pop()
        if len(colors) == len(graph):
            return colors
        v = next_vertex(graph, colors)
        available = sorted(set(range(k)) - {colors[w] for w in graph[v] if w in colors})
        # Unused colors are interchangeable once all fixed labels have been installed.
        used = set(colors.values())
        choices = [c for c in available if c in used]
        first_unused = next((c for c in available if c not in used), None)
        if first_unused is not None:
            choices.append(first_unused)
        stack.extend({**colors, v: c} for c in reversed(sorted(choices)))
    return None


def next_vertex(graph, colors):
    return max(
        (i for i in range(len(graph)) if i not in colors),
        key=lambda i: (
            len({colors[w] for w in graph[i] if w in colors}),
            len(graph[i]),
            -i,
        ),
    )


def color_constraints(graph, *, seconds):
    n = len(graph)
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

    greedy = start.copy()
    while len(greedy) < n:
        v = next_vertex(graph, greedy)
        greedy[v] = min(options(v, greedy, max(greedy.values()) + 2))
    upper = max(greedy.values()) + 1
    deadline = time.monotonic() + seconds

    lower = len(anchors)
    result = dict(edges=sum(map(len, graph)) // 2, anchors=anchors, upper=upper)
    try:
        while lower < upper:
            if coloring_witness(graph, start, lower, deadline) is not None:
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
                feasible = (
                    coloring_witness(graph, {**start, v: c}, lower, deadline)
                    is not None
                )
            except TimeoutError:
                # Retain every untested choice; a timeout cannot force membership.
                feasible = True
                result["complete"] = False
            if feasible:
                choices.append(c + 1)
        possible.append(choices)
    return dict(**result, possible=possible)
