"""One-step unrooted topology changes for a fixed partition."""

from collections.abc import Iterator

from .clone_tree import TreeCandidate, normalize_tree


def daughter_forks(tree: TreeCandidate, parent: int) -> Iterator[TreeCandidate]:
    """Move a newly split leaf to a fork on each other edge of its parent.

    TreeCandidate.splits assigns the last observed index to the new leaf
    and shifts any existing hidden nodes above it.
    """
    daughter = int(tree.z.max())
    remaining = [edge for edge in tree.edges if daughter not in edge]
    hub = tree.n_nodes
    for edge in remaining:
        if parent not in edge:
            continue
        edges = [other for other in remaining if other != edge]
        edges.extend((hub, node) for node in (*edge, daughter))
        yield TreeCandidate(tree.z, *normalize_tree(edges, daughter + 1))


def _splits(edges, k):
    """Identify a tree by its edge splits, independent of hidden labels.

    normalize_tree emits parents before children and roots at observed node 0.
    The side away from 0 therefore identifies each unordered split uniquely.
    """
    masks = [1 << i if i < k else 0 for i in range(len(edges) + 1)]
    for parent, child in reversed(edges):
        masks[parent] |= masks[child]
    return frozenset(masks[1:])


def _slides(tree, k):
    adj = [set() for _ in range(tree.n_nodes)]
    for u, v in tree.edges:
        adj[u].add(v)
        adj[v].add(u)

    for i, edge in enumerate(tree.edges):
        rest = tree.edges[:i] + tree.edges[i + 1 :]
        for branch, source in (edge, edge[::-1]):
            for dest in sorted(adj[source] - {branch}):
                yield [*rest, (branch, dest)]
                # Resolve the incident edge by attaching at a new fork.
                hub = tree.n_nodes
                remaining = [(a, b) for a, b in rest if {a, b} != {source, dest}]
                yield [*remaining, (source, hub), (dest, hub), (branch, hub)]
                # A hidden junction can separate two observed neighbours.
                # Let the detached branch move across that junction in one step.
                if source >= k and dest < k:
                    for other in sorted(adj[dest] - {source}):
                        yield [*rest, (branch, other)]


def local_topologies(tree: TreeCandidate) -> Iterator[TreeCandidate]:
    """Yield the incumbent and distinct local alternatives, preserving labels."""
    yield tree
    k = int(tree.z.max()) + 1
    normalized, _ = normalize_tree(tree.edges, k)
    seen = {_splits(normalized, k)}
    for proposal in _slides(tree, k):
        edges, nodes = normalize_tree(proposal, k)
        key = _splits(edges, k)
        if key not in seen:
            seen.add(key)
            yield TreeCandidate(tree.z, edges, nodes)
