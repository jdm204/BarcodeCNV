"""Descriptive annotations of a fixed fit. Never used to score or prune clones."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class GroupReport:
    unresolved_barcodes: int
    evidence: dict[int, str]
    internal_private: set[int]
    primary: set[int]
    connects_primary: list[bool]

    @classmethod
    def from_fit(cls, groups, edges):
        """Count final assignments and inspect the unrooted tree before any pruning."""
        neighbors = defaultdict(set)
        supported = set()
        for edge in edges:
            u, v = edge["parent"], edge["child"]
            neighbors[u].add(v)
            neighbors[v].add(u)
            if edge.get("allele_support") == "allele_supported":
                supported.update((u, v))

        evidence = {0: "unresolved"}
        internal = set()
        primary = set()
        sizes = Counter(groups)
        for group, size in sizes.items():
            if group == 0:
                continue
            if size >= 2:
                evidence[group] = "replicated"
            elif len(neighbors[group]) == 1 and group in supported:
                evidence[group] = "allele_supported_private"
            else:
                evidence[group] = "uncorroborated_private"
                if len(neighbors[group]) > 1:
                    internal.add(group)
                continue
            primary.add(group)

        # Peel non-primary leaves on a local copy. Paths may traverse private
        # or latent nodes, so checking just the endpoints would lose edges.
        leaves = deque(
            v for v in neighbors if len(neighbors[v]) == 1 and v not in primary
        )
        while leaves:
            v = leaves.popleft()
            for u in neighbors.pop(v):
                neighbors[u].remove(v)
                if len(neighbors[u]) == 1 and u not in primary:
                    leaves.append(u)
        connects = [e["parent"] in neighbors and e["child"] in neighbors for e in edges]
        return cls(sizes[0], evidence, internal, primary, connects)

    def annotate_states(self, states):
        """Repeat each region's contrast class on all of its clone rows."""
        if states.empty:
            return states.assign(contrast=pd.Series(dtype=str))
        rid = states["region_id"]
        calls = states["state"]
        core = calls.where(states["group"].isin(self.primary))
        distinct = core.groupby(rid).transform("nunique")
        return states.assign(
            contrast=np.select(
                [
                    distinct > 1,
                    distinct == 0,
                    calls.groupby(rid).transform("nunique") > 1,
                ],
                ["primary_contrast", "insufficient_primary", "private_only"],
                default="no_state_difference",
            )
        )

    def summary(self, subclonal):
        counts = Counter(self.evidence.values())
        regions = (
            {}
            if subclonal is None
            else subclonal.drop_duplicates("region_id")["contrast"].value_counts()
        )
        return {
            "assigned_groups": len(self.evidence) - 1,
            "unresolved_barcodes": self.unresolved_barcodes,
            "primary_groups": len(self.primary),
            "replicated": counts["replicated"],
            "allele_supported_private": counts["allele_supported_private"],
            "uncorroborated_private": counts["uncorroborated_private"],
            "internal_private": len(self.internal_private),
            "connecting_edges": sum(self.connects_primary),
            "primary_contrasts": int(regions.get("primary_contrast", 0)),
            "private_only": int(regions.get("private_only", 0)),
        }
