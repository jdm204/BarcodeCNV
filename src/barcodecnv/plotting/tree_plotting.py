"""Unrooted Felsenstein-1981 clone-tree visualization."""

from __future__ import annotations

import math
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .style import styled


def _tree_adjacency(edges_df):
    adj: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    observed: dict[int, bool] = {}
    for row in edges_df.itertuples(index=False):
        u, v = int(row.parent), int(row.child)
        length = float(row.expected_events)
        reset = float(row.reset_probability)
        adj[u].append((v, length, reset))
        adj[v].append((u, length, reset))
        observed[u] = bool(row.parent_is_observed)
        observed[v] = bool(row.child_is_observed)
    return adj, observed


def _layout_centroid(adj, observed):
    """Pick a balanced geometric center (purely for layout; the tree is unrooted)."""
    nodes = sorted(adj)
    n = len(nodes)
    best_node = nodes[0]
    best_key = (n + 1, 1, nodes[0])
    for cand in nodes:
        max_comp = 0
        for nb, _, _ in adj[cand]:
            seen = {cand, nb}
            stack = [nb]
            while stack:
                cur = stack.pop()
                for nxt, _, _ in adj[cur]:
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            max_comp = max(max_comp, len(seen) - 1)
        key = (max_comp, 1 if observed.get(cand, False) else 0, -len(adj[cand]), cand)
        if key < best_key:
            best_key = key
            best_node = cand
    return best_node


def _equal_angle_layout(adj, observed, *, min_branch_length=0.35):
    """Felsenstein equal-angle unrooted layout with branch lengths from expected_events."""
    center = _layout_centroid(adj, observed)

    children: dict[int, list[tuple[int, float]]] = defaultdict(list)
    order: list[int] = []
    seen = {center}
    stack = [center]
    while stack:
        u = stack.pop()
        order.append(u)
        for v, length, _ in sorted(adj[u], key=lambda item: item[0]):
            if v not in seen:
                seen.add(v)
                children[u].append((v, length))
                stack.append(v)

    weight: dict[int, float] = {}
    for u in reversed(order):
        if not children[u]:
            weight[u] = 1.0
        else:
            weight[u] = max(sum(weight[v] for v, _ in children[u]), 1.0)

    pos: dict[int, np.ndarray] = {center: np.array([0.0, 0.0], dtype=float)}
    node_angle: dict[int, float] = {center: 0.0}

    def place(u: int, start_angle: float, sweep: float):
        kids = children[u]
        if not kids:
            return
        total_w = sum(weight[v] for v, _ in kids)
        cursor = start_angle
        for v, length in kids:
            share = sweep * (weight[v] / total_w)
            mid = cursor + 0.5 * share
            blen = max(float(min_branch_length), float(length))
            pos[v] = pos[u] + blen * np.array([math.cos(mid), math.sin(mid)])
            node_angle[v] = mid
            place(v, cursor, share)
            cursor += share

    if len(children[center]) == 1:
        v, length = children[center][0]
        blen = max(float(min_branch_length), float(length))
        pos[center] = np.array([-0.5 * blen, 0.0])
        pos[v] = np.array([0.5 * blen, 0.0])
        node_angle[center] = math.pi
        node_angle[v] = 0.0
    else:
        start = math.pi / 2.0 - math.pi / max(len(children[center]), 2)
        place(center, start, 2.0 * math.pi)

    return pos, node_angle


def _widest_gap_angle(
    u: int,
    pos: dict[int, np.ndarray],
    adj,
    extra_points: list[np.ndarray] | None = None,
) -> float:
    """Return the bisecting angle of the widest open angular gap around node `u`."""
    angles = [
        math.atan2(pos[v][1] - pos[u][1], pos[v][0] - pos[u][0]) for v, _, _ in adj[u]
    ]
    if extra_points:
        for pt in extra_points:
            angles.append(math.atan2(pt[1] - pos[u][1], pt[0] - pos[u][0]))
    angles.sort()
    if not angles:
        return math.pi / 2.0
    if len(angles) == 1:
        return angles[0] + math.pi
    best_gap = -1.0
    best_mid = 0.0
    for i, a in enumerate(angles):
        b = angles[i + 1] if i + 1 < len(angles) else angles[0] + 2.0 * math.pi
        gap = b - a
        if gap > best_gap:
            best_gap = gap
            best_mid = a + 0.5 * gap
    return best_mid


def _edge_bipartition_map(edges_df, observed_clones: set[int]):
    """Map sorted clade tuples (1-based clone IDs) to their separating edge (u, v)."""
    adj, _ = _tree_adjacency(edges_df)
    k = len(observed_clones)
    mapping: dict[tuple[int, ...], tuple[int, int, tuple[int, ...]]] = {}
    for row in edges_df.itertuples(index=False):
        u, v = int(row.parent), int(row.child)
        comp = {v}
        stack = [v]
        while stack:
            cur = stack.pop()
            for nb, _, _ in adj[cur]:
                if (cur == v and nb == u) or (cur == u and nb == v):
                    continue
                if nb not in comp:
                    comp.add(nb)
                    stack.append(nb)
        side_v = tuple(sorted(c for c in comp if c in observed_clones))
        side_u = tuple(sorted(c for c in observed_clones if c not in side_v))
        if 1 < len(side_v) < k:
            mapping[side_v] = (u, v, side_v)
        if 1 < len(side_u) < k:
            mapping[side_u] = (v, u, side_u)
    return mapping


def _parse_clade(value) -> tuple[int, ...] | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    parts = [p.strip() for p in text.split(",") if p.strip()]
    try:
        return tuple(sorted(int(p) for p in parts))
    except ValueError:
        return None


def _branch_event_labels(edges_df, clone_states, observed_clones: set[int]):
    """Concise per-edge CN event labels sorted largest genomic span first."""
    if clone_states is None:
        return {}
    tbl = clone_states.table()
    if tbl.empty:
        return {}
    from ..core.genome import is_mitochondrial

    by_region = {}
    for rid, sub in tbl.groupby("region_id", sort=False):
        chrom = str(sub.iloc[0]["chromosome"])
        if is_mitochondrial(chrom):
            continue
        start = int(sub.iloc[0]["start"])
        end = int(sub.iloc[0]["end"])
        span = max(end - start, 0)
        states = {
            int(r.group): str(r.state)
            for r in sub.itertuples(index=False)
            if r.state is not None
            and not (isinstance(r.state, float) and np.isnan(r.state))
            and str(r.state).strip().lower() not in ("", "nan", "none")
        }
        if not states:
            continue
        by_region[rid] = (chrom, span, states)

    adj, _ = _tree_adjacency(edges_df)
    labels: dict[tuple[int, int], list[str]] = defaultdict(list)
    for row in edges_df.itertuples(index=False):
        u, v = int(row.parent), int(row.child)
        comp = {v}
        stack = [v]
        while stack:
            cur = stack.pop()
            for nb, _, _ in adj[cur]:
                if (cur == v and nb == u) or (cur == u and nb == v):
                    continue
                if nb not in comp:
                    comp.add(nb)
                    stack.append(nb)
        side_a = {c for c in comp if c in observed_clones}
        side_b = observed_clones - side_a
        if not side_a or not side_b:
            continue
        key = (min(u, v), max(u, v))
        # Keep the largest-span separating segment per (chromosome, state-pair)
        best_by_tag: dict[str, int] = {}
        for _rid, (chrom, span, states) in by_region.items():
            sa = {states[c] for c in side_a if c in states}
            sb = {states[c] for c in side_b if c in states}
            if len(sa) == 1 and len(sb) == 1 and sa != sb:
                s_a, s_b = next(iter(sa)), next(iter(sb))
                pair = "/".join(sorted((s_a, s_b), reverse=True))
                tag = f"{chrom} {pair}"
                if span > best_by_tag.get(tag, -1):
                    best_by_tag[tag] = span
        labels[key] = [
            tag
            for tag, _ in sorted(
                best_by_tag.items(), key=lambda item: (-item[1], item[0])
            )
        ]
    return labels


@styled(grid=False)
def plot_clone_tree(
    result,
    *,
    clone_states=None,
    show_events: bool = True,
    max_branch_events: int = 2,
    show_clades: bool = True,
    show_edge_labels: bool = True,
    min_branch_length: float = 0.35,
    ax=None,
):
    """Plot the inferred unrooted F81 clone tree.

    Parameters
    ----------
    result:
        ``CloneGroupingResult`` fitted with ``structure="tree"`` and at least
        two clones.
    clone_states:
        Optional ``CloneStateCallResult`` from ``result.call_clone_states()``.
        When ``show_events=True`` and ``clone_states`` is omitted, clone states
        are derived automatically from ``result`` if available.
    show_events:
        Annotate edges with the largest-span CN events cleanly separating each
        bipartition (capped at ``max_branch_events`` with a ``+N`` overflow).
    max_branch_events:
        Maximum number of event tags shown per branch before collapsing extras
        into ``(+N)`` (default ``2``).
    show_clades:
        Annotate clade-placed sparse barcodes (``status == "clade"``) onto
        their separating tree edge.
    show_edge_labels:
        Display expected CN segment transitions (``expected_events``) on edges.
    min_branch_length:
        Floor on rendered branch length so short edges remain legible.
    ax:
        Optional Matplotlib ``Axes`` to draw into.
    """
    edges_df = result.tree_edges_table()
    if edges_df.empty:
        raise ValueError(
            "clone tree plotting requires a tree grouping with at least two clones"
        )
    if max_branch_events < 0:
        raise ValueError("max_branch_events must be nonnegative")

    if show_events and clone_states is None and hasattr(result, "call_clone_states"):
        try:
            clone_states = result.call_clone_states()
        except Exception:
            clone_states = None

    groups_df = result.groups_table()
    adj, observed = _tree_adjacency(edges_df)
    observed_clones = {n for n, is_obs in observed.items() if is_obs}
    has_steiner = any(not is_obs for is_obs in observed.values())
    event_labels = (
        _branch_event_labels(edges_df, clone_states, observed_clones)
        if show_events and max_branch_events > 0
        else {}
    )
    has_any_events = any(bool(v) for v in event_labels.values())
    max_ev = float(edges_df["expected_events"].max()) if len(edges_df) else 1.0
    min_frac = 0.72 if len(observed_clones) >= 6 else 0.56
    eff_min_branch = (
        max(float(min_branch_length), min_frac * max_ev)
        if (has_any_events and show_edge_labels)
        else float(min_branch_length)
    )
    pos, _ = _equal_angle_layout(adj, observed, min_branch_length=eff_min_branch)

    clone_stats: dict[int, tuple[int, int]] = {}
    for cid in sorted(observed_clones):
        sub = groups_df[groups_df["group"] == cid]
        clone_stats[cid] = (int(len(sub)), int(sub["cells"].sum()))

    clade_barcodes: dict[tuple[int, ...], list[tuple[str, int]]] = defaultdict(list)
    abstained_rows = []
    if "status" in groups_df.columns:
        for row in groups_df.itertuples(index=False):
            bc_lbl = str(getattr(row, "barcode_id", row.barcode))
            if row.status == "clade":
                cl = _parse_clade(row.clade)
                if cl is not None and len(cl) > 1:
                    clade_barcodes[cl].append((bc_lbl, int(row.cells)))
            elif row.status == "abstained":
                abstained_rows.append((bc_lbl, int(row.cells)))

    created_fig = ax is None
    if created_fig:
        if len(observed_clones) == 2 and not has_steiner:
            fig_w, fig_h = 7.4, 3.2
        elif len(observed_clones) <= 4:
            fig_w, fig_h = 7.6, 5.8
        elif len(observed_clones) <= 5:
            fig_w, fig_h = 8.8, 6.8
        else:
            fig_w, fig_h = 10.6, 7.8
        fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)
    else:
        fig = ax.figure

    coords = np.vstack(list(pos.values()))
    span_x = float(np.ptp(coords[:, 0])) if len(coords) > 1 else 1.0
    span_y = float(np.ptp(coords[:, 1])) if len(coords) > 1 else 1.0
    scale = max(span_x, span_y, 1.0)
    centroid = coords.mean(axis=0)

    # 1. Draw tree edges and edge labels
    edge_color = "#334155"
    for row in edges_df.itertuples(index=False):
        u, v = int(row.parent), int(row.child)
        if u not in pos or v not in pos:
            continue
        p_u, p_v = pos[u], pos[v]
        ax.plot(
            [p_u[0], p_v[0]],
            [p_u[1], p_v[1]],
            color=edge_color,
            linewidth=2.2,
            solid_capstyle="round",
            zorder=2,
        )
        if show_edge_labels:
            mid = 0.5 * (p_u + p_v)
            ev_val = float(row.expected_events)
            key = (min(u, v), max(u, v))
            tags = event_labels.get(key) or []
            if tags:
                shown = list(tags[:max_branch_events])
                extra = len(tags) - len(shown)
                if extra > 0:
                    shown[-1] = f"{shown[-1]} (+{extra})"
                text = "\n".join([f"{ev_val:.1f} ev", *shown])
                box_edge = "#cbd5e1"
                box_pad = 0.25
            else:
                text = f"{ev_val:.1f} ev"
                box_edge = "none"
                box_pad = 0.18
            ax.text(
                mid[0],
                mid[1],
                text,
                fontsize=7.6 if tags else 8.0,
                color="#334155",
                ha="center",
                va="center",
                bbox=dict(
                    boxstyle=f"round,pad={box_pad}",
                    facecolor="white",
                    edgecolor=box_edge,
                    linewidth=0.8,
                    alpha=0.96,
                ),
                zorder=4,
            )

    # 2. Annotate clade-placed sparse barcodes on their separating edge
    has_clade_annotations = False
    clade_avoid_by_node: dict[int, list[np.ndarray]] = defaultdict(list)
    extra_bounds: list[np.ndarray] = []
    if show_clades and clade_barcodes:
        bipartitions = _edge_bipartition_map(edges_df, observed_clones)
        for clade, items in sorted(clade_barcodes.items()):
            edge_info = bipartitions.get(clade)
            if edge_info is None:
                continue
            has_clade_annotations = True
            u, v, _ = edge_info
            p_u, p_v = pos[u], pos[v]
            anchor = 0.5 * (p_u + p_v)
            dv = p_v - p_u
            norm = float(np.hypot(dv[0], dv[1])) or 1.0
            perp = np.array([-dv[1] / norm, dv[0] / norm])
            # Choose the perpendicular side with larger clearance from other nodes
            other_pts = [pt for nid, pt in pos.items() if nid not in (u, v)]
            cand_a = anchor + 0.16 * scale * perp
            cand_b = anchor - 0.16 * scale * perp
            if other_pts:
                clear_a = min(float(np.linalg.norm(cand_a - pt)) for pt in other_pts)
                clear_b = min(float(np.linalg.norm(cand_b - pt)) for pt in other_pts)
                if clear_b > clear_a:
                    perp = -perp
            elif np.dot(perp, anchor - centroid) > 0:
                perp = -perp
            tip = anchor + 0.16 * scale * perp
            clade_avoid_by_node[u].append(tip)
            clade_avoid_by_node[v].append(tip)
            extra_bounds.append(tip)
            ax.plot(
                [anchor[0], tip[0]],
                [anchor[1], tip[1]],
                color="#d97706",
                linewidth=1.6,
                linestyle="--",
                zorder=3,
            )
            ax.scatter(
                [tip[0]],
                [tip[1]],
                s=52,
                marker="D",
                facecolor="#fef3c7",
                edgecolor="#d97706",
                linewidth=1.4,
                zorder=5,
            )
            clade_str = "{" + ", ".join(f"G{c}" for c in clade) + "}"
            if len(items) <= 2:
                bc_str = ", ".join(f"{b} ({n})" for b, n in items)
            else:
                tot_cells = sum(n for _, n in items)
                bc_str = f"{len(items)} barcodes ({tot_cells} cells)"
            ha = "left" if perp[0] >= 0 else "right"
            va = "bottom" if perp[1] >= 0 else "top"
            ax.text(
                tip[0] + 0.025 * scale * (1 if perp[0] >= 0 else -1),
                tip[1] + 0.02 * scale * (1 if perp[1] >= 0 else -1),
                f"{bc_str}\nclade {clade_str}",
                fontsize=7.9,
                color="#92400e",
                ha=ha,
                va=va,
                bbox=dict(
                    boxstyle="round,pad=0.25",
                    facecolor="#fffbeb",
                    edgecolor="#f59e0b",
                    linewidth=0.85,
                ),
                zorder=6,
            )

    # 3. Draw nodes (Steiner junctions + observed clones)
    max_cells = max((c for _, c in clone_stats.values()), default=1)
    for node, p in pos.items():
        if not observed.get(node, False):
            ax.scatter(
                [p[0]],
                [p[1]],
                s=65,
                facecolor="white",
                edgecolor="#475569",
                linewidth=1.8,
                zorder=5,
            )
            continue

        n_bc, n_cells = clone_stats.get(node, (0, 0))
        size = 380.0 + 380.0 * math.sqrt(max(n_cells, 1) / max(max_cells, 1))
        ax.scatter(
            [p[0]],
            [p[1]],
            s=size,
            facecolor="#1b6f72",
            edgecolor="#0f3d3e",
            linewidth=1.8,
            zorder=6,
        )
        ax.text(
            p[0],
            p[1],
            f"G{node}",
            fontsize=9.5,
            fontweight="bold",
            color="white",
            ha="center",
            va="center",
            zorder=7,
        )

        # Place barcode/cell summary along the widest open gap avoiding edges & clade callouts
        gap_ang = _widest_gap_angle(
            node, pos, adj, extra_points=clade_avoid_by_node.get(node)
        )
        is_leaf = len(adj[node]) == 1
        offset = (0.095 if is_leaf else 0.085) * scale
        lx = p[0] + offset * math.cos(gap_ang)
        ly = p[1] + offset * math.sin(gap_ang)
        cos_a = math.cos(gap_ang)
        sin_a = math.sin(gap_ang)
        ha = "left" if cos_a > 0.15 else ("right" if cos_a < -0.15 else "center")
        va = "bottom" if sin_a > 0.15 else ("top" if sin_a < -0.15 else "center")
        cell_word = "cells" if n_cells != 1 else "cell"
        ax.text(
            lx,
            ly,
            f"{n_bc} bc · {n_cells} {cell_word}",
            fontsize=8.5,
            color="#0f172a",
            fontweight="normal",
            ha=ha,
            va=va,
            zorder=7,
        )

    all_pts = np.vstack([coords, *extra_bounds]) if extra_bounds else coords
    pad_x = 0.34 * scale
    pad_y = (0.24 if (len(observed_clones) == 2 and not has_steiner) else 0.32) * scale
    ax.set_xlim(float(all_pts[:, 0].min()) - pad_x, float(all_pts[:, 0].max()) + pad_x)
    ax.set_ylim(float(all_pts[:, 1].min()) - pad_y, float(all_pts[:, 1].max()) + pad_y)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#1b6f72",
            markeredgecolor="#0f3d3e",
            markersize=9,
            label="Observed clone",
        ),
    ]
    if has_steiner:
        handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="white",
                markeredgecolor="#475569",
                markeredgewidth=1.6,
                markersize=6.5,
                label="Inferred ancestor",
            )
        )
    if has_clade_annotations:
        handles.append(
            Line2D(
                [0],
                [0],
                marker="D",
                color="#d97706",
                linestyle="--",
                markerfacecolor="#fef3c7",
                markeredgecolor="#d97706",
                markersize=6.5,
                label="Clade-placed barcode",
            )
        )
    ax.legend(
        handles=handles,
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#e2e8f0",
        fontsize=8.2,
    )

    total_bc = len(groups_df)
    total_cells = int(groups_df["cells"].sum())
    title = (
        f"Unrooted F81 clone tree · {result.kind} evidence · "
        f"{len(observed_clones)} clones · {total_bc} barcodes ({total_cells:,} cells)"
    )
    ax.set_title(title, fontsize=11.5, fontweight="bold", color="#0f172a", pad=10)

    footer_parts = [
        "Branch lengths scaled by expected segment CN transitions (ev)"
        if has_any_events
        else "Branch lengths proportional to expected segment CN transitions (ev)"
    ]
    if abstained_rows:
        ab_cells = sum(n for _, n in abstained_rows)
        footer_parts.append(
            f"Abstained: {len(abstained_rows)} barcode{'s' if len(abstained_rows) != 1 else ''} ({ab_cells} cells)"
        )
    if created_fig:
        fig.text(
            0.5,
            0.01,
            "  ·  ".join(footer_parts),
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#64748b",
        )
    return fig
