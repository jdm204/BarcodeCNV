"""Post-fit clone-tree diagnostics, edge allele support, and edge contraction."""

import logging
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from ..calling.depth_controls import DepthOptions
from ..core.genome import normalize_chromosome
from ..core.numerics.quadrature_rules import (
    as_kernel_offset_log_weights,
    region_offset_log_weights,
)
from .clone_tree import (
    _reorder_partition_and_tree,
    build_tree_adj,
    build_tree_edges_df,
    score_tree_vb,
    tree_clade_placement,
    tree_edge_component,
)
from .clone_tree import (
    tree_partition_prior as _partition_prior,
)
from .grouping_result import (
    CloneGroupingResult,
    DualCloneGroupingResult,
)
from .segment_evidence import (
    ALLELE_SUPPORT_LOG_BF_THRESHOLD,
    AssembledEvidence,
    _estimate_reference_alpha,
    classify_allele_log_bf,
    compute_edge_segment_allele_log_bf,
    pack_stage2_segment_evidence,
)
from .shared_phase import score_fixed_tree

LOG = logging.getLogger("barcodecnv")


def _placement_metadata(placements: pd.DataFrame, fit: dict, seg_sub_prob) -> dict:
    """Common per-barcode placement and segment subclonal metadata fields."""
    return {
        "objective": float(fit["score"]),
        "n_groups": int(fit["k"]),
        "fit_groups": placements["fit_group"].tolist(),
        "credible_groups": [list(c) for c in placements["credible_groups"]],
        "clades": [list(c) for c in placements["clade"]],
        "placement_status": placements["status"].tolist(),
        "log_margins": [
            None if pd.isna(v) else float(v) for v in placements["log_margin"]
        ],
        "clade_log_margins": [
            None if pd.isna(v) else float(v) for v in placements["clade_log_margin"]
        ],
        "subclonal_segments": int((fit["w"] > 0.5).sum()),
        "segment_subclonal_probability": [
            None if pd.isna(v) else float(v) for v in seg_sub_prob
        ],
    }


def _serialize_tree_edges(tree_edges: pd.DataFrame) -> list[dict]:
    """Convert tree_edges DataFrame to JSON-safe records (no NaN / pd.NA)."""
    rows = []
    for rec in tree_edges.to_dict(orient="records"):
        clean = {}
        for k, v in rec.items():
            if pd.isna(v):
                clean[k] = None
            elif isinstance(v, (float, np.floating)):
                clean[k] = None if not np.isfinite(v) else float(v)
            elif isinstance(v, np.integer):
                clean[k] = int(v)
            elif isinstance(v, np.bool_):
                clean[k] = bool(v)
            else:
                clean[k] = v
        rows.append(clean)
    return rows


def _annotate_tree_edge_allele_support(
    tree_edges: pd.DataFrame | None,
    fit: dict,
    evidence: AssembledEvidence,
    ll_grid: np.ndarray,
    state_prior: np.ndarray,
    *,
    threshold: float = ALLELE_SUPPORT_LOG_BF_THRESHOLD,
) -> pd.DataFrame | None:
    """Add per-edge allele-only support across differing segments for each tree split."""
    if tree_edges is None:
        return None
    out = tree_edges.copy()
    if out.empty:
        out["n_diff_segments"] = pd.Series(dtype="int64")
        out["n_supported_segments"] = pd.Series(dtype="Int64")
        out["n_rna_only_segments"] = pd.Series(dtype="Int64")
        out["n_opposed_segments"] = pd.Series(dtype="Int64")
        out["allele_log_bf"] = pd.Series(dtype="float64")
        out["allele_support"] = pd.Series(dtype="object")
        return out

    k_cnt = int(fit["k"])
    n_nodes = int(fit["n_nodes"])
    z = np.asarray(fit["z"], dtype=int)
    var_idx = np.flatnonzero(np.asarray(fit["w"], dtype=float) > 0.5)
    lp = np.log(np.asarray(state_prior, dtype=float))
    mu_lw = np.asarray(evidence.mu_log_w, dtype=float)
    dual = bool(evidence.channels.dual)
    af_ll = evidence.channels.grid.alleles

    # Reuse F81 BP messages from fit (or compute them when a minimal fit dict is passed)
    bp = fit.get("bp")
    if bp is not None:
        _, _, root, up, down, _, _, _ = bp
    else:
        from ..core.numerics.clone_tree_kernels import f81_bp_step
        from ..core.numerics.tree_scoring import postorder_arrays

        q_count, _, r_count, s_count = ll_grid.shape
        pooled = np.zeros((q_count, r_count, k_cnt, s_count), dtype=np.float64)
        for c in range(k_cnt):
            pooled[:, :, c, :] = ll_grid[:, z == c, :, :].sum(axis=1)
        e_p, e_c, root = postorder_arrays(fit["edges"], n_nodes)
        eps = np.asarray(fit.get("eps", np.full(len(e_p), 0.02)), dtype=np.float64)
        eps = np.clip(eps, 1e-6, 1.0 - 1e-6)
        _, _, _, _, up, down, _ = f81_bp_step(
            pooled,
            as_kernel_offset_log_weights(mu_lw, r_count),
            lp,
            e_p,
            e_c,
            n_nodes,
            root,
            np.log(eps),
            np.log(1.0 - eps),
        )

    # Exact F81 marginal MAP state at every tree node (observed + Steiner) per variable segment
    node_post = up + down  # (N, Q, R, S)
    seg_node_states: dict[int, np.ndarray] = {}
    for r in var_idx:
        mu_r = region_offset_log_weights(mu_lw, r)
        root_lq = logsumexp(node_post[root, :, r, :], axis=1) + mu_r
        q_best = int(np.argmax(root_lq))
        seg_node_states[int(r)] = np.argmax(node_post[:, q_best, r, :], axis=1)

    # Build undirected adjacency sets on 0-based tree nodes (0..k-1 are observed clones)
    adj = build_tree_adj(fit["edges"], n_nodes)

    n_diffs: list[int] = []
    n_sups: list = []
    n_rnas: list = []
    n_opps: list = []
    al_bfs: list[float] = []
    al_sups: list[str] = []

    for row in out.itertuples(index=False):
        u = int(row.parent) - 1
        v = int(row.child) - 1
        seen = tree_edge_component(adj, u, v)
        side_u = [c for c in seen if c < k_cnt]
        side_v = [c for c in range(k_cnt) if c not in seen]

        n_diff = 0
        n_sup = 0
        n_rna = 0
        n_opp = 0
        total_daf = 0.0
        if side_u and side_v and seg_node_states:
            for r, node_s in seg_node_states.items():
                s_u = int(node_s[u])
                s_v = int(node_s[v])
                if s_u != s_v:
                    n_diff += 1
                    if dual:
                        clones_u = [
                            c for c in side_u if int(node_s[c]) == s_u
                        ] or side_u
                        clones_v = [
                            c for c in side_v if int(node_s[c]) == s_v
                        ] or side_v
                        b_u = np.isin(z, clones_u)
                        b_v = np.isin(z, clones_v)
                        daf = compute_edge_segment_allele_log_bf(
                            af_ll, b_u, b_v, r, s_u, s_v
                        )
                        total_daf += daf
                        status = classify_allele_log_bf(daf, threshold=threshold)
                        if status == "allele_supported":
                            n_sup += 1
                        elif status == "allele_opposed":
                            n_opp += 1
                        else:
                            n_rna += 1

        n_diffs.append(n_diff)
        if not dual:
            n_sups.append(pd.NA)
            n_rnas.append(pd.NA)
            n_opps.append(pd.NA)
            al_bfs.append(np.nan)
            al_sups.append("counts_only")
        else:
            n_sups.append(n_sup)
            n_rnas.append(n_rna)
            n_opps.append(n_opp)
            al_bfs.append(round(total_daf, 4))
            if total_daf >= threshold or (n_sup >= 2 and n_sup > n_opp):
                al_sups.append("allele_supported")
            elif total_daf <= -threshold and n_sup == 0:
                al_sups.append("allele_opposed")
            else:
                al_sups.append("rna_only")

    out["n_diff_segments"] = n_diffs
    out["n_supported_segments"] = pd.array(n_sups, dtype="Int64")
    out["n_rna_only_segments"] = pd.array(n_rnas, dtype="Int64")
    out["n_opposed_segments"] = pd.array(n_opps, dtype="Int64")
    out["allele_log_bf"] = al_bfs
    out["allele_support"] = al_sups
    return out


def _compute_cohort_diagnostics(
    calls,
    evidence,
    ll_grid,
    state_prior,
    fit,
    bc_offset,
    *,
    using_self_ref: bool,
    threads: int,
    tree_edges: pd.DataFrame | None = None,
) -> dict:
    """Lightweight post-grouping diagnostics for cell-type skew and RNA-only splits."""
    max_abs_offset = float(np.max(np.abs(bc_offset))) if len(bc_offset) else 0.0
    diag_calls = calls
    calls_meta = getattr(calls, "metadata", None) or {}
    if using_self_ref and calls_meta.get("self_reference_clonal_debiased"):
        try:
            from .clonal_anchors import apply_clonal_self_ref_anchors

            unanchored, _, _ = apply_clonal_self_ref_anchors(calls, [])
            if unanchored is not None:
                diag_calls = unanchored
        except Exception:
            diag_calls = calls
    try:
        alpha_p05 = float(
            _estimate_reference_alpha(
                diag_calls.prepared.bundle,
                diag_calls.model,
                None,
                depth_opts=DepthOptions(0.05, likelihood_threads=threads),
                center_offset=not using_self_ref,
            )
        )
    except Exception:
        alpha_p05 = float("nan")
    expr_het_warn = bool(
        (np.isfinite(alpha_p05) and alpha_p05 > 0.08) or max_abs_offset > 0.35
    )

    diag: dict = {
        "alpha_p05": None if not np.isfinite(alpha_p05) else round(alpha_p05, 4),
        "max_abs_barcode_offset": round(max_abs_offset, 4),
        "expression_heterogeneity_warning": expr_het_warn,
    }

    var_idx = np.flatnonzero(np.asarray(fit["w"], dtype=float) > 0.5)
    if evidence.channels.dual and len(var_idx) > 0 and int(fit["k"]) > 1:
        af_ll = evidence.channels.grid.alleles
        mu_lw = evidence.mu_log_w
        lp = np.log(np.asarray(state_prior, dtype=float))
        z = np.asarray(fit["z"], dtype=int)
        k_cnt = int(fit["k"])
        n_sup = 0
        n_opp = 0
        n_rna_only = 0
        for r in var_idx:
            pooled = np.stack(
                [ll_grid[:, z == c, r, :].sum(axis=1) for c in range(k_cnt)],
                axis=1,
            )
            lind_q = logsumexp(pooled + lp[None, None, :], axis=2).sum(axis=1)
            mu_r = region_offset_log_weights(mu_lw, r)
            q_best = int(np.argmax(lind_q + mu_r))
            # Compare allele likelihood under the fitted group states against
            # the best single common allele state on the same barcodes so shared
            # clonal allelic imbalance earns zero credit for separating clones.
            assigned = (z >= 0) & (z < k_cnt)
            af_split = 0.0
            for c in range(k_cnt):
                s_c = int(np.argmax(pooled[q_best, c] + lp))
                af_split += float(af_ll[z == c, r, s_c].sum())
            af_common = (
                float(np.max(af_ll[assigned, r, :].sum(axis=0)))
                if np.any(assigned)
                else 0.0
            )
            d_af = af_split - af_common
            status = classify_allele_log_bf(d_af)
            if status == "allele_supported":
                n_sup += 1
            elif status == "allele_opposed":
                n_opp += 1
            else:
                n_rna_only += 1
        n_var = int(len(var_idx))
        sup_frac = float(n_sup / n_var)
        rna_only_warn = bool(n_var >= 5 and sup_frac < 0.25)
        diag["channel_concordance"] = {
            "n_variable_segments": n_var,
            "n_allele_supported": n_sup,
            "n_allele_opposed": n_opp,
            "n_rna_only": n_rna_only,
            "allele_supported_fraction": round(sup_frac, 4),
            "rna_only_warning": rna_only_warn,
        }
        if rna_only_warn:
            LOG.warning(
                "Only %d/%d (%.0f%%) variable segments have positive allelic support "
                "(dAF > 2; %d opposed, %d RNA-only); subclonal splits may reflect "
                "transcriptional/cell-type heterogeneity rather than true CNAs.",
                n_sup,
                n_var,
                100.0 * sup_frac,
                n_opp,
                n_rna_only,
            )

    if (
        tree_edges is not None
        and not tree_edges.empty
        and "allele_support" in tree_edges.columns
        and evidence.channels.dual
    ):
        sup_s = tree_edges["allele_support"]
        n_edges = int(len(tree_edges))
        n_sup_e = int((sup_s == "allele_supported").sum())
        n_opp_e = int((sup_s == "allele_opposed").sum())
        n_rna_e = int((sup_s == "rna_only").sum())
        diag["edge_concordance"] = {
            "n_edges": n_edges,
            "n_allele_supported_edges": n_sup_e,
            "n_allele_opposed_edges": n_opp_e,
            "n_rna_only_edges": n_rna_e,
            "rna_only_or_opposed_edge_fraction": round(
                float((n_rna_e + n_opp_e) / n_edges), 4
            ),
        }

    if expr_het_warn:
        LOG.warning(
            "Elevated cohort expression heterogeneity detected (alpha_p05=%s, "
            "max|barcode_offset|=%.3f); inspect for cell-type or library-composition skew.",
            f"{alpha_p05:.3f}" if np.isfinite(alpha_p05) else "nan",
            max_abs_offset,
        )
    return diag


_VALID_DROP_EDGE_STATUSES = frozenset({"rna_only", "allele_opposed"})


def _contract_tree_edges(
    z: np.ndarray,
    edges: list[tuple[int, int]],
    n_nodes: int,
    drop_mask: list[bool],
) -> tuple[np.ndarray, list[tuple[int, int]], int]:
    """Contract marked edges in an unrooted clone tree (0-based node IDs)."""
    k_old = int(np.max(z)) + 1
    parent = list(range(n_nodes))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for (u, v), drop in zip(edges, drop_mask):
        if drop:
            union(int(u), int(v))

    comp_members: dict[int, list[int]] = {}
    for node in range(n_nodes):
        comp_members.setdefault(find(node), []).append(node)

    obs_roots = sorted(
        r for r, mems in comp_members.items() if any(m < k_old for m in mems)
    )
    steiner_roots = sorted(
        r for r, mems in comp_members.items() if all(m >= k_old for m in mems)
    )
    comp_to_new: dict[int, int] = {}
    for new_id, r in enumerate(obs_roots):
        comp_to_new[r] = new_id
    k_new = len(obs_roots)
    for offset, r in enumerate(steiner_roots):
        comp_to_new[r] = k_new + offset
    n_tmp = k_new + len(steiner_roots)

    z_new = np.array([comp_to_new[find(int(c))] for c in z], dtype=np.int64)
    if k_new <= 1:
        return z_new, [], 1

    seen_e: set[tuple[int, int]] = set()
    kept_edges: list[tuple[int, int]] = []
    for (u, v), drop in zip(edges, drop_mask):
        if drop:
            continue
        nu = comp_to_new[find(int(u))]
        nv = comp_to_new[find(int(v))]
        if nu == nv:
            continue
        key = (min(nu, nv), max(nu, nv))
        if key not in seen_e:
            seen_e.add(key)
            kept_edges.append((nu, nv))

    return _reorder_partition_and_tree(z_new, kept_edges, n_tmp)


def _gene_islands_equal(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if set(a.keys()) != set(b.keys()):
        return False
    for ch in a:
        sa, ea = a[ch]
        sb, eb = b[ch]
        if not (np.array_equal(sa, sb) and np.array_equal(ea, eb)):
            return False
    return True


def _validate_collapse_inputs(
    result: CloneGroupingResult,
    min_allele_log_bf: float,
    drop_statuses: tuple[str, ...] | None,
    genes,
) -> set[str] | None:
    """Validate tree contraction inputs and optional gene annotations."""
    if not isinstance(result, CloneGroupingResult):
        raise TypeError("collapse_unsupported_edges requires CloneGroupingResult")
    if result.calls.kind != "dual":
        raise ValueError(
            "collapse_unsupported_edges requires dual evidence (allele counts)."
        )
    if result.metadata.get("structure", "tree") != "tree":
        raise ValueError(
            "collapse_unsupported_edges requires a tree-structured grouping (structure='tree')."
        )
    if drop_statuses is not None:
        drop_set = {str(s) for s in drop_statuses}
        if not drop_set or not drop_set.issubset(_VALID_DROP_EDGE_STATUSES):
            raise ValueError(
                f"drop_statuses must be a non-empty subset of "
                f"{sorted(_VALID_DROP_EDGE_STATUSES)}, got {drop_statuses!r}"
            )
    else:
        drop_set = None
        if isinstance(min_allele_log_bf, (bool, np.bool_)) or not np.isfinite(
            float(min_allele_log_bf)
        ):
            raise ValueError(
                f"min_allele_log_bf must be a finite number, got {min_allele_log_bf!r}"
            )

    if genes is not None:
        from .segment_evidence import _calls_genome, _load_gene_islands

        override_islands = _load_gene_islands(
            genes, require_spans=False, genome=_calls_genome(result.calls)
        )
        has_fitted_islands = (
            getattr(result, "gene_islands", None) is not None
            or result.metadata.get("locus_units") == "markers"
        )
        if (
            override_islands is not None
            and has_fitted_islands
            and not _gene_islands_equal(
                override_islands, getattr(result, "gene_islands", None)
            )
        ):
            raise ValueError(
                "genes annotation differs from the gene islands used to fit this "
                "grouping; refit with group_clones(..., genes=...) or "
                "infer(..., genes=...) before contracting edges."
            )
    return drop_set


def _is_edge_dropped(row, drop_set: set[str] | None, min_allele_log_bf: float) -> bool:
    """Return True if edge row fails the allelic support contraction criterion."""
    if drop_set is not None:
        return str(row.allele_support) in drop_set
    bf = row.allele_log_bf
    return (
        bf is None or not np.isfinite(float(bf)) or float(bf) < float(min_allele_log_bf)
    )


def _run_contraction_passes(
    z: np.ndarray,
    edges_df: pd.DataFrame,
    n_nodes: int,
    ll_grid: np.ndarray,
    mu_log_w: np.ndarray,
    lp: np.ndarray,
    state_prior: np.ndarray,
    evidence: AssembledEvidence,
    drop_set: set[str] | None,
    min_allele_log_bf: float,
    a: float,
    b: float,
    conc: float,
    size_w: float,
):
    """Iteratively contract unsupported tree edges and re-score VB branch lengths."""
    total_collapsed = 0
    n_passes = 0
    max_passes = len(edges_df) + 1
    cur_edges_df = edges_df
    fit: dict = {}

    while n_passes < max_passes:
        drop_mask = [
            _is_edge_dropped(r, drop_set, min_allele_log_bf)
            for r in cur_edges_df.itertuples(index=False)
        ]
        if not any(drop_mask):
            break
        n_passes += 1
        total_collapsed += sum(drop_mask)
        # Align edge pairs strictly with cur_edges_df row order (postorder from
        # build_tree_edges_df) rather than preorder `edges` from normalize_tree.
        df_edges = [
            (int(r.parent) - 1, int(r.child) - 1)
            for r in cur_edges_df.itertuples(index=False)
        ]
        z, edges, n_nodes = _contract_tree_edges(z, df_edges, n_nodes, drop_mask)
        elbo, eps, m_hat, seg_l0, seg_ltree, seg_sub_prob, bp = score_tree_vb(
            ll_grid,
            mu_log_w,
            lp,
            z,
            edges,
            n_nodes,
            alpha_prior=a,
            beta_prior=b,
        )
        score = float(elbo + _partition_prior(z, conc, size_w))
        k_cur = int(z.max()) + 1
        raw_edges_df = build_tree_edges_df(bp, k_cur, m_hat, eps)
        fit = dict(
            z=z,
            k=k_cur,
            edges=edges,
            n_nodes=n_nodes,
            score=score,
            elbo=float(elbo),
            eps=eps,
            m_hat=m_hat,
            l0=seg_l0,
            l1=seg_ltree,
            w=seg_sub_prob,
            bp=bp,
            tree_edges=raw_edges_df,
        )
        cur_edges_df = _annotate_tree_edge_allele_support(
            raw_edges_df, fit, evidence, ll_grid, state_prior
        )
        if k_cur <= 1 or cur_edges_df.empty:
            break

    return fit, cur_edges_df, total_collapsed, n_passes


def collapse_unsupported_edges(
    result: CloneGroupingResult,
    *,
    min_allele_log_bf: float = 2.0,
    drop_statuses: tuple[str, ...] | None = None,
    genes=None,
    out=None,
) -> CloneGroupingResult:
    """Opt-in allele-corroborated tree contraction for dual-mode clone groupings.

    Iteratively contracts tree edges lacking allelic corroboration—either those
    with ``allele_log_bf < min_allele_log_bf`` (default ``2.0`` nats, collapsing
    both ``rna_only`` and ``allele_opposed`` splits) or those whose
    ``allele_support`` lies in ``drop_statuses`` (e.g. ``("allele_opposed",)``).
    Contracting an edge between an unobserved Steiner node and a single observed
    clone absorbs the Steiner node into that clone without merging observed
    clones; contracting an edge separating observed clones merges them. After
    contraction, Layer-2 F81 branch lengths, leave-one-out leaf/clade
    placements, per-edge allele support, and cohort diagnostics are re-evaluated
    on the contracted tree so every downstream table stays self-consistent.

    Notes
    -----
    This filter is strictly opt-in: balanced copy-number changes
    (``1+1 <-> 2+2``), SNP-sparse focal events, and amplicon-dosage splits atop
    clonal amplifications can legitimately produce low or negative per-edge
    allelic Bayes factors and will be collapsed when ``min_allele_log_bf`` is
    applied indiscriminately.
    """
    drop_set = _validate_collapse_inputs(
        result, min_allele_log_bf, drop_statuses, genes
    )

    edges_df = result._model_edges_table()
    fit_groups_meta = result.metadata.get("fit_groups")
    default_k = int(np.max(result.groups)) if len(result.groups) else 0
    k_before = (
        int(max(fit_groups_meta))
        if fit_groups_meta
        else int(result.metadata.get("n_groups", default_k))
    )
    n_edges_before = int(len(edges_df))

    def _make_collapse_meta(n_collapsed: int, k_after: int, n_passes: int) -> dict:
        return {
            "min_allele_log_bf": None
            if drop_set is not None
            else float(min_allele_log_bf),
            "drop_statuses": sorted(drop_set) if drop_set is not None else None,
            "n_edges_before": n_edges_before,
            "n_edges_collapsed": int(n_collapsed),
            "n_groups_before": int(k_before),
            "n_groups_after": int(k_after),
            "n_passes": int(n_passes),
        }

    def _unchanged_result(k_after: int):
        meta_copy = deepcopy(result.metadata)
        meta_copy["edge_collapse"] = _make_collapse_meta(0, k_after, 0)
        out_res = replace(result, metadata=meta_copy)
        if out is not None:
            out_res.save(out)
        return out_res

    if edges_df.empty or k_before <= 1:
        return _unchanged_result(max(k_before, 1))

    if (edges_df["allele_support"] == "unavailable").any():
        raise ValueError(
            "Tree edges lack allele_support annotations; re-run group_clones() first."
        )

    drop_mask = [
        _is_edge_dropped(r, drop_set, min_allele_log_bf)
        for r in edges_df.itertuples(index=False)
    ]
    if not any(drop_mask):
        return _unchanged_result(k_before)

    if not fit_groups_meta or len(fit_groups_meta) != len(result.groups):
        raise ValueError(
            "Grouping metadata is missing 'fit_groups'; cannot contract clone tree."
        )

    spec = result.model_spec()
    options = spec.options
    working_calls = result.calls
    all_segs = working_calls.segments
    barcodes = working_calls.barcodes
    b_count = len(barcodes)
    excluded = {normalize_chromosome(c) for c in options.exclude_chromosomes}
    included_mask = np.array(
        [normalize_chromosome(str(c)) not in excluded for c in all_segs.chromosome],
        dtype=bool,
    )
    included_indices = np.flatnonzero(included_mask)
    spec, evidence, ll_grid, mu_log_w, state_prior, _ = result._build_evidence_channels(
        working_calls, included_indices, genes=genes
    )
    islands = spec.gene_islands
    bc_offset = evidence.channels.bc_offset
    lp = np.log(state_prior)
    prior_opts = options.prior
    a = float(prior_opts.edge_prior_alpha)
    b = float(prior_opts.edge_prior_beta)
    conc = float(prior_opts.concentration)
    size_w = float(prior_opts.size_prior_weight)

    z = np.asarray(fit_groups_meta, dtype=np.int64) - 1
    edges = [
        (int(r.parent) - 1, int(r.child) - 1) for r in edges_df.itertuples(index=False)
    ]
    n_nodes = int(
        result.metadata.get(
            "tree_n_nodes",
            max((max(u, v) for u, v in edges), default=int(z.max())) + 1,
        )
    )

    fit, cur_edges_df, total_collapsed, n_passes = _run_contraction_passes(
        z,
        edges_df,
        n_nodes,
        ll_grid,
        mu_log_w,
        lp,
        state_prior,
        evidence,
        drop_set,
        min_allele_log_bf,
        a,
        b,
        conc,
        size_w,
    )

    phase = score_fixed_tree(evidence, fit, options)
    if phase:
        cur_edges_df = phase.annotate(cur_edges_df)
    placements = tree_clade_placement(
        ll_grid,
        mu_log_w,
        state_prior,
        fit,
        barcodes,
        scores_bk=phase.placements if phase else None,
        placement_odds=options.placement_odds,
        threads=options.threads,
    )
    groups = np.array(
        [0 if pd.isna(v) else int(v) for v in placements["group"]], dtype=int
    )
    cohort_diag = _compute_cohort_diagnostics(
        working_calls,
        evidence,
        ll_grid,
        state_prior,
        fit,
        bc_offset,
        using_self_ref=spec.using_self_ref,
        threads=options.threads,
        tree_edges=cur_edges_df,
    )

    seg_sub = np.full(len(all_segs), np.nan, dtype=float)
    seg_sub[included_indices] = fit["w"]

    meta = deepcopy(result.metadata)
    meta.pop("shared_phase", None)
    if phase:
        meta["shared_phase"] = phase.metadata(included_indices)
    meta.update(
        {
            "cohort_diagnostics": cohort_diag,
            **_placement_metadata(placements, fit, seg_sub),
            "resolved": int(np.sum(placements["group"].to_numpy() > 0)),
            "tree_n_nodes": int(fit["n_nodes"]),
            "tree_edges": _serialize_tree_edges(cur_edges_df),
            "edge_collapse": _make_collapse_meta(
                total_collapsed, int(fit["k"]), n_passes
            ),
        }
    )
    seg_ll_full, seg_off_full, off_w_full = pack_stage2_segment_evidence(
        ll_grid,
        mu_log_w,
        included_indices,
        len(all_segs),
        channels=evidence,
        metadata=meta,
    )
    out_res = DualCloneGroupingResult(
        calls=working_calls,
        groups=groups,
        method=result.method,
        support=np.full(b_count, np.nan),
        metadata=meta,
        clonal_profile=result.clonal_profile,
        segment_log_likelihoods=seg_ll_full,
        segment_offset_log_likelihoods=seg_off_full,
        segment_offset_log_weights=off_w_full,
        gene_islands=islands,
    )
    if out is not None:
        out_res.save(out)
    return out_res
