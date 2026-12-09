"""Conditional clone states and conflict diagnostics from original likelihoods."""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax

from ..core.cn_states import baseline_state_label
from ..stage_io import LoadableStage, write_snapshot
from .segment_evidence import (
    compute_state_allele_support,
    iter_fine_reference_offset_chunks,
    leave_one_clone_out_offset_weights,
    marginalize_offset_grid,
    offset_grid_fingerprint,
)

CLONE_COLUMNS = [
    "group",
    "region_id",
    "chromosome",
    "start",
    "end",
    "members",
    "state",
    "conditional_support",
    "informative_members",
    "log_bf_independent_vs_shared",
    "conflict_count",
    "conflicting_barcodes",
    "used_for_grouping",
    "allele_log_bf",
    "allele_support",
]
_LEGACY_CLONE_COLUMNS = CLONE_COLUMNS[:-2]
MEMBER_COLUMNS = [
    "barcode",
    "group",
    "region_id",
    "chromosome",
    "start",
    "end",
    "clone_state",
    "individual_state",
    "individual_support",
    "peer_state",
    "peer_support",
    "log_lr_against_clone",
    "leave_one_out_split_log_bf",
    "conflict",
    "used_for_grouping",
]


@dataclass(frozen=True, kw_only=True)
class CloneStateCallResult(LoadableStage):
    """A shared-state posterior conditional on a fixed partition, not new membership.

    Probabilities have clone × assessed interval × unordered state axes. Unassigned
    barcodes appear only in members_table. No barcode calls are overwritten.
    """

    original: object
    groups: np.ndarray
    probabilities: np.ndarray
    state_prior: np.ndarray
    clone_metrics: pd.DataFrame
    member_metrics: pd.DataFrame
    metadata: dict

    def __post_init__(self):
        from .grouping_result import CloneGroupingResult

        if not isinstance(self.original, CloneGroupingResult):
            raise TypeError("clone states require a grouping result")
        e = self.original.calls.assess_regions()
        groups = np.array(self.groups, copy=True)
        p = np.array(self.probabilities, dtype=float, copy=True)
        prior = np.array(self.state_prior, dtype=float, copy=True)
        if (
            not np.array_equal(groups, sorted(set(self.original.groups) - {0}))
            or p.shape != (len(groups), len(e.starts), len(e.state_labels))
            or not np.isfinite(p).all()
            or np.any(p < 0)
            or not np.allclose(p.sum(-1), 1)
            or prior.shape != (len(e.state_labels),)
            or not np.isfinite(prior).all()
            or np.any(prior <= 0)
            or not np.isclose(prior.sum(), 1)
        ):
            raise ValueError("invalid clone-state axes or probabilities")
        for name, value in [
            ("groups", groups),
            ("probabilities", p),
            ("state_prior", prior),
        ]:
            value.flags.writeable = False
            object.__setattr__(self, name, value)
        for name, columns, expected in [
            ("clone_metrics", CLONE_COLUMNS, len(groups) * len(e.starts)),
            ("member_metrics", MEMBER_COLUMNS, len(e.barcodes) * len(e.starts)),
        ]:
            value = getattr(self, name)
            if (
                name == "clone_metrics"
                and isinstance(value, pd.DataFrame)
                and list(value.columns) == _LEGACY_CLONE_COLUMNS
                and len(value) == expected
            ):
                value = deepcopy(value)
                value["allele_log_bf"] = np.nan
                value["allele_support"] = "unavailable"
            if (
                not isinstance(value, pd.DataFrame)
                or list(value.columns) != columns
                or len(value) != expected
            ):
                raise ValueError("invalid clone-state diagnostic table")
            object.__setattr__(self, name, deepcopy(value))
        object.__setattr__(self, "metadata", deepcopy(self.metadata))

    @property
    def kind(self):
        return self.original.kind

    @property
    def state_labels(self):
        return self.original.calls.assess_regions().state_labels

    def table(self):
        return deepcopy(self.clone_metrics)

    def cohort_table(self):
        """Regional evidence conditional on the assigned clones and regional factors.

        "Common altered" requires every assigned clone to have the same altered
        genotype. Disagreement includes distinct altered genotypes. The log BFs
        compare normalized conditional hypotheses under the fitted state prior.
        """
        from ..core.numerics.cohort_root import category_log_masses

        e = self.original.calls.assess_regions()
        region = pd.DataFrame(
            {
                "region_id": [f"R{i + 1:03d}" for i in range(len(e.starts))],
                "chromosome": e.chromosomes,
                "start": e.starts,
                "end": e.ends,
            }
        )
        names = ("all_baseline", "common_altered", "different_genotypes")
        n = len(self.groups)
        eta = self.metadata.get("root_divergence")
        eta = 1.0 if eta is None else eta
        probabilities = np.full((len(region), 3), np.nan)
        clonal = np.full(len(region), np.nan)
        heterogeneous = clonal.copy()
        if n:
            ploidy = int(round(self.original.model_spec().baseline_ploidy))
            baseline_label = baseline_state_label(ploidy, dual=(self.kind == "dual"))
            labels, grid_ll, mu_w, _ = self.original.effective_segment_offset_grid()
            baseline = labels.index(baseline_label)
            m_q = np.stack(
                [
                    category_log_masses(
                        np.stack(
                            [
                                grid_ll[q, self.original.groups == g].sum(0)
                                for g in self.groups
                            ]
                        ),
                        self.state_prior,
                        eta,
                        baseline,
                    )
                    for q in range(grid_ll.shape[0])
                ],
                axis=0,
            )
            m = marginalize_offset_grid(m_q, mu_w)
            p = category_log_masses(
                np.zeros((n, 1, len(self.state_prior))), self.state_prior, eta, baseline
            )[0]
            probabilities = softmax(m, axis=1)
            common = np.logaddexp(m[:, 0], m[:, 1])
            with np.errstate(invalid="ignore"):
                clonal = (m[:, 1] - p[1]) - (m[:, 0] - p[0])
                if np.isfinite(p[2]):
                    heterogeneous = (m[:, 2] - p[2]) - (
                        common - np.logaddexp(p[0], p[1])
                    )
        for j, name in enumerate(names):
            region["p_" + name] = probabilities[:, j]
        region["log_bf_common_altered_vs_baseline"] = clonal
        region["log_bf_different_vs_common"] = heterogeneous
        region["assigned_clones"] = n
        if self.metadata.get("clonal_calls_suppressed"):
            # Under a cohort self-reference, clonal baseline vs. clonal altered
            # calls are unidentifiable; retain only subclonal heterogeneity columns.
            region["p_all_baseline"] = np.nan
            region["p_common_altered"] = np.nan
            region["log_bf_common_altered_vs_baseline"] = np.nan
        return region

    def members_table(self):
        return deepcopy(self.member_metrics)

    def conflicts_table(self):
        return (
            self.members_table()
            .loc[lambda t: t.conflict.astype(bool)]
            .reset_index(drop=True)
        )

    def plot(
        self,
        *,
        chromosome=None,
        barcode_labels=None,
        region_filter=None,
        layout="genome",
        exclude_mitochondrial=True,
    ):
        """Shared CN states, conditional support and local disagreement flags.

        ``layout="genome"`` (default) aligns segments to physical whole-genome
        chromosome coordinates matching ``plot_signals()`` and shows all nuclear
        assessed intervals by default (``region_filter="all"``).
        ``layout="regions"`` renders equal-width tiles for each selected interval
        (default ``region_filter="nonclonal"``) so narrow variable segments and
        their coordinate labels remain legible without overlap.
        """
        from ..plotting.clone_state_plotting import plot_clone_states

        return plot_clone_states(
            self,
            chromosome=chromosome,
            barcode_labels=barcode_labels,
            region_filter=region_filter,
            layout=layout,
            exclude_mitochondrial=exclude_mitochondrial,
        )

    def plot_ascn(self, *, group=None, barcode_labels=None):
        """Genome-wide major/minor copies, one linear-axis panel per clone."""
        from ..plotting.clone_state_plotting import plot_clone_ascn

        return plot_clone_ascn(self, group=group, barcode_labels=barcode_labels)

    def gene_table(self, genes, *, region_filter="all"):
        """Clone state and support per overlapping gene, including unmeasured genes."""
        from ..output import clone_genes

        return clone_genes(self, genes, region_filter=region_filter)

    def annotated_table(self, genes, *, region_filter="all"):
        """Clone/region calls with aligned gene-ID and symbol tuples and counts."""
        from ..output import annotated_clones

        return annotated_clones(self, genes, region_filter=region_filter)

    def save(self, out, *, genes=None, snapshot=True):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
        self.table().to_csv(out / "subclonal_states.tsv", sep="\t", index=False)
        self.members_table().to_csv(out / "member_evidence.tsv", sep="\t", index=False)
        self.conflicts_table().to_csv(out / "conflicts.tsv", sep="\t", index=False)
        self.cohort_table().to_csv(out / "cohort_evidence.tsv", sep="\t", index=False)
        if genes is not None:
            import json

            self.gene_table(genes).to_csv(
                out / "clone_gene_states.tsv", sep="\t", index=False
            )
            annotated = self.annotated_table(genes)
            for key in ("gene_ids", "gene_names"):
                annotated[key] = annotated[key].map(json.dumps)
            annotated.to_csv(out / "clone_regions_annotated.tsv", sep="\t", index=False)
        if snapshot:
            write_snapshot(self, out / "snapshot", "clone_states")
        return out


def _is_self_referenced_grouping(grouping) -> bool:
    meta = getattr(grouping, "metadata", None) or {}
    resolved = meta.get("resolved")
    ref_mode = (
        resolved.get("reference_mode_used") if isinstance(resolved, dict) else None
    ) or meta.get("reference_mode_used")
    if ref_mode in ("self_input", "self", "self_fallback"):
        return True
    if ref_mode == "external":
        return False
    is_self = getattr(grouping.calls, "is_self_referenced", None)
    if is_self is not None:
        return bool(is_self)
    if grouping.calls.prepared is None:
        return False
    from .segment_evidence import _is_self_referenced_prepared

    return _is_self_referenced_prepared(grouping.calls.prepared)


def _score_offset_grid_chunk(
    chunk_ll: np.ndarray,
    chunk_mu_w: np.ndarray,
    groups: np.ndarray,
    grouping_groups: np.ndarray,
    lp: np.ndarray,
    x_chunk: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Score clone, peer, conflict, and LOO-offset member quantities on a segment chunk.

    Parameters
    ----------
    chunk_ll : ndarray, shape ``(Q, B, R_c, S)``
    chunk_mu_w : ndarray, shape ``(Q,)`` or ``(Q, R_c)``
    groups : ndarray, shape ``(K,)``
    grouping_groups : ndarray, shape ``(B,)``
    lp : ndarray, shape ``(S,)``
    x_chunk : ndarray, shape ``(B, R_c, S)``
        Full-prior per-barcode marginal log-likelihoods used when there are no
        other clones to estimate a leave-one-clone-out regional offset (unassigned
        barcodes or single-clone partitions).
    """
    _, b_count, r_count, s_count = chunk_ll.shape
    k_count = len(groups)
    clone_post = np.empty((k_count, r_count, s_count), dtype=np.float64)
    clone_indep = np.full((k_count, r_count), np.nan, dtype=np.float64)
    member_own_ll = np.array(x_chunk, dtype=np.float64, copy=True)
    member_peer_post = np.full((b_count, r_count, s_count), np.nan, dtype=np.float64)
    member_gain = np.full((b_count, r_count), np.nan, dtype=np.float64)
    if r_count == 0 or k_count == 0:
        return clone_post, clone_indep, member_own_ll, member_peer_post, member_gain

    group_members = [np.flatnonzero(grouping_groups == int(g)) for g in groups]
    pooled_by_gi = [chunk_ll[:, ix, :, :].sum(axis=1) for ix in group_members]
    clone_marg_arr = np.stack(
        [logsumexp(pq + lp[None, None, :], axis=-1) for pq in pooled_by_gi], axis=0
    )

    for gi, g_int in enumerate(groups):
        ix = group_members[gi]
        pooled_q = pooled_by_gi[gi]  # (Q, R_c, S)
        w_other = leave_one_clone_out_offset_weights(
            clone_marg_arr, chunk_mu_w, gi
        )  # (Q, R_c)
        pooled_ll = logsumexp(pooled_q + w_other[:, :, None], axis=0)  # (R_c, S)
        weights = pooled_ll + lp[None, :]
        lse_weights = logsumexp(weights, axis=-1)  # (R_c,)
        if not np.isfinite(lse_weights).all():
            raise ValueError(
                f"no possible shared state for group {int(g_int)}; inspect original member evidence"
            )
        clone_post[gi] = softmax(weights, axis=-1)

        member_ll_q = chunk_ll[:, ix, :, :]  # (Q, n_g, R_c, S)
        member_marg_q = logsumexp(
            member_ll_q + lp[None, None, None, :], axis=-1
        )  # (Q, n_g, R_c)
        l_all_indep = logsumexp(w_other + member_marg_q.sum(axis=1), axis=0)  # (R_c,)
        clone_indep[gi] = l_all_indep - lse_weights

        if k_count > 1:
            # Explicit leave-one-clone-out regional offset marginal for each member:
            # learns only the regional offset from the other clones (holding out this
            # barcode's entire clone) and evaluates this barcode's own likelihood.
            own_ll_g = logsumexp(
                member_ll_q + w_other[:, None, :, None], axis=0
            )  # (n_g, R_c, S)
            member_own_ll[ix] = own_ll_g

        if len(ix) > 1:
            can_sub = bool(np.isfinite(pooled_q).all())
            for pos, i in enumerate(ix):
                if can_sub:
                    peers_q = pooled_q - chunk_ll[:, i, :, :]
                else:
                    peers = ix[ix != i]
                    peers_q = chunk_ll[:, peers, :, :].sum(axis=1)
                peers_ll = logsumexp(peers_q + w_other[:, :, None], axis=0)
                peer_log = peers_ll + lp[None, :]
                peer_log = peer_log - logsumexp(peer_log, axis=-1, keepdims=True)
                member_peer_post[i] = softmax(peer_log, axis=-1)
                l_indep_pair = logsumexp(
                    w_other
                    + logsumexp(peers_q + lp[None, None, :], axis=-1)
                    + member_marg_q[:, pos, :],
                    axis=0,
                )
                member_gain[i] = l_indep_pair - lse_weights

    return clone_post, clone_indep, member_own_ll, member_peer_post, member_gain


def _can_use_fine_offset_grid(grouping, e) -> bool:
    """Return True when ``grouping`` carries an unmodified selective-refinement grid."""
    if grouping.calls.prepared is None:
        return False
    off_ll = grouping.segment_offset_log_likelihoods
    off_w = grouping.segment_offset_log_weights
    if off_ll is None or off_w is None or np.asarray(off_w).ndim != 2:
        return False
    if len(grouping.calls.segments) != len(e.starts):
        return False
    expected_digest = grouping.metadata.get("segment_offset_grid_digest")
    if not isinstance(expected_digest, str) or not expected_digest:
        return False
    return expected_digest == offset_grid_fingerprint(off_ll, off_w)


def _compute_clone_and_member_scores(
    grouping,
    e,
    groups: np.ndarray,
    labels,
    grid_ll: np.ndarray,
    x: np.ndarray,
    mu_w: np.ndarray,
    lp: np.ndarray,
    spec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Compute clone/member LOO posteriors, using the fine uniform scan when available."""
    n_regions = len(e.starts)
    b_count = len(e.barcodes)
    s_count = len(labels)
    k_count = len(groups)
    clone_post = np.empty((k_count, n_regions, s_count), dtype=np.float64)
    clone_indep = np.full((k_count, n_regions), np.nan, dtype=np.float64)
    member_own_ll = np.array(x, dtype=np.float64, copy=True)
    member_peer_post = np.full((b_count, n_regions, s_count), np.nan, dtype=np.float64)
    member_gain = np.full((b_count, n_regions), np.nan, dtype=np.float64)

    if n_regions == 0 or k_count == 0:
        return (
            clone_post,
            clone_indep,
            member_own_ll,
            member_peer_post,
            member_gain,
            False,
        )

    used_fine = False
    scored_mask = np.zeros(n_regions, dtype=bool)
    if _can_use_fine_offset_grid(grouping, e):
        from .segment_evidence import _build_evidence_channels

        off_ll = np.asarray(grouping.segment_offset_log_likelihoods, dtype=np.float64)
        finite_seg = np.all(np.isfinite(off_ll), axis=(0, 1, 3))
        fine_idx = np.flatnonzero(finite_seg)
        if len(fine_idx):
            channels = _build_evidence_channels(
                grouping.calls,
                fine_idx,
                spec.gene_islands,
                spec.options,
                ploidy_grid=spec.ploidy_grid,
                bc_offset_override=spec.barcode_nuclear_offsets,
            )
            ch_labels = tuple(str(lbl) for lbl in channels["state_labels"])
            target_labels = tuple(str(lbl) for lbl in labels)
            if set(ch_labels) == set(target_labels):
                if ch_labels != target_labels:
                    idx_map = [ch_labels.index(lbl) for lbl in target_labels]
                    channels = dict(channels)
                    channels["state_labels"] = list(target_labels)
                    channels["af_ll"] = np.asarray(channels["af_ll"])[:, :, idx_map]
                    if "fold_inv" in channels:
                        channels["fold_inv"] = np.asarray(channels["fold_inv"])[idx_map]
                    if (
                        "hap_fold_inv" in channels
                        and channels["hap_fold_inv"] is not None
                    ):
                        channels["hap_fold_inv"] = np.asarray(channels["hap_fold_inv"])[
                            idx_map
                        ]
                for (
                    r0,
                    r1,
                    raw_c,
                    _,
                    lw_fine,
                ) in iter_fine_reference_offset_chunks(
                    channels, baseline_ploidy=spec.baseline_ploidy, chunk_size=16
                ):
                    used_fine = True
                    seg_ids = fine_idx[r0:r1]
                    cp_c, ci_c, own_c, peer_c, gain_c = _score_offset_grid_chunk(
                        raw_c,
                        lw_fine,
                        groups,
                        grouping.groups,
                        lp,
                        x[:, seg_ids, :],
                    )
                    clone_post[:, seg_ids, :] = cp_c
                    clone_indep[:, seg_ids] = ci_c
                    member_own_ll[:, seg_ids, :] = own_c
                    member_peer_post[:, seg_ids, :] = peer_c
                    member_gain[:, seg_ids] = gain_c
                    scored_mask[seg_ids] = True

    rem_idx = np.flatnonzero(~scored_mask)
    if len(rem_idx):
        rem_mu_w = mu_w[:, rem_idx] if np.asarray(mu_w).ndim == 2 else mu_w
        cp_r, ci_r, own_r, peer_r, gain_r = _score_offset_grid_chunk(
            grid_ll[:, :, rem_idx, :],
            rem_mu_w,
            groups,
            grouping.groups,
            lp,
            x[:, rem_idx, :],
        )
        clone_post[:, rem_idx, :] = cp_r
        clone_indep[:, rem_idx] = ci_r
        member_own_ll[:, rem_idx, :] = own_r
        member_peer_post[:, rem_idx, :] = peer_r
        member_gain[:, rem_idx] = gain_r

    return (
        clone_post,
        clone_indep,
        member_own_ll,
        member_peer_post,
        member_gain,
        used_fine,
    )


def _compute_assessed_region_mask(
    grouping,
    prob_arr: np.ndarray,
    groups: np.ndarray,
    n_regions: int,
    suppress_clonal: bool,
) -> list[bool]:
    """Determine per-region assessment status under self-reference clonal suppression."""
    seg_sub_prob = grouping.metadata.get("segment_subclonal_probability")
    if isinstance(seg_sub_prob, list) and len(seg_sub_prob) == n_regions:
        sub_probs = np.array(
            [np.nan if v is None else float(v) for v in seg_sub_prob], dtype=float
        )
    else:
        sub_probs = None
    winners = prob_arr.argmax(-1) if len(groups) else np.empty((0, n_regions), int)
    assessed_mask = []
    for r in range(n_regions):
        if not suppress_clonal:
            assessed_mask.append(True)
            continue
        if sub_probs is not None:
            assessed_mask.append(
                bool(np.isfinite(sub_probs[r]) and sub_probs[r] >= 0.5)
            )
        else:
            varies = len(set(winners[:, r])) > 1 if len(groups) > 1 else False
            assessed_mask.append(bool(varies))
    return assessed_mask


def _compute_dual_allele_support_grid(
    grouping, e, groups: np.ndarray, spec, baseline_label: str
):
    """Compute per-clone leave-one-island-out allelic support in dual mode."""
    af_ll = None
    af_loio_min = None
    af_idx: dict[str, int] = {}
    if grouping.kind == "dual" and len(grouping.calls.segments) == len(e.starts):
        grouping.calls._require_prepared("call_clone_states (dual)")
        from .segment_evidence import compute_allele_channel

        loio_groups = [np.flatnonzero(grouping.groups == g) for g in groups]
        af_labels, af_ll, af_loio_min = compute_allele_channel(
            grouping.calls,
            list(range(len(e.starts))),
            islands=spec.gene_islands,
            ase_nodes=int(spec.options.nuisance.ase_nodes),
            ase_outlier_probability=float(
                spec.options.nuisance.ase_outlier_probability
            ),
            gene_island_pad_bp=int(spec.options.nuisance.gene_island_pad_bp),
            threads=int(spec.options.threads),
            loio_groups=loio_groups,
            loio_baseline=baseline_label,
        )
        af_idx = {str(lbl): i for i, lbl in enumerate(af_labels)}
    return af_ll, af_loio_min, af_idx


def _build_clone_and_member_metric_rows(
    grouping,
    e,
    groups: np.ndarray,
    labels,
    grid_ll: np.ndarray,
    x: np.ndarray,
    mu_w: np.ndarray,
    lp: np.ndarray,
    post_by_group: dict,
    group_offset_w: dict[int, np.ndarray],
    assessed_mask: list[bool],
    haploid_mask: list[bool],
    conflict_bf: float,
    baseline_label: str,
    af_ll,
    af_loio_min,
    af_idx: dict[str, int],
    group_to_loio_idx: dict[int, int],
    *,
    precomputed: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    | None = None,
):
    """Compute per-member peer conflicts and per-clone state/allele-support rows."""
    from ..core.haploid import (
        aggregate_haploid_posterior,
        format_haploid_state_label,
    )

    haploid_label_indices_list: dict[str, list[int]] = {}
    for idx_s, raw_lbl in enumerate(labels):
        h_lbl = format_haploid_state_label(raw_lbl)
        haploid_label_indices_list.setdefault(h_lbl, []).append(idx_s)
    haploid_label_indices = {
        k: np.asarray(v, dtype=int) for k, v in haploid_label_indices_list.items()
    }

    def _pick_state_and_support(probs_vec, is_hap: bool) -> tuple[str, float]:
        if is_hap:
            lbl, sup, _ = aggregate_haploid_posterior(probs_vec, labels)
            return lbl, sup
        best_i = int(np.argmax(probs_vec))
        return str(labels[best_i]), float(probs_vec[best_i])

    clone_rows = []
    member_rows = []
    group_to_gi = {int(g): gi for gi, g in enumerate(groups)}
    if precomputed is not None:
        pre_clone_post, pre_clone_indep, pre_own_ll, pre_peer_post, pre_gain = (
            precomputed
        )
        own_post_all = softmax(pre_own_ll + lp[None, None, :], axis=-1)
    else:
        pre_clone_post = pre_clone_indep = pre_own_ll = pre_peer_post = pre_gain = None
        own_post_all = softmax(x + lp, axis=-1)

    for group in [*groups, 0]:
        ix = np.flatnonzero(grouping.groups == group)
        if not len(ix):
            continue
        gi = group_to_gi.get(int(group))
        if precomputed is not None:
            post = pre_clone_post[gi] if (group and gi is not None) else None
            weights = None
        else:
            post, weights = (
                post_by_group[int(group)] if group else (None, np.zeros_like(x[0]))
            )
        for r, (chrom, start, end) in enumerate(zip(e.chromosomes, e.starts, e.ends)):
            state = int(post[r].argmax()) if group else 0
            region_assessed = bool(assessed_mask[r])
            region_haploid = bool(haploid_mask[r])
            w_r = (
                group_offset_w[int(group)][:, r]
                if (precomputed is None and group)
                else mu_w
            )
            if group:
                clone_lbl, clone_sup = _pick_state_and_support(post[r], region_haploid)
            else:
                clone_lbl, clone_sup = str(labels[0]), float("nan")
            conflicts = []
            for i in ix:
                peers = ix[ix != i] if group else np.array([], dtype=int)
                if precomputed is not None:
                    own_ll_i = pre_own_ll[i, r]
                    own = own_post_all[i, r]
                    gain = float(pre_gain[i, r]) if (group and len(peers)) else np.nan
                    peer = pre_peer_post[i, r] if (group and len(peers)) else None
                else:
                    # Pool peers at each offset node before marginalising shared regional offset.
                    if len(peers):
                        peers_q = grid_ll[:, peers, r, :].sum(axis=1)
                        peers_ll = logsumexp(peers_q + w_r[:, None], axis=0)
                    else:
                        peers_q = None
                        peers_ll = np.zeros_like(lp)
                    peer_log = peers_ll + lp
                    peer_log_norm = peer_log - logsumexp(peer_log)
                    peer = softmax(peer_log_norm)
                    if group and len(peers):
                        l_indep_pair = logsumexp(
                            w_r
                            + logsumexp(peers_q + lp[None, :], axis=-1)
                            + logsumexp(grid_ll[:, i, r, :] + lp[None, :], axis=-1)
                        )
                        gain = float(l_indep_pair - logsumexp(weights[r]))
                    else:
                        gain = np.nan
                    if group and len(groups) > 1:
                        own_ll_i = logsumexp(grid_ll[:, i, r, :] + w_r[:, None], axis=0)
                        own = softmax(own_ll_i + lp)
                    else:
                        own_ll_i = x[i, r]
                        own = own_post_all[i, r]
                conflict = bool(np.isfinite(gain) and gain >= np.log(conflict_bf))
                if conflict:
                    conflicts.append(e.barcodes[i])
                own_lbl, own_sup = _pick_state_and_support(own, region_haploid)
                if group and len(peers) and peer is not None:
                    peer_lbl, peer_sup = _pick_state_and_support(peer, region_haploid)
                else:
                    peer_lbl, peer_sup = None, np.nan
                if group:
                    if region_haploid:
                        hap_ix = haploid_label_indices[clone_lbl]
                        clone_ll_i = float(np.max(own_ll_i[hap_ix]))
                    else:
                        clone_ll_i = float(own_ll_i[state])
                    log_lr_against_clone = float(own_ll_i.max() - clone_ll_i)
                else:
                    log_lr_against_clone = np.nan
                member_rows.append(
                    [
                        e.barcodes[i],
                        int(group),
                        f"R{r + 1:03d}",
                        chrom,
                        int(start),
                        int(end),
                        (clone_lbl if (group and region_assessed) else None),
                        own_lbl,
                        own_sup,
                        peer_lbl,
                        peer_sup,
                        log_lr_against_clone,
                        gain,
                        conflict,
                        None,
                    ]
                )
            if group:
                if precomputed is not None:
                    independent = float(pre_clone_indep[gi, r])
                else:
                    l_all_indep = logsumexp(
                        w_r
                        + np.sum(
                            logsumexp(
                                grid_ll[:, ix, r, :] + lp[None, None, :], axis=-1
                            ),
                            axis=1,
                        )
                    )
                    independent = float(l_all_indep - logsumexp(weights[r]))
                allele_lbf, allele_sup = compute_state_allele_support(
                    kind=grouping.kind,
                    region_assessed=region_assessed,
                    region_haploid=region_haploid,
                    state_label=clone_lbl,
                    baseline_label=baseline_label,
                    af_ll=af_ll,
                    af_loio_min=af_loio_min,
                    af_idx=af_idx,
                    ix=ix,
                    group_loio_idx=group_to_loio_idx.get(int(group)),
                    r_idx=r,
                )
                clone_rows.append(
                    [
                        int(group),
                        f"R{r + 1:03d}",
                        chrom,
                        int(start),
                        int(end),
                        len(ix),
                        (clone_lbl if region_assessed else None),
                        (clone_sup if region_assessed else np.nan),
                        int(np.sum(e.informativeness[ix, r] > 1e-12)),
                        independent,
                        len(conflicts),
                        ";".join(conflicts),
                        None,
                        allele_lbf,
                        allele_sup,
                    ]
                )
    return clone_rows, member_rows


def call_clone_states(
    grouping,
    *,
    conflict_bf=10.0,
    allow_self_ref_clonal=False,
    genes=None,
    out=None,
):
    """Infer shared clone states; expose local conflicts without forcing agreement.

    Works on subclonal_mixture groupings and historical saved groupings. Under a
    cohort self-reference (``self_input``, ``self``, or ``self_fallback``),
    clonal (non-varying) segments are unidentifiable against the cohort median
    and are reported as unassessed (``state = None``, ``conditional_support = NaN``)
    unless ``allow_self_ref_clonal=True``.

    For assigned barcodes in multi-clone partitions, ``individual_state``,
    ``individual_support``, and ``log_lr_against_clone`` marginalise the barcode's
    own regional likelihood over the leave-one-clone-out regional reference-offset
    posterior learned strictly from the other clones (holding out the barcode's
    entire clone). For unassigned barcodes or single-clone partitions (no other
    clones), they marginalise over the full unconditioned reference-offset prior.

    A conflict flags independent target evidence over the leave-target-out peer
    predictive evidence by at least ``conflict_bf``. This model-dependent
    diagnostic is not an automatic split rule or calibrated error probability.
    Singleton/unassigned barcodes have no peer conflict test.
    """
    from ..core.haploid import is_haploid_sex_region
    from ..core.provenance import resolve_calls_sex_karyotype
    from .grouping_result import CloneGroupingResult

    if not isinstance(grouping, CloneGroupingResult):
        raise TypeError("call_clone_states requires CloneGroupingResult")
    if not np.isfinite(conflict_bf) or conflict_bf <= 1:
        raise ValueError("conflict_bf must be finite and greater than one")
    suppress_clonal = _is_self_referenced_grouping(grouping) and not bool(
        allow_self_ref_clonal
    )
    e = grouping.calls.assess_regions()
    labels, grid_ll, mu_w, prior = grouping.effective_segment_offset_grid()
    if np.any(prior <= 0):
        raise ValueError(
            "clone-state inference requires positive prior mass for every state"
        )
    eff_labels, ll_marg, _ = grouping.effective_segment_log_likelihoods()
    if (
        grouping.segment_log_likelihoods is not None
        and list(eff_labels) == list(labels)
        and ll_marg.shape == grid_ll.shape[1:]
    ):
        x = ll_marg
    else:
        x = marginalize_offset_grid(grid_ll, mu_w)
    lp = np.log(prior)
    groups = np.array(sorted(set(grouping.groups) - {0}), dtype=int)

    karyotype = resolve_calls_sex_karyotype(grouping.calls)
    if genes is not None:
        from ..io.loading import validate_gene_resource_genome
        from .segment_evidence import _calls_genome

        validate_gene_resource_genome(genes, _calls_genome(grouping.calls))
    spec = grouping.model_spec(genes=genes)
    baseline_ploidy = int(round(spec.baseline_ploidy))
    baseline_label = baseline_state_label(
        baseline_ploidy, dual=(grouping.kind == "dual")
    )

    # Pool barcodes within each clone at every offset node q, then marginalize the
    # shared regional reference offset via leave-one-clone-out weights so different
    # clones never adopt contradictory regional offsets. When prepared evidence and
    # an unmodified selective-refinement grid are present, stream the full fine
    # uniform offset grid in segment chunks so large-clone LOO posteriors are exact.
    (
        prob_arr,
        clone_indep,
        member_own_ll,
        member_peer_post,
        member_gain,
        used_fine,
    ) = _compute_clone_and_member_scores(
        grouping, e, groups, labels, grid_ll, x, mu_w, lp, spec
    )
    assessed_mask = _compute_assessed_region_mask(
        grouping, prob_arr, groups, len(e.starts), suppress_clonal
    )

    group_to_loio_idx = {int(g): gi for gi, g in enumerate(groups)}
    af_ll, af_loio_min, af_idx = _compute_dual_allele_support_grid(
        grouping, e, groups, spec, baseline_label
    )

    haploid_mask = [
        is_haploid_sex_region(
            ch,
            st,
            en,
            karyotype
            if karyotype is not None
            else ("XY" if ch in ("chrY", "Y") else None),
            baseline_ploidy=baseline_ploidy,
        )
        for ch, st, en in zip(e.chromosomes, e.starts, e.ends)
    ]

    clone_rows, member_rows = _build_clone_and_member_metric_rows(
        grouping,
        e,
        groups,
        labels,
        grid_ll,
        x,
        mu_w,
        lp,
        {},
        {},
        assessed_mask,
        haploid_mask,
        float(conflict_bf),
        baseline_label,
        af_ll,
        af_loio_min,
        af_idx,
        group_to_loio_idx,
        precomputed=(
            prob_arr,
            clone_indep,
            member_own_ll,
            member_peer_post,
            member_gain,
        ),
    )
    result = CloneStateCallResult(
        original=grouping,
        groups=groups,
        probabilities=prob_arr,
        state_prior=prior,
        clone_metrics=pd.DataFrame(clone_rows, columns=CLONE_COLUMNS),
        member_metrics=pd.DataFrame(member_rows, columns=MEMBER_COLUMNS),
        metadata=dict(
            root_divergence=None,
            conflict_bf=float(conflict_bf),
            scope="subclonal_only_self_reference"
            if suppress_clonal
            else "all_assessed_intervals",
            clonal_calls_suppressed=bool(suppress_clonal),
            assessed_region_mask=assessed_mask,
            sex_karyotype=karyotype,
            haploid_region_mask=haploid_mask,
            input="original_regional_state_log_likelihoods",
            interpretation="State probabilities conditional on a fixed shared-state clone model, not membership or biological truth probabilities.",
            member_offset_rule="leave-one-clone-out regional reference-offset posterior learned from other clones for assigned barcodes (full reference-offset prior when unassigned or single-clone)",
            reference_offset_quadrature="fine_uniform_grid"
            if used_fine
            else "stored_offset_grid",
            conflict_rule="log marginal evidence for independent target state minus leave-target-out shared-state predictive log evidence >= log(conflict_bf); no automated regrouping",
            grouping_usage="unavailable/not a regional input for subclonal_mixture",
        ),
    )
    if out is not None:
        result.save(out, genes=genes)
    return result
