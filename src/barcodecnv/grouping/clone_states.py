"""Conditional clone states and conflict diagnostics from original likelihoods."""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax

from ..io.stage_io import LoadableStage, write_snapshot
from .cohort_root import clone_predictive_prior, conditional_root_priors, root_message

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
ALLELE_SUPPORT_LOG_BF_THRESHOLD = 2.0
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
        from ..io.stages import CloneGroupingResult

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
        from .cohort_root import category_log_masses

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
            baseline_label = (
                str(ploidy)
                if self.kind == "counts"
                else f"{(ploidy + 1) // 2}+{ploidy // 2}"
            )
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
            m = logsumexp(m_q + mu_w[:, None, None], axis=0)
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
        from .gene_annotation import clone_genes

        return clone_genes(self, genes, region_filter=region_filter)

    def annotated_table(self, genes, *, region_filter="all"):
        """Clone/region calls with aligned gene-ID and symbol tuples and counts."""
        from .gene_annotation import annotated_clones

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
    unless ``allow_self_ref_clonal=True``. A conflict flags independent target
    evidence over the leave-target-out peer predictive evidence by at least
    ``conflict_bf``. This model-dependent diagnostic is not an automatic split
    rule or calibrated error probability. Singleton/unassigned barcodes have no
    peer conflict test.
    """
    from ..io.stages import CloneGroupingResult
    from ..prep.sex_chromosomes import (
        aggregate_haploid_posterior,
        is_haploid_sex_region,
    )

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
    x = logsumexp(grid_ll + mu_w[:, None, None, None], axis=0)
    lp = np.log(prior)
    groups = np.array(sorted(set(grouping.groups) - {0}), dtype=int)
    used = (
        set(grouping.metadata.get("selected_regions", []))
        if grouping.method == "clone_profile"
        and "selected_regions" in grouping.metadata
        else None
    )
    eta = (
        grouping.metadata.get("method_options", {}).get("root_divergence")
        if grouping.method == "clone_profile"
        else None
    )
    root_other = (
        conditional_root_priors(x, grouping.groups, prior, eta)
        if eta is not None
        else {}
    )
    posts = []
    post_by_group = {}
    indep_by_group = {}
    clone_lp_by_group = {}
    group_offset_w: dict[int, np.ndarray] = {}

    # Pool barcodes within each clone at every offset node q, then marginalize the
    # shared regional reference offset jointly across all clones in region r so
    # different clones in the same region never adopt contradictory reference offsets.
    pooled_by_group: dict[int, np.ndarray] = {}
    clone_marg_q: dict[int, np.ndarray] = {}
    for group in groups:
        ix = np.flatnonzero(grouping.groups == group)
        if not len(ix):
            continue
        clone_lp = (
            clone_predictive_prior(root_other[group], prior, eta)
            if eta is not None
            else np.broadcast_to(lp, x.shape[1:])
        )
        clone_lp_by_group[int(group)] = clone_lp
        pooled_q = grid_ll[:, ix, :, :].sum(axis=1)  # (Q, R, S)
        pooled_by_group[int(group)] = pooled_q
        clone_marg_q[int(group)] = logsumexp(pooled_q + clone_lp[None, :, :], axis=-1)

    for group in groups:
        g_int = int(group)
        if g_int not in pooled_by_group:
            continue
        ix = np.flatnonzero(grouping.groups == group)
        clone_lp = clone_lp_by_group[g_int]
        pooled_q = pooled_by_group[g_int]
        if len(mu_w) > 1 and eta is None:
            other_margs = [v for k, v in clone_marg_q.items() if k != g_int]
            w_other = mu_w[:, None] + (
                sum(other_margs)
                if other_margs
                else np.zeros((len(mu_w), x.shape[1]), dtype=float)
            )
            lse_w = logsumexp(w_other, axis=0, keepdims=True)
            w_other = np.where(np.isfinite(lse_w), w_other - lse_w, mu_w[:, None])
        else:
            w_other = np.broadcast_to(mu_w[:, None], (len(mu_w), x.shape[1])).copy()
        group_offset_w[g_int] = w_other
        pooled_ll = logsumexp(pooled_q + w_other[:, :, None], axis=0)
        weights = pooled_ll + clone_lp
        if eta is not None:
            independent_root = sum(
                (root_message(x[i], prior, eta) for i in ix), start=root_other[group]
            )
            shared_root = root_other[group] + root_message(pooled_ll, prior, eta)
            indep_by_group[g_int] = logsumexp(independent_root, axis=-1) - logsumexp(
                shared_root, axis=-1
            )
        if not np.isfinite(logsumexp(weights, axis=-1)).all():
            raise ValueError(
                f"no possible shared state for group {group}; inspect original member evidence"
            )
        post = softmax(weights, axis=-1)
        posts.append(post)
        post_by_group[g_int] = (post, weights)

    prob_arr = np.array(posts).reshape(len(groups), len(e.starts), len(labels))
    seg_sub_prob = grouping.metadata.get("segment_subclonal_probability")
    if isinstance(seg_sub_prob, list) and len(seg_sub_prob) == len(e.starts):
        sub_probs = np.array(
            [np.nan if v is None else float(v) for v in seg_sub_prob], dtype=float
        )
    else:
        sub_probs = None
    winners = prob_arr.argmax(-1) if len(groups) else np.empty((0, len(e.starts)), int)
    assessed_mask = []
    for r in range(len(e.starts)):
        if not suppress_clonal:
            assessed_mask.append(True)
            continue
        if sub_probs is not None:
            prob_sub = bool(np.isfinite(sub_probs[r]) and sub_probs[r] >= 0.5)
            assessed_mask.append(prob_sub)
        else:
            varies = len(set(winners[:, r])) > 1 if len(groups) > 1 else False
            assessed_mask.append(bool(varies))

    sex_meta = (
        grouping.calls.metadata.get("sex")
        or getattr(grouping.calls.prepared, "provenance", {}).get("sex")
        or {}
    )
    karyotype = sex_meta.get("karyotype") if isinstance(sex_meta, dict) else None
    if genes is not None:
        from ..io.loading import validate_gene_resource_genome
        from .segment_evidence import _calls_genome

        validate_gene_resource_genome(genes, _calls_genome(grouping.calls))
    spec = grouping.model_spec(genes=genes)
    baseline_ploidy = int(round(spec.baseline_ploidy))
    baseline_label = (
        str(baseline_ploidy)
        if grouping.kind == "counts"
        else f"{(baseline_ploidy + 1) // 2}+{baseline_ploidy // 2}"
    )

    def _minor_allele_fraction(label: str) -> float | None:
        if "+" not in label:
            return None
        parts = label.split("+")
        if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
            return None
        a, b = int(parts[0]), int(parts[1])
        return 0.5 if (a + b) == 0 else min(a, b) / (a + b)

    base_af = _minor_allele_fraction(baseline_label)
    af_ll = None
    af_loio_min = None
    af_idx: dict[str, int] = {}
    group_to_loio_idx = {int(g): gi for gi, g in enumerate(groups)}
    if grouping.kind == "dual" and len(grouping.calls.segments) == len(e.starts):
        grouping.calls._require_prepared("call_clone_states (dual)")
        from .segment_evidence import compute_allele_channel

        loio_groups = [np.flatnonzero(grouping.groups == g) for g in groups]
        af_labels, af_ll, af_loio_min = compute_allele_channel(
            grouping.calls,
            list(range(len(e.starts))),
            islands=spec.gene_islands,
            ase_nodes=int(spec.options.ase_nodes),
            ase_outlier_probability=float(spec.options.ase_outlier_probability),
            gene_island_pad_bp=int(spec.options.gene_island_pad_bp),
            threads=int(spec.options.threads),
            loio_groups=loio_groups,
            loio_baseline=baseline_label,
        )
        af_idx = {str(lbl): i for i, lbl in enumerate(af_labels)}

    haploid_mask = [
        is_haploid_sex_region(ch, st, en, karyotype, baseline_ploidy=baseline_ploidy)
        for ch, st, en in zip(e.chromosomes, e.starts, e.ends)
    ]

    def _pick_state_and_support(probs_vec, is_hap: bool) -> tuple[str, float]:
        if is_hap:
            lbl, sup, _ = aggregate_haploid_posterior(probs_vec, labels)
            return lbl, sup
        best_i = int(np.argmax(probs_vec))
        return str(labels[best_i]), float(probs_vec[best_i])

    clone_rows = []
    member_rows = []
    individual = softmax(x + lp, axis=-1)
    for group in [*groups, 0]:
        ix = np.flatnonzero(grouping.groups == group)
        if not len(ix):
            continue
        post, weights = (
            post_by_group[int(group)] if group else (None, np.zeros_like(x[0]))
        )
        clone_lp = (
            clone_lp_by_group[int(group)] if group else np.broadcast_to(lp, x.shape[1:])
        )
        independent_difference = indep_by_group.get(int(group))
        for r, (chrom, start, end) in enumerate(zip(e.chromosomes, e.starts, e.ends)):
            state = int(post[r].argmax()) if group else 0
            region_assessed = bool(assessed_mask[r])
            region_haploid = bool(haploid_mask[r])
            w_r = group_offset_w[int(group)][:, r] if group else mu_w
            if group:
                clone_lbl, clone_sup = _pick_state_and_support(post[r], region_haploid)
            else:
                clone_lbl, clone_sup = str(labels[0]), float("nan")
            used_here = (r in used) if used is not None else None
            conflicts = []
            for i in ix:
                # Pool peers at each offset node before marginalising shared regional offset.
                peers = ix[ix != i] if group else np.array([], dtype=int)
                if len(peers):
                    peers_q = grid_ll[:, peers, r, :].sum(axis=1)
                    peers_ll = logsumexp(peers_q + w_r[:, None], axis=0)
                else:
                    peers_q = None
                    peers_ll = np.zeros_like(lp)
                peer_log = peers_ll + clone_lp[r]
                singleton_lp = lp
                if group and len(peers) and eta is not None:
                    root_with_peers = (
                        root_other[group][r]
                        + root_message(peers_ll[None, :], prior, eta)[0]
                    )
                    singleton_lp = clone_predictive_prior(root_with_peers, prior, eta)
                peer_log_norm = peer_log - logsumexp(peer_log)
                peer = softmax(peer_log_norm)
                if group and len(peers):
                    if eta is not None:
                        gain = float(
                            logsumexp(x[i, r] + singleton_lp)
                            - logsumexp(x[i, r] + peer_log_norm)
                        )
                    else:
                        l_indep_pair = logsumexp(
                            w_r
                            + logsumexp(peers_q + clone_lp[r][None, :], axis=-1)
                            + logsumexp(
                                grid_ll[:, i, r, :] + singleton_lp[None, :], axis=-1
                            )
                        )
                        gain = float(l_indep_pair - logsumexp(weights[r]))
                else:
                    gain = np.nan
                conflict = bool(gain >= np.log(conflict_bf))
                if conflict:
                    conflicts.append(e.barcodes[i])
                own = individual[i, r]
                own_lbl, own_sup = _pick_state_and_support(own, region_haploid)
                if group and len(peers):
                    peer_lbl, peer_sup = _pick_state_and_support(peer, region_haploid)
                else:
                    peer_lbl, peer_sup = None, np.nan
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
                        float(x[i, r].max() - x[i, r, state]) if group else np.nan,
                        gain,
                        conflict,
                        used_here,
                    ]
                )
            if group:
                if independent_difference is not None:
                    independent = float(independent_difference[r])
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
                if grouping.kind != "dual":
                    allele_lbf = np.nan
                    allele_sup = "counts_only"
                elif not region_assessed:
                    allele_lbf = np.nan
                    allele_sup = "unassessed"
                elif region_haploid:
                    allele_lbf = np.nan
                    allele_sup = "haploid_region"
                elif clone_lbl == baseline_label:
                    allele_lbf = 0.0
                    allele_sup = "baseline"
                elif af_ll is None or (
                    clone_lbl not in af_idx or baseline_label not in af_idx
                ):
                    allele_lbf = np.nan
                    allele_sup = "unavailable"
                else:
                    st_af = _minor_allele_fraction(clone_lbl)
                    if (
                        st_af is not None
                        and base_af is not None
                        and abs(st_af - base_af) < 1e-6
                    ):
                        allele_lbf = 0.0
                        allele_sup = "balanced_state"
                    else:
                        s_u = af_idx[clone_lbl]
                        allele_lbf = float(
                            af_ll[ix, r, s_u].sum()
                            - af_ll[ix, r, af_idx[baseline_label]].sum()
                        )
                        loio_ok = True
                        if af_loio_min is not None and int(group) in group_to_loio_idx:
                            loio_ok = (
                                float(
                                    af_loio_min[group_to_loio_idx[int(group)], r, s_u]
                                )
                                > 1e-6
                            )
                        if allele_lbf >= ALLELE_SUPPORT_LOG_BF_THRESHOLD and loio_ok:
                            allele_sup = "allele_supported"
                        elif allele_lbf <= -ALLELE_SUPPORT_LOG_BF_THRESHOLD:
                            allele_sup = "allele_opposed"
                        else:
                            allele_sup = "rna_only"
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
                        used_here,
                        allele_lbf,
                        allele_sup,
                    ]
                )
    result = CloneStateCallResult(
        original=grouping,
        groups=groups,
        probabilities=prob_arr,
        state_prior=prior,
        clone_metrics=pd.DataFrame(clone_rows, columns=CLONE_COLUMNS),
        member_metrics=pd.DataFrame(member_rows, columns=MEMBER_COLUMNS),
        metadata=dict(
            root_divergence=eta,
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
            conflict_rule="log marginal evidence for independent target state minus leave-target-out shared-state predictive log evidence >= log(conflict_bf); no automated regrouping",
            grouping_usage="selected intervals for clone_profile; unavailable/not a regional input for other groupers",
        ),
    )
    if out is not None:
        result.save(out)
    return result
