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
]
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
            ploidy = self.original.calls.model.baseline_ploidy
            baseline_label = (
                str(ploidy)
                if self.kind == "counts"
                else f"{(ploidy + 1) // 2}+{ploidy // 2}"
            )
            baseline = e.state_labels.index(baseline_label)
            ll = np.stack(
                [
                    e.log_likelihoods[self.original.groups == g].sum(0)
                    for g in self.groups
                ]
            )
            m = category_log_masses(ll, self.state_prior, eta, baseline)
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
        return region

    def members_table(self):
        return deepcopy(self.member_metrics)

    def conflicts_table(self):
        return (
            self.members_table()
            .loc[lambda t: t.conflict.astype(bool)]
            .reset_index(drop=True)
        )

    def plot(self, *, chromosome=None, barcode_labels=None, region_filter="nonclonal"):
        """Shared CN states, conditional support and local disagreement flags.

        Interval widths are proportional to genomic span, with gaps omitted.
        By default, intervals with identical MAP states across clones are hidden.
        Use region_filter="all" to include them.
        """
        from ..plotting.clone_state_plotting import plot_clone_states

        return plot_clone_states(
            self,
            chromosome=chromosome,
            barcode_labels=barcode_labels,
            region_filter=region_filter,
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

    def save(self, out, *, genes=None):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        self.original.save(out / "grouping", plots=False)
        self.table().to_csv(out / "clone_states.tsv", sep="\t", index=False)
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
        write_snapshot(self, out, "clone_states")
        return out


def call_clone_states(grouping, *, conflict_bf=10.0, out=None):
    """Infer shared clone states; expose local conflicts without forcing agreement.

    Works on subclonal_mixture groupings and historical saved groupings. All
    assessed intervals are included, even those excluded from a historical
    grouping. A conflict flags independent target evidence over the
    leave-target-out peer predictive evidence by at least conflict_bf. This
    model-dependent diagnostic is not an automatic split rule or calibrated
    error probability. Singleton/unassigned barcodes have no peer conflict test.
    """
    from ..io.stages import CloneGroupingResult

    if not isinstance(grouping, CloneGroupingResult):
        raise TypeError("call_clone_states requires CloneGroupingResult")
    if not np.isfinite(conflict_bf) or conflict_bf <= 1:
        raise ValueError("conflict_bf must be finite and greater than one")
    e = grouping.calls.assess_regions()
    x = e.log_likelihoods
    labels = e.state_labels
    keys = [
        f"{max(s.h1, s.h2)}+{min(s.h1, s.h2)}"
        if grouping.kind == "dual"
        else str(s.total_cn)
        for s in grouping.calls.model.states
    ]
    prior = np.array(
        [
            sum(p for key, p in zip(keys, grouping.calls.model.initial) if key == label)
            for label in labels
        ]
    )
    if np.any(prior <= 0):
        raise ValueError(
            "clone-state inference requires positive prior mass for every state"
        )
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
    clone_rows = []
    member_rows = []
    individual = softmax(x + lp, axis=-1)
    for group in [*groups, 0]:
        ix = np.flatnonzero(grouping.groups == group)
        if not len(ix):
            continue
        clone_lp = (
            clone_predictive_prior(root_other[group], prior, eta)
            if group and eta is not None
            else np.broadcast_to(lp, x.shape[1:])
        )
        weights = x[ix].sum(0) + clone_lp if group else np.zeros_like(x[0])
        if group and eta is not None:
            independent_root = sum(
                (root_message(x[i], prior, eta) for i in ix), start=root_other[group]
            )
            shared_root = root_other[group] + root_message(x[ix].sum(0), prior, eta)
            independent_difference = logsumexp(independent_root, axis=-1) - logsumexp(
                shared_root, axis=-1
            )
        if group and not np.isfinite(logsumexp(weights, axis=-1)).all():
            raise ValueError(
                f"no possible shared state for group {group}; inspect original member evidence"
            )
        post = softmax(weights, axis=-1)
        if group:
            posts.append(post)
        for r, (chrom, start, end) in enumerate(zip(e.chromosomes, e.starts, e.ends)):
            state = int(post[r].argmax())
            used_here = (r in used) if used is not None else None
            conflicts = []
            for i in ix:
                # Sum peers directly: subtraction could produce inf-inf for impossible states.
                peers = ix[ix != i] if group else np.array([], dtype=int)
                peers_ll = x[peers, r].sum(0)
                peer_log = peers_ll + clone_lp[r]
                singleton_lp = lp
                if group and len(peers) and eta is not None:
                    root_with_peers = (
                        root_other[group][r]
                        + root_message(peers_ll[None, :], prior, eta)[0]
                    )
                    singleton_lp = clone_predictive_prior(root_with_peers, prior, eta)
                peer_log -= logsumexp(peer_log)
                peer = softmax(peer_log)
                gain = (
                    float(
                        logsumexp(x[i, r] + singleton_lp)
                        - logsumexp(x[i, r] + peer_log)
                    )
                    if group and len(peers)
                    else np.nan
                )
                conflict = bool(gain >= np.log(conflict_bf))
                if conflict:
                    conflicts.append(e.barcodes[i])
                own = individual[i, r]
                best = int(own.argmax())
                member_rows.append(
                    [
                        e.barcodes[i],
                        int(group),
                        f"R{r + 1:03d}",
                        chrom,
                        int(start),
                        int(end),
                        labels[state] if group else None,
                        labels[best],
                        float(own[best]),
                        labels[peer.argmax()] if group and len(peers) else None,
                        float(peer.max()) if group and len(peers) else np.nan,
                        float(x[i, r].max() - x[i, r, state]) if group else np.nan,
                        gain,
                        conflict,
                        used_here,
                    ]
                )
            if group:
                independent = float(
                    independent_difference[r]
                    if eta is not None
                    else logsumexp(x[ix, r] + lp, axis=-1).sum() - logsumexp(weights[r])
                )
                clone_rows.append(
                    [
                        int(group),
                        f"R{r + 1:03d}",
                        chrom,
                        int(start),
                        int(end),
                        len(ix),
                        labels[state],
                        float(post[r, state]),
                        int(np.sum(e.informativeness[ix, r] > 1e-12)),
                        independent,
                        len(conflicts),
                        ";".join(conflicts),
                        used_here,
                    ]
                )
    result = CloneStateCallResult(
        original=grouping,
        groups=groups,
        probabilities=np.array(posts).reshape(len(groups), len(e.starts), len(labels)),
        state_prior=prior,
        clone_metrics=pd.DataFrame(clone_rows, columns=CLONE_COLUMNS),
        member_metrics=pd.DataFrame(member_rows, columns=MEMBER_COLUMNS),
        metadata=dict(
            root_divergence=eta,
            conflict_bf=float(conflict_bf),
            scope="all_assessed_intervals",
            input="original_regional_state_log_likelihoods",
            interpretation="State probabilities conditional on a fixed shared-state clone model, not membership or biological truth probabilities.",
            conflict_rule="log marginal evidence for independent target state minus leave-target-out shared-state predictive log evidence >= log(conflict_bf); no automated regrouping",
            grouping_usage="selected intervals for clone_profile; unavailable/not a regional input for other groupers",
        ),
    )
    if out is not None:
        result.save(out)
    return result
