"""Optional regional state sharing conditional on an existing clone partition.

This is not independent confirmation of the partition, a rerun of the HMM, or
an ancestry model. Local likelihood opposition and membership support gate updates.
"""

import json
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax


def _readonly(value):
    value = np.array(value, copy=True)
    value.flags.writeable = False
    return value


def _conditional_states(x, groups, prior, deviation_probability):
    """Leave-target-out clone state; a member may deviate with probability epsilon."""
    x = x - x.max(-1, keepdims=True)
    log_prior = np.log(prior)
    epsilon = deviation_probability
    normal = logsumexp(x + log_prior, axis=-1)
    contributions = np.logaddexp(
        np.log1p(-epsilon) + x, np.log(epsilon) + normal[..., None]
    )
    peer = np.broadcast_to(prior, x.shape).copy()
    for group in np.unique(groups[groups > 0]):
        ix = np.flatnonzero(groups == group)
        if len(ix) > 1:
            peer[ix] = softmax(
                log_prior + contributions[ix].sum(0) - contributions[ix], axis=-1
            )
    predictive = (1 - epsilon) * peer + epsilon * prior
    return softmax(x + np.log(predictive), axis=-1), peer


@dataclass(frozen=True, kw_only=True)
class CloneBorrowingResult:
    """Original grouping plus conditional unordered-state probabilities and audit.

    `probabilities` contains all conditional regional estimates. Only `applied`
    entries enter `calls` and plots; all other original marker marginals survive.
    Haplotype orientation is retained from the original call, never shared across
    barcodes. Membership support is a gate, not another likelihood factor.
    """

    original: object
    probabilities: np.ndarray
    peer_probabilities: np.ndarray
    applied: np.ndarray
    membership_support: np.ndarray
    options: dict

    def __post_init__(self):
        for name in (
            "probabilities",
            "peer_probabilities",
            "applied",
            "membership_support",
        ):
            object.__setattr__(self, name, _readonly(getattr(self, name)))
        object.__setattr__(self, "options", dict(self.options))

    @property
    def kind(self):
        return self.original.kind

    def table(self):
        calls = self.original.calls
        e = calls.assess_regions()
        table = self.original.informativeness_table()
        table = table.rename(
            columns={
                "posterior_state": "original_state",
                "posterior_support": "original_support",
            }
        )
        labels = np.asarray(e.state_labels)
        peer_state = self.peer_probabilities.argmax(-1)
        opposition = (
            e.log_likelihoods.max(-1)
            - np.take_along_axis(e.log_likelihoods, peer_state[..., None], axis=-1)[
                ..., 0
            ]
        )
        table["conditional_state"] = labels[self.probabilities.argmax(-1)].ravel()
        table["conditional_support"] = self.probabilities.max(-1).ravel()
        table["peer_state"] = labels[peer_state].ravel()
        table["peer_support"] = self.peer_probabilities.max(-1).ravel()
        table["log_bf_against_peer"] = opposition.ravel()
        table["borrowing_membership_support"] = self.membership_support.ravel()
        table["peer_count"] = np.repeat(
            [
                sum(self.original.groups == g) - 1 if g > 0 else 0
                for g in self.original.groups
            ],
            len(e.starts),
        )
        table["peer_count_passed"] = (table.group > 0) & (
            table.peer_count >= self.options["min_peers"]
        )
        table["peer_support_passed"] = (
            table.peer_support >= self.options["min_peer_support"]
        )
        table["conditional_support_passed"] = (
            table.conditional_support >= self.options["min_state_support"]
        )
        table["conditional_agrees_with_peer"] = (
            table.conditional_state == table.peer_state
        )
        table["local_opposition_passed"] = table.log_bf_against_peer < np.log(
            self.options["max_opposition_bf"]
        )
        threshold = self.options["min_membership_support"]
        table["membership_passed"] = (
            True
            if threshold is None
            else table.borrowing_membership_support >= threshold
        )
        table["applied"] = self.applied.ravel()
        table["final_state"] = np.where(
            table.applied, table.conditional_state, table.original_state
        )
        table["final_support"] = np.where(
            table.applied, table.conditional_support, table.original_support
        )
        table["state_changed"] = table.applied & (
            table.original_state != table.conditional_state
        )
        return table

    @cached_property
    def calls(self):
        """New regional calls; original results and likelihood diagnostics are untouched."""
        original = self.original.calls
        e = original.assess_regions()
        keys = np.asarray(
            [
                f"{max(s.h1, s.h2)}+{min(s.h1, s.h2)}"
                if original.kind == "dual"
                else str(s.total_cn)
                for s in original.model.states
            ]
        )
        p = original.probabilities.copy()
        for r, (a, z) in enumerate(zip(e.marker_starts, e.marker_stops)):
            for i in np.flatnonzero(self.applied[:, r]):
                row = p[i, a:z]
                for k, label in enumerate(e.state_labels):
                    ix = np.flatnonzero(keys == label)
                    orientation = row[:, ix]
                    den = orientation.sum(-1, keepdims=True)
                    orientation = np.divide(
                        orientation,
                        den,
                        out=np.full_like(orientation, 1 / len(ix)),
                        where=den > 0,
                    )
                    row[:, ix] = self.probabilities[i, r, k] * orientation
        return replace(
            original,
            probabilities=p,
            metadata={
                **original.metadata,
                "clone_borrowing": {
                    **self.options,
                    "applied_barcode_regions": int(self.applied.sum()),
                    "interpretation": "conditional on supplied clone partition",
                },
            },
        )

    @cached_property
    def grouping(self):
        return replace(self.original, calls=self.calls)

    def plot_summary(self, **kwargs):
        return self.grouping.plot_summary(**kwargs)

    def plot_signals(self, **kwargs):
        return self.grouping.plot_signals(**kwargs)

    def save(self, out):
        """Save original calls, derived calls, and a complete borrowing audit."""
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        self.original.save(out / "original")
        self.grouping.save(out / "borrowed")
        self.table().to_csv(out / "clone_borrowing.tsv", sep="\t", index=False)
        np.savez_compressed(
            out / "clone_borrowing.npz",
            probabilities=self.probabilities,
            peer_probabilities=self.peer_probabilities,
            applied=self.applied,
            membership_support=self.membership_support,
        )
        (out / "clone_borrowing.json").write_text(
            json.dumps(self.options, indent=2) + "\n"
        )
        return out


def borrow_clone_states(
    grouping,
    *,
    deviation_probability=0.1,
    min_peers=2,
    min_peer_support=0.9,
    min_state_support=0.9,
    max_opposition_bf=10.0,
    membership_support=None,
    min_membership_support=0.9,
):
    """Borrow from clone peers, without modifying the partition or original calls.

    By default membership is screened using the grouper's support. Supply a
    barcode × assessed-interval matrix of leave-region/chromosome-out support
    for stronger protection against circularity. NaN never passes the gate.
    Set min_membership_support=None explicitly to condition on trusted groups
    without a membership check. These conditional supports are not calibrated
    probabilities of correctness; shared reference errors can be reinforced.
    """
    from .stages import CloneGroupingResult

    if not isinstance(grouping, CloneGroupingResult):
        raise TypeError("clone borrowing requires a CloneGroupingResult")
    if "clone_borrowing" in grouping.calls.metadata:
        raise ValueError("borrow from original calls, not previously borrowed calls")
    if not np.isfinite(deviation_probability) or not 0 < deviation_probability < 1:
        raise ValueError("deviation_probability must lie strictly between 0 and 1")
    if (
        isinstance(min_peers, bool)
        or not isinstance(min_peers, (int, np.integer))
        or min_peers < 1
    ):
        raise ValueError("min_peers must be a positive integer")
    for name, value in [
        ("min_peer_support", min_peer_support),
        ("min_state_support", min_state_support),
        ("min_membership_support", min_membership_support),
    ]:
        if value is None and name == "min_membership_support":
            continue
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be in [0, 1]")
    if not np.isfinite(max_opposition_bf) or max_opposition_bf <= 1:
        raise ValueError("max_opposition_bf must be greater than 1")
    calls = grouping.calls
    e = calls.assess_regions()
    x = e.log_likelihoods
    groups = grouping.groups
    keys = np.asarray(
        [
            f"{max(s.h1, s.h2)}+{min(s.h1, s.h2)}"
            if calls.kind == "dual"
            else str(s.total_cn)
            for s in calls.model.states
        ]
    )
    prior = np.array(
        [
            np.asarray(calls.model.initial)[keys == label].sum()
            for label in e.state_labels
        ]
    )
    if np.any(prior <= 0):
        raise ValueError("clone borrowing requires positive prior mass for each state")
    supplied = membership_support is not None
    membership = np.asarray(
        grouping.support if not supplied else membership_support, dtype=float
    )
    if membership.shape == (len(groups),):
        membership = np.broadcast_to(membership[:, None], x.shape[:2])
    if (
        membership.shape != x.shape[:2]
        or np.isinf(membership).any()
        or np.any((membership < 0) | (membership > 1))
    ):
        raise ValueError(
            "membership_support must be barcode or barcode × interval support in [0, 1] or NaN"
        )
    post, peer = _conditional_states(x, groups, prior, deviation_probability)
    peers = np.array([sum(groups == g) - 1 if g > 0 else 0 for g in groups])
    best = peer.argmax(-1)
    opposition = x.max(-1) - np.take_along_axis(x, best[..., None], axis=-1)[..., 0]
    applied = (
        (groups[:, None] > 0)
        & (peers[:, None] >= min_peers)
        & (peer.max(-1) >= min_peer_support)
        & (post.max(-1) >= min_state_support)
        & (post.argmax(-1) == best)
        & (opposition < np.log(max_opposition_bf))
    )
    if min_membership_support is not None:
        applied &= membership >= min_membership_support
    options = dict(
        deviation_probability=deviation_probability,
        min_peers=int(min_peers),
        min_peer_support=min_peer_support,
        min_state_support=min_state_support,
        max_opposition_bf=max_opposition_bf,
        min_membership_support=min_membership_support,
        membership_source="supplied" if supplied else "grouping_support",
    )
    return CloneBorrowingResult(
        original=grouping,
        probabilities=post,
        peer_probabilities=peer,
        applied=applied,
        membership_support=membership,
        options=options,
    )
