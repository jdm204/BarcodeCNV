"""Nested whole-cell resampling of expression-only grouping, not clone posteriors.

Every outer draw rebuilds the self reference, inner bootstrap features, split
proposals, stopping decisions and memberships. The observed gene universe and
algorithm are held fixed. Unresolved labels never count as a shared group.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .bootstrap import bootstrap_features
from .self_clones import call_self_clones

STABILITY_METHODS = ("self_expression", "self_expression_correlation")


def _match_groups(original, replicate):
    """Leave each queried barcode out of reciprocal-majority group matching.

    A replicate group must retain a strict majority of an original group's other
    members, and those members must be a strict majority of its own peers. A
    merge retaining majorities of multiple original groups is ambiguous. Ties,
    unmatched splits and ambiguous merges remain unmatched, never forced.
    """
    ids = np.unique(original[original > 0])
    matched = np.zeros(len(original), dtype=int)
    for i, group in enumerate(replicate):
        if group == 0:
            continue
        peers = np.arange(len(original)) != i
        candidate = (replicate == group) & peers
        overlaps = np.array([np.sum(candidate & (original == g)) for g in ids])
        sizes = np.array([np.sum(peers & (original == g)) for g in ids])
        retained = (sizes > 0) & (overlaps > sizes / 2)
        if retained.sum() == 1:
            index = np.flatnonzero(retained)[0]
            if overlaps[index] > candidate.sum() / 2:
                matched[i] = ids[index]
    return matched


@dataclass(frozen=True)
class GroupingStability:
    """Stored empirical regroupings and explicit assignment/matching summaries.

    Arrays follow ``barcodes``; replicate labels are local to each row. Matching
    is leave-one-barcode-out, so a barcode cannot anchor its own assignment.
    ``membership_stability`` uses all replicates as denominator, including
    abstentions and unmatched partitions; initially unresolved barcodes get NaN.
    Filtering only demotes observed memberships. It never promotes an initially
    unresolved barcode or discovers new groups.
    """

    barcodes: tuple[str, ...]
    original_groups: np.ndarray
    replicate_groups: np.ndarray
    method: str
    seed: int
    inner_replicates: int
    minimum_membership: float = 0.9
    matched_groups: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        original = np.array(self.original_groups, copy=True)
        samples = np.array(self.replicate_groups, copy=True)
        if (
            original.shape != (len(self.barcodes),)
            or samples.ndim != 2
            or samples.shape[1] != len(original)
            or len(samples) == 0
            or not np.issubdtype(original.dtype, np.integer)
            or not np.issubdtype(samples.dtype, np.integer)
            or np.any(original < 0)
            or np.any(samples < 0)
            or len(set(self.barcodes)) != len(original)
            or not np.isfinite(self.minimum_membership)
            or not 0 <= self.minimum_membership <= 1
        ):
            raise ValueError("invalid grouping stability labels, axes or cutoff")
        matched = np.array([_match_groups(original, row) for row in samples])
        for name, value in (
            ("original_groups", original),
            ("replicate_groups", samples),
            ("matched_groups", matched),
        ):
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        object.__setattr__(self, "barcodes", tuple(self.barcodes))

    @property
    def replicates(self):
        return len(self.replicate_groups)

    @property
    def assignment_rate(self):
        return (self.replicate_groups > 0).mean(axis=0)

    @property
    def membership_stability(self):
        rates = (self.matched_groups == self.original_groups[None, :]).mean(axis=0)
        return np.where(self.original_groups > 0, rates, np.nan)

    @property
    def switching_rate(self):
        rates = (
            (self.matched_groups > 0)
            & (self.matched_groups != self.original_groups[None, :])
        ).mean(axis=0)
        return np.where(self.original_groups > 0, rates, np.nan)

    @property
    def unmatched_assignment_rate(self):
        return ((self.replicate_groups > 0) & (self.matched_groups == 0)).mean(axis=0)

    @property
    def both_assigned(self):
        assigned = (self.replicate_groups > 0).astype(float)
        return assigned.T @ assigned / self.replicates

    @property
    def co_grouping(self):
        total = np.zeros((len(self.barcodes), len(self.barcodes)))
        for row in self.replicate_groups:
            total += (row[:, None] == row[None, :]) & (row[:, None] > 0)
        return total / self.replicates

    @property
    def conditional_co_grouping(self):
        coverage = self.both_assigned
        return np.divide(
            self.co_grouping,
            coverage,
            out=np.full(coverage.shape, np.nan),
            where=coverage > 0,
        )

    def co_grouping_table(self, *, conditional=False):
        values = self.conditional_co_grouping if conditional else self.co_grouping
        return pd.DataFrame(values, index=self.barcodes, columns=self.barcodes)

    def table(self):
        """Membership decisions; unsupported singleton remnants are unresolved."""
        original = self.original_groups
        groups = original.copy()
        rates = self.membership_stability
        reasons = np.where(original > 0, "retained", "initially_unresolved").astype(
            object
        )
        low = (original > 0) & (rates < self.minimum_membership)
        groups[low] = 0
        reasons[low] = "low_membership_stability"
        for group in np.unique(groups[groups > 0]):
            selected = groups == group
            if selected.sum() == 1:
                groups[selected] = 0
                reasons[selected] = "singleton_after_stability_filter"
        return pd.DataFrame(
            dict(
                barcode=self.barcodes,
                discovered_group=original,
                group=groups,
                assignment_rate=self.assignment_rate,
                membership_stability=rates,
                switching_rate=self.switching_rate,
                unmatched_assignment_rate=self.unmatched_assignment_rate,
                grouping_status=reasons,
            )
        )

    @property
    def groups(self):
        return self.table().group.to_numpy()

    def metadata(self):
        return dict(
            method=self.method,
            outer_replicates=self.replicates,
            inner_replicates=self.inner_replicates,
            seed=self.seed,
            minimum_membership=self.minimum_membership,
            resampling="whole cells within each lineage, with replacement; nested inner resampling",
            matching="leave-one-barcode-out reciprocal strict majority; ambiguous merges unmatched",
            scope="gene universe, lineage labels and algorithm fixed; no reference, phase or CN model used",
            interpretation="empirical grouping stability, not clone posterior probabilities",
        )


def expression_grouping_stability(
    bundle,
    original_groups,
    *,
    method,
    replicates=64,
    inner_replicates=64,
    seed=42,
    minimum_membership=0.9,
    workers=1,
    progress=lambda message: None,
):
    """Refit the expression grouping procedure for each outer cell resample."""
    if method not in STABILITY_METHODS:
        raise ValueError(
            "full regrouping stability currently requires expression-only grouping"
        )
    if (
        not isinstance(replicates, int)
        or replicates < 20
        or not isinstance(inner_replicates, int)
        or inner_replicates < 20
        or not isinstance(workers, int)
        or workers < 1
        or not isinstance(seed, int)
        or seed < 0
    ):
        raise ValueError(
            "at least 20 outer/inner resamples, positive workers and nonnegative seed required"
        )
    members = [
        np.flatnonzero(bundle.membership == i) for i in range(len(bundle.barcodes))
    ]
    membership = np.repeat(np.arange(len(members)), [len(ix) for ix in members])
    genes = pd.DataFrame(
        dict(chromosome=np.array(bundle.grid.chrom)[bundle.gene_markers])
    )

    def regroup(draw):
        seeds = np.random.SeedSequence([seed, draw + 1]).generate_state(2)
        rng = np.random.default_rng(int(seeds[0]))
        indices = np.concatenate(
            [rng.choice(ix, len(ix), replace=True) for ix in members]
        )
        features = bootstrap_features(
            bundle.expression[:, indices],
            bundle.libraries[indices],
            membership,
            genes,
            bundle.barcodes,
            replicates=inner_replicates,
            seed=int(seeds[1]),
        )
        return call_self_clones(features, method=method).groups

    rows = []

    def collect(iterator):
        for i, labels in enumerate(iterator, 1):
            rows.append(labels)
            if i % max(1, replicates // 8) == 0 or i == replicates:
                progress(f"Grouping stability: {i}/{replicates} complete regroupings")

    if workers == 1:
        collect(map(regroup, range(replicates)))
    else:
        with ThreadPoolExecutor(max_workers=min(workers, replicates)) as executor:
            collect(executor.map(regroup, range(replicates)))
    return GroupingStability(
        bundle.barcodes,
        np.array(original_groups),
        np.array(rows),
        method,
        seed,
        inner_replicates,
        minimum_membership,
    )
