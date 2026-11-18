"""Conditional inference over coherent relocations of a fixed number of cuts."""

from dataclasses import dataclass
from itertools import islice
from math import prod

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from .cohort_partition import (
    ConditionalPartitionDomain,
    _group_options,
    group_conditional_domains,
    validate_disjoint_domains,
    validate_grouping_inputs,
)
from .gene_annotation import _full_annotation
from .hmm import HMMEngine


def _layouts(cuts, radius):
    """Generate ordered marker-gap tuples without materializing a Cartesian product."""
    n = cuts[-1]

    def visit(prefix):
        j = len(prefix)
        if j == len(cuts) - 1:
            yield (*prefix, n)
            return
        lo = max(prefix[-1] + 1, cuts[j] - radius)
        hi = min(n - (len(cuts) - 1 - j), cuts[j] + radius)
        for gap in range(lo, hi + 1):
            yield from visit((*prefix, gap))

    yield from visit((0,))


@dataclass(frozen=True)
class CohortBoundaryLocations:
    """Location and state factors conditional on cut count and fitted nuisance laws.

    factor can enter group_conditional_domains directly. Its mixture constants
    include the specified location prior and phase terms exactly once. Each
    proposed clone partition consequently recomputes its own location weights.
    """

    workspace: object
    layouts: tuple
    source_posterior: object
    log_prior: np.ndarray
    factor: ConditionalPartitionDomain
    fitted_groups: tuple
    location_prior: str

    def condition(self, groups=None):
        """Condition location and copy-state probabilities on barcode membership.

        Labels follow factor.barcodes. Zero denotes an unresolved barcode with
        its own nuisance chain. Omit groups to use the source fit's membership.
        """
        labels = np.asarray(self.fitted_groups if groups is None else groups)
        if (
            labels.shape != (len(self.factor.barcodes),)
            or not np.issubdtype(labels.dtype, np.integer)
            or (labels < 0).any()
        ):
            raise ValueError("supply one nonnegative integer group per fitted barcode")
        _, membership = np.unique(labels, return_inverse=True)
        unknown = np.flatnonzero(labels == 0)
        membership[unknown] = len(membership) + np.arange(len(unknown))
        _, membership = np.unique(membership, return_inverse=True)
        terms = self.factor.constants.copy()
        for unit in np.unique(membership):
            terms += self.factor.clone_scores(np.flatnonzero(membership == unit))
        normalizer = float(logsumexp(terms))
        weights = np.exp(terms.reshape(len(self.layouts), -1) - normalizer)
        return ConditionalBoundaryPosterior(
            self, tuple(map(int, labels)), membership, weights, normalizer
        )


def cohort_boundary_locations(
    workspace,
    posterior,
    resets,
    *,
    radius=None,
    location_prior="gap",
    max_layouts=4096,
    max_bytes=256 << 20,
):
    """Integrate coherent cut relocations on the fitted native marker grid.

    radius=None allows every ordered set of distinct internal gaps with the
    discovered cut count. An integer radius restricts each cut to that many
    marker gaps either side of its discovered position. A gap prior gives equal
    mass to each allowed layout. The base prior gives equal mass to each legal
    integer-coordinate tuple within that space. Both are uniform within a gap.
    Budgets raise before allocating the component-by-layout emission tensor.
    """
    for name, value in (("max_layouts", max_layouts), ("max_bytes", max_bytes)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < 1
        ):
            raise ValueError(f"{name} must be a positive integer")
    if radius is not None and (
        isinstance(radius, bool)
        or not isinstance(radius, (int, np.integer))
        or radius < 0
    ):
        raise ValueError("radius must be a nonnegative integer or None")
    if location_prior not in ("gap", "base"):
        raise ValueError("location_prior must be gap or base")
    cuts = workspace._cuts(posterior.cuts)
    layouts = tuple(
        islice(
            _layouts(cuts, cuts[-1] if radius is None else int(radius)),
            int(max_layouts) + 1,
        )
    )
    if len(layouts) > max_layouts:
        raise ValueError(
            "relocation space exceeds max_layouts; restrict radius or increase budget"
        )
    # The grouper proposes moves from its first component; use the discovered layout.
    layouts = (cuts, *(layout for layout in layouts if layout != cuts))
    depth = workspace.reference.depth
    shape = (
        len(layouts),
        len(posterior.phase_chains),
        len(depth.data.group_ids),
        len(cuts) - 1,
        len(workspace.prior),
    )
    if 8 * prod(shape) > max_bytes:
        raise ValueError(
            "relocation emissions exceed max_bytes; restrict radius or increase budget"
        )
    grid, ix = depth.data.grid, workspace.marker_indices
    # At gap g, inclusive interbase positions run from end[g-1] to start[g]-1.
    widths = grid.start[ix[1:]] - grid.end[ix[:-1]]
    if np.any(widths <= 0):
        raise ValueError("location inference requires ordered, disjoint marker spans")
    log_width = np.log(widths)
    log_prior = np.zeros(len(layouts))
    if location_prior == "base":
        for i, layout in enumerate(layouts):
            log_prior[i] = sum(log_width[g - 1] for g in layout[1:-1])
    log_prior -= logsumexp(log_prior)
    factor = ConditionalPartitionDomain.from_posterior(
        workspace, posterior, resets, layouts=layouts, log_location_prior=log_prior
    )
    if posterior.inferred_groups:
        groups = posterior.inferred_groups
    elif posterior.barcode_to_clone:
        groups = tuple(
            np.asarray(posterior.clone_labels)[list(posterior.barcode_to_clone)]
        )
    else:
        # Independent barcode fits have no external membership to borrow from.
        informative = np.any(np.ptp(factor.emissions, axis=-1) > 1e-12, axis=(0, 2))
        groups = tuple(np.where(informative, np.arange(1, len(informative) + 1), 0))
    return CohortBoundaryLocations(
        workspace, layouts, posterior, log_prior, factor, groups, location_prior
    )


@dataclass(frozen=True)
class ConditionalBoundaryPosterior:
    locations: CohortBoundaryLocations
    groups: tuple
    membership: np.ndarray
    component_weights: np.ndarray
    log_evidence_lower_bound: float

    @property
    def probabilities(self):
        return self.component_weights.sum(axis=1)

    def gaps_table(self):
        """Marginal mass of each ordered cut at each inclusive coordinate gap."""
        work = self.locations.workspace
        grid, ix = work.reference.depth.data.grid, work.marker_indices
        rows = []
        for j in range(1, len(self.locations.layouts[0]) - 1):
            gaps = np.array([layout[j] for layout in self.locations.layouts])
            unique, indices = np.unique(gaps, return_inverse=True)
            mass = np.bincount(indices, self.probabilities)
            for g, p in zip(unique, mass):
                rows.append(
                    (
                        j,
                        g,
                        grid.chrom[ix[g]],
                        grid.end[ix[g - 1]],
                        grid.start[ix[g]] - 1,
                        p,
                    )
                )
        return pd.DataFrame(
            rows, columns=["cut", "gap", "chromosome", "start", "end", "probability"]
        )

    def gene_probabilities(self, genes, *, genome="hg38"):
        """Whole-gene state probabilities, including spans crossing one or more cuts.

        Every base of a gene must have an altered state for whole_gene_altered.
        wholly_baseline analogously requires baseline throughout. The remaining
        probability is a mixture of altered and baseline segments within the
        gene. Only genes fully inside the observed assessment are returned.
        """
        work = self.locations.workspace
        grid, ix = work.reference.depth.data.grid, work.marker_indices
        chrom = grid.chrom[ix[0]]
        ann = _full_annotation(genes, genome)
        ann = ann.loc[
            (ann.chromosome == chrom)
            & (ann.start >= grid.start[ix[0]])
            & (ann.end <= grid.end[ix[-1]])
        ].reset_index(drop=True)
        starts, ends = ann.start.to_numpy() - 1, ann.end.to_numpy() - 1
        factor = self.locations.factor
        units = int(self.membership.max()) + 1
        sums = np.zeros((len(ann), units, 2))
        single = np.zeros(len(ann))
        model = work.reference.depth.model
        q = np.broadcast_to(factor.prior, (len(factor.resets) + 1, len(work.prior)))
        r = factor.resets[:, None, None]
        with np.errstate(divide="ignore"):
            engine = HMMEngine(
                np.log((1 - r) * np.eye(q.shape[1]) + r * q[1:, None, :]), np.log(q[0])
            )
        classes = (model.state_classes == 0, model.state_classes != 0)
        phase_count = self.component_weights.shape[1]
        for i, layout in enumerate(self.locations.layouts):
            mass = self.component_weights[i]
            if not mass.any() or not len(ann):
                continue
            cuts = np.asarray(layout[1:-1], int)
            blocks = _gene_spans(
                starts, ends, grid.end[ix[cuts - 1]], grid.start[ix[cuts]] - 1
            )
            for (s, t), (rows, prob) in blocks.items():
                if s == t:
                    single[rows] += mass.sum() * prob
            for h, weight in enumerate(mass):
                if weight == 0:
                    continue
                e = factor.emissions[i * phase_count + h]
                for u in range(units):
                    chain = engine.infer(e[self.membership == u].sum(axis=0))
                    # Pairwise transition laws are needed only for genes crossing cuts.
                    laws = None
                    for (s, t), (rows, prob) in blocks.items():
                        vals = []
                        for mask in classes:
                            if s == t:
                                value = chain.probabilities[s, mask].sum()
                            else:
                                if laws is None:
                                    laws = chain.markov_parameters()
                                marg, tr = laws
                                state = np.exp(marg[s, mask])
                                for transition in tr[s:t]:
                                    state = state @ np.exp(
                                        transition[np.ix_(mask, mask)]
                                    )
                                value = state.sum()
                            vals.append(value)
                        sums[rows, u] += (weight * prob[:, None]) * np.asarray(vals)
        b = len(self.groups)
        rows = np.repeat(np.arange(len(ann)), b)
        out = ann.iloc[rows][
            ["gene", "gene_name", "chromosome", "start", "end"]
        ].reset_index(drop=True)
        out["start"] -= 1
        out["barcode"] = np.tile(factor.barcodes, len(ann))
        out["group"] = np.tile(self.groups, len(ann))
        out["p_one_segment"] = single[rows].clip(0, 1)
        p = sums[:, self.membership].reshape(-1, 2).clip(0, 1)
        p[out.group == 0] = np.nan
        out["p_wholly_baseline"], out["p_whole_gene_altered"] = p.T
        out["p_mixed_within_gene"] = (1 - p.sum(axis=1)).clip(0, 1)
        return out


def _gene_spans(a, z, lower, upper):
    """Group genes by possible pairs of first and last overlapping segments."""

    # A single base can straddle at most one gap in location space.
    def positions(x):
        before = np.searchsorted(upper, x, side="right")
        idx = np.minimum(before, len(lower) - 1)
        if len(lower):
            chance = np.where(
                before < len(lower),
                np.clip((x - lower[idx] + 1) / (upper[idx] - lower[idx] + 1), 0, 1),
                0,
            )
        else:
            chance = np.zeros(len(x))
        return before, chance

    s, ps = positions(a)
    t, pt = positions(z)
    shared = s == t
    result = {}
    for left, right, weights in (
        (s, t, np.where(shared, 1 - pt, (1 - ps) * (1 - pt))),
        (s, t + 1, np.where(shared, pt - ps, (1 - ps) * pt)),
        (s + 1, t, np.where(shared, 0, ps * (1 - pt))),
        (s + 1, t + 1, np.where(shared, ps, ps * pt)),
    ):
        for row in np.flatnonzero(weights > 0):
            key = (left[row], right[row])
            rows, probs = result.setdefault(key, ([], []))
            rows.append(row)
            probs.append(weights[row])
    return {
        k: (np.asarray(rows), np.asarray(probs)) for k, (rows, probs) in result.items()
    }


@dataclass(frozen=True)
class LocationGroupingResult:
    """Conditional partition search and location probabilities at its selected membership."""

    memberships: pd.DataFrame
    domains: tuple
    score: float | None
    trace: tuple
    budget_exhausted: bool


def group_cohort_locations(prepared, locations, *, grouping_options=None, initial=None):
    """Score each clone partition by summing over the layouts shared by its barcodes."""
    locations = tuple(locations)
    opts = _group_options(grouping_options)
    barcodes = prepared.bundle.barcodes
    if initial is not None:
        initial = np.asarray(initial)
        if initial.shape != (len(barcodes),) or not np.issubdtype(
            initial.dtype, np.integer
        ):
            raise ValueError("initial partition must give an integer label per barcode")
    if not locations:
        memberships = pd.DataFrame(
            dict(barcode=barcodes, group=np.zeros(len(barcodes), int))
        )
        return LocationGroupingResult(memberships, (), None, (), False)
    if any(not isinstance(loc, CohortBoundaryLocations) for loc in locations):
        raise TypeError("supply native cohort boundary locations")
    validate_disjoint_domains(loc.workspace for loc in locations)
    validate_grouping_inputs(
        prepared,
        [(loc.workspace, loc.source_posterior, loc.factor.resets) for loc in locations],
    )
    result = group_conditional_domains(
        [loc.factor for loc in locations], opts, initial=initial
    )
    labels = result["groups"]
    return LocationGroupingResult(
        pd.DataFrame(dict(barcode=barcodes, group=labels)),
        tuple(loc.condition(labels) for loc in locations),
        result["score"],
        tuple(result["trace"]),
        result["budget_exhausted"],
    )
