"""Evidence adapters for a shared boundary search.

Counts use additive segment emissions. Dual evidence retains a two-state phase
transfer matrix per CN state and segment; phase is never reset at a CN cut.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import logsumexp

from ..core.numerics.boundary_evidence_kernels import (
    _build_tree_from_emissions as _build_tree_from_emissions,
)
from ..core.numerics.boundary_evidence_kernels import (
    _build_tree_internal as _build_tree_internal,
)
from ..core.numerics.boundary_evidence_kernels import (
    _compute_fixed_segment_ops as _compute_fixed_segment_ops,
)
from ..core.numerics.boundary_evidence_kernels import (
    _compute_interval_ops as _compute_interval_ops,
)
from ..core.numerics.boundary_evidence_kernels import (
    _compute_unit_ops as _compute_unit_ops,
)
from ..core.numerics.boundary_evidence_kernels import (
    _copy_op as _copy_op,
)
from ..core.numerics.boundary_evidence_kernels import (
    _event_probability_numba as _event_probability_numba,
)
from ..core.numerics.boundary_evidence_kernels import (
    _linear_product_range as _linear_product_range,
)
from ..core.numerics.boundary_evidence_kernels import (
    _local_evidence_numba as _local_evidence_numba,
)
from ..core.numerics.boundary_evidence_kernels import (
    _mm2 as _mm2,
)
from ..core.numerics.boundary_evidence_kernels import (
    _mul3 as _mul3,
)
from ..core.numerics.boundary_evidence_kernels import (
    _mul_into as _mul_into,
)
from ..core.numerics.boundary_evidence_kernels import (
    _mul_with_bridge as _mul_with_bridge,
)
from ..core.numerics.boundary_evidence_kernels import (
    _pure_phase_bridge as _pure_phase_bridge,
)
from ..core.numerics.boundary_evidence_kernels import (
    _query_phase_tree as _query_phase_tree,
)
from ..core.numerics.boundary_evidence_kernels import (
    _range_op_omitting as _range_op_omitting,
)
from ..core.numerics.boundary_evidence_kernels import (
    _range_product_scalar as _range_product_scalar,
)
from ..core.numerics.boundary_transitions import fit_transitions
from ..core.numerics.hmm import HMMEngine


class BoundaryChain:
    """A small HMM over segments, with an explicit numerical-to-CN state map."""

    def __init__(self, engine, emission, state_map, state_count):
        self.engine, self.emission = engine, emission
        self.state_map = np.asarray(state_map)
        self.posterior = engine.infer(emission)
        self._markov_params = None
        self.probabilities = np.stack(
            [
                self.posterior.probabilities[:, self.state_map == k].sum(1)
                for k in range(state_count)
            ],
            axis=1,
        )
        self.path = self.state_map[engine.viterbi(emission)[0]]

    def _get_markov_parameters(self):
        if self._markov_params is None:
            self._markov_params = self.posterior.markov_parameters()
        return self._markov_params

    def change_probability(self):
        marginals, transitions = self._get_markov_parameters()
        same = self.state_map[:, None] == self.state_map[None, :]
        return np.clip(
            1 - np.exp(marginals[:-1, :, None] + transitions)[:, same].sum(1), 0, 1
        )

    def event_probability(self, a, z, states):
        allowed = np.isin(self.state_map, states)
        marginals, transitions = self._get_markov_parameters()
        return float(_event_probability_numba(marginals, transitions, a, z, allowed))


class CountsBoundaryEvidence:
    def __init__(self, emission, prior):
        from .shared_boundaries import _prefix

        self.prefix = _prefix(emission)
        self.n = emission.shape[1]
        self.prior = prior

    def focal_prefixes(self):
        return (self.prefix,)

    def fit(self, cuts, options, *, relocation_seed=None):
        return fit_transitions(
            np.diff(self.prefix[:, cuts], axis=1),
            self.prior,
            options,
            initial=relocation_seed,
        )

    def upper_bound(self, cuts):
        from ..core.numerics.boundary_transitions import state_evidence_upper_bound

        return state_evidence_upper_bound(
            np.diff(self.prefix[:, cuts], axis=1), self.prior
        )

    def evidence(self, cuts, reset):
        from .shared_boundaries import _state_evidence

        return _state_evidence(self.prefix, np.asarray(cuts), self.prior, reset)

    def chains(self, cuts, resets):
        from .shared_boundaries import _engine

        engine = _engine(len(cuts) - 1, self.prior, resets)
        return [
            BoundaryChain(engine, e, np.arange(len(self.prior)), len(self.prior))
            for e in np.diff(self.prefix[:, cuts], axis=1)
        ]

    def local_evidence(self, a, z):
        return self.prefix[:, z] - self.prefix[:, a]


@dataclass(frozen=True)
class GeneSpan:
    """Individual gene span mapped onto a block's marker axis."""

    name: str
    m_lo: int
    m_hi: int
    depth: float
    start_bp: int
    end_bp: int
    ambiguous_snps: int = 0


def select_flank_logo_candidates(
    gene_memberships,
    marker_depths,
    marker_coords,
    m_a: int,
    m_z: int,
    cut_pos: int | None,
    side: int,
    *,
    local_window_bp: int = 2_000_000,
):
    """Select global top-1 and local in-window top-3 individual genes on a flank.

    For local candidates, intersects each gene's marker slice with the physical
    ``local_window_bp`` window adjacent to ``cut_pos``, ranks by observed depth
    strictly inside that intersection (excluding genes with zero in-window
    observations), and returns that same in-window depth as the numerator paired
    with the in-window total depth as denominator.

    Returns ``(flank_total, candidates)`` where each candidate is
    ``(GeneSpan, candidate_depth, denominator_depth)``.
    """
    flank_depths = marker_depths[m_a:m_z]
    flank_total = float(flank_depths.sum())
    if flank_total <= 0.0:
        return flank_total, []

    flank_genes = []
    for g in gene_memberships:
        if g.m_hi <= m_a or g.m_lo >= m_z:
            continue
        ov_a = max(g.m_lo, m_a)
        ov_z = min(g.m_hi, m_z)
        g_depth = float(marker_depths[ov_a:ov_z].sum())
        if g_depth > 0.0:
            flank_genes.append((g, g_depth))
    if not flank_genes:
        return flank_total, []

    candidates = []
    seen = set()
    # 1. Global highest-depth individual gene across the full flank.
    g_glob, d_glob = max(flank_genes, key=lambda item: (item[1], -item[0].m_lo))
    candidates.append((g_glob, d_glob, flank_total))
    seen.add((g_glob.m_lo, g_glob.m_hi))

    # 2. Top-3 highest-depth individual genes measured strictly inside the
    # physical local_window_bp window adjacent to cut_pos.
    if cut_pos is not None and local_window_bp > 0 and marker_coords is not None:
        if side == 0:
            in_win_m = (cut_pos - marker_coords[m_a:m_z, 1]) <= local_window_bp
        else:
            in_win_m = (marker_coords[m_a:m_z, 0] - cut_pos) <= local_window_bp
        if np.any(in_win_m):
            win_depths = np.where(in_win_m, flank_depths, 0.0)
            win_total = float(win_depths.sum())
            if win_total > 0.0:
                win_prefix = np.empty(len(win_depths) + 1, dtype=np.float64)
                win_prefix[0] = 0.0
                np.cumsum(win_depths, out=win_prefix[1:])
                local_genes = []
                for g, _ in flank_genes:
                    rel_a = max(g.m_lo, m_a) - m_a
                    rel_z = min(g.m_hi, m_z) - m_a
                    g_win_depth = float(win_prefix[rel_z] - win_prefix[rel_a])
                    if g_win_depth > 0.0:
                        local_genes.append((g, g_win_depth))
                local_genes.sort(
                    key=lambda item: (-item[1], item[0].m_lo, item[0].m_hi)
                )
                for g_loc, d_loc in local_genes[:3]:
                    key = (g_loc.m_lo, g_loc.m_hi)
                    if key not in seen:
                        candidates.append((g_loc, d_loc, win_total))
                        seen.add(key)

    return flank_total, candidates


class PhaseProducts:
    """Linear-memory range products; query cost is logarithmic in marker count."""

    def __init__(self, leaves, *, _tree=None, _size=None):
        if _tree is not None:
            self.size = _size
            self.tree = _tree
            identity = np.full(_tree.shape[1:], -np.inf)
            identity[..., 0, 0] = identity[..., 1, 1] = 0.0
            self.identity = identity
        else:
            self.size = 1 << (leaves.shape[0] - 1).bit_length()
            identity = np.full(leaves.shape[1:], -np.inf)
            identity[..., 0, 0] = identity[..., 1, 1] = 0.0
            self.identity = identity
            self.tree = np.broadcast_to(
                identity, (2 * self.size, *identity.shape)
            ).copy()
            self.tree[self.size : self.size + len(leaves)] = leaves
            _build_tree_internal(self.tree, self.size)
        # Cache small segment operators, never full per-candidate marker arrays.
        self.product = lru_cache(maxsize=4096)(self._product)

    @classmethod
    def from_emissions(cls, emission, entry):
        size = 1 << (emission.shape[1] - 1).bit_length()
        tree = _build_tree_from_emissions(emission, entry, size)
        return cls(None, _tree=tree, _size=size)

    def _product(self, a, z):
        if a >= z:
            return self.identity
        return _query_phase_tree(self.tree, self.size, a, z)


class FixedPhaseProducts:
    """O(M) linear-sweep segment operators for fixed-cut dual evaluation.

    Avoids allocating the O(M * B * K) segment tree when all queried ranges
    align with a known partition (and its single-cut deletions / local runs).
    """

    def __init__(self, emission, entry, cuts):
        self._emission = emission
        self._entry = entry
        cuts_arr = np.asarray(cuts, dtype=np.int64)
        self._cut_to_idx = {int(c): i for i, c in enumerate(cuts_arr)}
        self._seg_full, self._seg_tail = _compute_fixed_segment_ops(
            emission, entry, cuts_arr
        )
        identity = np.full(
            (emission.shape[0], emission.shape[2], 2, 2), -np.inf, dtype=np.float64
        )
        identity[..., 0, 0] = identity[..., 1, 1] = 0.0
        self.identity = identity
        self.product = lru_cache(maxsize=4096)(self._product)

    def _product(self, a, z):
        if a >= z:
            return self.identity
        iz = self._cut_to_idx.get(z)
        if iz is not None:
            ia = self._cut_to_idx.get(a)
            if ia is not None:
                if ia + 1 == iz:
                    return self._seg_full[ia]
                acc = self._seg_full[ia].copy()
                for s in range(ia + 1, iz):
                    _mul_into(acc, self._seg_full[s], acc)
                return acc
            ia_tail = self._cut_to_idx.get(a - 1)
            if ia_tail is not None:
                if ia_tail + 1 == iz:
                    return self._seg_tail[ia_tail]
                acc = self._seg_tail[ia_tail].copy()
                for s in range(ia_tail + 1, iz):
                    _mul_into(acc, self._seg_full[s], acc)
                return acc
        return _linear_product_range(self._emission, self._entry, a, z)


class DualBoundaryEvidence:
    def __init__(
        self,
        emission,
        prior,
        phase,
        phase_initial,
        *,
        fixed_cuts=None,
        unit_bounds=None,
        unit_labels=None,
        unit_depths=None,
        unit_coords=None,
        unit_span_coords=None,
        gene_memberships=None,
        marker_depths=None,
        marker_coords=None,
    ):
        self.prior = prior
        self.phase_initial = phase_initial
        # Remove only constants independent of BOTH CN and phase.
        self.emission = np.ascontiguousarray(
            emission - emission.max(axis=(2, 3), keepdims=True)
        )
        entry = np.ascontiguousarray(
            np.concatenate((np.array([[[0.0, -np.inf], [-np.inf, 0.0]]]), phase))
        )
        self._entry = entry
        self._unit_starts = None
        self._unit_ends = None
        self._unit_to_marker = None
        self._unit_tail = None
        self._unit_bridge = None
        self.unit_labels = unit_labels
        self.unit_depths = (
            None if unit_depths is None else np.asarray(unit_depths, dtype=np.float64)
        )
        self.unit_coords = (
            None if unit_coords is None else np.asarray(unit_coords, dtype=np.int64)
        )
        self._unit_span_coords = (
            None
            if unit_span_coords is None
            else np.asarray(unit_span_coords, dtype=np.int64)
        )
        self.gene_memberships = (
            None if gene_memberships is None else tuple(gene_memberships)
        )
        self._marker_depths = (
            None
            if marker_depths is None
            else np.asarray(marker_depths, dtype=np.float64)
        )
        self._marker_coords = (
            None if marker_coords is None else np.asarray(marker_coords, dtype=np.int64)
        )
        if unit_bounds is not None:
            if fixed_cuts is not None:
                raise ValueError("unit_bounds and fixed_cuts cannot be combined")
            u_starts = np.asarray(unit_bounds[0], dtype=np.int64)
            u_ends = np.asarray(unit_bounds[1], dtype=np.int64)
            self._unit_starts = u_starts
            self._unit_ends = u_ends
            self._unit_to_marker = np.append(u_starts, emission.shape[1])
            self.n = len(u_starts)
            unit_full, unit_tail, unit_bridge = _compute_unit_ops(
                self.emission, entry, u_starts, u_ends
            )
            self._unit_tail = unit_tail
            self._unit_bridge = unit_bridge
            self.products = PhaseProducts(unit_full)
        else:
            self.n = emission.shape[1]
            if fixed_cuts is not None:
                self.products = FixedPhaseProducts(self.emission, entry, fixed_cuts)
            else:
                self.products = PhaseProducts.from_emissions(self.emission, entry)

    def marker_cuts(self, cuts):
        if self._unit_to_marker is None:
            return tuple(int(c) for c in cuts)
        return tuple(int(self._unit_to_marker[c]) for c in cuts)

    def raw_cut_gap(self, grid, ix, cut):
        """Inclusive raw observation gap between the markers flanking ``cut``."""
        m_cut = (
            int(self._unit_to_marker[cut])
            if self._unit_to_marker is not None
            else int(cut)
        )
        return int(grid.end[ix[m_cut - 1]]), int(grid.start[ix[m_cut]] - 1)

    def cut_gap(self, grid, ix, cut):
        """Inclusive allowed cut gap respecting atomic unit genomic extents."""
        if self._unit_span_coords is not None:
            lo = int(self._unit_span_coords[cut - 1, 1])
            hi = int(self._unit_span_coords[cut, 0] - 1)
            if lo <= hi:
                return lo, hi
        return self.raw_cut_gap(grid, ix, cut)

    def focal_prefixes(self):
        from .shared_boundaries import _prefix

        # Mix the marginal phase prior at each observation for proposal
        # ranking. The full phase transfer operators score every candidate.
        values = logsumexp(
            self.emission + self.phase_initial[None, :, None, :], axis=-1
        )
        if self._unit_starts is not None:
            unit_vals = np.empty(
                (values.shape[0], len(self._unit_starts), values.shape[2]),
                dtype=np.float64,
            )
            for u, (lo, hi) in enumerate(zip(self._unit_starts, self._unit_ends)):
                unit_vals[:, u, :] = values[:, lo:hi, :].sum(axis=1)
            return (_prefix(unit_vals),)
        return (_prefix(values),)

    def operators(self, cuts):
        return np.stack(
            [self.products.product(a, z) for a, z in zip(cuts, cuts[1:])], axis=1
        )

    def omitted_operators(self, cuts, omit_unit):
        """Exact segment operators with one unit replaced by its pure-phase bridge."""
        if self._unit_bridge is None:
            raise RuntimeError("omitted_operators requires unit_bounds")
        ops = []
        for a, z in zip(cuts, cuts[1:]):
            if a <= omit_unit < z:
                left = self.products.product(a, omit_unit)
                right = self.products.product(omit_unit + 1, z)
                ops.append(_mul_with_bridge(left, self._unit_bridge[omit_unit], right))
            else:
                ops.append(self.products.product(a, z))
        return np.stack(ops, axis=1)

    def omitted_range_operators(self, cuts, omit_lo, omit_hi):
        """Exact segment operators with marker slice ``[omit_lo, omit_hi)`` omitted.

        Emissions inside ``[omit_lo, omit_hi)`` are zeroed while preserving exact
        phase transitions across the omitted markers. Works for both unit-level
        and marker-level partitions.
        """
        omit_lo = int(omit_lo)
        omit_hi = int(omit_hi)
        if omit_lo >= omit_hi:
            return self.operators(cuts)
        ops = []
        if self._unit_starts is not None:
            m_cuts = self.marker_cuts(cuts)
            for a, z, m_a, m_z in zip(cuts, cuts[1:], m_cuts, m_cuts[1:]):
                if omit_hi <= m_a or omit_lo >= m_z:
                    ops.append(self.products.product(a, z))
                    continue
                ov_lo = max(omit_lo, m_a)
                ov_hi = min(omit_hi, m_z)
                u_ov_lo = max(
                    a, int(np.searchsorted(self._unit_ends, ov_lo, side="right"))
                )
                u_ov_hi = min(
                    z, int(np.searchsorted(self._unit_starts, ov_hi, side="left"))
                )
                if u_ov_lo >= u_ov_hi:
                    ops.append(self.products.product(a, z))
                elif (
                    u_ov_hi - u_ov_lo == 1
                    and omit_lo <= int(self._unit_starts[u_ov_lo])
                    and omit_hi >= int(self._unit_ends[u_ov_lo])
                ):
                    u = u_ov_lo
                    left = self.products.product(a, u)
                    right = self.products.product(u + 1, z)
                    ops.append(_mul_with_bridge(left, self._unit_bridge[u], right))
                else:
                    left = self.products.product(a, u_ov_lo)
                    mid = _range_op_omitting(
                        self.emission,
                        self._entry,
                        int(self._unit_starts[u_ov_lo]),
                        int(self._unit_ends[u_ov_hi - 1]),
                        omit_lo,
                        omit_hi,
                    )
                    right = self.products.product(u_ov_hi, z)
                    ops.append(_mul3(left, mid, right))
        else:
            for a, z in zip(cuts, cuts[1:]):
                if omit_hi <= a or omit_lo >= z:
                    ops.append(self.products.product(a, z))
                    continue
                ov_lo = max(a, omit_lo)
                ov_hi = min(z, omit_hi)
                left = self.products.product(a, ov_lo)
                bridge = _pure_phase_bridge(self._entry, ov_lo, ov_hi)
                right = self.products.product(ov_hi, z)
                ops.append(_mul_with_bridge(left, bridge, right))
        return np.stack(ops, axis=1)

    def _score_ops(self, ops, n_cuts, options):
        from ..core.numerics.boundary_phase import fit_phase_transitions, phase_evidence

        penalty = (n_cuts - 2) * options.boundary_penalty
        if options.learn_reset_probabilities:
            fit = fit_phase_transitions(ops, self.prior, self.phase_initial[0], options)
            return float(fit.evidence.sum()) + float(fit.log_prior) - penalty
        ev = phase_evidence(
            ops,
            self.prior,
            self.phase_initial[0],
            np.full(n_cuts - 2, options.reset_probability),
        )
        return float(ev.sum()) - penalty

    def score_omitting_range(self, cuts, omit_lo, omit_hi, options):
        """Exact penalized partition score when markers in ``[omit_lo, omit_hi)`` are omitted."""
        ops = self.omitted_range_operators(cuts, omit_lo, omit_hi)
        return self._score_ops(ops, len(cuts), options)

    def cut_logo_sensitivity(self, cuts, options, *, local_window_bp: int = 2_000_000):
        """Leave-one-gene-out removal gain for every interior cut in ``cuts``.

        Tests omitting individual gene spans (rather than transitively merged
        search islands) on each adjacent flank — both the global highest-depth
        gene on the flank and the top-3 highest-depth genes within
        ``local_window_bp`` of the cut — while preserving phase continuity across
        the omitted gene. Ambiguous SNPs shared by overlapping genes are omitted
        whenever any covering gene is omitted, while SNPs unique to an
        overlapping neighbour are retained.

        Returns an empty dict when gene span memberships are unavailable.
        """
        if self.gene_memberships is None or self._marker_depths is None:
            return {}
        m_cuts = self.marker_cuts(cuts)
        score_cache = {}

        def _cached_omit_score(c_tuple, g_lo, g_hi):
            key = (c_tuple, g_lo, g_hi)
            val = score_cache.get(key)
            if val is None:
                val = self.score_omitting_range(c_tuple, g_lo, g_hi, options)
                score_cache[key] = val
            return val

        out = {}
        for j in range(1, len(cuts) - 1):
            deleted = cuts[:j] + cuts[j + 1 :]
            best_gain = np.inf
            best_gene = ""
            best_frac = 0.0
            best_ambig = 0
            tested_any_gene = False
            if self._unit_span_coords is not None:
                cut_pos = int(
                    (
                        self._unit_span_coords[cuts[j] - 1, 1]
                        + self._unit_span_coords[cuts[j], 0]
                        - 1
                    )
                    // 2
                )
            elif self._marker_coords is not None:
                cut_pos = int(
                    (
                        self._marker_coords[m_cuts[j] - 1, 1]
                        + self._marker_coords[m_cuts[j], 0]
                        - 1
                    )
                    // 2
                )
            else:
                cut_pos = None

            tested_slices = set()
            for side, (m_a, m_z) in enumerate(
                ((m_cuts[j - 1], m_cuts[j]), (m_cuts[j], m_cuts[j + 1]))
            ):
                flank_total, candidates = select_flank_logo_candidates(
                    self.gene_memberships,
                    self._marker_depths,
                    self._marker_coords,
                    m_a,
                    m_z,
                    cut_pos,
                    side,
                    local_window_bp=local_window_bp,
                )
                if flank_total <= 0.0:
                    gain = -float(options.boundary_penalty)
                    if gain < best_gain:
                        best_gain, best_gene, best_frac, best_ambig = gain, "", 0.0, 0
                    tested_any_gene = True
                    continue
                for g_cand, d_cand, denom in candidates:
                    if g_cand.m_lo >= g_cand.m_hi:
                        continue
                    tested_any_gene = True
                    slice_key = (g_cand.m_lo, g_cand.m_hi)
                    frac = min(1.0, float(d_cand / denom)) if denom > 0.0 else 0.0
                    if slice_key in tested_slices:
                        continue
                    tested_slices.add(slice_key)
                    gain = _cached_omit_score(
                        cuts, g_cand.m_lo, g_cand.m_hi
                    ) - _cached_omit_score(deleted, g_cand.m_lo, g_cand.m_hi)
                    if gain < best_gain:
                        best_gain = gain
                        best_gene = g_cand.name
                        best_frac = frac
                        best_ambig = int(g_cand.ambiguous_snps)
            if not tested_any_gene:
                out[j] = dict(
                    logo_removal_gain=float("nan"),
                    dominant_flank_gene="",
                    dominant_flank_obs_fraction=float("nan"),
                    dominant_flank_ambiguous_snps=0,
                    logo_status="no_overlapping_gene",
                )
            else:
                out[j] = dict(
                    logo_removal_gain=float(best_gain),
                    dominant_flank_gene=best_gene,
                    dominant_flank_obs_fraction=float(best_frac),
                    dominant_flank_ambiguous_snps=int(best_ambig),
                    logo_status="tested",
                )
        return out

    def fit(self, cuts, options, *, relocation_seed=None):
        from ..core.numerics.boundary_phase import fit_phase_transitions

        return fit_phase_transitions(
            self.operators(cuts),
            self.prior,
            self.phase_initial[0],
            options,
            initial=relocation_seed,
        )

    def upper_bound(self, cuts):
        from ..core.numerics.boundary_phase import phase_evidence_upper_bound

        return phase_evidence_upper_bound(
            self.operators(cuts), self.prior, self.phase_initial[0]
        )

    def evidence(self, cuts, reset):
        from ..core.numerics.boundary_phase import phase_evidence

        return phase_evidence(
            self.operators(cuts),
            self.prior,
            self.phase_initial[0],
            np.full(len(cuts) - 2, reset),
        )

    def local_evidence(self, a, z):
        # A local constant-state score starts with the phase prior AT its first
        # observation, not the entry transition from the preceding segment.
        if self._unit_starts is not None:
            m_a = int(self._unit_starts[a])
            if a + 1 == z:
                tail = self._unit_tail[a]
            else:
                tail = np.empty_like(self._unit_tail[a])
                _mul_into(self._unit_tail[a], self.products.product(a + 1, z), tail)
            return _local_evidence_numba(
                self.emission[:, m_a],
                tail,
                self.phase_initial[m_a],
            )
        return _local_evidence_numba(
            self.emission[:, a],
            self.products.product(a + 1, z),
            self.phase_initial[a],
        )

    def chains(self, cuts, resets):
        operators = self.operators(cuts)
        k = len(self.prior)
        cn = (1 - resets[:, None, None]) * np.eye(k) + resets[
            :, None, None
        ] * self.prior
        with np.errstate(divide="ignore"):
            cn = np.log(cn)
        result = []
        for op in operators:
            # Integrate interior phase states, keeping phase at segment ends.
            initial = (
                np.log(self.prior)[:, None]
                + logsumexp(self.phase_initial[0][None, :, None] + op[0], axis=1)
            ).ravel()
            transitions = (
                cn[:, :, None, :, None] + op[1:].transpose(0, 2, 1, 3)[:, None]
            ).reshape(len(resets), 2 * k, 2 * k)
            # Backward normalization converts these evidence-bearing factors to
            # an ordinary posterior Markov chain for the existing HMM adapter.
            backward = np.zeros((len(cuts) - 1, 2 * k))
            for j in range(len(resets) - 1, -1, -1):
                backward[j] = logsumexp(transitions[j] + backward[j + 1][None], axis=1)
            tr = transitions + backward[1:, None, :]
            normal = logsumexp(tr, axis=2, keepdims=True)
            # Unreachable phase states can have no continuation under a hard
            # phase constraint. Their transition rows are arbitrary normalized
            # rows: no posterior mass enters them.
            tr = np.subtract(
                tr,
                normal,
                out=np.full_like(tr, -np.log(2 * k)),
                where=np.isfinite(normal),
            )
            ini = initial + backward[0]
            ini -= logsumexp(ini)
            engine = HMMEngine(tr, ini)
            result.append(
                BoundaryChain(
                    engine, np.zeros_like(backward), np.repeat(np.arange(k), 2), k
                )
            )
        return result
