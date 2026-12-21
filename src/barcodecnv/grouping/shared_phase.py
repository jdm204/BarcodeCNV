"""Final fixed-tree phase integration. Discovery and tree search use prepared phase."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from ..core.numerics.logmath import compress_phase
from ..core.numerics.phase_guides import outlier_scores
from ..core.numerics.shared_phase import PhaseEvidence, PhaseTree, evaluate
from .partition_fit import TreeFit


class PhaseCollector:
    """Keep sparse emissions, never a full barcode x marker x state tensor."""

    def __init__(self, ph, starts, ends, eps):
        self.ph = ph
        self.starts = starts
        self.ends = ends
        self.eps = eps
        self.outliers = np.zeros(len(starts))
        self.rows = []

    def add(self, first, em, ase, weights):
        null = em[:, :, 0, :].mean(axis=-1)
        if self.eps:
            self.outliers += outlier_scores(
                ase, weights, self.ph, self.starts, self.ends, null
            )
        centered = em - null[:, :, None, None]
        bc, locus = np.nonzero(np.any(centered != 0, axis=(2, 3)))
        self.rows.append((bc + first, locus, centered[bc, locus]))

    def finish(self):
        bc, j, em = (np.concatenate(parts) for parts in zip(*self.rows))
        live, ix = np.unique(j, return_inverse=True)
        units = np.searchsorted(self.ends, live, side="right")
        bounds = np.unique(np.r_[0, np.flatnonzero(np.diff(units)) + 1, len(live)])
        transitions = np.concatenate((self.ph[:1], compress_phase(self.ph[1:], live)))[
            : len(live)
        ]
        if not np.allclose(transitions, transitions[:, ::-1, ::-1]):
            raise ValueError(
                "Clone sharing requires symmetric prepared phase transitions"
            )
        return PhaseEvidence(
            transitions,
            bounds[:-1],
            bounds[1:],
            self.outliers[units[bounds[:-1]]],
            self.eps,
            bc,
            ix.ravel(),
            em,
        )


@dataclass(frozen=True)
class TreePhase:
    placements: np.ndarray
    probabilities: np.ndarray
    joint: np.ndarray
    conditional: np.ndarray
    exact: np.ndarray

    def annotate(self, edges):
        """Report full marginal contrasts across all segments of each branch."""
        out = edges.copy()
        out["joint_log_bf"] = self.joint.sum(0)
        out["conditional_allele_log_bf"] = self.conditional.sum(0)
        return out

    def metadata(self, indices):
        return dict(
            segment_indices=indices.tolist(),
            probabilities=self.probabilities.tolist(),
            joint=self.joint.tolist(),
            conditional=self.conditional.tolist(),
            exact=self.exact.tolist(),
        )


def _score_segment(model, record, z, k, grid, af, weights, seed, *, placements):
    # The grid includes the independent allele term. Only the RNA remainder
    # belongs in the shared marginal. The independent scores seed guides.
    independent = np.zeros((k, af.shape[1]))
    np.add.at(independent, z, af)
    return evaluate(
        model,
        record,
        z,
        grid - af,
        weights,
        independent,
        seed=seed,
        placements=placements,
    )


def prepare_records(evidence, options):
    channels = evidence.channels
    if not options.regulatory_probability:
        return channels.phase_records
    from ..core.numerics.regulatory import proposal_guides, regulatory_record

    guides = proposal_guides(channels.model)
    lp = PhaseTree.build(
        evidence.state_prior, channels.state_groups, [], [], 0
    ).log_prior

    def prepare(r):
        return regulatory_record(
            channels.phase_records[r],
            lp,
            guides,
            options.regulatory_probability,
            [options.seed, r],
        )

    with ThreadPoolExecutor(max_workers=options.threads) as pool:
        return tuple(pool.map(prepare, range(len(channels.phase_records))))


def score_fixed_tree(evidence, fit: TreeFit, options, *, records=None):
    """Integrate homolog/ASE paths on the selected offset grid in segment order."""
    channels = evidence.channels
    if not channels.phase_records:
        return None
    if records is None:
        records = prepare_records(evidence, options)
    z = np.asarray(fit.membership, dtype=int)
    messages = fit.messages
    edges = (
        np.column_stack((messages.parents, messages.children))
        if messages is not None
        else np.empty((0, 2), dtype=int)
    )
    if len(channels.phase_records) != evidence.ll_grid.shape[2]:
        raise ValueError("Phase records must align with included segments")
    model = PhaseTree.build(
        evidence.state_prior,
        channels.state_groups,
        edges,
        fit.reset_probabilities,
        messages.root if messages is not None else 0,
    )

    def score(r):
        lw = evidence.mu_log_w
        return _score_segment(
            model,
            records[r],
            z,
            fit.n_groups,
            evidence.ll_grid[:, :, r],
            channels.grid.alleles[:, r],
            lw[:, r] if lw.ndim == 2 else lw,
            np.random.SeedSequence([options.seed, r]),
            placements=True,
        )

    with ThreadPoolExecutor(max_workers=options.threads) as pool:
        results = list(pool.map(score, range(len(channels.phase_records))))
    return TreePhase(
        sum(r.placement for r in results),
        np.stack([r.probabilities for r in results]),
        np.stack([r.joint for r in results]),
        np.stack([r.conditional_alleles for r in results]),
        np.array([r.exact for r in results]),
    )


def assigned_state_probabilities(
    grouping, options, labels, prior, records, grid, weights, alleles, groups, indices
):
    """Recondition the fitted F81 tree on assigned barcodes and active RNA offsets."""
    from ..core.cn_states import state_configuration_groups

    meta = grouping.metadata
    fit_order = {r: i for i, r in enumerate(meta["shared_phase"]["segment_indices"])}
    names, orientations = state_configuration_groups(grouping.calls.model, True)
    if tuple(labels) != names or len(records) != grid.shape[2]:
        raise ValueError("Phase evidence must align with the clone-state grid")
    edges = meta["tree_edges"]
    model = PhaseTree.build(
        prior,
        orientations,
        [(edge["parent"] - 1, edge["child"] - 1) for edge in edges],
        [edge["reset_probability"] for edge in edges],
        edges[-1]["parent"] - 1 if edges else 0,
    )
    k = max(meta["fit_groups"])
    assigned = grouping.groups > 0
    z = grouping.groups[assigned] - 1

    def score(r):
        record = records[r]
        if options.regulatory_probability:
            from ..core.numerics.regulatory import proposal_guides, regulatory_record

            record = regulatory_record(
                record,
                model.log_prior,
                proposal_guides(grouping.calls.model),
                options.regulatory_probability,
                [options.seed, fit_order[r]],
            )
        result = _score_segment(
            model,
            record,
            z,
            k,
            grid[:, assigned, r, :],
            alleles[assigned, r],
            weights[:, r] if weights.ndim == 2 else weights,
            np.random.SeedSequence([options.seed, fit_order[r]]),
            placements=False,
        )
        return result.probabilities[groups - 1]

    with ThreadPoolExecutor(max_workers=options.threads) as pool:
        return np.stack(list(pool.map(score, indices)), axis=1)
