"""Opt-in genomic-axis partitioning with monotone local incompatibilities."""

import itertools
import logging

import numpy as np

from .depth_controls import DepthOptions, DepthWorkspace
from .grouping_axis import AxisScore, compress_phase
from .grouping_profile import fit
from .grouping_proposals import expression_profiles, tree_bipartitions
from .local_clone_evidence import SharedGeneEvidence, bipartitions, qualify

LOG = logging.getLogger("barcodecnv")


def genomic_inputs(calls, selected, options):
    data = calls.discovery.prepared.bundle.prepared()
    indices = np.flatnonzero(selected)
    depth = DepthOptions(
        outlier_probability=calls.metadata["depth_outlier_probability"],
        outlier_log_sd=calls.metadata["depth_outlier_log_sd"],
        likelihood_threads=options.threads,
    )
    if calls.kind == "dual":
        from .joint import JointWorkspace

        work = JointWorkspace(
            data,
            calls.model,
            calls.parameters,
            depth_options=depth,
            shared_phase=calls.discovery.shared_phase,
            phase_paths=calls.discovery.phase_paths,
        )
        if np.any(work.shared_potential != 0):
            raise ValueError("genomic_profile requires saved discovery phase paths")
        emissions = work.emissions(calls.parameters)
        phase = compress_phase(work.phase_transitions, indices)
        initial = work.phase_initial[indices]
    else:
        emissions = DepthWorkspace(data, calls.model, depth).emissions(calls.parameters)
        phase = np.full((max(0, len(indices) - 1), 2, 2), -np.log(2))
        initial = np.full((len(indices), 2), -np.log(2))
    raw = np.empty((len(calls.barcodes), len(indices), len(calls.model.states), 2))
    for j, emission in enumerate(emissions):
        raw[j] = (
            emission[indices] if calls.kind == "dual" else emission[indices, :, None]
        )
    positions = (data.grid.start[indices].astype(float) + data.grid.end[indices]) / 2
    chromosomes = np.asarray(data.grid.chrom)[indices]
    scorer = AxisScore(
        raw,
        chromosomes,
        positions,
        phase,
        initial,
        calls.model.initial,
        options.continuity_bp,
    )
    keys = list(
        zip(
            chromosomes.tolist(),
            (positions // options.proposal_window_bp).astype(int).tolist(),
        )
    )
    x = np.stack(
        [
            raw[:, np.array([v == key for v in keys])].sum(1).max(-1)
            for key in dict.fromkeys(keys)
        ],
        axis=1,
    )
    x -= x.max(2, keepdims=True)
    return scorer, x


def merge_comparisons(previous, current, eligible):
    """Test old-clone pieces newly placed together, without protecting old labels."""
    result = {}
    for group in sorted(set(current)):
        pieces = [
            tuple(map(int, np.flatnonzero((current == group) & (previous == old))))
            for old in sorted(set(previous))
        ]
        pieces = [tuple(i for i in v if i in eligible) for v in pieces]
        for left, right in itertools.combinations([v for v in pieces if v], 2):
            pair = tuple(sorted((left, right)))
            result[str(pair)] = [pair]
    return result


def group_genomic(calls, selected, options):
    n = len(calls.barcodes)
    local_mask = calls.assessed if options.local_region_filter == "all" else selected
    if not n or (
        not selected.any() and not (options.local_contrasts and local_mask.any())
    ):
        return np.zeros(n, int), {"status": "no_selected_regions"}
    LOG.info("Building genomic grouping axis for %s barcodes", n)
    if selected.any():
        scorer, x = genomic_inputs(calls, selected, options)
    else:
        # Local constraints can distinguish clones even with no globally
        # supported intervals. Do not silently reintroduce excluded evidence.
        scorer = None
        x = np.zeros((n, 0, len(calls.model.states)))
    cache = {}

    def evidence(ids):
        ids = tuple(sorted(ids))
        if ids not in cache:
            if len(cache) >= options.cache_size:
                cache.clear()
            cache[ids] = scorer.score_members(ids) if scorer is not None else 0.0
        return cache[ids]

    edges = set()

    def refit():
        return fit(
            x,
            calls.model.initial,
            options,
            cluster_evidence=evidence,
            incompatible=sorted(edges),
        )

    fitted = refit()
    LOG.info("Initial genomic partition: %s groups", len(set(fitted["z"])))
    history = [
        {"round": 0, "groups": fitted["z"].tolist(), "objective": fitted["score"]}
    ]
    rows = []
    status = "disabled"
    exhausted = fitted["budget_exhausted"]
    truncated = []
    excluded = []
    proposal_audit = []
    interval_audit = []
    if options.local_contrasts:
        local = SharedGeneEvidence(calls, options)
        excluded = [calls.barcodes[i] for i in range(n) if i not in local.eligible]
        assessed = calls.assess_regions()
        intervals = [
            (int(a), int(z))
            for a, z in zip(assessed.marker_starts, assessed.marker_stops)
            if local_mask[a:z].all()
        ]
        statuses = assessed.metrics_table()
        for a, z in intervals:
            i = int(np.flatnonzero(assessed.marker_starts == a)[0])
            interval_audit.append(
                dict(
                    region_id=str(statuses.iloc[i].region_id),
                    chromosome=str(assessed.chromosomes[i]),
                    start=int(assessed.starts[i]),
                    end=int(assessed.ends[i]),
                    call_status=str(statuses.iloc[i].status),
                    used_for_global=bool(selected[a:z].all()),
                )
            )
        comparisons = {}
        profiles = None
        for group in sorted(set(fitted["z"])):
            members = tuple(
                int(i)
                for i in np.flatnonzero(fitted["z"] == group)
                if i in local.eligible
            )
            pairs = list(bipartitions(members, options.max_exhaustive_barcodes))
            tree_pairs = []
            if len(members) > options.max_exhaustive_barcodes:
                if options.local_expression_tree:
                    if profiles is None:
                        profiles = expression_profiles(
                            local.bundle, options.local_tree_window_genes
                        )
                    tree_pairs = tree_bipartitions(profiles, members, calls.barcodes)
                    pairs = sorted(
                        set(tuple(sorted(pair)) for pair in pairs + tree_pairs)
                    )
                if not tree_pairs:
                    truncated.append(list(members))
            proposal_audit.append(
                dict(
                    members=list(members),
                    proposals=len(pairs),
                    tree_proposals=len(tree_pairs),
                    exhaustive=len(members) <= options.max_exhaustive_barcodes,
                )
            )
            if pairs:
                comparisons[str(members)] = pairs
        status = "converged"
        for iteration in range(options.max_local_rounds):
            if not comparisons:
                break
            table = local.screen(intervals, comparisons)
            accepted = qualify(table, options.local_threshold, options.local_overlap)
            new_edges = {
                tuple(sorted((i, j)))
                for row in table.loc[accepted].itertuples()
                for i in row.left
                for j in row.right
            }
            if not table.empty:
                table["call_status"] = table.candidate.map(
                    lambda i: interval_audit[i]["call_status"]
                )
                table["used_for_global"] = table.candidate.map(
                    lambda i: interval_audit[i]["used_for_global"]
                )
                table["accepted"] = table.index.isin(accepted)
                table["round"] = iteration + 1
                rows.extend(table.to_dict("records"))
            added = new_edges - edges
            if not added:
                break
            previous = fitted["z"].copy()
            edges.update(added)
            fitted = refit()
            exhausted |= fitted["budget_exhausted"]
            assert all(fitted["z"][i] != fitted["z"][j] for i, j in edges)
            history.append(
                {
                    "round": iteration + 1,
                    "groups": fitted["z"].tolist(),
                    "objective": fitted["score"],
                    "added_edges": sorted(added),
                }
            )
            comparisons = merge_comparisons(previous, fitted["z"], local.eligible)
            LOG.info(
                "Genomic grouping round %s: %s groups, %s incompatibilities",
                iteration + 1,
                len(set(fitted["z"])),
                len(edges),
            )
        else:
            if comparisons:
                status = "round_limit"
    z = fitted["z"]
    return z + 1, dict(
        status="complete",
        objective=float(fitted["score"]),
        search_budget_exhausted=bool(exhausted),
        trace=fitted["trace"],
        local_status=status,
        local_proposals=rows,
        local_history=history,
        incompatible_pairs=sorted(edges),
        singleton_only_groups=truncated,
        local_proposal_search=proposal_audit,
        local_intervals=interval_audit,
        local_excluded_barcodes=excluded,
        axis_evaluations=scorer.evaluations if scorer is not None else 0,
        input="fixed_genomic_axis",
        phase_assumption="shared residual phase per clone",
        diagnostic_barcode_order=list(calls.barcodes),
        local_span_policy="reciprocal_overlap_with_common_span_fallback",
        local_scope="expression-only; full-data candidates and calibration; conditional half-cell validation",
        assigned_conditional_probability=fitted["conditional"][
            np.arange(n), z
        ].tolist(),
    )
