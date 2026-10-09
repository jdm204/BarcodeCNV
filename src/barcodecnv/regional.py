"""Absolute calling inside discovery regions, with independent HMM boundaries."""

from dataclasses import asdict

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import pdist, squareform

from .data import Grid
from .depth_controls import DepthOptions, DepthWorkspace
from .fitting import FitOptions
from .hmm import HMMEngine
from .model import HaplotypeCNModel1
from .region_states import _StateEvidenceBuilder, validate_region_filter
from .stages import (
    CountsCloneGroupingResult,
    CountsRegionalCallResult,
    DualCloneGroupingResult,
    DualRegionalCallResult,
    RegionalCallResult,
    SubclonalDiscoveryResult,
)
from .total_cn import TotalCNModel3States


def _regions(discovery):
    """Union candidates, retaining endpoints as permitted internal changes."""
    b = discovery.prepared.bundle
    chrom = np.asarray(b.grid.chrom)
    pos = (b.grid.start.astype(float) + b.grid.end) / 2
    regions = []
    for c in dict.fromkeys(chrom):
        candidates = sorted(
            (r.start, r.end) for r in discovery.regions if r.chromosome == c
        )
        unions = []
        for lo, hi in candidates:
            if unions and lo <= unions[-1][1]:
                unions[-1][1] = max(unions[-1][1], hi)
            else:
                unions.append([lo, hi])
        endpoints = sorted({x for r in candidates for x in r})
        for lo, hi in unions:
            ix = np.flatnonzero((chrom == c) & (pos >= lo) & (pos < hi))
            if not len(ix):
                continue
            a, z = ix[0], ix[-1] + 1
            cuts = np.unique(
                [
                    a,
                    z,
                    *[
                        a + np.searchsorted(pos[a:z], x)
                        for x in endpoints
                        if lo < x < hi
                    ],
                ]
            )
            regions.append((a, z, cuts))
    return regions


def _transitions(bundle, model, a, z, cuts, restrict):
    n = len(model.states)
    if not restrict:
        grid = Grid(
            bundle.grid.chrom[a:z], bundle.grid.start[a:z], bundle.grid.end[a:z]
        )
        return model.cn_transitions(grid)
    tr = np.full((z - a - 1, n, n), -np.inf)
    tr[:, np.arange(n), np.arange(n)] = 0
    pos = (bundle.grid.start.astype(float) + bundle.grid.end) / 2
    mids = (pos[cuts[:-1]] + pos[cuts[1:] - 1]) / 2
    for j, k in enumerate(cuts[1:-1]):
        stay = np.exp(-(mids[j + 1] - mids[j]) / model.correlation_length_bp)
        step = (1 - stay) * np.broadcast_to(model.initial, (n, n)) + stay * np.eye(n)
        with np.errstate(divide="ignore"):
            tr[k - a - 1] = np.log(step)
    return tr


def _transition_factors(bundle, model, a, z, cuts, restrict):
    pos = (bundle.grid.start.astype(float) + bundle.grid.end) / 2
    if not restrict:
        stay = -np.diff(pos[a:z]) / model.correlation_length_bp
        with np.errstate(divide="ignore"):
            return stay, np.log(-np.expm1(stay))
    stay = np.zeros(z - a - 1)
    reset = np.full(z - a - 1, -np.inf)
    mids = (pos[cuts[:-1]] + pos[cuts[1:] - 1]) / 2
    for j, k in enumerate(cuts[1:-1]):
        persistence = np.exp(-(mids[j + 1] - mids[j]) / model.correlation_length_bp)
        with np.errstate(divide="ignore"):
            stay[k - a - 1] = np.log(persistence)
            reset[k - a - 1] = np.log1p(-persistence)
    return stay, reset


def call_regions(
    discovery,
    *,
    model=None,
    parameters=None,
    depth_options=DepthOptions(),
    fit_options=FitOptions(),
    restrict_boundaries=True,
    out=None,
):
    """Call only discovered regions; never pass messages across unassessed gaps.

    With no supplied parameters, calibration uses the full prepared sample, as
    in the current validated workflow. Supplying fitted parameters makes regional
    posteriors independent of outside observations. Neither calibration nor calling
    changes the discovery result. Dual calling integrates per-barcode CN × phase;
    discovery's shared phase is retained as provenance, not imposed on the HMM.
    """
    if not isinstance(discovery, SubclonalDiscoveryResult):
        raise TypeError("call_regions requires a typed subclonal discovery result")
    model = model or (
        TotalCNModel3States() if discovery.kind == "counts" else HaplotypeCNModel1()
    )
    if model.evidence_kind != discovery.kind:
        raise TypeError("CN model is incompatible with discovery evidence")
    if not isinstance(restrict_boundaries, bool):
        raise TypeError("restrict_boundaries must be boolean")
    b = discovery.prepared.bundle
    regions = _regions(discovery)
    evidence = _StateEvidenceBuilder(discovery, model, regions)
    mask = np.zeros(len(b.grid), bool)
    p = np.full((len(b.barcodes), len(b.grid), len(model.states)), np.nan)
    calibration = "supplied" if parameters is not None else "not_needed"
    calibration_diagnostics = None
    if regions:
        if b.reference_fractions.sum() <= 0:
            raise ValueError("absolute regional calling requires a fitted reference")
        data = b.prepared()
        if parameters is None:
            fitted = model.compile(data, depth_options=depth_options).fit_parameters(
                options=fit_options
            )
            parameters = fitted.parameters
            calibration_diagnostics = asdict(fitted)
            calibration = "whole_sample"
        if discovery.kind == "dual":
            from .joint import JointWorkspace

            workspace = JointWorkspace(
                data, model, parameters, depth_options=depth_options
            )
            emissions = workspace.emissions(parameters)
        else:
            workspace = None
            emissions = DepthWorkspace(data, model, depth_options).emissions(parameters)
        factorized = workspace is not None and workspace.factorized
        engines = []
        for a, z, cuts in regions:
            if factorized:
                stay, reset = _transition_factors(
                    b, model, a, z, cuts, restrict_boundaries
                )
                engines.append((stay, reset, workspace.phase_transitions[a : z - 1]))
                mask[a:z] = True
                continue
            cn = _transitions(b, model, a, z, cuts, restrict_boundaries)
            if workspace is None:
                initial = np.log(model.initial)
                tr = cn
            else:
                phase = workspace.phase_transitions[a : z - 1]
                k = len(model.states)
                tr = (cn[:, :, None, :, None] + phase[:, None, :, None, :]).reshape(
                    z - a - 1, 2 * k, 2 * k
                )
                initial = np.repeat(np.log(model.initial), 2) - np.log(2)
            engines.append(HMMEngine(tr, initial))
            mask[a:z] = True
        for i, emission in enumerate(emissions):
            evidence.add(
                i,
                emission,
                workspace.phase_transitions if workspace is not None else None,
            )
            for (a, z, _), engine in zip(regions, engines):
                if factorized:
                    from .joint_forward import marginals

                    post = marginals(emission[a:z], *engine, np.log(model.initial)).sum(
                        -1
                    )
                else:
                    post = engine.infer(emission[a:z].reshape(z - a, -1)).probabilities
                    if workspace is not None:
                        post = post.reshape(z - a, len(model.states), 2).sum(-1)
                p[i, a:z] = post
    result_type = (
        CountsRegionalCallResult
        if discovery.kind == "counts"
        else DualRegionalCallResult
    )
    result = result_type(
        discovery=discovery,
        model=model,
        parameters=parameters,
        probabilities=p,
        assessed=mask,
        state_evidence=evidence.finish(),
        metadata={
            "calibration_scope": calibration,
            "calibration_diagnostics": calibration_diagnostics,
            "restrict_boundaries": restrict_boundaries,
            "depth_outlier_probability": depth_options.outlier_probability,
            "depth_outlier_log_sd": depth_options.outlier_log_sd,
            "absolute_phase": "per_barcode_joint"
            if discovery.kind == "dual"
            else "none",
        },
    )
    if out is not None:
        result.save(out)
    return result


def group_clones(
    calls,
    *,
    method="hierarchical",
    region_filter="supported",
    max_groups=None,
    out=None,
):
    """Group supported between-barcode differences by default.

    region_filter="nonclonal" additionally includes unresolved candidates; "all"
    includes every assessed interval. Original calls and diagnostics are retained.

    Hierarchical selection mirrors the pilot (average linkage, silhouette,
    allowing single-barcode groups); it has no calibrated rejection/stability rule.
    By default every K from 2 to N-1 is considered; max_groups optionally caps it.
    Spectral distance margins are not posterior membership probabilities.
    No assessed genes returns every barcode unresolved rather than one clone.
    """
    from .spectral_clones import _bin_probabilities, _silhouette, call_depth_spectral

    if not isinstance(calls, RegionalCallResult):
        raise TypeError("group_clones requires regional calls")
    if method not in ("depth_spectral", "hierarchical"):
        raise ValueError(
            "regional grouping method must be depth_spectral or hierarchical"
        )
    if max_groups is not None and (
        isinstance(max_groups, bool)
        or not isinstance(max_groups, int)
        or max_groups < 2
    ):
        raise ValueError("max_groups must be None or an integer >=2")
    validate_region_filter(region_filter)
    selected = calls.region_mask(region_filter=region_filter)
    b = calls.discovery.prepared.bundle
    groups = np.zeros(len(b.barcodes), int)
    support = np.full(len(groups), np.nan)
    markers = np.unique(b.gene_markers[selected[b.gene_markers]])
    metadata = {
        "status": "no_selected_genes",
        "support_kind": "unavailable",
        "region_filter": region_filter,
        "selected_markers": int(selected.sum()),
    }
    if len(markers) and len(groups) >= 2:
        # Physical binning extends markers to adjacent midpoints. Give each
        # assessed component its own axis so it cannot fill an unassessed gap.
        components = np.empty(len(b.grid), dtype=object)
        # Split at exclusions, including internal clonal/unresolved intervals.
        # Never interpolate across a filtered gap or across chromosomes.
        active = np.flatnonzero(selected)
        boundaries = (
            np.flatnonzero(
                (np.diff(active) != 1)
                | (
                    np.asarray(b.grid.chrom)[active[1:]]
                    != np.asarray(b.grid.chrom)[active[:-1]]
                )
            )
            + 1
        )
        for run in np.split(active, boundaries):
            a, z = int(run[0]), int(run[-1]) + 1
            components[a:z] = f"{b.grid.chrom[a]}:{a}:{z}"
        grid = Grid(
            tuple(components[markers]), b.grid.start[markers], b.grid.end[markers]
        )
        probabilities = calls.classes[:, markers]
        cells = np.bincount(b.membership, minlength=len(groups))
        if method == "depth_spectral":
            result = call_depth_spectral(probabilities, cells, grid)
            groups = result.groups
            metadata.update(status="complete", feature_info=result.feature_info)
        else:
            bins = _bin_probabilities(probabilities, grid)
            x = bins[:, :, 1:].reshape(len(groups), -1)
            tree = linkage(x, method="average")
            distance = squareform(pdist(x))
            candidates = []
            limit = (
                len(groups) - 1
                if max_groups is None
                else min(max_groups, len(groups) - 1)
            )
            for k in range(2, limit + 1):
                lab = cut_tree(tree, n_clusters=k).ravel() + 1
                candidates.append((float(_silhouette(distance, lab)), k, lab))
            # Identical profiles do not constitute a discovered split.
            if candidates and np.any(distance > 0):
                best = max(candidates, key=lambda v: v[0])
                if best[0] > 0:
                    groups = best[2]
            metadata.update(
                status="complete",
                candidates=[{"silhouette": s, "groups": k} for s, k, _ in candidates],
            )
    labels = sorted(set(groups) - {0}, key=lambda g: (-sum(groups == g), g))
    mapping = {g: i + 1 for i, g in enumerate(labels)}
    groups = np.array([mapping.get(g, 0) for g in groups])
    cls = (
        CountsCloneGroupingResult if calls.kind == "counts" else DualCloneGroupingResult
    )
    result = cls(
        calls=calls, groups=groups, method=method, support=support, metadata=metadata
    )
    if out is not None:
        result.save(out)
    return result
