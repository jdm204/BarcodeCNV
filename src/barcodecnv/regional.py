"""Absolute calling inside discovery regions, with independent HMM boundaries."""

from dataclasses import asdict

import numpy as np

from .data import Grid
from .depth_controls import DepthOptions, DepthWorkspace
from .fitting import FitOptions
from .hmm import HMMEngine
from .model import HaplotypeCNModel1
from .region_states import _StateEvidenceBuilder
from .stages import (
    CountsRegionalCallResult,
    DualRegionalCallResult,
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
    reference=None,
    parameters=None,
    depth_options=DepthOptions(),
    fit_options=FitOptions(),
    restrict_boundaries=True,
    out=None,
):
    """Call only discovered regions; never pass messages across unassessed gaps.

    reference optionally attaches a fitted/profile reference to a new discovery
    object; the input measurements and discovery are unchanged.
    With no supplied parameters, calibration uses the full prepared sample, as
    in the current validated workflow. Supplying fitted parameters makes regional
    posteriors independent of outside observations. Neither calibration nor calling
    changes the discovery result. Dual calling and calibration use discovery's
    correlated phase paths, with barcode-specific CN states. Legacy marginal-only
    discoveries retain independent transfer; missing phase uses the original prior.
    """
    if not isinstance(discovery, SubclonalDiscoveryResult):
        raise TypeError("call_regions requires a typed subclonal discovery result")
    if reference is not None:
        from dataclasses import replace

        from .evidence import with_reference

        discovery = replace(
            discovery, prepared=with_reference(discovery.prepared, reference)
        )
    model = model or (
        TotalCNModel3States() if discovery.kind == "counts" else HaplotypeCNModel1()
    )
    if model.evidence_kind != discovery.kind:
        raise TypeError("CN model is incompatible with discovery evidence")
    if not isinstance(restrict_boundaries, bool):
        raise TypeError("restrict_boundaries must be boolean")
    b = discovery.prepared.bundle
    shared_phase = getattr(discovery, "shared_phase", None)
    phase_paths = getattr(discovery, "phase_paths", None)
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
            if discovery.kind == "dual":
                from .joint import fit_joint_depth

                fitted = fit_joint_depth(
                    data,
                    model,
                    options=fit_options,
                    depth_options=depth_options,
                    shared_phase=shared_phase,
                    phase_paths=phase_paths,
                )
                if not fitted.converged:
                    raise RuntimeError("haplotype depth calibration did not converge")
            else:
                fitted = model.compile(
                    data, depth_options=depth_options
                ).fit_parameters(options=fit_options)
            parameters = fitted.parameters
            calibration_diagnostics = asdict(fitted)
            calibration = "whole_sample"
        if discovery.kind == "dual":
            from .joint import JointWorkspace

            workspace = JointWorkspace(
                data,
                model,
                parameters,
                depth_options=depth_options,
                shared_phase=shared_phase,
                phase_paths=phase_paths,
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
                initial = (
                    np.log(model.initial)[:, None] + workspace.phase_initial[a]
                ).ravel()
            engines.append(HMMEngine(tr, initial))
            mask[a:z] = True
        for i, emission in enumerate(emissions):
            evidence.add(
                i,
                emission,
                workspace.phase_transitions if workspace is not None else None,
                workspace.phase_initial if workspace is not None else None,
            )
            for (a, z, _), engine in zip(regions, engines):
                if factorized:
                    from .joint_forward import marginals

                    post = marginals(
                        emission[a:z],
                        *engine,
                        np.log(model.initial),
                        workspace.phase_initial[a],
                    ).sum(-1)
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
            "absolute_phase": (
                "none"
                if discovery.kind != "dual"
                else "shared_discovery_paths_v1"
                if phase_paths is not None
                else "shared_discovery_marginals_v1"
                if shared_phase is not None and np.isfinite(shared_phase).any()
                else "per_barcode_joint"
            ),
        },
    )
    if out is not None:
        result.save(out)
    return result
