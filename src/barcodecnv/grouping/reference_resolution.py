"""Choose the inference reference and preserve that decision during grouping."""

import logging
from dataclasses import replace

from ..calling.depth_controls import DepthOptions
from ..core.numerics.calibration import fit_reference_alpha
from ..prep.evidence import is_self_referenced_prepared, with_self_reference
from ..prep.reference import cohort_self_reference

LOG = logging.getLogger("barcodecnv")

DEFAULT_STAGE1_OUTLIER_PROBABILITY = 0.30
DEFAULT_LAYER1_OUTLIER_PROBABILITY = 0.05


def _depth_options_from_calls(calls, threads):
    meta = calls.metadata.get("depth_options", {})
    layer1_p_out = calls.metadata.get("layer1_depth_outlier_probability")
    if layer1_p_out is None:
        layer1_p_out = meta.get(
            "outlier_probability",
            calls.metadata.get(
                "depth_outlier_probability", DEFAULT_LAYER1_OUTLIER_PROBABILITY
            ),
        )
    return DepthOptions(
        outlier_probability=float(layer1_p_out),
        outlier_log_sd=meta.get(
            "outlier_log_sd",
            calls.metadata.get("depth_outlier_log_sd", 3.0),
        ),
        likelihood_threads=threads,
    )


def _estimate_reference_alpha(
    bundle, model, profile, *, depth_opts, center_offset: bool = False
) -> float:
    """Fast 1D MLE of per-gene depth dispersion alpha under a reference profile."""
    if profile is None:
        ref_bundle = bundle
    else:
        values = [profile.get(g, 0.0) for g in bundle.gene_ids]
        ref_bundle = replace(bundle, reference_fractions=values)
    g = ref_bundle.prepared().genes
    return fit_reference_alpha(
        g.count,
        g.expected,
        g.weight,
        center_offset=center_offset,
        depth_family=model.depth_family,
        outlier_probability=depth_opts.outlier_probability,
        outlier_log_sd=depth_opts.outlier_log_sd,
        threads=depth_opts.likelihood_threads,
    )


def _ref_diag(
    mode_used: str,
    *,
    external_alpha: float | None = None,
    self_reference_alpha: float | None = None,
    mismatch: bool = False,
    **extra,
) -> dict:
    return {
        "reference_mode_used": mode_used,
        "external_alpha": external_alpha,
        "self_reference_alpha": self_reference_alpha,
        "reference_mismatch_detected": mismatch,
        **extra,
    }


def _check_external_mismatch(
    bundle,
    model,
    *,
    alpha_ext: float,
    depth_opts,
    sex_info,
    mismatch_alpha_ratio: float,
    warn_context: str,
    genome=None,
) -> tuple[bool, float | None]:
    """Compare external vs cohort self-reference dispersion; return (is_mismatch, alpha_self)."""
    try:
        self_profile = cohort_self_reference(bundle, sex_info=sex_info, genome=genome)
    except ValueError:
        return False, None
    alpha_self = _estimate_reference_alpha(
        bundle, model, self_profile, depth_opts=depth_opts
    )
    ratio = alpha_ext / max(alpha_self, 0.02)
    if ratio >= mismatch_alpha_ratio:
        LOG.warning(
            "External reference dispersion (alpha=%.3f) exceeds cohort "
            "self-reference (alpha=%.3f) by %.1fx; falling back to cohort "
            "self-reference %s.",
            alpha_ext,
            alpha_self,
            ratio,
            warn_context,
        )
        return True, alpha_self
    return False, alpha_self


def _override_calls_with_self_reference(
    calls,
    sex_info,
    *,
    mode_used: str,
    alpha_self: float,
    alpha_ext: float,
    has_ext_ref: bool,
    min_alpha: float,
    mismatch: bool,
):
    """Replace ``calls`` expression reference with a cohort self-reference override."""
    discovery_ref = _extract_discovery_reference(calls)
    self_prep = with_self_reference(calls.prepared, sex_info=sex_info)
    alpha_use = max(alpha_self, min_alpha)
    working = replace(
        calls,
        prepared=self_prep,
        parameters=replace(calls.parameters, alpha=alpha_use, mu=0.0),
        state_evidence=None,
        metadata={
            **calls.metadata,
            "discovery_reference": discovery_ref,
            "grouping_reference_override": {
                "reference_mode_used": mode_used,
                "alpha": float(alpha_use),
                "mu": 0.0,
            },
            "self_reference_clonal_debiased": False,
            "self_reference_clonal_anchors": [],
            "self_reference_clonal_mu_shift": 0.0,
        },
    )
    diag = _ref_diag(
        mode_used,
        external_alpha=alpha_ext if has_ext_ref else None,
        self_reference_alpha=alpha_self,
        mismatch=mismatch,
        discovery_reference=discovery_ref,
    )
    return working, True, diag


def _reference_input_status(prepared) -> tuple[bool, bool]:
    """Return ``(is_self_input, has_external_reference)`` for prepared evidence."""
    is_self_input = is_self_referenced_prepared(prepared)
    has_ext_ref = (not is_self_input) and (
        float(prepared.bundle.reference_fractions.sum()) > 0
    )
    return is_self_input, has_ext_ref


def _evaluate_auto_external_mismatch(
    bundle,
    model,
    *,
    alpha_ext: float,
    depth_opts,
    sex_info,
    b_count: int,
    threshold: float,
    ratio: float,
    warn_context: str,
    genome=None,
) -> tuple[bool, float | None]:
    """Decide whether an external reference fails the auto dispersion-ratio check."""
    if b_count < 3 or alpha_ext <= threshold:
        return False, None
    return _check_external_mismatch(
        bundle,
        model,
        alpha_ext=alpha_ext,
        depth_opts=depth_opts,
        sex_info=sex_info,
        mismatch_alpha_ratio=ratio,
        warn_context=warn_context,
        genome=genome,
    )


def resolve_inference_reference(
    prepared,
    model,
    *,
    depth_outlier_probability: float | None,
    joint_depth_calibration: str,
    likelihood_threads: int,
    grouping_options,
):
    """Resolve reference, Stage-1/Layer-1 outlier rates, calibration mode, and alpha floor.

    Runs identically for counts-only and dual evidence before Stage-1 boundary
    calling so that:
    1. Cohort self-references lock calibration to ``noise_only`` (preventing
       CN-offset aliasing such as 2N->4N at ``mu = -log(2)``) and apply the
       Stage-1 ``self_reference_min_alpha`` floor.
    2. External references whose gene-level dispersion exceeds the cohort
       self-reference by at least ``mismatch_alpha_ratio`` (and exceeds
       ``mismatch_alpha_threshold``) fall back to cohort self-reference before
       Stage 1 for both counts and dual evidence.
    3. When ``depth_outlier_probability`` is ``None`` (auto), Stage-1 boundary
       search uses ``DEFAULT_STAGE1_OUTLIER_PROBABILITY`` (0.30) to cap
       single-gene DE leverage below the breakpoint penalty, while Layer-1
       segment evidence uses ``0.05`` alongside its segment-level Student-t RNA
       drift and gene-island ASE marginalisation.

    Returns ``(resolved_prepared, stage1_depth_opts, calibration_mode, stage1_min_alpha, ref_diag)``.
    """
    from ..prep.sex_chromosomes import (
        anchor_external_chry_reference,
        resolve_sex_info,
    )

    sex_info = resolve_sex_info(prepared)
    bundle = prepared.bundle
    b_count = len(bundle.barcodes)
    cal_self = (
        "noise_only" if joint_depth_calibration == "auto" else joint_depth_calibration
    )
    cal_ext = (
        "offset_and_noise"
        if joint_depth_calibration == "auto"
        else joint_depth_calibration
    )
    p_stage1_self = (
        DEFAULT_STAGE1_OUTLIER_PROBABILITY
        if depth_outlier_probability is None
        else float(depth_outlier_probability)
    )
    p_check = (
        DEFAULT_LAYER1_OUTLIER_PROBABILITY
        if depth_outlier_probability is None
        else float(depth_outlier_probability)
    )
    stage1_self_opts = DepthOptions(
        p_stage1_self, likelihood_threads=likelihood_threads
    )
    stage1_ext_opts = DepthOptions(p_check, likelihood_threads=likelihood_threads)
    self_floor = float(grouping_options.nuisance.self_reference_min_alpha)

    mode = grouping_options.reference_mode
    is_self_input, has_ext_ref = _reference_input_status(prepared)

    def _finish_external(prep, diag):
        if sex_info.y_present:
            prep, patched = anchor_external_chry_reference(prep, sex_info)
            if patched and isinstance(diag, dict):
                diag = {**diag, "external_chry_anchored": True}
        return prep, stage1_ext_opts, cal_ext, 0.0, diag

    def _finish_self(prep, diag):
        return prep, stage1_self_opts, cal_self, self_floor, diag

    if mode == "external":
        if not has_ext_ref:
            raise ValueError(
                "reference_mode='external' requires an external expression reference, "
                "but the prepared input has no external reference or uses a cohort "
                "self-reference. Pass reference=... to infer() (or --reference / "
                "--reference-panel during preprocess/run), or use "
                "reference_mode='auto' or 'self'."
            )
        return _finish_external(prepared, _ref_diag("external"))

    if is_self_input:
        return _finish_self(prepared, _ref_diag("self_input"))

    if mode == "self":
        return _finish_self(
            with_self_reference(prepared, sex_info=sex_info), _ref_diag("self")
        )

    # mode == "auto"
    if not has_ext_ref:
        return _finish_self(
            with_self_reference(prepared, sex_info=sex_info),
            _ref_diag("self_fallback", mismatch=True),
        )

    if b_count < 3:
        return _finish_external(prepared, _ref_diag("external"))

    alpha_ext = _estimate_reference_alpha(
        bundle, model, None, depth_opts=stage1_ext_opts, center_offset=True
    )
    is_mismatch, alpha_self = _evaluate_auto_external_mismatch(
        bundle,
        model,
        alpha_ext=alpha_ext,
        depth_opts=stage1_ext_opts,
        sex_info=sex_info,
        b_count=b_count,
        threshold=grouping_options.nuisance.mismatch_alpha_threshold,
        ratio=grouping_options.nuisance.mismatch_alpha_ratio,
        warn_context="before boundary calling and clone grouping",
        genome=getattr(prepared, "genome", None),
    )
    if is_mismatch:
        return _finish_self(
            with_self_reference(prepared, sex_info=sex_info),
            _ref_diag(
                "self_fallback",
                external_alpha=alpha_ext,
                self_reference_alpha=alpha_self,
                mismatch=True,
            ),
        )
    return _finish_external(
        prepared,
        _ref_diag(
            "external",
            external_alpha=alpha_ext,
            self_reference_alpha=alpha_self,
        ),
    )


def _extract_discovery_reference(calls) -> dict:
    """Summarize the reference and depth parameters used during Stage-1 discovery."""
    existing = calls.metadata.get("discovery_reference")
    if isinstance(existing, dict):
        return dict(existing)
    counts = calls.prepared.counts_evidence
    ref_prov = counts.reference_provenance
    is_self = is_self_referenced_prepared(calls.prepared)
    has_ref = float(calls.prepared.bundle.reference_fractions.sum()) > 0
    mode = "self" if is_self else ("external" if has_ref else "none")
    info = {
        "mode": mode,
        "source": ref_prov.source if ref_prov is not None else None,
        "kind": ref_prov.kind if ref_prov is not None else None,
        "alpha": (
            float(calls.parameters.alpha) if calls.parameters is not None else None
        ),
        "mu": (
            float(getattr(calls.parameters, "mu", 0.0))
            if calls.parameters is not None
            else None
        ),
    }
    if getattr(counts, "reference_fit", None) is not None:
        fit_meta = getattr(counts.reference_fit, "metadata", None)
        if isinstance(fit_meta, dict) and fit_meta.get("panel"):
            info["panel"] = fit_meta["panel"]
    return info


def _resolve_grouping_calls(calls, options):
    """Select external or cohort self-reference for Layer-1/Layer-2 grouping."""
    alpha_ext = float(calls.parameters.alpha)
    b_count = len(calls.barcodes)
    pre_diag = calls.metadata.get("reference_resolution")
    is_self_input, has_ext_ref = _reference_input_status(calls.prepared)

    if options.reference_mode == "external":
        if not has_ext_ref:
            raise ValueError(
                "reference_mode='external' requires an external expression reference, "
                "but these calls have no external reference or use a cohort "
                "self-reference. Refit with an external reference or use "
                "reference_mode='auto' or 'self'."
            )
        return calls, False, _ref_diag("external", external_alpha=alpha_ext)

    if is_self_input:
        alpha_use = max(alpha_ext, options.nuisance.self_reference_min_alpha)
        working = (
            replace(
                calls,
                parameters=replace(calls.parameters, alpha=alpha_use),
                state_evidence=None,
            )
            if abs(alpha_use - alpha_ext) > 1e-12
            else calls
        )
        if isinstance(pre_diag, dict):
            diag = dict(pre_diag)
            if diag.get("self_reference_alpha") is None:
                diag["self_reference_alpha"] = alpha_ext
            return working, True, diag
        return working, True, _ref_diag("self_input", self_reference_alpha=alpha_ext)

    if (
        isinstance(pre_diag, dict)
        and options.reference_mode == "auto"
        and pre_diag.get("reference_mode_used") == "external"
    ):
        diag = dict(pre_diag)
        if diag.get("external_alpha") is None:
            diag["external_alpha"] = alpha_ext
        return calls, False, diag

    if (
        options.reference_mode == "auto"
        and has_ext_ref
        and (b_count < 3 or alpha_ext <= options.nuisance.mismatch_alpha_threshold)
    ):
        return calls, False, _ref_diag("external", external_alpha=alpha_ext)

    # Either reference_mode == "self", missing external reference, or alpha_ext > threshold
    from ..prep.sex_chromosomes import resolve_sex_info

    sex_info = resolve_sex_info(calls.prepared)
    depth_opts = _depth_options_from_calls(calls, options.threads)

    if options.reference_mode == "self" or not has_ext_ref:
        mode_used = "self" if options.reference_mode == "self" else "self_fallback"
        try:
            self_profile = cohort_self_reference(calls.prepared, sex_info=sex_info)
        except ValueError:
            if options.reference_mode == "self":
                raise
            return calls, False, _ref_diag("external", external_alpha=alpha_ext)
        alpha_self = _estimate_reference_alpha(
            calls.prepared.bundle, calls.model, self_profile, depth_opts=depth_opts
        )
        return _override_calls_with_self_reference(
            calls,
            sex_info,
            mode_used=mode_used,
            alpha_self=alpha_self,
            alpha_ext=alpha_ext,
            has_ext_ref=has_ext_ref,
            min_alpha=options.nuisance.self_reference_min_alpha,
            mismatch=False,
        )

    is_mismatch, alpha_self = _evaluate_auto_external_mismatch(
        calls.prepared.bundle,
        calls.model,
        alpha_ext=alpha_ext,
        depth_opts=depth_opts,
        sex_info=sex_info,
        b_count=b_count,
        threshold=options.nuisance.mismatch_alpha_threshold,
        ratio=options.nuisance.mismatch_alpha_ratio,
        warn_context="for clone grouping",
        genome=getattr(calls, "genome", None),
    )
    if is_mismatch:
        return _override_calls_with_self_reference(
            calls,
            sex_info,
            mode_used="self_fallback",
            alpha_self=alpha_self,
            alpha_ext=alpha_ext,
            has_ext_ref=True,
            min_alpha=options.nuisance.self_reference_min_alpha,
            mismatch=True,
        )
    return (
        calls,
        False,
        _ref_diag(
            "external", external_alpha=alpha_ext, self_reference_alpha=alpha_self
        ),
    )
