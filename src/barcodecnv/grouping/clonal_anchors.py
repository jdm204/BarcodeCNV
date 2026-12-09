"""Clonal HMM self-reference anchoring helpers for Stage-2 subclonal calls."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..calling.clonal_hmm import ClonalProfileResult
from ..core.genome import normalize_chromosome
from .segment_evidence import (
    offset_grid_fingerprint,
    pack_normalized_segment_ll_grids,
    pack_offset_log_weights,
)

_EXPRESSION_BASELINE_CAVEAT_MARKERS = (
    "KRAB-ZNF",
    "gene/housekeeping-rich",
)


def _map_clonal_state_label(state: str, kind: str, *, ploidy: float = 2.0) -> str:
    if kind == "counts":
        b0 = int(round(ploidy))
        return {"loss": str(b0 - 1), "neutral": str(b0), "gain": str(b0 + 1)}.get(
            state, state
        )
    return state


def _segment_anchor_mode(row, *, has_anc_col: bool) -> str | None:
    """Classify whether a clonal HMM segment should de-bias a cohort self-reference.

    Returns ``"ancestral"`` when the segment passes ancestral corroboration (or
    no corroboration column is present), ``"majority_dosage"`` when ancestral
    corroboration was rejected because a subclonal subset diverged on top of a
    clonal background yet a strict majority of informative barcodes support the
    altered state and the observed cohort dosage lies strictly closer (in
    log-space) to ``expected_fold`` than to ``1.0``, or ``None`` otherwise.
    """
    fold = float(row.expected_fold)
    if not np.isfinite(fold) or fold <= 0.0 or abs(fold - 1.0) < 1e-6:
        return None
    if not has_anc_col or bool(row.ancestral_supported):
        return "ancestral"
    if bool(getattr(row, "bound_sensitive", False)):
        return None
    obs = getattr(row, "obs_dosage", np.nan)
    n_inf = getattr(row, "n_barcodes_informative", 0)
    n_sup = getattr(row, "n_barcodes_supporting", 0)
    n_cnf = getattr(row, "n_barcodes_conflicting", 0)
    if obs is None or not np.isfinite(float(obs)) or float(obs) <= 0.0:
        return None
    n_inf_i = int(n_inf)
    n_sup_i = int(n_sup)
    n_cnf_i = int(n_cnf)
    if n_inf_i < 2 or n_sup_i <= n_cnf_i or 2 * n_sup_i <= n_inf_i:
        return None
    log_obs = float(np.log(float(obs)))
    log_fold = float(np.log(fold))
    if log_obs * log_fold > 0.0 and abs(log_obs - log_fold) < abs(log_obs):
        return "majority_dosage"
    return None


def _has_expression_baseline_caveat(caveat: object) -> bool:
    if caveat is None or (isinstance(caveat, float) and np.isnan(caveat)):
        return False
    s = str(caveat)
    return any(marker in s for marker in _EXPRESSION_BASELINE_CAVEAT_MARKERS)


def _is_expression_only_clonal_state(
    state: str | None, kind: str, ploidy: float
) -> bool:
    """Return True when a clonal state has no allelic imbalance relative to baseline."""
    if state is None or kind != "dual":
        return True
    s = str(state)
    if "+" not in s:
        return True
    parts = s.split("+", 1)
    if not (parts[0].isdigit() and parts[1].isdigit()):
        return True
    a, b = int(parts[0]), int(parts[1])
    theta = 0.5 if (a + b) == 0 else min(a, b) / float(a + b)
    base_theta = 0.5 if abs(float(ploidy) - 2.0) < 1e-6 else (1.0 / 3.0)
    return abs(theta - base_theta) < 1e-6


def extract_clonal_anchors(clonal_profile: ClonalProfileResult) -> list[dict]:
    """Return canonical clonal anchor specs qualifying for self-ref de-biasing."""
    segs = clonal_profile.segments
    if (
        segs.empty
        or (np.abs(segs["expected_fold"].to_numpy(dtype=float) - 1.0) < 1e-6).all()
    ):
        return []
    has_anc_col = "ancestral_supported" in segs.columns
    is_ref_free = (
        clonal_profile.metadata.get("reference_mode", "reference_free")
        == "reference_free"
    )
    anchors: list[dict] = []
    for row in segs.itertuples():
        mode = _segment_anchor_mode(row, has_anc_col=has_anc_col)
        if mode is None:
            continue
        if (
            is_ref_free
            and _has_expression_baseline_caveat(getattr(row, "caveat", ""))
            and _is_expression_only_clonal_state(
                getattr(row, "state", None),
                clonal_profile.kind,
                clonal_profile.ploidy,
            )
        ):
            continue
        anchors.append(
            {
                "chromosome": normalize_chromosome(str(row.chromosome)),
                "start": int(row.start),
                "end": int(row.end),
                "state": str(getattr(row, "state", "")),
                "expected_fold": float(row.expected_fold),
                "anchor_mode": mode,
            }
        )
    return anchors


def _anchor_key(anchors: list[dict]) -> list[tuple[str, int, int, float]]:
    return [
        (
            normalize_chromosome(str(a["chromosome"])),
            int(a["start"]),
            int(a["end"]),
            round(float(a["expected_fold"]), 9),
        )
        for a in anchors
    ]


def apply_clonal_self_ref_anchors(
    calls,
    anchors: list[dict],
    *,
    prior_anchors: list[dict] | None = None,
    prior_mu_shift: float = 0.0,
) -> tuple[object | None, float, bool]:
    """Anchor self-reference fractions on ``calls`` to clonal-HMM expected folds.

    Under cohort self-reference, ``r_self[g] ~= f_clonal[g] * r_diploid[g]``.
    Dividing ``r_self[g]`` by ``f_clonal[g]`` on genes inside corroborated
    clonal HMM segments—or segments where a strict majority of barcodes share a
    non-diploid background with matching cohort dosage despite subclonal
    divergence—restores the diploid baseline while leaving diploid (f=1.0) and
    minority-subclonal regions untouched.

    If ``calls`` was already anchored with ``prior_anchors`` /
    ``prior_mu_shift`` (e.g. during Stage 2), identical ``anchors`` are not
    applied a second time, and differing ``anchors`` first invert the prior
    anchoring so reference fractions are never double-divided.

    Returns ``(updated_calls, mu_shift, changed)`` where ``updated_calls`` is
    ``None`` when no anchors apply and no prior anchors were present.
    """
    from ..prep.evidence import PreparedDualEvidence

    if prior_anchors is None:
        calls_meta = getattr(calls, "metadata", None) or {}
        if calls_meta.get("self_reference_clonal_debiased"):
            prior_anchors = calls_meta.get("self_reference_clonal_anchors")
            prior_mu_shift = float(
                calls_meta.get("self_reference_clonal_mu_shift") or 0.0
            )
    prior = list(prior_anchors or [])
    if prior and _anchor_key(anchors) == _anchor_key(prior):
        calls_meta = getattr(calls, "metadata", None) or {}
        if not calls_meta.get("self_reference_clonal_debiased"):
            stamped_meta = dict(calls_meta)
            stamped_meta["self_reference_clonal_debiased"] = True
            stamped_meta["self_reference_clonal_anchors"] = [
                dict(item) for item in prior
            ]
            stamped_meta["self_reference_clonal_mu_shift"] = float(prior_mu_shift)
            return replace(calls, metadata=stamped_meta), float(prior_mu_shift), False
        return calls, float(prior_mu_shift), False
    if not anchors and not prior:
        return None, 0.0, False

    prep = calls.prepared
    counts = prep.counts if isinstance(prep, PreparedDualEvidence) else prep
    b = counts.bundle
    ref = np.array(b.reference_fractions, dtype=np.float64, copy=True)
    g_chrom = np.array(
        [normalize_chromosome(str(c)) for c in np.asarray(b.grid.chrom)[b.gene_markers]]
    )
    g_pos0 = np.asarray(b.grid.start, dtype=np.int64)[b.gene_markers] - 1

    base_mu = (
        float(calls.parameters.mu) - float(prior_mu_shift)
        if calls.parameters is not None
        else 0.0
    )
    if prior:
        if abs(float(prior_mu_shift)) > 0.0:
            ref *= float(np.exp(float(prior_mu_shift)))
        for item in prior:
            ch = normalize_chromosome(str(item["chromosome"]))
            m = (
                (g_chrom == ch)
                & (g_pos0 >= int(item["start"]))
                & (g_pos0 < int(item["end"]))
            )
            if m.any():
                ref[m] *= float(item["expected_fold"])

    changed = bool(prior)
    applied_anchors: list[dict] = []
    for item in anchors:
        fold = float(item["expected_fold"])
        ch = normalize_chromosome(str(item["chromosome"]))
        m = (
            (g_chrom == ch)
            & (g_pos0 >= int(item["start"]))
            & (g_pos0 < int(item["end"]))
        )
        if m.any():
            ref[m] /= fold
            changed = True
            applied_anchors.append(dict(item))
    if not changed:
        return None, 0.0, False

    # Preserve exact expected rate on diploid (f=1.0) genes: only rescale ref
    # if dividing by clonal folds pushes ref.sum() above 1.0, and compensate
    # params.mu by +log(new_sum) so rate_g = L * ref_g * exp(mu) is invariant
    # on every f=1.0 gene.
    new_sum = float(ref.sum())
    mu_shift = 0.0
    if new_sum > 1.0:
        ref /= new_sum
        mu_shift = float(np.log(new_sum))

    updated_counts = replace(counts, bundle=replace(b, reference_fractions=ref))
    updated_prep = (
        replace(prep, counts=updated_counts)
        if isinstance(prep, PreparedDualEvidence)
        else updated_counts
    )
    updated_params = (
        replace(calls.parameters, mu=base_mu + mu_shift)
        if calls.parameters is not None
        else calls.parameters
    )
    updated_meta = dict(getattr(calls, "metadata", None) or {})
    updated_meta["self_reference_clonal_debiased"] = bool(applied_anchors)
    updated_meta["self_reference_clonal_anchors"] = applied_anchors
    updated_meta["self_reference_clonal_mu_shift"] = (
        float(mu_shift) if applied_anchors else 0.0
    )
    updated_calls = replace(
        calls,
        prepared=updated_prep,
        parameters=updated_params,
        metadata=updated_meta,
        state_evidence=None,
    )
    return updated_calls, mu_shift, True


def _debiased_self_ref_calls(
    grouping, clonal_profile: ClonalProfileResult, *, genes=None
):
    """Anchor self-reference fractions to clonal_profile folds for subclonal re-scoring."""
    from .clone_states import _is_self_referenced_grouping

    if not _is_self_referenced_grouping(grouping):
        return None
    anchors = extract_clonal_anchors(clonal_profile)
    calls_meta = getattr(grouping.calls, "metadata", None) or {}
    if calls_meta.get("self_reference_clonal_debiased"):
        prior_anchors = calls_meta.get("self_reference_clonal_anchors")
        prior_mu_shift = float(calls_meta.get("self_reference_clonal_mu_shift") or 0.0)
    else:
        prior_anchors = (
            grouping.metadata.get("self_reference_clonal_anchors")
            if grouping.metadata.get("self_reference_clonal_debiased")
            else None
        )
        prior_mu_shift = (
            float(grouping.metadata.get("self_reference_clonal_mu_shift") or 0.0)
            if prior_anchors
            else 0.0
        )
    updated_calls, _, changed = apply_clonal_self_ref_anchors(
        grouping.calls,
        anchors,
        prior_anchors=prior_anchors,
        prior_mu_shift=prior_mu_shift,
    )
    if updated_calls is None:
        return None
    if not changed:
        return grouping

    # Rebuild Stage-2 marginalised & offset-grid segment likelihoods on the
    # anchored calls so downstream call_clone_states() and subinterval scoring
    # retain full Stage-2 reference_bias_sd quadrature and rna_drift_sd instead
    # of degrading to un-marginalised Q=1 Stage-1 likelihoods.
    if (
        getattr(grouping, "segment_log_likelihoods", None) is not None
        and updated_calls.parameters is not None
        and updated_calls.prepared is not None
    ):
        old_sll = np.asarray(grouping.segment_log_likelihoods, dtype=np.float64)
        n_segs = len(updated_calls.segments)
        if old_sll.shape[1] == n_segs:
            inc = np.flatnonzero(np.any(np.isfinite(old_sll), axis=(0, 2)))
        else:
            inc = np.arange(n_segs, dtype=int)
        if len(inc) > 0:
            _, ch_deb, ll_g, mu_w, _, _ = grouping._build_evidence_channels(
                updated_calls, inc, genes=genes
            )
            seg_ll_full, seg_off_full = pack_normalized_segment_ll_grids(
                ll_g,
                mu_w,
                inc,
                n_segs,
                segment_ll_marginal=ch_deb.get("segment_ll_marginal"),
            )
            off_w_full = pack_offset_log_weights(mu_w, inc, n_segs)
            new_meta = dict(grouping.metadata)
            if off_w_full.ndim == 2:
                new_meta["segment_offset_grid_digest"] = offset_grid_fingerprint(
                    seg_off_full, off_w_full
                )
            else:
                new_meta.pop("segment_offset_grid_digest", None)
            return replace(
                grouping,
                calls=updated_calls,
                metadata=new_meta,
                segment_log_likelihoods=seg_ll_full,
                segment_offset_log_likelihoods=seg_off_full,
                segment_offset_log_weights=off_w_full,
            )

    new_meta = dict(grouping.metadata)
    new_meta.pop("segment_offset_grid_digest", None)
    return replace(
        grouping,
        calls=updated_calls,
        metadata=new_meta,
        segment_log_likelihoods=None,
        segment_offset_log_likelihoods=None,
        segment_offset_log_weights=None,
    )
