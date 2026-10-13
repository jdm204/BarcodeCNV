"""Whole-genome expression correlation with experimental singleton support.

This method ignores regional HMM states and event selection. Support diagnostics
are empirical, not clone probabilities. Residual nulls are not depth matched.
"""

from dataclasses import dataclass

import numpy as np

from .bootstrap import aggregate_cells
from .clone_calling import _assess_distances, _membership
from .grouping_wgec_null import calibrate
from .grouping_wgec_split import split
from .self_clones import excess_variation, profile_distances
from .smoothing import infercnv_smoothing


@dataclass(frozen=True)
class WGECOptions:
    bootstraps: int = 64
    seed: int = 270929
    null_repeats: int = 256
    null_seed: int = 9231
    window_length: int = 101

    def __post_init__(self):
        for name, minimum in [
            ("bootstraps", 20),
            ("seed", 0),
            ("null_repeats", 20),
            ("null_seed", 0),
            ("window_length", 1),
        ]:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.window_length % 2 != 1:
            raise ValueError("window_length must be odd")


def expression_features(bundle, options):
    chrom = np.asarray(bundle.grid.chrom)[bundle.gene_markers]
    members = [
        np.flatnonzero(bundle.membership == i) for i in range(len(bundle.barcodes))
    ]
    rng = np.random.default_rng(options.seed)
    values = []
    for draw in range(options.bootstraps + 1):
        samples = (
            members
            if draw == 0
            else [rng.choice(ix, len(ix), replace=True) for ix in members]
        )
        counts = aggregate_cells(bundle.expression, samples)
        libraries = np.array([bundle.libraries[ix].sum() for ix in samples])
        reference = np.median(counts / libraries[None, :], axis=1)
        if reference.sum() <= 0:
            return None
        reference *= np.median(counts.sum(0)) / reference.sum()
        values.append(
            infercnv_smoothing(
                counts, chrom, reference=reference, window_length=options.window_length
            )
        )
    x = values[0]
    boot = np.array(values[1:])
    valid = np.isfinite(x).all(1) & np.isfinite(boot).all(axis=(0, 2))
    return x[valid], boot[:, valid], np.array([len(ix) for ix in members])


def fit(x, boot, cells, options):
    """Fit from whole-genome smoothed features, retaining audit diagnostics."""
    if x.shape[0] == 0 or len(cells) < 2:
        return np.zeros(len(cells), int), dict(status="insufficient_features")
    diagnostic = excess_variation(x, boot)
    if diagnostic["bootstrap_tail"] > diagnostic["alpha"]:
        return np.ones(len(cells), int), dict(
            status="no_excess_profile_variation", excess_variation=diagnostic
        )
    expected, distances = profile_distances(x, boot, "correlation")
    threshold, calibration = calibrate(
        x, distances, cells, seed=options.null_seed, repeats=options.null_repeats
    )
    # Own-clone uncertainty from paired cell-bootstrap profiles, not zero distance.
    residual = boot - boot.mean(0)
    diagonal = []
    n = len(boot)
    for k in range(n):
        xx = x + residual[k]
        yy = x + residual[(k + n // 2) % n]
        xx -= xx.mean(0)
        yy -= yy.mean(0)
        den = np.linalg.norm(xx, axis=0) * np.linalg.norm(yy, axis=0)
        diagonal.append(
            np.clip(
                1
                - np.divide(
                    (xx * yy).sum(0), den, out=np.ones(x.shape[1]), where=den > 0
                ),
                0,
                2,
            )
        )
    for i in range(len(cells)):
        distances[i, i] = np.array(diagonal)[:, i]
    discovered, nodes = split(
        distances, cells, proposal=expected, search_threshold=threshold
    )
    anchors, _ = _membership(distances, cells, discovered, allow_singletons=True)
    groups, support, audit = _assess_distances(
        distances,
        distances,
        expected[:, :, None],
        cells,
        anchors,
        baseline="profile_q95",
        allow_singletons=True,
    )
    return groups, dict(
        status="complete",
        excess_variation=diagnostic,
        search_null={
            **calibration,
            "threshold": threshold if np.isfinite(threshold) else None,
        },
        nodes=nodes,
        membership=audit,
        preference_support=support.tolist(),
        discovered_groups=discovered.tolist(),
        anchor_groups=anchors.tolist(),
    )


def group_wgec(calls, selected, options):
    bundle = calls.discovery.prepared.bundle
    features = expression_features(bundle, options)
    if features is None:
        return np.zeros(len(bundle.barcodes), int), dict(status="no_cohort_reference")
    groups, metadata = fit(*features, options)
    metadata.update(
        input="whole_genome_self_centred_expression",
        genes=features[0].shape[0],
        uses_hmm_calls=False,
        uses_hf=False,
        support_interpretation="empirical preference and compatibility diagnostics; not clone probabilities",
    )
    return groups, _json_values(metadata)


def _json_values(value):
    """Keep diagnostics usable in strict JSON output bundles."""
    if isinstance(value, dict):
        return {key: _json_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_values(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value
