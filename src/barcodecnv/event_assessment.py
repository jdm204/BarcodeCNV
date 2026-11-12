"""Event scoring orchestration; selection is deliberately a separate operation."""

import hashlib
import json

import numpy as np
import pandas as pd

from .event_metrics import (
    add_comparison_metrics,
    add_regression_diagnostics,
    barcode_effect_support,
    covariance,
    gaussian_predictive,
    gene_removal_metrics,
    hf_spatial_metrics,
    spatial_shuffle_metrics,
)


def _shuffle_seed(seed, region, channel):
    """Stable per-interval streams, independent of candidate IDs and ordering."""
    key = [
        "event-shuffle-v1",
        seed,
        region.chromosome,
        int(region.start),
        int(region.end),
        channel,
    ]
    digest = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).digest()
    return int.from_bytes(digest[:16], "big")


def score_event(observations, region, parts, options):
    B = len(observations.barcodes)
    full, keys = observations.full, observations.keys
    r = region
    obs = observations.design(parts)
    if obs is None:
        return dict(
            region_id=r.region_id,
            chrom=r.chromosome,
            start=r.start,
            end=r.end,
            length_mb=(r.end - r.start) / 1e6,
            bins=len(parts),
            expression_bins=0,
            hf_bins=0,
            status="insufficient_evidence",
        ), np.zeros(2 * B)
    C = [covariance(obs["boot"][s], obs["floor"][s]) for s in [0, 1]]
    marginal_cov = {}
    # Learn HF orientation for the event from the training half alone, then freeze
    # those signs when predicting its held-out half. Local SNP phase remains fixed.
    designs = []
    for side in [0, 1]:
        A = obs["A"].copy()
        matrix = []
        hrows = []
        for channel, _part, h, ix, a, z in obs["rows"]:
            if channel == 1:
                v = np.zeros(B)
                v[ix] = h.T @ obs["y"][side][a:z]
                matrix.append(v)
                hrows.append((a, z))
        if matrix:
            u, s, v = np.linalg.svd(np.asarray(matrix), full_matrices=False)
            signs = np.where(u[:, 0] >= 0, 1.0, -1.0)
            for (a, z), sign in zip(hrows, signs):
                A[a:z] *= sign
        designs.append(A)
    row = dict(
        status="assessed",
        region_id=r.region_id,
        chrom=r.chromosome,
        start=int(r.start),
        end=int(r.end),
        length_mb=(r.end - r.start) / 1e6,
        bins=len(parts),
        expression_bins=len(set(obs["window"][obs["channel"] == 0])),
        hf_bins=len(set(obs["window"][obs["channel"] == 1])),
    )
    learned = {}
    for name, ch in [("expression", [0]), ("hf", [1]), ("joint", [0, 1])]:
        keep = np.isin(obs["channel"], ch)
        cols = np.concatenate([np.arange(c * B, (c + 1) * B) for c in ch])
        prior = np.concatenate([np.full(B, 0.2 if c == 0 else 1.5) for c in ch])
        scores = []
        means = []
        cov = (
            C
            if name == "joint"
            else [
                covariance(
                    obs["boot"][side][:, keep], obs["floor"][side][np.ix_(keep, keep)]
                )
                for side in [0, 1]
            ]
            if keep.any()
            else [np.empty((0, 0)), np.empty((0, 0))]
        )
        marginal_cov[name] = cov
        for side in [0, 1]:
            y = [v[keep] for v in obs["y"]]
            A = designs[side][np.ix_(keep, cols)]
            score, m = gaussian_predictive(
                y[side], cov[side], y[1 - side], cov[1 - side], A, prior
            )
            scores.append(score)
            means.append(m)
        row[name + "_ab"], row[name + "_ba"] = scores
        row[name + "_score"] = min(scores) if np.isfinite(scores).all() else np.nan
        learned[name] = means
    # Compare to ignoring cross-window sampling covariance, holding model fixed.
    keep = obs["channel"] == 0
    cols = np.arange(B)
    ids = obs["window"][keep]
    y = [v[keep] for v in obs["y"]]
    ce = marginal_cov["expression"]
    aa = obs["A"][np.ix_(keep, cols)]
    if keep.any():
        independent = [c * (ids[:, None] == ids[None, :]) for c in ce]
        row["independent_expression_score"] = min(
            gaussian_predictive(
                y[s], independent[s], y[1 - s], independent[1 - s], aa, np.full(B, 0.2)
            )[0]
            for s in [0, 1]
        )
        bin_scores = []
        for part in dict.fromkeys(ids):
            ix = ids == part
            bin_scores.append(
                [
                    gaussian_predictive(
                        y[side][ix],
                        ce[side][np.ix_(ix, ix)],
                        y[1 - side][ix],
                        ce[1 - side][np.ix_(ix, ix)],
                        aa[ix],
                        np.full(B, 0.2),
                    )[0]
                    for side in [0, 1]
                ]
            )
        row["separate_bin_expression_score"] = float(np.min(np.sum(bin_scores, axis=0)))
        row["strongest_bin_expression_score"] = float(
            np.max(np.min(bin_scores, axis=1))
        )
        row.update(
            spatial_shuffle_metrics(
                y,
                ce,
                aa,
                ids,
                seed=_shuffle_seed(options.seed, r, "expression"),
                repeats=options.shuffles,
            )
        )
        usable = list(dict.fromkeys(ids))
        row.update(
            gene_removal_metrics(
                [v[0][usable] for v in observations.halves],
                [v[2][usable] for v in observations.halves],
                [[side[p] for p in usable] for side in observations.gene_counts],
                [observations.gene_ids[p] for p in usable],
                observations.libraries,
                learned["expression"],
                [keys[p][2] - keys[p][1] for p in usable],
            )
        )
        theta = np.mean(learned["expression"], axis=0)
        # Diagnostic spatial consistency, equal physical length weights, no truth groups.
        projections = []
        length = []
        for part in dict.fromkeys(ids):
            v = full[0][part] - np.mean(full[0][part])
            projections.append(
                float(v @ theta / (np.linalg.norm(v) * np.linalg.norm(theta) + 1e-12))
            )
            length.append(keys[part][2] - keys[part][1])
        row["expression_spatial_cosine"] = np.average(projections, weights=length)
        row["expression_positive_span_fraction"] = np.average(
            np.array(projections) > 0, weights=length
        )
        row["expression_effect_rms"] = np.sqrt(np.mean(theta**2))
    else:
        theta = np.zeros(B)
    hmeans = learned["hf"]
    if all(m is not None for m in hmeans):
        hh = np.mean(
            [hmeans[0], hmeans[1] * (1 if hmeans[0] @ hmeans[1] >= 0 else -1)], axis=0
        )
    else:
        hh = np.zeros(B)
    if all(m is not None for m in hmeans):
        keep = obs["channel"] == 1
        row.update(
            hf_spatial_metrics(
                [v[keep] for v in obs["y"]],
                marginal_cov["hf"],
                obs["A"][np.ix_(keep, np.arange(B, 2 * B))],
                obs["window"][keep],
                {i: k[2] - k[1] for i, k in enumerate(keys)},
                seed=_shuffle_seed(options.seed, r, "hf"),
                repeats=options.shuffles,
            )
        )
    for channel, pattern in [("expression", theta), ("hf", hh)]:
        if np.isfinite(row[channel + "_score"]):
            support, concentration = barcode_effect_support(pattern)
            row[channel + "_effective_barcodes"] = support
            row[channel + "_max_barcode_energy_fraction"] = concentration
    return row, np.r_[theta / 0.2, hh / 1.5]


def extent_families(scores, templates, B):

    remaining = list(np.argsort(-scores.joint_score.fillna(-np.inf).to_numpy()))
    families = []
    while remaining:
        best = remaining.pop(0)
        family = [best]
        stay = []
        a = scores.iloc[best]
        va = templates[best]
        for j in remaining:
            bb = scores.iloc[j]
            vb = templates[j]
            overlap = (
                max(0, min(a.end, bb.end) - max(a.start, bb.start))
                if a.chrom == bb.chrom
                else 0
            )
            similarity = (va[:B] @ vb[:B] + abs(va[B:] @ vb[B:])) / (
                np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12
            )
            if (
                overlap / min(a.end - a.start, bb.end - bb.start) >= 0.5
                and similarity >= 0.8
            ):
                family.append(j)
            else:
                stay.append(j)
        families.append(
            dict(
                representative=a.region_id,
                members=scores.iloc[family].region_id.tolist(),
            )
        )
        remaining = stay
    return families


BASE_METRICS = [
    f"{channel}_{suffix}"
    for channel in ("expression", "hf", "joint")
    for suffix in ("ab", "ba", "score")
] + [
    "independent_expression_score",
    "separate_bin_expression_score",
    "strongest_bin_expression_score",
    "expression_spatial_cosine",
    "expression_positive_span_fraction",
    "expression_effect_rms",
    "expression_gene_projection_ab",
    "expression_gene_projection_ba",
    "expression_leave_gene_retention_ab",
    "expression_leave_gene_retention_ba",
    "expression_leave_gene_retention",
    "expression_leave_gene_worst_gene_ab",
    "expression_leave_gene_worst_gene_ba",
    "expression_leave_gene_worst_gene",
    "shuffle_median",
    "shuffle_q05",
    "shuffle_q95",
    "shuffle_drop",
    "shuffle_drop_q05",
    "shuffle_drop_fraction",
    "shuffle_win_fraction",
    "shuffle_repeats",
    "hf_spatial_cosine",
    "hf_positive_span_fraction",
    "hf_shuffle_median",
    "hf_shuffle_q05",
    "hf_shuffle_q95",
    "hf_shuffle_drop",
    "hf_shuffle_drop_q05",
    "hf_shuffle_drop_fraction",
    "hf_shuffle_win_fraction",
    "hf_shuffle_repeats",
    "expression_effective_barcodes",
    "expression_max_barcode_energy_fraction",
    "hf_effective_barcodes",
    "hf_max_barcode_energy_fraction",
]

BASE_METRICS += [f"expression_removal_measured_genes_{d}" for d in ("ab", "ba")]
BASE_METRICS += [
    f"expression_remove_top{k}_{metric}_{direction}"
    for k in (1, 2, 3)
    for metric in ("genes", "projection", "retention")
    for direction in ("ab", "ba")
] + [f"expression_remove_top{k}_retention" for k in (1, 2, 3)]


def score_events(observations, regions, options):
    rows, templates = [], []
    for r, parts in zip(regions.itertuples(), observations.parts):
        row, template = score_event(observations, r, parts, options)
        rows.append(row)
        templates.append(template)
    frame = pd.DataFrame(rows).reindex(
        columns=[
            "region_id",
            "chrom",
            "start",
            "end",
            "length_mb",
            "bins",
            "expression_bins",
            "hf_bins",
            "status",
        ]
        + BASE_METRICS
    )
    for name in ("shuffle_repeats", "hf_shuffle_repeats"):
        frame[name] = frame[name].fillna(0).astype(int)
    frame = add_comparison_metrics(frame)
    templates = np.asarray(templates).reshape(len(rows), 2 * len(observations.barcodes))
    families = extent_families(frame, templates, len(observations.barcodes))
    frame, lines = add_regression_diagnostics(
        frame.set_index("region_id"), [f["representative"] for f in families]
    )
    return frame.reset_index(), templates, families, lines
