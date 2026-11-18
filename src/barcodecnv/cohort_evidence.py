"""Cohort agreement within segments and in copy-number changes across cuts."""

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax

from .cohort_root import agreement_log_masses


def _categories(laws, codes, neutral):
    """Reduce a product of chain marginals or adjacent-state joints to three cases."""

    def collapse(law):
        flat = law.reshape(len(law), codes.size) if law.ndim == 3 else law
        result = np.full((int(codes.max()) + 1, len(law)), -np.inf)
        np.logaddexp.at(result, codes.ravel(), flat.T)
        return result.T

    same, different = agreement_log_masses(collapse(law) for law in laws)
    return np.column_stack(
        (
            logsumexp(same[:, neutral], axis=1),
            logsumexp(same[:, ~neutral], axis=1),
            different,
        )
    )


def _masses(laws, vectors, baseline):
    states, codes = np.unique(vectors, axis=0, return_inverse=True)
    neutral = np.all(np.sort(states, axis=1) == baseline, axis=1)
    segments = _categories((m for m, _ in laws), codes.ravel(), neutral)
    changes = vectors[None, :, :] - vectors[:, None, :]
    changes, codes = np.unique(
        changes.reshape(-1, vectors.shape[1]), axis=0, return_inverse=True
    )
    cuts = _categories(
        (m[:-1, :, None] + tr for m, tr in laws),
        codes.reshape(len(vectors), len(vectors)),
        np.all(changes == 0, axis=1),
    )
    return segments, cuts


def _odds_update(num, denom, prior_num, prior_denom):
    if (
        np.isneginf(prior_num)
        or np.isneginf(prior_denom)
        or (np.isneginf(num) and np.isneginf(denom))
    ):
        return np.nan
    return (num - denom) - (prior_num - prior_denom)


def cohort_evidence(posterior, model, grid, marker_indices, *, barcode_mask=None):
    """Conditional cohort probabilities from a fitted, fixed-geometry native posterior.

    Each CN chain is counted once. After clone grouping, unresolved barcodes
    are excluded by default. A segment compares absolute copy states.
    A cut compares signed changes, so a common gain of one copy can occur on
    different backgrounds. In dual mode ordered haplotypes also distinguish
    opposite-homolog events. Marginalize the shared phase sectors only after
    combining all chains within each sector.

    Segment coordinates enclose the observed markers (zero-based, half-open).
    Internal cut coordinates are the inclusive limits of the observable gap.
    The neutral case means a common baseline genotype for segments and zero
    change for cuts. For odd ploidy either shared baseline orientation counts.
    Odds updates are relative to the fitted chain prior with all emissions
    removed. Their interpretation conditions on the selected geometry, clone
    membership, nuisance approximation and any empirical state frequencies.
    """
    ix = np.asarray(marker_indices)
    cuts = np.asarray(posterior.cuts)
    if (
        ix.shape != (cuts[-1],)
        or not np.issubdtype(ix.dtype, np.integer)
        or ix.min() < 0
        or ix.max() >= len(grid)
        or np.any(np.diff(ix) <= 0)
        or len({grid.chrom[i] for i in ix}) != 1
    ):
        raise ValueError("supply the ordered marker indices of the fitted domain")
    first = posterior.cn_chains[0]
    membership = getattr(posterior, "barcode_to_clone", ())
    membership = np.asarray(membership if len(membership) else np.arange(len(first)))
    groups = getattr(posterior, "inferred_groups", ())
    if barcode_mask is None and groups:
        barcode_mask = np.asarray(groups) > 0
    selected = (
        np.ones(len(membership), bool)
        if barcode_mask is None
        else np.asarray(barcode_mask)
    )
    if selected.dtype != bool or selected.shape != membership.shape:
        raise ValueError("barcode_mask must select from the fitted barcode axis")
    units = np.unique(membership[selected])
    engine = first[0].engine
    if len(engine.initial) != len(model.states):
        raise ValueError("model catalogue and native CN chains must match")
    # Native components share the same CN prior, including profiled redraws.
    empty = np.zeros((len(cuts) - 1, len(engine.initial)))
    prior = engine.infer(empty).markov_parameters()
    component_laws = [
        [chains[i].posterior.markov_parameters() for i in units]
        for chains in posterior.cn_chains
    ]
    total = np.array([[s.total_cn] for s in model.states])
    ploidy = model.baseline_ploidy
    measures = [("total_cn", total, [ploidy])]
    if model.evidence_kind == "dual":
        haplotypes = np.array([[s.h1, s.h2] for s in model.states])
        measures.append(("haplotype_cn", haplotypes, [ploidy // 2, (ploidy + 1) // 2]))
    with np.errstate(divide="ignore"):
        log_w = np.log(posterior.component_weights)
    rows = []
    for measure, vectors, baseline in measures:
        if len(units):
            reference = _masses([prior] * len(units), vectors, baseline)
            by_component = [_masses(laws, vectors, baseline) for laws in component_laws]
            fitted = [
                logsumexp(np.stack(parts) + log_w[:, None, None], axis=0)
                for parts in zip(*by_component)
            ]
        for kind in ("segment", "cut"):
            is_cut = kind == "cut"
            for j in range(len(cuts) - 1 - is_cut):
                if is_cut:
                    gap = cuts[j + 1]
                    lo, hi = grid.end[ix[gap - 1]], grid.start[ix[gap]] - 1
                else:
                    lo, hi = grid.start[ix[cuts[j]]] - 1, grid.end[ix[cuts[j + 1] - 1]]
                p = np.full(3, np.nan)
                shared = different = np.nan
                if len(units):
                    m, r = fitted[int(is_cut)][j], reference[int(is_cut)][j]
                    # The three cases exhaust the sample space. Combining many
                    # chains and phase weights can leave roundoff in their mass.
                    p = softmax(m)
                    shared = _odds_update(m[1], m[0], r[1], r[0])
                    different = _odds_update(
                        m[2], np.logaddexp(*m[:2]), r[2], np.logaddexp(*r[:2])
                    )
                rows.append(
                    dict(
                        chromosome=grid.chrom[ix[0]],
                        kind=kind,
                        start=lo,
                        end=hi,
                        measure=measure,
                        assessed_barcodes=int(selected.sum()),
                        assessed_chains=len(units),
                        p_common_baseline_or_unchanged=p[0],
                        p_common_alteration_or_change=p[1],
                        p_different=p[2],
                        conditional_log_odds_update_shared_vs_null=shared,
                        conditional_log_odds_update_different_vs_agreement=different,
                    )
                )
    return pd.DataFrame(rows)
