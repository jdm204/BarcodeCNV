"""One-step reference panel mixture fit from native baseline segment cores."""

from dataclasses import replace

import numpy as np
import pandas as pd

from .cohort_partition import CohortCloneResult
from .gene_annotation import _full_annotation, cohort_gene_calls
from .loading import canonical_genes
from .reference import ReferencePanel, fit_reference, read_panel
from .shared_boundaries import _intervals


def _assessed_genes(result, genes):
    prepared = result.prepared
    annotation = _full_annotation(genes, prepared.genome)
    rows = []
    selected = result.memberships.group.to_numpy() > 0
    measure = "haplotype_cn" if result.kind == "dual" else "total_cn"
    for work, posterior, _ in result.domains:
        ref = work.reference.depth
        evidence = posterior.cohort_evidence(
            ref.model, ref.data.grid, work.marker_indices, barcode_mask=selected
        )
        segments = evidence.loc[
            (evidence.kind == "segment") & (evidence.measure == measure)
        ]
        calls = cohort_gene_calls(prepared, work, posterior, annotation)
        whole = calls.overlaps.loc[
            calls.overlaps.whole_gene_resolved,
            ["gene", "chromosome", "gene_start", "gene_end", "segment"],
        ].copy()
        whole["baseline_probability"] = (
            segments.p_common_baseline_or_unchanged.to_numpy()[
                whole.segment.to_numpy(dtype=int) - 1
            ]
        )
        rows.append(whole)
    if not rows:
        raise ValueError("reference refit requires assessed native domains")
    table = pd.concat(rows, ignore_index=True).rename(
        columns={"gene_start": "start", "gene_end": "end"}
    )
    ids = canonical_genes(prepared.bundle.gene_ids)
    index = dict(zip(ids, range(len(ids))))
    table = table.loc[table.gene.isin(index)].copy()
    if not table.gene.is_unique:
        raise ValueError("gene maps to more than one baseline assessment")
    table["row"] = table.gene.map(index)
    return table


def _shape_error(counts, profile):
    if len(counts) < 2:
        return None
    residual = np.log(profile / profile.sum()) - np.log(counts / counts.sum())
    return float(np.mean(residual**2))


def refit_cohort_reference(
    result,
    genes,
    *,
    reference_panel=None,
    baseline_probability=0.95,
    holdout_regions=(),
    min_cpm=2.0,
    max_iter=2000,
):
    """Return a global panel mixture estimated on jointly supported whole baseline genes.

    Positive group labels define the pooled cells. A dual fit requires agreement
    on the baseline haplotype genotype; a counts fit uses total CN at the supplied
    ploidy. Physical holdout intervals are zero-based and half-open. Their genes
    are excluded from mixture fitting; fully contained baseline genes with
    positive counts and reference rates supply the held-out shape comparison.
    Baseline selection conditions on the supplied cohort fit and its cut positions.
    """
    if not isinstance(result, CohortCloneResult) or not result.converged:
        raise ValueError("reference refit requires a converged native grouping")
    if not np.isfinite(baseline_probability) or not 0 < baseline_probability <= 1:
        raise ValueError("baseline_probability must be in (0, 1]")
    prepared = result.prepared
    prior_fit = prepared.reference_fit
    if reference_panel is None:
        if prior_fit is None:
            raise ValueError(
                "supply a reference panel or use prepared evidence with an attached panel fit"
            )
        panel = prior_fit.panel
    else:
        panel = (
            reference_panel
            if isinstance(reference_panel, ReferencePanel)
            else read_panel(reference_panel)
        )
    bundle = prepared.bundle
    assigned = result.memberships.loc[result.memberships.group > 0, "barcode"]
    cells = np.isin(bundle.barcode_labels, assigned)
    if not cells.any():
        raise ValueError("no assigned barcode cells for reference refitting")
    counts = np.asarray(bundle.expression[:, cells].sum(axis=1)).ravel()
    table = _assessed_genes(result, genes)
    holds = _intervals(holdout_regions)
    touches = np.zeros(len(table), bool)
    inside = touches.copy()
    for chrom, a, z in holds:
        on = table.chromosome == chrom
        touches |= on & (table.start < z) & (a < table.end)
        inside |= on & (a <= table.start) & (table.end <= z)
    base = table.baseline_probability >= baseline_probability

    def fit(mask):
        subset = table.loc[mask]
        return fit_reference(
            panel,
            subset.gene,
            counts[subset.row.to_numpy(dtype=int)],
            subset,
            genome=prepared.genome,
            method="global",
            min_cpm=min_cpm,
            max_iter=max_iter,
        )

    updated = fit(base & ~touches)
    training = updated.audit["fitting_gene_ids"]
    ix = table.set_index("gene").loc[training, "row"].to_numpy()
    before = bundle.reference_fractions[ix]
    after = np.array([updated.profile[g] for g in training])
    positive = before > 0
    audit = dict(
        baseline_probability=float(baseline_probability),
        baseline_measure="haplotype_cn" if result.kind == "dual" else "total_cn",
        source_ploidy=sorted(
            {w.reference.depth.model.baseline_ploidy for w, _, _ in result.domains}
        ),
        assigned_cells=int(cells.sum()),
        assigned_barcodes=len(assigned),
        assessed_assay_genes=len(table),
        baseline_assay_genes=int(base.sum()),
        training_comparison_genes=int(positive.sum()),
        training_before=_shape_error(counts[ix][positive], before[positive]),
        training_after=_shape_error(counts[ix][positive], after[positive]),
        original_panel=prior_fit.panel.id if prior_fit is not None else None,
        original_weights=prior_fit.weights if prior_fit is not None else None,
        holdout_regions=holds,
    )
    if holds:
        control = fit(~touches)
        eligible = {
            g
            for g, x in zip(panel.genes, panel.expression.mean(axis=1))
            if x * 1e6 > min_cpm
        }
        test = table.loc[
            base
            & inside
            & table.gene.isin(eligible)
            & (counts[table.row] > 0)
            & (bundle.reference_fractions[table.row] > 0)
        ]
        iy = test.row.to_numpy()
        audit["holdout"] = dict(
            gene_ids=test.gene.tolist(),
            control_training_gene_ids=control.audit["fitting_gene_ids"],
            control_weights=control.weights,
            original=_shape_error(counts[iy], bundle.reference_fractions[iy]),
            all_assessed_refit=_shape_error(
                counts[iy], np.array([control.profile[g] for g in test.gene])
            ),
            baseline_refit=_shape_error(
                counts[iy], np.array([updated.profile[g] for g in test.gene])
            ),
            objective="mean squared log error, normalizing observations and predictions on the same held-out baseline genes",
            selection="held out of both panel mixture fits; original segment selection used the cohort data",
        )
    return replace(updated, audit={**updated.audit, "baseline_refit": audit})
