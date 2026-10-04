"""Count-based CN/phase inference with selectable clone calling."""

import numpy as np
import pandas as pd
from numba import njit

from .bootstrap import bootstrap_features
from .clone_calling import (
    SELF_METHODS,
    call_clones,
    default_clone_method,
    validate_clone_method,
)
from .depth_controls import DepthOptions
from .fitting import FitOptions
from .group_calls import summarize_groups
from .grouping import barcode_order, cluster, common_refinement, recursive_groups
from .grouping_stability import expression_grouping_stability
from .haplotypes import local_refinement, rolling_features
from .model import HaplotypeCNModel1
from .self_clones import call_self_clones
from .smoothing import infercnv_smoothing


@njit(cache=True)
def path_distances(paths):
    # Input draw × barcode × gene, output barcode × barcode × draw.
    d, b, g = paths.shape
    result = np.zeros((b, b, d), np.float32)
    for draw in range(d):
        for a in range(b):
            for z in range(a):
                n = 0
                for j in range(g):
                    n += paths[draw, a, j] != paths[draw, z, j]
                result[a, z, draw] = result[z, a, draw] = n / g
    return result


def run_pbpc(
    bundle,
    *,
    replicates=64,
    draws=256,
    seed=42,
    cn_refinement=True,
    clone_method=None,
    hf_refinement=True,
    grouping_bootstraps=0,
    min_membership_stability=0.9,
    grouping_workers=1,
    options=FitOptions(),
    model=HaplotypeCNModel1(),
    depth_options=DepthOptions(),
    progress=lambda message: None,
):
    if clone_method is None:
        clone_method = default_clone_method(model.evidence_kind)
    validate_clone_method(clone_method)
    if replicates < 20:
        raise ValueError("at least 20 cell bootstraps are required")
    if draws < 0 or (cn_refinement and draws < 1):
        raise ValueError("CN refinement needs positive draws")
    if bundle.reference_fractions.sum() <= 0:
        raise ValueError("full inference requires an external reference")
    progress("Expression smoothing and whole-cell bootstrap grouping")
    genes = pd.DataFrame(
        dict(
            gene=bundle.gene_ids,
            chromosome=[bundle.grid.chrom[t] for t in bundle.gene_markers],
        )
    )
    features = bootstrap_features(
        bundle.expression,
        bundle.libraries,
        bundle.membership,
        genes,
        bundle.barcodes,
        replicates=replicates,
        seed=seed,
    )
    phase_groups = None
    if model.evidence_kind == "dual":
        phase_groups, _, _, _ = cluster(features["self_expression"])
    weighted = recursive_groups(features["x"], features["boot"])
    core = recursive_groups(features["x"], features["boot"], core_fraction=0.5)
    expression_groups = common_refinement(weighted["labels"], core["labels"])
    progress(
        f"Fitting {type(model).__name__}; specified baseline {model.baseline_ploidy}N"
    )
    workspace = model.compile(bundle.prepared(), depth_options=depth_options)
    barcodes = workspace.fit(
        options=options,
        pooled_data=bundle.prepared(phase_groups) if phase_groups is not None else None,
    )
    parameters = barcodes.dispersion.parameters
    progress(
        f"Depth fit: log offset {parameters.mu:.3f}, "
        f"noise sigma {np.sqrt(np.log1p(parameters.alpha)):.3f}"
        + (" (parameter at search boundary)" if barcodes.dispersion.at_boundary else "")
    )
    labels = expression_groups.copy()
    audit = []
    distances = None
    clone_calls = None
    grouping_hf = None
    usable_hf = (
        len(bundle.loci) and float(((bundle.h1 + bundle.h2).T @ bundle.het).sum()) > 0
    )
    if cn_refinement:
        if clone_method in SELF_METHODS:
            progress("Self-centred expression clone calling")
            if clone_method == "self_expression_hf_debiased" and usable_hf:
                grouping_hf = rolling_features(
                    bundle,
                    barcodes.pooled_fit.final_phase.phase,
                    replicates=replicates,
                    seed=seed,
                    resampling_seed=seed,
                )
            clone_calls = call_self_clones(
                features,
                method=clone_method,
                hf=grouping_hf,
                weighted=weighted,
                core=core,
            )
        elif clone_method == "depth_spectral":
            progress("Depth-adjusted spectral clone calling")
            clone_calls = call_clones(
                None,
                barcodes.classes,
                features["cells"],
                method=clone_method,
                grid=bundle.grid,
            )
        else:
            progress("Independent posterior CN paths and group refinement")
            seeds = np.random.SeedSequence(seed).spawn(len(bundle.barcodes))
            paths = np.empty(
                (draws, len(bundle.barcodes), len(bundle.gene_ids)), dtype=np.uint8
            )
            classes = model.state_classes.astype(np.uint8)
            for b, (chain, key) in enumerate(zip(barcodes.posterior.chains, seeds)):
                paths[:, b] = classes[
                    chain.sample_paths(draws, key)[:, bundle.gene_markers]
                ]
            distances = path_distances(paths)
            clone_calls = call_clones(
                distances,
                barcodes.classes[:, bundle.gene_markers],
                features["cells"],
                method=clone_method,
                expression_groups=expression_groups,
            )
        labels, audit = clone_calls.groups, clone_calls.nodes
        progress(
            f"Clone calling ({clone_method}): {len(set(labels) - {0})} groups, {np.sum(labels == 0)} unresolved barcodes"
        )
    pre_hf_groups = labels.copy()
    hf_features = grouping_hf
    hf_audit = []
    hf_stability = None
    hf_status = "disabled" if not hf_refinement else "no_usable_allele_counts"
    if hf_refinement and usable_hf:
        progress("Rolling haplotype fractions and local group refinement")
        if hf_features is None:
            hf_features = rolling_features(
                bundle,
                barcodes.pooled_fit.final_phase.phase,
                replicates=replicates,
                seed=seed,
            )
        labels, hf_audit, hf_stability = local_refinement(
            hf_features["x"], hf_features["boot"], labels, return_stability=True
        )
        hf_status = "applied"
    if hf_features is not None:
        # Resampling arrays are temporary; retain only summaries for reporting.
        hf_features.pop("boot")
    grouping_stability = None
    if grouping_bootstraps:
        if not cn_refinement or (hf_refinement and usable_hf):
            raise ValueError(
                "regrouping stability requires expression-only groups without HF refinement"
            )
        progress("Full regrouping stability from nested whole-cell resampling")
        grouping_stability = expression_grouping_stability(
            bundle,
            labels,
            method=clone_method,
            replicates=grouping_bootstraps,
            inner_replicates=replicates,
            seed=seed,
            minimum_membership=min_membership_stability,
            workers=grouping_workers,
            progress=progress,
        )
        labels = grouping_stability.groups
        progress(
            f"After stability filtering: {len(set(labels) - {0})} groups, "
            f"{np.sum(labels == 0)} unresolved barcodes "
            f"(minimum membership stability {min_membership_stability:.0%})"
        )
    order = barcode_order(labels, features["cells"])
    ref = bundle.reference_fractions.copy()
    pooled_counts = (
        bundle.prepared()
        .genes.count.reshape(len(bundle.barcodes), len(bundle.gene_ids))
        .T
    )
    ref *= np.median(pooled_counts.sum(axis=0)) / ref.sum()
    external = infercnv_smoothing(pooled_counts, genes.chromosome, reference=ref)
    progress("Final group consensus, member disagreement and pseudobulk CN calls")
    group_calls = summarize_groups(
        bundle,
        model,
        barcodes.classes,
        labels,
        options=options,
        depth_options=depth_options,
    )
    return dict(
        bundle=bundle,
        fit=barcodes,
        groups=labels,
        expression_groups=expression_groups,
        phase_groups=phase_groups,
        order=order,
        cells=features["cells"],
        self_expression=features["self_expression"],
        external_expression=external,
        weighted=weighted,
        core=core,
        cn_audit=audit,
        clone_calls=clone_calls,
        distances=distances,
        pre_hf_groups=pre_hf_groups,
        hf_features=hf_features,
        hf_audit=hf_audit,
        hf_stability=hf_stability,
        hf_status=hf_status,
        group_calls=group_calls,
        grouping_stability=grouping_stability,
    )
