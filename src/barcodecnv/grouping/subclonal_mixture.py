"""Layer 2: Clone-tree and subclonal-mixture grouping on joint-cut segments.

Consumes Layer-1 nuisance-marginalised segment log-likelihoods from
``segment_evidence.py`` and fits either an unrooted reversible Felsenstein-1981
variational-Bayes clone tree (with hierarchical clade placement) or an optional
flat clonal-vs-subclonal state-sharing mixture.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np
import pandas as pd

from ..calling.model import Parameters
from ..calling.shared_boundary_result import SharedBoundaryResult
from ..core.genome import (
    get_genome,
    normalize_chromosome,
)
from ..core.numerics.quadrature_rules import normalize_offset_log_weights
from ..core.numerics.tree_offsets import TreePilot
from .adaptive_tree import fit_adaptive_tree, refine_peer_drift, replay_reference_tree
from .clone_tree import (
    fit_f81_clone_tree,
    tree_clade_placement,
)
from .flat_mixture import (
    _fit_partition,
    _predictive_abstention,
)
from .grouping_result import (
    CloneGroupingResult,
    CountsCloneGroupingResult,
    DualCloneGroupingResult,
)
from .options import SubclonalMixtureOptions
from .partition_fit import PartitionFit, TreeFit
from .reference_resolution import _resolve_grouping_calls
from .segment_evidence import (
    AssembledEvidence,
    EvidenceChannels,
    _assemble_ll_grid,
    _build_evidence_channels,
    _resolve_gene_islands,
    pack_stage2_segment_evidence,
)
from .shared_phase import score_fixed_tree
from .tree_contraction import (
    _annotate_tree_edge_allele_support,
    _compute_cohort_diagnostics,
    _placement_metadata,
    _serialize_tree_edges,
)

LOG = logging.getLogger("barcodecnv")


@dataclass(frozen=True)
class SubclonalMixtureResult:
    """Subclonal clone grouping, tree edges, segment diagnostics, and placements.

    placements has one row per barcode: fit_group is the MAP partition label,
    group is nullable Int64 (NA means clade-placed or abstained under
    placement_odds), credible_groups lists all clones within placement_odds of
    the best clone, clade records the tightest supported tree clade (equal to
    ``(group,)`` when leaf-assigned), log_margin is the leave-one-out
    prior-free log Bayes factor vs. the strongest runner-up, and
    clade_log_margin is the log Bayes factor vs. the strongest clone outside
    the clade. tree_edges records the unrooted F81 clone tree edges when
    ``options.structure == "tree"`` (``None`` for ``"flat"``). grouping is a
    standard CloneGroupingResult (group 0 denotes non-leaf placement)
    compatible with clone calling, borrowing and saving.
    """

    placements: pd.DataFrame
    segments: pd.DataFrame
    grouping: CloneGroupingResult
    objective: float
    n_groups: int
    tree_edges: pd.DataFrame | None = None

    @property
    def options(self) -> SubclonalMixtureOptions:
        return self.grouping.fitted_options


def _empty_subclonal_mixture_result(
    calls: SharedBoundaryResult,
    all_segs: pd.DataFrame,
    included_mask: np.ndarray,
    cls,
    options: SubclonalMixtureOptions,
    out,
) -> SubclonalMixtureResult:
    """Build empty SubclonalMixtureResult when zero barcodes or segments are eligible."""
    barcodes = calls.barcodes
    b_count = len(barcodes)
    groups = np.zeros(b_count, dtype=int)
    placements = pd.DataFrame(
        dict(
            barcode=list(barcodes),
            fit_group=pd.array([pd.NA] * b_count, dtype="Int64"),
            group=pd.array([pd.NA] * b_count, dtype="Int64"),
            credible_groups=[() for _ in range(b_count)],
            clade=[() for _ in range(b_count)],
            log_margin=np.full(b_count, np.nan),
            clade_log_margin=np.full(b_count, np.nan),
            status=["abstained"] * b_count,
            is_singleton=[False] * b_count,
        )
    )
    seg_df = all_segs[["segment_id", "chromosome", "start", "end"]].copy()
    seg_df["included"] = included_mask
    seg_df["log_clonal"] = np.nan
    seg_df["log_subclonal"] = np.nan
    seg_df["log_bf_subclonal"] = np.nan
    seg_df["subclonal_probability"] = np.nan
    grouping = cls(
        fitted_options=options,
        calls=calls,
        groups=groups,
        method="subclonal_mixture",
        support=np.full(b_count, np.nan),
        metadata={
            "status": "no_eligible_segments" if b_count else "no_barcodes",
            "structure": options.structure,
            "support_kind": "unavailable",
        },
    )
    if out is not None:
        grouping.save(out)
    return SubclonalMixtureResult(
        placements=placements,
        segments=seg_df,
        grouping=grouping,
        objective=float("nan"),
        n_groups=0,
        tree_edges=None,
    )


def _apply_stage2_clonal_anchoring(
    working_calls: SharedBoundaryResult,
    using_self_ref: bool,
    cand_ploidies: tuple[float, ...],
    ref_diag: dict,
    options: SubclonalMixtureOptions,
):
    """Optionally anchor self-reference fractions to corroborated clonal HMM segments."""
    ref_diag = dict(ref_diag)
    ref_diag["self_reference_clonal_debiased"] = False
    ref_diag["self_reference_clonal_anchors"] = []
    ref_diag["self_reference_clonal_mu_shift"] = 0.0
    stage2_clonal_profile = None
    if (
        options.clonal_anchor
        and using_self_ref
        and working_calls.kind == "dual"
        and len(cand_ploidies) == 1
        and cand_ploidies[0] in (2.0, 3.0)
    ):
        from ..calling.clonal_hmm import ClonalHMMOptions, infer_clonal_profile
        from .clonal_anchors import (
            apply_clonal_self_ref_anchors,
            extract_clonal_anchors,
        )

        anchor_ref = (
            "none"
            if (
                options.reference_mode == "self"
                or ref_diag.get("reference_mode_used") == "self"
            )
            else None
        )
        stage2_clonal_profile = infer_clonal_profile(
            working_calls,
            reference=anchor_ref,
            options=ClonalHMMOptions(baseline_ploidy=cand_ploidies[0]),
        )
        anchors = extract_clonal_anchors(stage2_clonal_profile)
        anchored_calls, mu_shift, changed = apply_clonal_self_ref_anchors(
            working_calls, anchors
        )
        if anchored_calls is not None:
            working_calls = anchored_calls
        if anchors and anchored_calls is not None:
            ref_diag["self_reference_clonal_debiased"] = True
            ref_diag["self_reference_clonal_anchors"] = [dict(a) for a in anchors]
            ref_diag["self_reference_clonal_mu_shift"] = float(mu_shift)
            if changed:
                LOG.info(
                    "Anchored self-reference to %d clonal HMM segment(s) before Stage-2 grouping",
                    len(anchors),
                )
    elif working_calls.metadata.get("self_reference_clonal_debiased"):
        from .clonal_anchors import apply_clonal_self_ref_anchors

        unanchored_calls, _, _ = apply_clonal_self_ref_anchors(working_calls, [])
        if unanchored_calls is not None:
            working_calls = unanchored_calls
    return working_calls, ref_diag, stage2_clonal_profile


@dataclass(frozen=True)
class _PloidyFit:
    evidence: AssembledEvidence
    fit: PartitionFit
    score: float
    pilot: TreePilot | None


def _fit_for_ploidy(channels, ploidy, options):
    evidence = _assemble_ll_grid(channels, baseline_ploidy=ploidy)
    args = evidence.ll_grid, evidence.mu_log_w, evidence.state_prior, options
    fit = _fit_partition(*args)
    pilot = None
    if options.structure == "tree":
        if channels.grid_for(ploidy).selective:
            evidence, fit, pilot = fit_adaptive_tree(evidence, options, fit.membership)
        else:
            fit = fit_f81_clone_tree(
                *args, init_z=fit.membership, chromosomes=channels.chromosomes
            )
    return _PloidyFit(
        evidence, fit, float(fit.score + float(evidence.shift.sum())), pilot
    )


def _fit_and_select_baseline_ploidy(
    channels: EvidenceChannels, cand_ploidies, model_ploidy, options
):
    """Keep the native baseline unless another improves the score by over two nats."""
    short_keys = [f"{p:g}" for p in cand_ploidies]
    use_repr = len(set(short_keys)) != len(short_keys)
    scores = {}
    best = native = None
    for ploidy in cand_ploidies:
        candidate = _fit_for_ploidy(channels, ploidy, options)
        # Avoid retaining a full barcode pilot while testing another ploidy.
        if len(cand_ploidies) > 1:
            candidate = replace(candidate, pilot=None)
        scores[repr(float(ploidy)) if use_repr else f"{ploidy:g}"] = candidate.score
        if native is None and abs(ploidy - model_ploidy) < 1e-6:
            native = candidate
        if best is None or candidate.score > best.score:
            best = candidate
    if native is not None and best.score - native.score <= 2.0:
        best = native
    return best, scores


def _build_subclonal_segments_df(
    all_segs: pd.DataFrame,
    included_mask: np.ndarray,
    included_indices: np.ndarray,
    fit: PartitionFit,
) -> pd.DataFrame:
    """Assemble per-segment clonal vs subclonal evidence table."""
    seg_df = all_segs[["segment_id", "chromosome", "start", "end"]].copy()
    seg_df["included"] = included_mask
    for col in (
        "log_clonal",
        "log_subclonal",
        "log_bf_subclonal",
        "subclonal_probability",
    ):
        seg_df[col] = np.nan
    seg_df.iloc[included_indices, seg_df.columns.get_loc("log_clonal")] = fit.log_clonal
    seg_df.iloc[included_indices, seg_df.columns.get_loc("log_subclonal")] = (
        fit.log_subclonal
    )
    seg_df.iloc[included_indices, seg_df.columns.get_loc("log_bf_subclonal")] = (
        fit.log_subclonal - fit.log_clonal
    )
    seg_df.iloc[included_indices, seg_df.columns.get_loc("subclonal_probability")] = (
        fit.subclonal_probability
    )
    return seg_df


def _resolve_candidate_ploidies(
    working_calls: SharedBoundaryResult,
    using_self_ref: bool,
    options: SubclonalMixtureOptions,
) -> tuple[float, tuple[float, ...]]:
    """Select eligible candidate baseline ploidies consistent with the model's depth ladder."""
    model_ploidy = float(working_calls.model.baseline_ploidy)
    max_fold = float(np.max(working_calls.model.depth_folds))
    if using_self_ref and options.baseline_ploidy_grid is not None:
        cand_ploidies = tuple(
            b0
            for b0 in options.baseline_ploidy_grid
            if abs(b0 - model_ploidy) < 1e-6 or max_fold >= b0 / model_ploidy - 1e-6
        )
        return model_ploidy, cand_ploidies or (model_ploidy,)
    return model_ploidy, (model_ploidy,)


def _build_subclonal_metadata(
    calls: SharedBoundaryResult,
    options: SubclonalMixtureOptions,
    ref_diag: dict,
    *,
    baseline_ploidy: float,
    cand_ploidies: tuple[float, ...],
    ploidy_scores: dict,
    islands,
    state_labels,
    state_prior: np.ndarray,
    bc_offset: np.ndarray,
    cohort_diag: dict,
    placements: pd.DataFrame,
    fit: PartitionFit,
    seg_df: pd.DataFrame,
    tree_edges: pd.DataFrame | None,
    tree_n_nodes: int,
) -> dict:
    """Assemble persisted metadata dictionary for a completed CloneGroupingResult."""
    metadata = {
        "status": "complete",
        "structure": options.structure,
        **ref_diag,
        "baseline_ploidy": float(baseline_ploidy),
        "baseline_ploidy_grid_used": [float(b0) for b0 in cand_ploidies],
        "baseline_ploidy_scores": ploidy_scores,
        "locus_units": (
            "gene_islands"
            if (calls.kind == "dual" and islands is not None)
            else ("markers" if calls.kind == "dual" else "counts_only")
        ),
        "state_labels": list(state_labels),
        "state_prior": state_prior.tolist(),
        "barcode_nuclear_offsets": bc_offset.tolist(),
        "cohort_diagnostics": cohort_diag,
        **_placement_metadata(placements, fit, seg_df["subclonal_probability"]),
        "region_filter": "all",
        "support_kind": "unavailable",
    }
    if tree_edges is not None:
        metadata["tree_n_nodes"] = tree_n_nodes
        metadata["tree_edges"] = _serialize_tree_edges(tree_edges)
    return metadata


def group_subclonal_mixture(
    calls: SharedBoundaryResult,
    *,
    genes=None,
    options: SubclonalMixtureOptions | None = None,
    out=None,
) -> SubclonalMixtureResult:
    """Group joint-cut calls using robust segment evidence and a subclonal mixture.

    Parameters
    ----------
    calls:
        Shared-boundary calls (counts or dual) from ``api.fit_shared_boundaries``
        or ``api.load_result``.
    genes:
        Optional gene annotation (path accepted by ``read_gene_coordinates`` or
        a DataFrame with chromosome/start/end columns). In dual mode, supplies
        merged gene-island locus units for gene-level ASE marginalization. When
        omitted, falls back to any gene-span file recorded in prepared provenance,
        or per-marker locus units otherwise.
    options:
        Optional ``SubclonalMixtureOptions``.
    out:
        Optional new output directory to save the resulting ``CloneGroupingResult``.
    """
    if not isinstance(calls, SharedBoundaryResult):
        raise TypeError("group_subclonal_mixture requires a SharedBoundaryResult")
    if options is None:
        options = SubclonalMixtureOptions()
    if not isinstance(options, SubclonalMixtureOptions):
        raise TypeError("options must be a SubclonalMixtureOptions instance")

    if options.regulatory_probability is None:
        options = replace(
            options,
            regulatory_probability=0.05 if options.uses_shared_phase(calls) else 0.0,
        )

    from ..io.loading import validate_gene_resource_genome
    from .segment_evidence import _calls_genome

    validate_gene_resource_genome(genes, _calls_genome(calls))

    barcodes = calls.barcodes
    b_count = len(barcodes)
    excluded = {normalize_chromosome(c) for c in options.exclude_chromosomes}
    allowed = set(get_genome(_calls_genome(calls)).primary_chromosomes) - excluded
    all_segs = calls.segments
    included_mask = np.array(
        [normalize_chromosome(c) in allowed for c in all_segs.chromosome],
        dtype=bool,
    )
    included_indices = np.flatnonzero(included_mask)

    cls = (
        CountsCloneGroupingResult if calls.kind == "counts" else DualCloneGroupingResult
    )

    if b_count == 0 or len(included_indices) == 0:
        return _empty_subclonal_mixture_result(
            calls, all_segs, included_mask, cls, options, out
        )

    calls._require_prepared("group_subclonal_mixture")

    if calls.parameters is None:
        raise ValueError(
            "subclonal_mixture requires fitted parameters; use fit_shared_boundaries"
        )
    if calls.kind == "dual" and not isinstance(calls.parameters, Parameters):
        raise ValueError("dual subclonal_mixture requires Parameters")

    working_calls, using_self_ref, ref_diag = _resolve_grouping_calls(calls, options)
    islands = _resolve_gene_islands(working_calls, genes)
    model_ploidy, cand_ploidies = _resolve_candidate_ploidies(
        working_calls, using_self_ref, options
    )

    # Anchor self-reference fractions to corroborated reference-free clonal HMM
    # segments before Stage-2 grouping (dual mode only, where alleles corroborate
    # clonal states and protect gene-dense euploid chromosomes like chr19).
    working_calls, ref_diag, stage2_clonal_profile = _apply_stage2_clonal_anchoring(
        working_calls, using_self_ref, cand_ploidies, ref_diag, options
    )
    channels = _build_evidence_channels(
        working_calls,
        included_indices,
        islands,
        options,
        ploidy_grid=cand_ploidies,
    )
    state_labels, bc_offset = channels.state_labels, channels.bc_offset
    selected, ploidy_scores = _fit_and_select_baseline_ploidy(
        channels, cand_ploidies, model_ploidy, options
    )
    evidence, fit, pilot = selected.evidence, selected.fit, selected.pilot
    del selected
    if isinstance(fit, TreeFit):
        evidence, fit, pilot = refine_peer_drift(evidence, fit, pilot, options)
        channels = evidence.channels
    records = None
    comparisons = []
    if options.regulatory_probability and channels.phase_records:
        from .regulatory import refine_tree

        evidence, fit, records, comparisons = refine_tree(
            evidence, fit, options, pilot=pilot
        )
    del pilot  # Release the search pilot before predictive placement.
    baseline_ploidy = evidence.ploidy
    ll_grid, state_prior, mu_log_w = (
        evidence.ll_grid,
        evidence.state_prior,
        evidence.mu_log_w,
    )
    phase = None
    if isinstance(fit, TreeFit):
        phase = score_fixed_tree(evidence, fit, options, records=records)
        placements = tree_clade_placement(
            ll_grid,
            mu_log_w,
            state_prior,
            fit,
            barcodes,
            scores_bk=phase.placements if phase else None,
            placement_odds=options.placement_odds,
            threads=options.threads,
        )
        tree_edges = _annotate_tree_edge_allele_support(fit, evidence)
        if phase:
            tree_edges = phase.annotate(tree_edges)
        tree_n_nodes = int(fit.n_nodes)
    else:
        placements = _predictive_abstention(
            ll_grid, mu_log_w, state_prior, fit.membership, barcodes, options
        )
        tree_edges = None
        tree_n_nodes = int(fit.n_groups)

    seg_df = _build_subclonal_segments_df(
        all_segs, included_mask, included_indices, fit
    )
    groups = np.array(
        [0 if pd.isna(v) else int(v) for v in placements["group"]], dtype=int
    )
    cohort_diag = _compute_cohort_diagnostics(
        working_calls,
        evidence,
        ll_grid,
        state_prior,
        fit,
        bc_offset,
        using_self_ref=using_self_ref,
        threads=options.threads,
        tree_edges=tree_edges,
    )
    metadata = _build_subclonal_metadata(
        calls,
        options,
        ref_diag,
        baseline_ploidy=baseline_ploidy,
        cand_ploidies=cand_ploidies,
        ploidy_scores=ploidy_scores,
        islands=islands,
        state_labels=state_labels,
        state_prior=state_prior,
        bc_offset=bc_offset,
        cohort_diag=cohort_diag,
        placements=placements,
        fit=fit,
        seg_df=seg_df,
        tree_edges=tree_edges,
        tree_n_nodes=tree_n_nodes,
    )
    if comparisons:
        metadata["regulatory_comparisons"] = comparisons
    if phase:
        metadata["shared_phase"] = phase.metadata(included_indices)
    cached_clonal = (
        stage2_clonal_profile
        if (
            stage2_clonal_profile is not None
            and np.isclose(float(stage2_clonal_profile.ploidy), float(baseline_ploidy))
        )
        else None
    )
    if channels.drift_posterior:
        metadata["drift_posterior"] = channels.drift_posterior
    if channels.drift_floors:
        metadata["drift_floors"] = channels.drift_floors
    if isinstance(fit, TreeFit) and channels.grid_for(baseline_ploidy).selective:
        metadata["reference_tree"] = {
            "membership": fit.membership.tolist(),
            "edges": [[int(a), int(b)] for a, b in fit.edges],
        }
    seg_ll_full, seg_off_full, off_w_full = pack_stage2_segment_evidence(
        ll_grid,
        mu_log_w,
        included_indices,
        len(all_segs),
        channels=evidence,
        metadata=metadata,
    )
    grouping = cls(
        fitted_options=options,
        calls=working_calls,
        groups=groups,
        method="subclonal_mixture",
        support=np.full(b_count, np.nan),
        metadata=metadata,
        clonal_profile=cached_clonal,
        segment_log_likelihoods=seg_ll_full,
        segment_offset_log_likelihoods=seg_off_full,
        segment_offset_log_weights=off_w_full,
        gene_islands=islands,
    )
    if out is not None:
        grouping.save(out)
    return SubclonalMixtureResult(
        placements=placements,
        segments=seg_df,
        grouping=grouping,
        objective=float(fit.score),
        n_groups=int(fit.n_groups),
        tree_edges=tree_edges,
    )


def resolve_grouping_gene_islands(grouping, calls, genes=None):
    """Return the exact gene-island spans used to generate ``grouping``'s likelihoods.

    An explicit ``genes`` annotation with full start/end spans overrides stored
    islands; a position-only ``genes`` table (no start/end spans) never silently
    discards fitted islands on an existing grouping.
    """
    from ..io.loading import validate_gene_resource_genome
    from .segment_evidence import _calls_genome, _load_gene_islands

    genome = _calls_genome(calls)
    validate_gene_resource_genome(genes, genome)
    if calls.kind != "dual":
        return None
    if genes is not None:
        explicit = _load_gene_islands(genes, require_spans=False, genome=genome)
        if explicit is not None:
            return explicit
    saved = getattr(grouping, "gene_islands", None)
    if saved is not None:
        return saved
    meta = getattr(grouping, "metadata", None)
    if isinstance(meta, dict) and (
        meta.get("locus_units") == "markers"
        or meta.get("status") in ("no_eligible_segments", "no_barcodes")
    ):
        return None
    return _resolve_gene_islands(calls, None)


@dataclass(frozen=True)
class GroupingModelSpec:
    """Canonical resolved Stage-2 model settings owned by a CloneGroupingResult."""

    options: SubclonalMixtureOptions
    baseline_ploidy: float
    ploidy_grid: tuple[float, ...]
    gene_islands: Mapping[str, tuple[np.ndarray, np.ndarray]] | None
    barcode_nuclear_offsets: np.ndarray | None
    state_labels: tuple[str, ...]
    locus_units: str
    using_self_ref: bool


def _freeze_gene_islands(
    islands,
) -> Mapping[str, tuple[np.ndarray, np.ndarray]] | None:
    if islands is None:
        return None
    frozen: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ch, (st, en) in islands.items():
        st_arr = np.array(st, dtype=np.int64, copy=True)
        en_arr = np.array(en, dtype=np.int64, copy=True)
        st_arr.flags.writeable = False
        en_arr.flags.writeable = False
        frozen[str(ch)] = (st_arr, en_arr)
    return MappingProxyType(frozen)


def resolve_grouping_model_spec(
    grouping, *, calls=None, genes=None
) -> GroupingModelSpec:
    """Resolve the single canonical GroupingModelSpec for any CloneGroupingResult."""
    eff_calls = grouping.calls if calls is None else calls
    meta = getattr(grouping, "metadata", None)
    meta_dict = meta if isinstance(meta, dict) else {}
    baseline_ploidy = float(
        meta_dict.get("baseline_ploidy", eff_calls.model.baseline_ploidy)
    )
    raw_ploidy_grid = meta_dict.get("baseline_ploidy_grid_used")
    raw_ploidy_scores = meta_dict.get("baseline_ploidy_scores")
    if isinstance(raw_ploidy_grid, (list, tuple)) and raw_ploidy_grid:
        parsed = [float(p) for p in raw_ploidy_grid]
        if not any(abs(p - baseline_ploidy) < 1e-12 for p in parsed):
            parsed.append(baseline_ploidy)
        ploidy_grid = tuple(parsed)
    elif isinstance(raw_ploidy_scores, dict) and raw_ploidy_scores:
        parsed = [float(k) for k in raw_ploidy_scores]
        if not any(abs(p - baseline_ploidy) < 1e-9 for p in parsed):
            parsed.append(baseline_ploidy)
        ploidy_grid = tuple(parsed)
    else:
        ploidy_grid = (baseline_ploidy,)
    islands = _freeze_gene_islands(
        resolve_grouping_gene_islands(grouping, eff_calls, genes=genes)
    )
    bc_raw = meta_dict.get("barcode_nuclear_offsets")
    if bc_raw is not None:
        bc_off = np.array(bc_raw, dtype=np.float64, copy=True)
        bc_off.flags.writeable = False
    else:
        bc_off = None
    raw_labels = meta_dict.get("state_labels")
    state_labels = (
        tuple(str(lbl) for lbl in raw_labels) if raw_labels is not None else ()
    )
    locus_units = (
        "gene_islands"
        if (eff_calls.kind == "dual" and islands is not None)
        else ("markers" if eff_calls.kind == "dual" else "counts_only")
    )
    using_self_ref = meta_dict.get("reference_mode_used") in (
        "self",
        "self_input",
        "self_fallback",
        "self_forced",
    )
    return GroupingModelSpec(
        options=grouping.fitted_options,
        baseline_ploidy=baseline_ploidy,
        ploidy_grid=ploidy_grid,
        gene_islands=islands,
        barcode_nuclear_offsets=bc_off,
        state_labels=state_labels,
        locus_units=locus_units,
        using_self_ref=using_self_ref,
    )


def build_grouping_evidence(
    grouping,
    calls,
    included_indices,
    *,
    genes=None,
    target_labels: tuple[str, ...] | None = None,
):
    """Build Stage-2 evidence channels and offset-grid log-likelihoods using ``grouping``'s spec."""
    from . import segment_evidence as _se

    spec = resolve_grouping_model_spec(grouping, calls=calls, genes=genes)
    channels = _se._build_evidence_channels(
        calls,
        included_indices,
        spec.gene_islands,
        spec.options,
        ploidy_grid=spec.ploidy_grid,
        bc_offset_override=spec.barcode_nuclear_offsets,
        fitted_drift=grouping.metadata.get("drift_posterior", {}),
        drift_floors=grouping.metadata.get("drift_floors"),
    )
    labels = channels.state_labels
    desired = (
        tuple(str(lbl) for lbl in target_labels)
        if target_labels is not None
        else (spec.state_labels if spec.state_labels else labels)
    )
    aligned = channels.aligned(desired)
    if target_labels is not None and aligned is None:
        raise ValueError(
            f"target_labels {desired!r} disagree with model state labels {labels!r}"
        )
    # Refine in native order so tie-breaking is independent of requested presentation.
    evidence = _se._assemble_ll_grid(channels, baseline_ploidy=spec.baseline_ploidy)
    evidence = replay_reference_tree(
        evidence, grouping.metadata.get("reference_tree"), spec.options.threads
    )
    if labels != desired and aligned is not None:
        idx = [labels.index(lbl) for lbl in desired]
        marginal = evidence.segment_ll_marginal
        evidence = replace(
            evidence,
            channels=aligned,
            ll_grid=evidence.ll_grid[..., idx],
            state_prior=evidence.state_prior[idx],
            segment_ll_marginal=None if marginal is None else marginal[..., idx],
        )
    mu_log_w = normalize_offset_log_weights(evidence.mu_log_w)
    return (
        spec,
        evidence,
        evidence.ll_grid,
        mu_log_w,
        evidence.state_prior,
        evidence.channels.state_labels,
    )


def group_clones(
    calls,
    *,
    options=None,
    genes=None,
    out=None,
):
    """Group shared-boundary calls into CN-consistent clones via subclonal_mixture.

    Evaluates all nuclear segments directly with bounded nuisance
    marginalization, an unrooted Felsenstein-1981 variational-Bayes clone tree
    (or optional flat state-sharing mixture), and prior-free leave-one-out
    leaf/clade placement. Group 0 denotes clade-placed or abstained barcodes.
    """
    if not isinstance(calls, SharedBoundaryResult):
        raise TypeError("group_clones requires SharedBoundaryResult")
    if options is None:
        options = SubclonalMixtureOptions()
    if not isinstance(options, SubclonalMixtureOptions):
        raise TypeError("group_clones requires SubclonalMixtureOptions")
    result = group_subclonal_mixture(calls, genes=genes, options=options)
    grouping = result.grouping
    grouping.metadata.update(
        method="subclonal_mixture",
        region_filter="all",
        grouping_scope="all_nuclear_segments",
        support_kind="unavailable",
    )
    if out is not None:
        grouping.save(out)
    return grouping
