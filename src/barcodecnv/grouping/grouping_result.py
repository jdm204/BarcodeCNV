"""Typed clone-grouping results built on shared-boundary calls."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import pandas as pd

from ..calling.shared_boundary_result import SharedBoundaryResult
from ..core.cn_states import state_label
from ..io.fs import readonly_array as _array
from ..stage_io import LoadableStage
from .options import SubclonalMixtureOptions
from .reporting import GroupReport

if TYPE_CHECKING:
    from ..calling.clonal_hmm import ClonalProfileResult
    from .clone_states import CloneStateCallResult
    from .compose import ComposedCloneStatesResult


@dataclass(frozen=True)
class DerivedStates:
    """One set of resolved results shared by reporting, plots and snapshots."""

    clonal_profile: ClonalProfileResult | None
    subclonal_states: CloneStateCallResult | None
    composed: ComposedCloneStatesResult | None
    clonal_skip_reason: str | None
    composed_skip_reason: str | None


@dataclass(kw_only=True)
class CloneGroupingResult(LoadableStage):
    calls: SharedBoundaryResult
    groups: np.ndarray
    method: str
    support: np.ndarray
    fitted_options: SubclonalMixtureOptions = SubclonalMixtureOptions()
    metadata: dict = field(default_factory=dict)
    clonal_profile: object | None = field(default=None, repr=False)
    subclonal_states: object | None = field(default=None, repr=False)
    composed_clone_states: object | None = field(default=None, repr=False)
    segment_log_likelihoods: np.ndarray | None = field(default=None, repr=False)
    segment_offset_log_likelihoods: np.ndarray | None = field(default=None, repr=False)
    segment_offset_log_weights: np.ndarray | None = field(default=None, repr=False)
    gene_islands: dict[str, tuple[np.ndarray, np.ndarray]] | None = field(
        default=None, repr=False
    )
    kind: ClassVar[str]

    def _export_metadata(self):
        """Keep the on-disk grouping settings separate from the inference request."""
        return {**self.metadata, "method_options": asdict(self.fitted_options)}

    def __post_init__(self):
        if not isinstance(self.fitted_options, SubclonalMixtureOptions):
            raise TypeError("fitted_options must be SubclonalMixtureOptions")
        if (
            not isinstance(self.calls, SharedBoundaryResult)
            or self.calls.kind != self.kind
        ):
            raise TypeError("grouping and boundary call evidence kinds disagree")
        groups = np.asarray(self.groups)
        if (
            groups.shape != (len(self.calls.barcodes),)
            or not np.issubdtype(groups.dtype, np.integer)
            or np.any(groups < 0)
        ):
            raise ValueError("group IDs must be nonnegative integers, one per barcode")
        self.groups = _array(groups, int)
        self.support = _array(self.support, float)
        if (
            self.support.shape != groups.shape
            or np.isinf(self.support).any()
            or np.any((self.support < 0) | (self.support > 1))
        ):
            raise ValueError("membership support must be NaN or in [0, 1]")
        if self.segment_log_likelihoods is not None:
            seg_ll = _array(self.segment_log_likelihoods, float)
            if seg_ll.ndim != 3 or seg_ll.shape[:2] != (
                len(self.calls.barcodes),
                len(self.calls.segments),
            ):
                raise ValueError(
                    "segment_log_likelihoods shape must be (n_barcodes, n_segments, n_states)"
                )
            self.segment_log_likelihoods = seg_ll
        if (self.segment_offset_log_likelihoods is None) != (
            self.segment_offset_log_weights is None
        ):
            raise ValueError(
                "segment_offset_log_likelihoods and segment_offset_log_weights must both be set or both None"
            )
        if self.segment_offset_log_likelihoods is not None:
            off_ll = _array(self.segment_offset_log_likelihoods, float)
            off_w = _array(self.segment_offset_log_weights, float)
            valid_w = (off_w.ndim == 1 and off_w.shape == (off_ll.shape[0],)) or (
                off_w.ndim == 2
                and off_w.shape == (off_ll.shape[0], len(self.calls.segments))
            )
            if (
                off_ll.ndim != 4
                or off_ll.shape[0] < 1
                or not valid_w
                or not np.all(np.isfinite(off_w))
                or off_ll.shape[1:3]
                != (len(self.calls.barcodes), len(self.calls.segments))
            ):
                raise ValueError(
                    "segment_offset_log_likelihoods must have shape (n_offsets, n_barcodes, n_segments, n_states)"
                )
            self.segment_offset_log_likelihoods = off_ll
            self.segment_offset_log_weights = off_w
        if self.gene_islands is not None:
            norm_islands: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for ch, pair in self.gene_islands.items():
                starts, ends = pair
                norm_islands[str(ch)] = (
                    _array(starts, np.int64),
                    _array(ends, np.int64),
                )
            self.gene_islands = norm_islands
        self.metadata = deepcopy(self.metadata)

    def _resolved_grouping_summary(self) -> dict:
        """Inference summary fields that can change after a tree contraction."""
        statuses = self.metadata.get("placement_status") or []
        shared = "shared_phase" in self.metadata
        return dict(
            shared_phase_used=shared,
            phase_model="clone_shared" if shared else "prepared_prior",
            n_clones=int(self.metadata.get("n_groups", len(set(self.groups) - {0}))),
            n_assigned=int(np.count_nonzero(self.groups > 0)),
            n_clade_placed=statuses.count("clade"),
            n_abstained=statuses.count("abstained"),
        )

    def model_spec(self, *, calls=None, genes=None):
        """Return the canonical resolved GroupingModelSpec owned by this grouping."""
        from .subclonal_mixture import resolve_grouping_model_spec

        return resolve_grouping_model_spec(self, calls=calls, genes=genes)

    def _build_evidence_channels(
        self, calls, included_indices, *, genes=None, target_labels=None
    ):
        """Build Stage-2 evidence channels and likelihood grid under this grouping's spec."""
        from .subclonal_mixture import build_grouping_evidence

        return build_grouping_evidence(
            self,
            calls,
            included_indices,
            genes=genes,
            target_labels=target_labels,
        )

    def effective_segment_offset_grid(self):
        """Return (state_labels, offset_ll_grid, offset_log_weights, state_prior).

        ``offset_ll_grid`` has shape ``(Q, B, R, S)`` and ``offset_log_weights``
        has shape ``(Q,)`` normalized to sum to 1 in probability space. Pooling
        barcodes within a clone along axis 1 *before* integrating axis 0 matches
        the Stage-2 tree/mixture generative model where all barcodes in a region
        share one regional reference offset. When only per-barcode marginals are
        available (legacy groupings), returns ``Q = 1`` with ``offset_log_weights = [0.0]``.
        """
        labels, ll_marg, prior = self.effective_segment_log_likelihoods()
        off_ll = self.segment_offset_log_likelihoods
        off_w = self.segment_offset_log_weights
        if (
            off_ll is not None
            and off_w is not None
            and off_ll.shape[2] == ll_marg.shape[1]
        ):
            meta_labels = self.metadata.get("state_labels")
            if (
                isinstance(meta_labels, (list, tuple))
                and len(meta_labels) == off_ll.shape[3]
                and set(map(str, meta_labels)) == set(labels)
            ):
                meta_labels_str = [str(x) for x in meta_labels]
                src_idx = [meta_labels_str.index(str(lbl)) for lbl in labels]
                aligned = off_ll[:, :, :, src_idx]
            elif off_ll.shape[3] == len(labels):
                aligned = off_ll
            else:
                aligned = None
            if aligned is not None:
                q_cnt = aligned.shape[0]
                grid = np.broadcast_to(
                    ll_marg[None, :, :, :], (q_cnt, *ll_marg.shape)
                ).copy()
                finite_seg = np.all(np.isfinite(aligned), axis=(0, 1, 3))
                grid[:, :, finite_seg, :] = aligned[:, :, finite_seg, :]
                from ..core.numerics.quadrature_rules import (
                    normalize_offset_log_weights,
                )

                mu_w = normalize_offset_log_weights(off_w)
                return labels, grid, mu_w, prior
        return (
            labels,
            ll_marg[None, :, :, :].copy(),
            np.zeros(1, dtype=float),
            prior,
        )

    def effective_segment_log_likelihoods(self):
        """Return (state_labels, log_likelihoods, state_prior) using Stage-2 evidence when available.

        For ``subclonal_mixture`` groupings, uses the nuisance-offset-marginalised,
        gene-island-ASE, clonal-anchored Stage-2 per-barcode segment log-likelihoods
        (falling back to Layer-1 ``assess_regions().log_likelihoods`` only for
        excluded segments such as ``chrM`` or historical groupings).
        """
        e = self.calls.assess_regions()
        labels = e.state_labels
        keys = [
            state_label(s, dual=(self.kind == "dual")) for s in self.calls.model.states
        ]
        prior = np.array(
            [
                sum(p for key, p in zip(keys, self.calls.model.initial) if key == label)
                for label in labels
            ],
            dtype=float,
        )
        ll = np.array(e.log_likelihoods, dtype=float, copy=True)
        seg_ll = self.segment_log_likelihoods
        if seg_ll is not None and ll.shape[1] == seg_ll.shape[1]:
            meta_labels = self.metadata.get("state_labels")
            if (
                isinstance(meta_labels, (list, tuple))
                and len(meta_labels) == seg_ll.shape[2]
                and set(map(str, meta_labels)) == set(labels)
            ):
                meta_labels_str = [str(x) for x in meta_labels]
                src_idx = [meta_labels_str.index(str(lbl)) for lbl in labels]
                aligned = seg_ll[:, :, src_idx]
                meta_prior = self.metadata.get("state_prior")
                if isinstance(meta_prior, (list, tuple)) and len(meta_prior) == len(
                    meta_labels
                ):
                    p_cand = np.array(
                        [float(meta_prior[i]) for i in src_idx], dtype=float
                    )
                    if np.all(np.isfinite(p_cand)) and np.all(p_cand > 0):
                        prior = p_cand / p_cand.sum()
            elif seg_ll.shape[2] == len(labels):
                aligned = seg_ll
            else:
                aligned = None
            if aligned is not None:
                finite_seg = np.all(np.isfinite(aligned), axis=(0, 2))
                ll[:, finite_seg, :] = aligned[:, finite_seg, :]
        return labels, ll, prior

    def barcode_segment_posteriors(self):
        """Return (state_labels, posteriors) of shape (B, R, S) per barcode (unpooled)."""
        from scipy.special import softmax

        labels, ll, prior = self.effective_segment_log_likelihoods()
        if ll.shape[1] == 0:
            return labels, np.empty_like(ll)
        lp = np.log(np.clip(prior, 1e-300, None))
        return labels, softmax(ll + lp[None, None, :], axis=-1)

    def _effective_region_evidence(self):
        e = self.calls.assess_regions()
        if self.segment_log_likelihoods is None:
            return e
        _, ll, _ = self.effective_segment_log_likelihoods()
        return replace(e, log_likelihoods=ll)

    def _summary_posteriors(self):
        """Map unpooled probabilities to the model catalogue once per segment."""
        if self.segment_log_likelihoods is None or not len(self.calls.segments):
            return None
        from ..calling.model import class_probabilities
        from ..plotting.cn_plotting import SegmentPosteriors

        labels, post = self.barcode_segment_posteriors()
        model = self.calls.model
        keys = np.array(
            [state_label(s, dual=self.kind == "dual") for s in model.states]
        )
        # Column -1 represents unassessed markers, including internal holes.
        p = np.zeros(
            (len(self.calls.barcodes), len(self.calls.segments) + 1, len(keys))
        )
        p[:, -1] = np.nan
        for i, label in enumerate(labels):
            ids = np.flatnonzero(keys == label)
            if len(ids):
                p[:, :-1, ids] = post[:, :, i : i + 1] / len(ids)
        index = np.full(len(self.calls.grid), -1, dtype=np.intp)
        for r, seg in enumerate(self.calls.segments.itertuples()):
            index[np.asarray(seg.marker_indices, dtype=int)] = r
        return SegmentPosteriors(index, p, class_probabilities(p, model))

    def with_prepared(self, prepared):
        """Attach prepared evidence to this grouping's boundary calls and nested states."""
        updated = replace(self, calls=self.calls.with_prepared(prepared))
        if updated.subclonal_states is not None:
            updated.subclonal_states = replace(
                updated.subclonal_states, original=updated
            )
        if (
            updated.composed_clone_states is not None
            and updated.composed_clone_states.clone_states is not None
        ):
            reattached_cs = (
                updated.subclonal_states
                if updated.subclonal_states is not None
                else replace(
                    updated.composed_clone_states.clone_states, original=updated
                )
            )
            updated.composed_clone_states = replace(
                updated.composed_clone_states, clone_states=reattached_cs
            )
        return updated

    def _resolved_baseline_ploidy(self) -> float:
        meta_ploidy = self.metadata.get("baseline_ploidy")
        model_ploidy = getattr(
            getattr(self.calls, "model", None), "baseline_ploidy", None
        )
        return float(
            meta_ploidy
            if meta_ploidy is not None
            else (model_ploidy if model_ploidy is not None else 2.0)
        )

    def _compute_clonal_profile(self, *, reference=None, options=None):
        """Compute genome-wide clonal HMM segments without mutating ``self``."""
        if reference is None and options is None and self.clonal_profile is not None:
            return self.clonal_profile
        from ..calling.clonal_hmm import ClonalHMMOptions, infer_clonal_profile

        ploidy = self._resolved_baseline_ploidy()
        eff_opts = (
            ClonalHMMOptions(baseline_ploidy=ploidy)
            if options is None
            else (
                replace(options, baseline_ploidy=ploidy)
                if options.baseline_ploidy is None
                else options
            )
        )
        return infer_clonal_profile(self, reference=reference, options=eff_opts)

    def call_clonal_profile(self, *, reference=None, options=None):
        """Infer (or reuse cached) genome-wide clonal HMM segments."""
        profile = self._compute_clonal_profile(reference=reference, options=options)
        if reference is None and options is None and self.clonal_profile is None:
            self.clonal_profile = profile
        return profile

    def clonal_segments_table(self):
        """Return genome-wide clonal HMM segments as a DataFrame."""
        return self.call_clonal_profile().table()

    def subclonal_states_table(self, *, only_subclonal: bool = True, **kwargs):
        """Return Stage-2 subclonal clone x segment states as a DataFrame."""
        states = self.call_clone_states(**kwargs)
        df = states.table()
        if only_subclonal and not df.empty:
            keep = set(states.subclonal_region_ids())
            df = df[df["region_id"].isin(keep)].reset_index(drop=True)
        return self._group_report().annotate_states(df)

    def clone_states_table(self, **kwargs):
        """Return composed (clonal + subclonal) clone x segment states."""
        if not kwargs and self.composed_clone_states is not None:
            return self.composed_clone_states.table()
        from .compose import compose_clone_states

        composed = compose_clone_states(
            self, clonal_profile=self.clonal_profile, **kwargs
        )
        if not kwargs:
            self.clonal_profile = composed.clonal_profile
            if self.subclonal_states is None and composed.clone_states is not None:
                self.subclonal_states = composed.clone_states
            self.composed_clone_states = composed
        return composed.table()

    def _resolve_derived_states(
        self, *, genes=None, subclonal_states=None
    ) -> DerivedStates:
        """Compute clonal_profile, subclonal_states, and composed states without mutating ``self``."""
        clonal_skip_reason = None
        clonal_profile = self.clonal_profile
        if clonal_profile is None:
            ploidy = self._resolved_baseline_ploidy()
            supported = (2.0, 3.0)
            if not self.calls.assessed.any():
                clonal_skip_reason = "no_assessed_regions"
            elif not any(np.isclose(ploidy, p) for p in supported):
                clonal_skip_reason = f"unsupported_ploidy_{ploidy:g}N_{self.kind}"
            elif self.calls.prepared is None:
                clonal_skip_reason = "prepared_evidence_not_attached"
            else:
                try:
                    clonal_profile = self._compute_clonal_profile()
                except ValueError as exc:
                    clonal_skip_reason = str(exc)

        if subclonal_states is None:
            subclonal_states = self.subclonal_states
        need_states = subclonal_states is None and np.any(self.groups > 0)
        composed = self.composed_clone_states
        composed_skip_reason = None
        if subclonal_states is None and not need_states:
            composed = None
            composed_skip_reason = "no_assigned_barcodes"
        elif clonal_profile is None:
            composed = None
            composed_skip_reason = (
                f"clonal_segments_unavailable:{clonal_skip_reason or 'unavailable'}"
            )
        elif composed is None:
            if self.calls.prepared is None:
                composed_skip_reason = "prepared_evidence_not_attached"
            else:
                from .compose import compose_clone_states

                try:
                    # Composition can produce both tables from the same fit.
                    composed = compose_clone_states(
                        self if need_states else subclonal_states,
                        clonal_profile=clonal_profile,
                        genes=genes,
                    )
                    subclonal_states = composed.clone_states
                except ValueError as exc:
                    composed_skip_reason = str(exc)
        if need_states and subclonal_states is None:
            subclonal_states = self.call_clone_states(genes=genes)
        return DerivedStates(
            clonal_profile=clonal_profile,
            subclonal_states=subclonal_states,
            composed=composed,
            clonal_skip_reason=clonal_skip_reason,
            composed_skip_reason=composed_skip_reason,
        )

    def _populate_derived_states(self, *, genes=None):
        """Attach successfully resolved states during inference."""
        states = self._resolve_derived_states(genes=genes)
        if states.clonal_profile is not None:
            self.clonal_profile = states.clonal_profile
        if states.subclonal_states is not None:
            self.subclonal_states = states.subclonal_states
        if states.composed is not None:
            self.composed_clone_states = states.composed
        return states.clonal_skip_reason, states.composed_skip_reason

    def _build_region_genes(
        self, genes=None, *, composed=None, allow_resolve: bool = True
    ):
        from ..output import interval_genes

        comp = composed if composed is not None else self.composed_clone_states
        if (
            allow_resolve
            and comp is None
            and np.any(self.groups > 0)
            and self.calls.prepared is not None
            and self.calls.assessed.any()
        ):
            ploidy = self._resolved_baseline_ploidy()
            supported = (2.0, 3.0)
            if any(np.isclose(ploidy, p) for p in supported):
                from .compose import compose_clone_states

                try:
                    cp = self._compute_clonal_profile()
                    sub = (
                        self.subclonal_states
                        if self.subclonal_states is not None
                        else self
                    )
                    comp = compose_clone_states(sub, clonal_profile=cp)
                except ValueError:
                    comp = None
        if comp is not None and not comp.composed.empty:
            regions_df = comp.composed[
                ["region_id", "chromosome", "start", "end"]
            ].drop_duplicates()
        else:
            e = self.calls.assess_regions()
            regions_df = pd.DataFrame(
                {
                    "region_id": [f"R{i + 1:03d}" for i in range(len(e.starts))],
                    "chromosome": list(e.chromosomes),
                    "start": np.asarray(e.starts, dtype=np.int64),
                    "end": np.asarray(e.ends, dtype=np.int64),
                }
            )
        return interval_genes(
            regions_df,
            self.calls.prepared,
            genes=genes,
            genome=self.calls.genome,
            expression_genes=self.calls.gene_ids,
        )

    def clone_gene_states_table(self, genes=None):
        """Final composed state per clone and gene overlap, including unassessed pieces."""
        from ..output import composed_gene_states

        states = self._resolve_derived_states(genes=genes)
        if states.composed is None:
            raise ValueError(
                f"Composed clone states unavailable: {states.composed_skip_reason}"
            )
        mapping, _ = self._build_region_genes(
            genes=genes, composed=states.composed, allow_resolve=False
        )
        return composed_gene_states(states.composed.table(), mapping)

    def region_genes_table(self, genes=None):
        """Return one-row-per-(region_id, gene) annotation table for joining calls."""
        df, _ = self._build_region_genes(genes=genes)
        return df

    def call_clone_states(
        self, *, conflict_bf=10.0, allow_self_ref_clonal=False, genes=None, out=None
    ):
        """Conditional clone states and member conflicts from original likelihoods."""
        if (
            self.subclonal_states is not None
            and self.calls.prepared is None
            and conflict_bf == 10.0
            and not allow_self_ref_clonal
            and genes is None
            and out is None
        ):
            return self.subclonal_states
        from .clone_states import call_clone_states

        return call_clone_states(
            self,
            conflict_bf=conflict_bf,
            allow_self_ref_clonal=allow_self_ref_clonal,
            genes=genes,
            out=out,
        )

    def fit_cell_assigner(self, *, options=None, training_cells=None):
        """Fit empirical cell profiles conditional on these fixed clones/segments."""
        from ..cells.cell_assignment import prepare_cell_assignment

        return prepare_cell_assignment(self, options=options).fit(
            training_cells=training_cells
        )

    def assign_cells(
        self,
        expression,
        *,
        options=None,
        calibration=None,
        calibrate=False,
        cells=None,
        decision="selective",
        out=None,
        max_error=0.05,
        min_cells=20,
        min_barcodes=2,
        ood_mode="auto",
        ood_quantile=0.95,
        n_folds=10,
        seed=0,
    ):
        """Assign additional cells from an ExpressionInput to this grouping.

        Pass ``calibrate=True`` for selective decisions using built-in
        barcode-level cross-validation, or supply a pre-computed ``calibration``
        policy. Use ``decision="maximum_score"`` for full exploratory
        assignments. By default training cells are skipped. Explicitly
        requesting a training cell raises an error.
        """
        from ..cells.cell_assignment import assign_cells

        return assign_cells(
            self,
            expression,
            options=options,
            calibration=calibration,
            calibrate=calibrate,
            cells=cells,
            decision=decision,
            out=out,
            max_error=max_error,
            min_cells=min_cells,
            min_barcodes=min_barcodes,
            ood_mode=ood_mode,
            ood_quantile=ood_quantile,
            n_folds=n_folds,
            seed=seed,
        )

    def _group_report(self):
        return GroupReport.from_fit(self.groups, self.metadata.get("tree_edges") or [])

    def groups_table(self):
        """Return barcode assignments with descriptive group-level evidence."""

        barcodes = self.calls.barcodes
        n = len(barcodes)
        data = {
            "barcode_id": self.calls.barcode_ids,
            "barcode": barcodes,
            "group": self.groups,
            "cells": self.calls.barcode_cell_counts,
        }
        meta = self.metadata
        if (
            "fit_groups" in meta
            and "placement_status" in meta
            and len(meta["fit_groups"]) == n
        ):
            data["fit_group"] = np.asarray(meta["fit_groups"], dtype=int)
            data["status"] = list(meta["placement_status"])
            if "clades" in meta and len(meta["clades"]) == n:
                data["clade"] = [
                    ",".join(str(int(g)) for g in c) for c in meta["clades"]
                ]
            if "log_margins" in meta and len(meta["log_margins"]) == n:
                data["log_margin"] = [
                    np.nan if v is None else float(v) for v in meta["log_margins"]
                ]
            if "clade_log_margins" in meta and len(meta["clade_log_margins"]) == n:
                data["clade_log_margin"] = [
                    np.nan if v is None else float(v) for v in meta["clade_log_margins"]
                ]
        if meta.get("support_kind") != "unavailable":
            data["support"] = self.support
        df = pd.DataFrame(data)
        report = self._group_report()
        df["group_evidence"] = df["group"].map(report.evidence)
        df["primary"] = df["group"].isin(report.primary)
        df["internal_private"] = df["group"].isin(report.internal_private)
        return df

    def phase_states_table(self):
        """Unordered state probabilities conditional on fitted tree membership."""
        phase = self.metadata.get("shared_phase")
        if phase is None:
            raise ValueError("Shared-phase tree scores are unavailable")
        rows = []
        labels = self.metadata["state_labels"]
        for i, idx in enumerate(phase["segment_indices"]):
            segment = self.calls.segments.iloc[idx]
            for k, prob in enumerate(phase["probabilities"][i], 1):
                rows.append(
                    dict(
                        region_id=f"R{idx + 1:03d}",
                        segment_id=segment.segment_id,
                        chromosome=segment.chromosome,
                        start=segment.start,
                        end=segment.end,
                        fit_group=k,
                        state=labels[int(np.argmax(prob))],
                        probability=max(prob),
                        exact=phase["exact"][i],
                        **dict(zip(labels, prob)),
                    )
                )
        return pd.DataFrame(rows)

    def phase_edges_table(self):
        """Per-segment branch evidence against setting the fitted reset rate to zero."""
        phase = self.metadata.get("shared_phase")
        if phase is None:
            raise ValueError("Shared-phase tree scores are unavailable")
        rows = []
        for i, idx in enumerate(phase["segment_indices"]):
            segment = self.calls.segments.iloc[idx]
            for j, edge in enumerate(self.metadata.get("tree_edges", [])):
                rows.append(
                    (
                        f"R{idx + 1:03d}",
                        segment.segment_id,
                        segment.chromosome,
                        segment.start,
                        segment.end,
                        edge["parent"],
                        edge["child"],
                        phase["joint"][i][j],
                        phase["conditional"][i][j],
                        phase["exact"][i],
                    )
                )
        return pd.DataFrame(
            rows,
            columns=[
                "region_id",
                "segment_id",
                "chromosome",
                "start",
                "end",
                "parent",
                "child",
                "joint_log_bf",
                "conditional_allele_log_bf",
                "exact",
            ],
        )

    def tree_edges_table(self):
        """Return the unrooted F81 clone-tree edges as a DataFrame (empty if flat or K <= 1)."""
        df = self._model_edges_table()
        df["connects_primary"] = np.asarray(
            self._group_report().connects_primary, dtype=bool
        )
        return df

    def _model_edges_table(self):
        columns = [
            "parent",
            "child",
            "parent_is_observed",
            "child_is_observed",
            "expected_events",
            "reset_probability",
            "n_diff_segments",
            "n_supported_segments",
            "n_rna_only_segments",
            "n_opposed_segments",
            "allele_log_bf",
            "allele_support",
        ]
        if "shared_phase" in self.metadata:
            columns.extend(["joint_log_bf", "conditional_allele_log_bf"])
        rows = self.metadata.get("tree_edges")
        if not rows:
            return pd.DataFrame(columns=columns)
        df = pd.DataFrame(rows)
        for col in (
            "n_diff_segments",
            "n_supported_segments",
            "n_rna_only_segments",
            "n_opposed_segments",
        ):
            if col not in df.columns:
                df[col] = pd.array([pd.NA] * len(df), dtype="Int64")
            else:
                df[col] = pd.array(
                    [pd.NA if pd.isna(v) else int(v) for v in df[col]],
                    dtype="Int64",
                )
        if "allele_log_bf" not in df.columns:
            df["allele_log_bf"] = np.nan
        else:
            df["allele_log_bf"] = pd.to_numeric(
                df["allele_log_bf"], errors="coerce"
            ).astype("float64")
        if "allele_support" not in df.columns:
            df["allele_support"] = "unavailable"
        return df[columns]

    def informativeness_table(self):
        if self.segment_log_likelihoods is None:
            return self.calls.informativeness_table().merge(
                self.groups_table(), on="barcode", how="left", validate="many_to_one"
            )
        from ..core.haploid import segment_posterior_calls

        evidence = self._effective_region_evidence()
        table = evidence.informativeness_table()
        labels, post = self.barcode_segment_posteriors()
        states_out, support_out = segment_posterior_calls(
            post,
            labels,
            self.calls.segments.itertuples(),
            karyotype=self.calls._resolved_sex_karyotype(),
            baseline_ploidy=int(round(self._resolved_baseline_ploidy())),
            genome=self.calls.genome,
        )
        table["posterior_state"] = states_out.ravel()
        table["posterior_support"] = support_out.ravel()
        return table.merge(
            self.groups_table(), on="barcode", how="left", validate="many_to_one"
        )

    def collapse_unsupported_edges(
        self,
        *,
        min_allele_log_bf: float = 2.0,
        drop_statuses: tuple[str, ...] | None = None,
        genes=None,
        out=None,
    ):
        """Opt-in allele-corroborated tree contraction (dual mode, tree grouping only)."""
        from .tree_contraction import collapse_unsupported_edges

        return collapse_unsupported_edges(
            self,
            min_allele_log_bf=min_allele_log_bf,
            drop_statuses=drop_statuses,
            genes=genes,
            out=out,
        )

    def plot_tree(
        self,
        *,
        clone_states=None,
        show_events=True,
        max_branch_events=2,
        show_clades=True,
        show_edge_labels=True,
        min_branch_length=0.35,
        ax=None,
    ):
        """Plot the inferred unrooted F81 clone tree (requires tree grouping with K >= 2)."""
        from ..plotting.tree_plotting import plot_clone_tree

        return plot_clone_tree(
            self,
            clone_states=clone_states,
            show_events=show_events,
            max_branch_events=max_branch_events,
            show_clades=show_clades,
            show_edge_labels=show_edge_labels,
            min_branch_length=min_branch_length,
            ax=ax,
        )

    def plot_informativeness(self):
        from ..plotting.informativeness_plotting import plot_informativeness

        return plot_informativeness(
            self._effective_region_evidence(),
            calls=self.calls,
            posteriors=self._summary_posteriors() if not np.any(self.groups) else None,
            groups=self.groups,
        )

    def plot_summary(
        self,
        *,
        region_filter=None,
        cn_palette="simple",
        cn_opacity="posterior",
        regions_only=True,
        show_labels=False,
        pooled=False,
    ):
        if pooled:
            from ..plotting.stage_plotting import plot_pooled_barcode_calls

            return plot_pooled_barcode_calls(self)
        from ..plotting.stage_plotting import plot_boundary_summary

        posteriors = self._summary_posteriors()
        calls = self.calls
        if posteriors is not None:
            calls = replace(calls, state_evidence=self._effective_region_evidence())
        return plot_boundary_summary(
            calls,
            self.groups,
            cn_palette=cn_palette,
            cn_opacity=cn_opacity,
            regions_only=regions_only,
            show_labels=show_labels,
            region_filter=(
                self.metadata.get("region_filter", "supported")
                if region_filter is None
                else region_filter
            ),
            posteriors=posteriors,
        )

    def plot_signals(
        self,
        *,
        hf_palette="symmetric",
        hf_fade_depth=15.0,
        region_filter=None,
        regions_only=True,
    ):
        """Compare observed and adjusted signals using attached prepared evidence.

        Show the supplied external reference when available, including after
        fallback, and a barcode-balanced comparison. The detection curve uses
        cell-level expression without segment calls or an external reference.
        RNA adjustment averages over dosages per barcode and is omitted without
        Stage-2 evidence. In dual mode the two HF panels use the same 5 Mb bins.
        The second estimates phase orientation from other barcodes' alleles alone.
        """
        from ..calling.clonal_hmm import detection_dosage
        from ..plotting.stage_plotting import plot_signals
        from .hf_tracks import haplotype_tracks
        from .nuisance import estimate_nuisance, external_fractions

        prepared = self.calls._require_prepared("plot_signals")
        return plot_signals(
            self,
            external=external_fractions(prepared),
            detection=detection_dosage(prepared.bundle),
            gene_log_shift=estimate_nuisance(self),
            hf=haplotype_tracks(self) if self.kind == "dual" else None,
            hf_palette=hf_palette,
            hf_fade_depth=hf_fade_depth,
            region_filter=region_filter,
            regions_only=regions_only,
        )

    def plot_subclonal_region(
        self,
        region_id: str,
        *,
        subclonal_states=None,
        hf_palette="symmetric",
        hf_fade_depth=15.0,
    ):
        """Plot a zoomed view of one subclonal region: states + observed evidence."""
        from ..plotting.region_detail_plotting import plot_subclonal_region

        return plot_subclonal_region(
            self,
            region_id,
            subclonal_states=(
                subclonal_states
                if subclonal_states is not None
                else self.subclonal_states
            ),
            hf_palette=hf_palette,
            hf_fade_depth=hf_fade_depth,
        )

    def save(
        self,
        out,
        *,
        cn_palette="simple",
        cn_opacity="posterior",
        regions_only=True,
        plots=True,
        region_plots=False,
        gene_states=False,
        segmentation=False,
        snapshot=True,
        genes=None,
    ):
        """Export tables, optional plots and a reloadable snapshot without changing the fit."""
        from .export import PlotOptions, save_grouping

        return save_grouping(
            self,
            out,
            genes=genes,
            snapshot=snapshot,
            segmentation=segmentation,
            plots=plots,
            gene_states=gene_states,
            style=PlotOptions(cn_palette, cn_opacity, regions_only, bool(region_plots)),
        )


@dataclass(kw_only=True)
class CountsCloneGroupingResult(CloneGroupingResult):
    kind: ClassVar[str] = "counts"


@dataclass(kw_only=True)
class DualCloneGroupingResult(CloneGroupingResult):
    kind: ClassVar[str] = "dual"
