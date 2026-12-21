"""Typed clone-grouping results built on shared-boundary calls."""

from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd

from ..calling.shared_boundary_result import SharedBoundaryResult
from ..core.cn_states import state_label
from ..io.fs import atomic_json as _json
from ..io.fs import readonly_array as _array
from ..stage_io import LoadableStage, write_snapshot
from .options import SubclonalMixtureOptions
from .reporting import GroupReport


def _directory(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    return out


def _summary_metadata(grouping, out, *, snapshot):
    """Keep one full copy of fitted diagnostics and link to it from the summary."""
    compact = grouping._export_metadata()
    details = {
        key: compact.pop(key)
        for key in ("drift_posterior", "shared_phase")
        if key in compact
    }
    if not details:
        return compact, {"status": "unavailable"}

    path = "snapshot" if snapshot else "diagnostics.json"
    if not snapshot:
        _json(out / path, details, indent=None)
    manifest = {"path": path}
    if "drift_posterior" in details:
        manifest["drift_posterior"] = {"chromosomes": len(details["drift_posterior"])}
    if "shared_phase" in details:
        manifest["shared_phase"] = {
            "segments": len(details["shared_phase"]["segment_indices"])
        }
    return compact, manifest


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

    def _calls_for_summary_plot(self):
        """Return boundary calls with Stage-2 unpooled per-barcode posteriors mapped to markers."""
        if self.segment_log_likelihoods is None or not len(self.calls.segments):
            return self.calls
        labels, post = self.barcode_segment_posteriors()
        dual = self.kind == "dual"
        keys = [state_label(s, dual=dual) for s in self.calls.model.states]
        label_to_model_ids = [np.flatnonzero(np.asarray(keys) == lbl) for lbl in labels]
        marker_probs = np.array(self.calls.probabilities, dtype=float, copy=True)
        for r, seg in enumerate(self.calls.segments.itertuples()):
            ix = np.asarray(seg.marker_indices, dtype=int)
            if not len(ix):
                continue
            row_p = np.zeros((len(self.calls.barcodes), len(self.calls.model.states)))
            for s_i, m_ids in enumerate(label_to_model_ids):
                if len(m_ids):
                    row_p[:, m_ids] = post[:, r, s_i : s_i + 1] / float(len(m_ids))
            marker_probs[:, ix, :] = row_p[:, None, :]
        return replace(
            self.calls,
            probabilities=marker_probs,
            state_evidence=self._effective_region_evidence(),
        )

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

    def _subclonal_region_ids(self, sub_df: pd.DataFrame) -> list[str]:
        """Return ordered region_ids that vary across clones (subclonal)."""
        if sub_df.empty:
            return []
        seg_sub_prob = self.metadata.get("segment_subclonal_probability")
        sub_prob_by_rid: dict[str, float] = {}
        if isinstance(seg_sub_prob, list):
            for i, v in enumerate(seg_sub_prob):
                sub_prob_by_rid[f"R{i + 1:03d}"] = np.nan if v is None else float(v)
        rids: list[str] = []
        for rid, grp in sub_df.groupby("region_id", sort=False):
            rid_s = str(rid)
            non_null = grp["state"].dropna().astype(str)
            if non_null.empty:
                continue
            varies = non_null.nunique() > 1
            sp = sub_prob_by_rid.get(rid_s, float("nan"))
            if varies or (np.isfinite(sp) and sp >= 0.5):
                rids.append(rid_s)
        return rids

    def subclonal_states_table(self, *, only_subclonal: bool = True, **kwargs):
        """Return Stage-2 subclonal clone x segment states as a DataFrame."""
        df = self.call_clone_states(**kwargs).table()
        if only_subclonal and not df.empty:
            keep = set(self._subclonal_region_ids(df))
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

    def _resolve_derived_states(self, *, genes=None, subclonal_states=None):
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
        return (
            clonal_profile,
            subclonal_states,
            composed,
            clonal_skip_reason,
            composed_skip_reason,
        )

    def _populate_derived_states(self, *, genes=None):
        """Ensure clonal_profile, subclonal_states, and composed_clone_states are populated."""
        (
            clonal_profile,
            subclonal_states,
            composed,
            clonal_skip_reason,
            composed_skip_reason,
        ) = self._resolve_derived_states(genes=genes)
        if clonal_profile is not None:
            self.clonal_profile = clonal_profile
        if subclonal_states is not None:
            self.subclonal_states = subclonal_states
        if composed is not None:
            self.composed_clone_states = composed
        return clonal_skip_reason, composed_skip_reason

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
            segment = self.calls.segments.iloc[idx].segment_id
            for k, prob in enumerate(phase["probabilities"][i], 1):
                rows.append(
                    dict(
                        segment_id=segment,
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
            segment = self.calls.segments.iloc[idx].segment_id
            for j, edge in enumerate(self.metadata.get("tree_edges", [])):
                rows.append(
                    (
                        segment,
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
                "segment_id",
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
        from ..core.haploid import (
            aggregate_haploid_posterior,
            is_haploid_sex_region,
        )

        evidence = self._effective_region_evidence()
        table = evidence.informativeness_table()
        labels, post = self.barcode_segment_posteriors()
        n_bc = len(self.calls.barcodes)
        n_seg = len(self.calls.segments)
        ploidy = int(round(self._resolved_baseline_ploidy()))
        karyotype = self.calls._resolved_sex_karyotype()
        states_out = np.empty((n_bc, n_seg), dtype=object)
        support_out = np.empty((n_bc, n_seg), dtype=float)
        labels_arr = np.asarray(labels)
        for r, seg in enumerate(self.calls.segments.itertuples()):
            eff_k = (
                karyotype
                if karyotype is not None
                else ("XY" if str(seg.chromosome) in ("chrY", "Y") else None)
            )
            if is_haploid_sex_region(
                str(seg.chromosome),
                float(seg.start),
                float(seg.end),
                eff_k,
                baseline_ploidy=ploidy,
                genome=self.calls.genome,
            ):
                for b_idx in range(n_bc):
                    lbl, sup, _ = aggregate_haploid_posterior(
                        post[b_idx, r], labels, baseline_ploidy=ploidy
                    )
                    states_out[b_idx, r] = lbl
                    support_out[b_idx, r] = sup
            else:
                states_out[:, r] = labels_arr[post[:, r].argmax(-1)]
                support_out[:, r] = post[:, r].max(-1)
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
            calls=self._calls_for_summary_plot(),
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

        return plot_boundary_summary(
            self._calls_for_summary_plot(),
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
            stage2_evidence=self.segment_log_likelihoods is not None,
        )

    def plot_signals(
        self,
        *,
        hf_palette="symmetric",
        hf_fade_depth=15.0,
        region_filter=None,
        regions_only=True,
        clonal_profile=None,
    ):
        """Plot observed signals; depth-faded symmetric HF palette by default."""
        from ..plotting.stage_plotting import plot_signals

        return plot_signals(
            self,
            hf_palette=hf_palette,
            hf_fade_depth=hf_fade_depth,
            region_filter=region_filter,
            regions_only=regions_only,
            clonal_profile=(
                clonal_profile if clonal_profile is not None else self.clonal_profile
            ),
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
        segmentation=False,
        snapshot=True,
        genes=None,
    ):
        from ..plotting.cn_plotting import validate_cn_opacity, validate_cn_palette

        validate_cn_palette(self.calls, cn_palette)
        validate_cn_opacity(cn_opacity)
        out = _directory(out)

        if segmentation:
            self.calls.save(
                out / "segmentation",
                write_informativeness=False,
                snapshot=False,
            )
            segmentation_status = {"status": "written", "path": "segmentation"}
        else:
            segmentation_status = {"status": "skipped", "reason": "not_requested"}

        self.groups_table().to_csv(out / "groups.tsv", sep="\t", index=False)
        self.informativeness_table().to_csv(
            out / "informativeness.tsv", sep="\t", index=False
        )

        if "shared_phase" in self.metadata:
            self.phase_edges_table().to_csv(
                out / "phase_edges.tsv", sep="\t", index=False
            )
        tree_edges = self.tree_edges_table()
        if not tree_edges.empty:
            tree_edges.to_csv(out / "tree_edges.tsv", sep="\t", index=False)
            tree_edges_status = {"status": "written", "path": "tree_edges.tsv"}
        else:
            tree_edges_status = {"status": "skipped", "reason": "no_tree_edges"}

        (
            clonal_profile,
            subclonal_states,
            composed,
            clonal_skip_reason,
            composed_skip_reason,
        ) = self._resolve_derived_states(genes=genes)

        # Clonal HMM segments (emitted for both self-ref and external-ref whenever supported)
        if clonal_profile is not None:
            clonal_profile.table().to_csv(
                out / "clonal_segments.tsv", sep="\t", index=False
            )
            clonal_segments_status = {
                "status": "written",
                "path": "clonal_segments.tsv",
                "ploidy": float(clonal_profile.ploidy),
                "ploidy_source": clonal_profile.metadata.get(
                    "ploidy_source", "user_specified"
                ),
                "reference_mode": clonal_profile.metadata.get(
                    "reference_mode", "reference_free"
                ),
            }
        else:
            clonal_segments_status = {
                "status": "skipped",
                "reason": clonal_skip_reason or "unavailable",
            }

        # Stage-2 subclonal clone states (filtered to varying/subclonal segments only)
        report = self._group_report()
        sub_only_df = None
        subclonal_region_ids: list[str] = []
        if subclonal_states is not None and np.any(self.groups > 0):
            full_sub_df = subclonal_states.table()
            subclonal_region_ids = self._subclonal_region_ids(full_sub_df)
            if subclonal_region_ids:
                sub_only_df = full_sub_df[
                    full_sub_df["region_id"].isin(set(subclonal_region_ids))
                ].reset_index(drop=True)
                sub_only_df = report.annotate_states(sub_only_df)
                sub_only_df.to_csv(out / "subclonal_states.tsv", sep="\t", index=False)
                subclonal_states_status = {
                    "status": "written",
                    "path": "subclonal_states.tsv",
                    "n_regions": len(subclonal_region_ids),
                }
            else:
                subclonal_states_status = {
                    "status": "skipped",
                    "reason": "no_subclonal_regions",
                }
        else:
            subclonal_states_status = {
                "status": "skipped",
                "reason": "no_assigned_barcodes",
            }

        # Composed (clonal + subclonal) clone states — primary biological output
        if composed is not None:
            composed.table().to_csv(out / "clone_states.tsv", sep="\t", index=False)
            clone_states_status = {
                "status": "written",
                "path": "clone_states.tsv",
            }
        else:
            clone_states_status = {
                "status": "skipped",
                "reason": composed_skip_reason or "unavailable",
            }

        if self.calls.prepared is not None or genes is not None:
            rg_df, rg_source = self._build_region_genes(
                genes=genes, composed=composed, allow_resolve=False
            )
            rg_df.to_csv(out / "region_genes.tsv", sep="\t", index=False)
            region_genes_status = {
                "status": "written",
                "path": "region_genes.tsv",
                "source": rg_source,
                "n_rows": int(len(rg_df)),
                "n_regions": int(rg_df["region_id"].nunique())
                if not rg_df.empty
                else 0,
            }
        else:
            region_genes_status = {
                "status": "skipped",
                "reason": "prepared_evidence_not_attached",
            }

        def _write_summary_and_snapshot():
            if snapshot:
                snapshot_result = (
                    self
                    if (
                        clonal_profile is self.clonal_profile
                        and subclonal_states is self.subclonal_states
                        and composed is self.composed_clone_states
                    )
                    else replace(
                        self,
                        clonal_profile=clonal_profile,
                        subclonal_states=subclonal_states,
                        composed_clone_states=composed,
                    )
                )
                write_snapshot(snapshot_result, out / "snapshot", "grouping")
                snapshot_status = {"status": "written", "path": "snapshot"}
            else:
                snapshot_status = {"status": "skipped", "reason": "not_requested"}
            metadata, diagnostics = _summary_metadata(self, out, snapshot=snapshot)
            _json(
                out / "summary.json",
                {
                    "kind": self.kind,
                    "method": self.method,
                    "metadata": metadata,
                    "diagnostics": diagnostics,
                    "clone_states": clone_states_status,
                    "subclonal_states": subclonal_states_status,
                    "reporting": report.summary(sub_only_df),
                    "clonal_segments": clonal_segments_status,
                    "region_genes": region_genes_status,
                    "tree_edges": tree_edges_status,
                    "segmentation": segmentation_status,
                    "snapshot": snapshot_status,
                    "plotting": {
                        "cn_palette": cn_palette,
                        "cn_opacity": cn_opacity,
                        "regions_only": regions_only,
                        "region_plots": bool(region_plots),
                    },
                },
            )

        if not plots:
            _write_summary_and_snapshot()
            return out
        import matplotlib.pyplot as plt

        plots_dir = out / "plots"
        plots_dir.mkdir(exist_ok=True)
        plot_specs = [("calls_genome_unpooled", self.plot_summary)]
        if self.calls.prepared is not None:
            plot_specs.append(("signals", self.plot_signals))
        for name, plot in plot_specs:
            if name == "signals":
                figure = plot(
                    regions_only=regions_only,
                    clonal_profile=clonal_profile,
                )
            else:
                figure = plot(
                    cn_palette=cn_palette,
                    cn_opacity=cn_opacity,
                    regions_only=regions_only,
                )
            try:
                figure.savefig(plots_dir / f"{name}.png", dpi=170)
                figure.savefig(plots_dir / f"{name}.pdf")
            finally:
                plt.close(figure)
        if np.any(self.groups > 0):
            from ..plotting.stage_plotting import plot_pooled_barcode_calls

            pooled_fig = plot_pooled_barcode_calls(
                self, composed=composed, subclonal_states=subclonal_states
            )
            try:
                pooled_fig.savefig(plots_dir / "calls_genome_pooled.png", dpi=170)
                pooled_fig.savefig(plots_dir / "calls_genome_pooled.pdf")
            finally:
                plt.close(pooled_fig)
        if clonal_profile is not None:
            cp_fig = clonal_profile.plot()
            try:
                cp_fig.savefig(plots_dir / "clonal_segments.png", dpi=170)
                cp_fig.savefig(plots_dir / "clonal_segments.pdf")
            finally:
                plt.close(cp_fig)
        if subclonal_states is not None:
            for cs_name, cs_layout in (
                ("subclonal_states", "genome"),
                ("subclonal_states_regions", "regions"),
            ):
                cs_fig = subclonal_states.plot(layout=cs_layout)
                try:
                    cs_fig.savefig(plots_dir / f"{cs_name}.png", dpi=170)
                    cs_fig.savefig(plots_dir / f"{cs_name}.pdf")
                finally:
                    plt.close(cs_fig)
        if composed is not None:
            comp_fig = composed.plot()
            try:
                comp_fig.savefig(plots_dir / "clone_states.png", dpi=170)
                comp_fig.savefig(plots_dir / "clone_states.pdf")
            finally:
                plt.close(comp_fig)
        if not tree_edges.empty:
            tree_fig = self.plot_tree(clone_states=subclonal_states)
            try:
                tree_fig.savefig(plots_dir / "tree.png", dpi=170)
                tree_fig.savefig(plots_dir / "tree.pdf")
            finally:
                plt.close(tree_fig)
        if region_plots and subclonal_region_ids and self.calls.prepared is not None:
            from ..plotting.region_detail_plotting import save_subclonal_region_plots

            save_subclonal_region_plots(
                self,
                plots_dir / "regions",
                subclonal_region_ids,
                subclonal_states=subclonal_states,
            )
        _write_summary_and_snapshot()
        return out


@dataclass(kw_only=True)
class CountsCloneGroupingResult(CloneGroupingResult):
    kind: ClassVar[str] = "counts"


@dataclass(kw_only=True)
class DualCloneGroupingResult(CloneGroupingResult):
    kind: ClassVar[str] = "dual"
