"""Explicit composition of clonal HMM segments with subclonal clone states.

Owns ``ComposedCloneStatesResult`` and ``compose_clone_states()`` inside
``grouping/`` so ``calling/clonal_hmm.py`` has no upward dependency on clone
grouping or clone-state calling.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax

from ..calling.clonal_hmm import (
    ClonalHMMOptions,
    ClonalProfileResult,
    infer_clonal_profile,
)
from ..genome import normalize_chromosome
from ..io.stage_io import LoadableStage, write_snapshot


@dataclass(frozen=True)
class ComposedCloneStatesResult(LoadableStage):
    """Composed clone × region states combining clonal HMM and subclonal calls."""

    composed: pd.DataFrame
    clonal_profile: ClonalProfileResult
    clone_states: object
    metadata: dict

    @property
    def kind(self) -> str:
        return self.clonal_profile.kind

    @property
    def ploidy(self) -> float:
        return self.clonal_profile.ploidy

    def table(self) -> pd.DataFrame:
        return self.composed.copy(deep=True)

    def events(self, *, include_sex: bool = False) -> pd.DataFrame:
        df = self.composed
        if df.empty:
            return df.copy(deep=True)
        base_ploidy = int(round(self.ploidy))
        base_label = (
            ("1+1" if abs(self.ploidy - 2.0) < 1e-6 else "2+1")
            if self.kind == "dual"
            else str(base_ploidy)
        )
        norm_chroms = df["chromosome"].map(lambda c: normalize_chromosome(str(c)))
        mask = df["state"].notna()
        if not include_sex:
            mask &= ~norm_chroms.isin(["chrX", "chrY"])
            mask &= df["state"] != base_label
        else:
            from ..prep.sex_chromosomes import is_haploid_sex_region

            sex_meta = None
            if self.clone_states is not None:
                orig = getattr(self.clone_states, "original", None)
                calls = getattr(orig, "calls", None)
                if calls is not None:
                    sex_meta = calls.metadata.get("sex_chromosomes")
                    if sex_meta is None and calls.prepared is not None:
                        sex_meta = calls.prepared.provenance.get("sex_chromosomes")
            karyotype = (
                sex_meta.get("karyotype") if isinstance(sex_meta, dict) else None
            )
            if karyotype is None and (norm_chroms == "chrY").any():
                karyotype = "XY"
            row_base = [
                "1"
                if is_haploid_sex_region(
                    ch, float(st), float(en), karyotype, baseline_ploidy=base_ploidy
                )
                else base_label
                for ch, st, en in zip(norm_chroms, df["start"], df["end"])
            ]
            mask &= df["state"].to_numpy() != np.asarray(row_base, dtype=object)
        return df[mask].reset_index(drop=True).copy(deep=True)

    def save(self, out, *, snapshot=True) -> Path:
        """Persist versioned snapshot and TSV reports without refitting on load."""
        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
        self.table().to_csv(out / "clone_states.tsv", sep="\t", index=False)
        self.clonal_profile.table().to_csv(
            out / "clonal_segments.tsv", sep="\t", index=False
        )
        if snapshot:
            write_snapshot(self, out / "snapshot", "composed_clone_states")
        return out

    def plot(self):
        """Plot composed clone × genome state tracks (clonal + subclonal)."""
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch, Rectangle

        from ..plotting.style import plot_style, segment_chromosome_offsets

        with plot_style(grid=False):
            df = self.composed
            if df.empty:
                fig, ax = plt.subplots(figsize=(8, 3))
                ax.text(
                    0.5, 0.5, "No clone state calls to plot", ha="center", va="center"
                )
                ax.axis("off")
                return fig

            # Discrete total-CN palette matching subclonal_states.png
            cn_colors = {
                0: "#252525",
                1: "#5794c6",
                2: "#f0f1f4",
                3: "#f4c68a",
                4: "#e58c58",
                5: "#c84b40",
                6: "#8c243b",
            }
            unassessed_color = "#E2E6EC"

            b0 = int(round(self.ploidy))

            def _parse_state(st):
                if pd.isna(st):
                    return None, False
                s = str(st)
                if "+" in s:
                    parts = s.split("+")
                    try:
                        a, b = int(parts[0]), int(parts[1])
                        return a + b, (b == 0 and a >= 2)
                    except ValueError:
                        return None, False
                try:
                    return int(float(s)), False
                except ValueError:
                    return {"loss": b0 - 1, "neutral": b0, "gain": b0 + 1}.get(s), False

            groups = sorted(df["group"].unique().tolist())
            chroms, offsets, centers = segment_chromosome_offsets(df)
            chrom_spans = {
                ch: (
                    offsets[ch],
                    offsets[ch] + float(df.loc[df["chromosome"] == ch, "end"].max()),
                )
                for ch in chroms
            }
            member_counts = (
                df.groupby("group")["members"].first().to_dict()
                if "members" in df.columns
                else {}
            )

            fig, ax = plt.subplots(
                figsize=(16, max(3.2, 0.62 * len(groups) + 1.8)),
                layout="constrained",
            )
            ax.set_facecolor("#FAFBFC")

            seen_cns: set[int] = set()
            has_loh = False
            has_subclonal = False
            has_unassessed = False

            for y_idx, g in enumerate(groups):
                sub = df[df["group"] == g]
                for row in sub.itertuples():
                    x0 = offsets[row.chromosome] + float(row.start)
                    x1 = offsets[row.chromosome] + float(row.end)
                    width = max(x1 - x0, 1.0)
                    tot_cn, is_loh = _parse_state(row.state)
                    if tot_cn is None:
                        col = unassessed_color
                        has_unassessed = True
                    else:
                        seen_cns.add(min(tot_cn, 6))
                        col = cn_colors.get(min(tot_cn, 6), "#8c243b")
                    diverges = (
                        row.call_source == "subclonal"
                        and pd.notna(row.state)
                        and (
                            pd.isna(row.clonal_background)
                            or str(row.state) != str(row.clonal_background)
                        )
                    )
                    if diverges:
                        has_subclonal = True
                    ax.add_patch(
                        Rectangle(
                            (x0, y_idx - 0.38),
                            width,
                            0.76,
                            facecolor=col,
                            edgecolor="#1C2129" if diverges else "none",
                            linewidth=0.8 if diverges else 0.0,
                            zorder=3 if diverges else 2,
                        )
                    )
                    if is_loh:
                        has_loh = True
                        ax.add_patch(
                            Rectangle(
                                (x0, y_idx - 0.38),
                                width,
                                0.76,
                                facecolor="#ddd0ee" if tot_cn == 2 else "none",
                                edgecolor="#542788",
                                hatch="////",
                                linewidth=0.0,
                                alpha=0.8 if tot_cn == 2 else 0.65,
                                zorder=4,
                            )
                        )

            for ch in chroms[1:]:
                ax.axvline(offsets[ch] - 7.5e6, color="#CBD5E1", lw=0.7, zorder=1)
            for y_sep in range(len(groups) - 1):
                ax.axhline(y_sep + 0.5, color="#FFFFFF", lw=1.2, zorder=5)

            y_labels = []
            for g in groups:
                m = member_counts.get(g)
                if m is not None and pd.notna(m):
                    m_i = int(m)
                    y_labels.append(
                        f"Clone {g} · {m_i} barcode{'s' if m_i != 1 else ''}"
                    )
                else:
                    y_labels.append(f"Clone {g}")
            ax.set_yticks(range(len(groups)), y_labels)
            ax.set_ylim(len(groups) - 0.5, -0.5)
            x_hi = max(hi for _, hi in chrom_spans.values())
            ax.set_xlim(-5e6, x_hi + 5e6)
            ax.set_xticks(
                [c[1] for c in centers],
                [c[0].replace("chr", "") for c in centers],
            )
            ax.set_xlabel("Chromosome")
            ref_mode = self.clonal_profile.metadata.get(
                "reference_mode", "reference_free"
            ).replace("_", " ")
            ploidy_lbl = (
                f"assumed {self.ploidy:.0f}N (counts-only)"
                if (self.kind == "counts" and not np.isclose(self.ploidy, 2.0))
                else f"{self.ploidy:.0f}N"
            )
            ax.set_title(
                f"Clone copy-number states (clonal + subclonal) · {self.kind} · {ref_mode} · {ploidy_lbl}",
                loc="left",
            )

            handles = []
            for cn in sorted(seen_cns):
                lbl = f"CN {cn}+" if cn == 6 else f"CN {cn}"
                handles.append(
                    Patch(
                        facecolor=cn_colors[cn],
                        edgecolor="#94A3B8" if cn == 2 else "none",
                        linewidth=0.5 if cn == 2 else 0.0,
                        label=lbl,
                    )
                )
            if has_loh:
                handles.append(
                    Patch(
                        facecolor="#ddd0ee",
                        edgecolor="#542788",
                        hatch="////",
                        label="LOH (minor = 0, CN ≥ 2)",
                    )
                )
            if has_subclonal:
                handles.append(
                    Patch(
                        facecolor="white",
                        edgecolor="#1C2129",
                        linewidth=0.9,
                        label="Subclonal divergence",
                    )
                )
            if has_unassessed:
                handles.append(
                    Patch(
                        facecolor=unassessed_color,
                        edgecolor="none",
                        label="Unassessed",
                    )
                )
            if handles:
                fig.legend(
                    handles=handles,
                    loc="outside lower center",
                    ncol=min(len(handles), 8),
                    frameon=False,
                )
            return fig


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


_EXPRESSION_BASELINE_CAVEAT_MARKERS = (
    "KRAB-ZNF",
    "gene/housekeeping-rich",
)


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
    from ..io.evidence import PreparedDualEvidence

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
            _, _, ll_g, mu_w, _, labels = grouping._build_evidence_channels(
                updated_calls, inc, genes=genes
            )
            b_count = ll_g.shape[1]
            marg_inc = logsumexp(ll_g + mu_w[:, None, None, None], axis=0)
            marg_inc = marg_inc - np.max(marg_inc, axis=-1, keepdims=True)
            seg_ll_full = np.full(
                (b_count, n_segs, len(labels)), np.nan, dtype=np.float64
            )
            seg_ll_full[:, inc, :] = marg_inc
            off_inc = ll_g - np.max(ll_g, axis=(0, 3), keepdims=True)
            seg_off_full = np.full(
                (ll_g.shape[0], b_count, n_segs, len(labels)),
                np.nan,
                dtype=np.float64,
            )
            seg_off_full[:, :, inc, :] = off_inc
            return replace(
                grouping,
                calls=updated_calls,
                segment_log_likelihoods=seg_ll_full,
                segment_offset_log_likelihoods=seg_off_full,
                segment_offset_log_weights=mu_w,
            )

    return replace(
        grouping,
        calls=updated_calls,
        segment_log_likelihoods=None,
        segment_offset_log_likelihoods=None,
        segment_offset_log_weights=None,
    )


@dataclass(frozen=True)
class _ClonalPiece:
    start: int
    end: int
    state: str | None
    support: float
    caveat: str
    het_fraction: float
    ancestral_supported: bool
    allelic_status: str
    bound_sensitive: bool = False


def _intersect_clonal_segments(
    r_start: int,
    r_end: int,
    sub: pd.DataFrame | None,
    kind: str,
    *,
    ploidy: float = 2.0,
) -> list[_ClonalPiece]:
    """Build an exact half-open partition of ``[r_start, r_end)`` against clonal segments.

    Uncovered leading, internal, and trailing gaps are retained explicitly as
    unassessed pieces (``state=None``). Calls are never extended beyond the
    clonal HMM segment bounds or snapped to a distant interval.
    """
    if r_end <= r_start:
        return []
    if sub is None or sub.empty:
        return [
            _ClonalPiece(
                r_start,
                r_end,
                None,
                float("nan"),
                "",
                float("nan"),
                False,
                "unresolved" if kind == "dual" else "unavailable",
            )
        ]

    sub_sorted = sub.sort_values(["start", "end"], kind="mergesort")
    s0 = sub_sorted["start"].to_numpy(dtype=np.int64)
    s1 = sub_sorted["end"].to_numpy(dtype=np.int64)
    has_anc = "ancestral_supported" in sub_sorted.columns
    has_al = "allelic_status" in sub_sorted.columns
    has_ch = "callable_het_rate" in sub_sorted.columns
    has_bs = "bound_sensitive" in sub_sorted.columns

    pieces: list[_ClonalPiece] = []
    cursor = int(r_start)
    unass_al = "unresolved" if kind == "dual" else "unavailable"

    for j in range(len(sub_sorted)):
        seg_s = int(s0[j])
        seg_e = int(s1[j])
        if seg_e <= cursor:
            continue
        if seg_s >= r_end:
            break
        p0 = max(cursor, seg_s)
        p1 = min(int(r_end), seg_e)
        if p0 > cursor:
            pieces.append(
                _ClonalPiece(
                    cursor, p0, None, float("nan"), "", float("nan"), False, unass_al
                )
            )
        if p1 > p0:
            row_c = sub_sorted.iloc[j]
            st = _map_clonal_state_label(str(row_c["state"]), kind, ploidy=ploidy)
            supp = float(row_c["posterior_support"])
            cav = str(row_c["caveat"]) if pd.notna(row_c.get("caveat", "")) else ""
            if has_ch and pd.notna(row_c["callable_het_rate"]):
                hf = float(row_c["callable_het_rate"])
            else:
                hf = float(row_c.get("het_gene_fraction", float("nan")))
            anc = bool(row_c["ancestral_supported"]) if has_anc else True
            al_st = (
                str(row_c["allelic_status"])
                if has_al
                else ("resolved" if kind == "dual" else "unavailable")
            )
            bs = bool(row_c["bound_sensitive"]) if has_bs else False
            pieces.append(_ClonalPiece(p0, p1, st, supp, cav, hf, anc, al_st, bs))
            cursor = p1

    if cursor < r_end:
        pieces.append(
            _ClonalPiece(
                cursor,
                int(r_end),
                None,
                float("nan"),
                "",
                float("nan"),
                False,
                unass_al,
            )
        )
    return pieces


_MAX_SHORT_OVERHANG_BP = 500_000
_MAX_SHORT_OVERHANG_FRAC = 0.05


def _coalesce_assessed_pieces(
    pieces: list[_ClonalPiece],
    *,
    chrom_hmm_min: int | None = None,
    chrom_hmm_max: int | None = None,
) -> list[_ClonalPiece]:
    """Absorb only genuinely terminal outer telomeric overhangs on assessed regions.

    Clonal HMM segments stop at the first/last active gene (``frac >= 0.10``),
    whereas Stage-2 segments extend to the first/last marker on the chromosome.
    When ``chrom_hmm_min`` / ``chrom_hmm_max`` (the chromosome-wide HMM coverage
    bounds) are supplied, only gaps lying strictly outside the chromosome-wide
    HMM span (``end <= chrom_hmm_min`` or ``start >= chrom_hmm_max``) qualify as
    terminal overhangs. Internal uncovered gaps — even if split by a Stage-2
    breakpoint — and long uncovered tails remain explicit ``state=None`` pieces.
    """
    if len(pieces) <= 1:
        return pieces
    out = list(pieces)

    # Leading genuinely terminal outer uncovered overhang only
    if len(out) >= 2 and out[0].state is None and out[1].state is not None:
        is_terminal = chrom_hmm_min is None or out[0].end <= chrom_hmm_min
        gap_bp = out[0].end - out[0].start
        cov_bp = out[1].end - out[1].start
        if (
            is_terminal
            and gap_bp <= _MAX_SHORT_OVERHANG_BP
            and cov_bp > 0
            and gap_bp <= _MAX_SHORT_OVERHANG_FRAC * cov_bp
        ):
            out[1] = replace(out[1], start=out[0].start)
            out.pop(0)

    # Trailing genuinely terminal outer uncovered overhang only
    if len(out) >= 2 and out[-1].state is None and out[-2].state is not None:
        is_terminal = chrom_hmm_max is None or out[-1].start >= chrom_hmm_max
        gap_bp = out[-1].end - out[-1].start
        cov_bp = out[-2].end - out[-2].start
        if (
            is_terminal
            and gap_bp <= _MAX_SHORT_OVERHANG_BP
            and cov_bp > 0
            and gap_bp <= _MAX_SHORT_OVERHANG_FRAC * cov_bp
        ):
            out[-2] = replace(out[-2], end=out[-1].end)
            out.pop()

    return out


def _is_loh_label(label) -> bool:
    """Return True for LOH allele-specific states (a+0 with a > 0; excludes 0+0)."""
    if label is None:
        return False
    s = str(label)
    if "+" not in s:
        return False
    parts = s.split("+")
    if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        return False
    return int(parts[0]) > 0 and int(parts[1]) == 0


def _minor_allele_fraction(label: str) -> float | None:
    if "+" not in label:
        return None
    parts = label.split("+")
    if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        return None
    a, b = int(parts[0]), int(parts[1])
    return 0.5 if (a + b) == 0 else min(a, b) / (a + b)


def _compute_allele_support_metrics(
    *,
    kind: str,
    region_assessed: bool,
    region_haploid: bool,
    state_label: str | None,
    baseline_label: str,
    af_ll,
    af_loio_min,
    af_idx: dict[str, int],
    ix: np.ndarray,
    group_loio_idx: int | None,
    r_idx: int,
) -> tuple[float, str]:
    """Compute exact (allele_log_bf, allele_support) matching clone_states.py."""
    from .clone_states import ALLELE_SUPPORT_LOG_BF_THRESHOLD

    if kind != "dual":
        return float("nan"), "counts_only"
    if not region_assessed or state_label is None:
        return float("nan"), "unassessed"
    if region_haploid:
        return float("nan"), "haploid_region"
    if state_label == baseline_label:
        return 0.0, "baseline"
    if af_ll is None or state_label not in af_idx or baseline_label not in af_idx:
        return float("nan"), "unavailable"
    st_af = _minor_allele_fraction(state_label)
    base_af = _minor_allele_fraction(baseline_label)
    if st_af is not None and base_af is not None and abs(st_af - base_af) < 1e-6:
        return 0.0, "balanced_state"
    s_u = af_idx[state_label]
    allele_lbf = float(
        af_ll[ix, r_idx, s_u].sum() - af_ll[ix, r_idx, af_idx[baseline_label]].sum()
    )
    loio_ok = True
    if af_loio_min is not None and group_loio_idx is not None:
        loio_ok = float(af_loio_min[group_loio_idx, r_idx, s_u]) > 1e-6
    if allele_lbf >= ALLELE_SUPPORT_LOG_BF_THRESHOLD and loio_ok:
        return allele_lbf, "allele_supported"
    if allele_lbf <= -ALLELE_SUPPORT_LOG_BF_THRESHOLD:
        return allele_lbf, "allele_opposed"
    return allele_lbf, "rna_only"


def _score_clone_subintervals(
    active_sub_res,
    subinterval_requests: list[tuple[str, int, int]],
    *,
    genes=None,
    conflict_bf: float = 10.0,
    baseline_label: str | None = None,
) -> dict[tuple[str, int, int], dict | None]:
    """Re-score clone-state posteriors and diagnostics on split subintervals.

    Returns a mapping from ``(chromosome, start, end)`` to a dict containing
    ``posts``, ``informative``, ``indep_lbf``, ``conflict_counts``,
    ``conflict_barcodes``, and dual allele-channel data, or ``None`` if the
    interval contains no markers.
    """
    from ..calling.region_states import score_marker_intervals

    if not subinterval_requests:
        return {}

    grouping = active_sub_res.original
    calls = grouping.calls
    b = calls.prepared.bundle
    groups = active_sub_res.groups
    lp = np.log(active_sub_res.state_prior)

    m_chrom = np.array([normalize_chromosome(str(c)) for c in b.grid.chrom])
    m_start = np.asarray(b.grid.start, dtype=np.int64) - 1
    m_end = np.asarray(b.grid.end, dtype=np.int64)

    req_markers: dict[tuple[str, int, int], np.ndarray] = {}
    for key in subinterval_requests:
        ch, p0, p1 = key
        req_markers[key] = np.flatnonzero(
            (m_chrom == ch) & (m_end > p0) & (m_start < p1)
        )

    active_keys = [k for k in subinterval_requests if len(req_markers[k])]
    if not active_keys or calls.parameters is None:
        return {k: None for k in subinterval_requests}

    from types import SimpleNamespace

    proxy_segs = pd.DataFrame(
        [
            dict(
                segment_id=f"SUB{i + 1:03d}",
                chromosome=ch,
                start=int(p0),
                end=int(p1),
                marker_indices=tuple(int(m) for m in req_markers[(ch, p0, p1)]),
            )
            for i, (ch, p0, p1) in enumerate(active_keys)
        ]
    )
    proxy_calls = SimpleNamespace(
        prepared=calls.prepared,
        metadata=calls.metadata,
        model=calls.model,
        parameters=calls.parameters,
        kind=calls.kind,
        segments=proxy_segs,
        shared_phase=calls.shared_phase,
        phase_paths=calls.phase_paths,
    )

    if getattr(grouping, "segment_log_likelihoods", None) is not None:
        _, _, ll_g, mu_w, _, labels = grouping._build_evidence_channels(
            proxy_calls,
            np.arange(len(active_keys), dtype=int),
            genes=genes,
            target_labels=tuple(active_sub_res.state_labels),
        )
    else:
        labels, ll_all = score_marker_intervals(
            calls, [req_markers[k] for k in active_keys]
        )
        ll_g = ll_all[None, :, :, :]
        mu_w = np.zeros(1, dtype=float)

    n_st = len(labels)
    group_indices = [np.flatnonzero(grouping.groups == g) for g in groups]
    barcodes = tuple(calls.barcodes)

    af_ll = None
    af_loio_min = None
    af_idx: dict[str, int] = {}
    if calls.kind == "dual" and calls.prepared is not None:
        from .segment_evidence import compute_allele_channel

        spec = grouping.model_spec(genes=genes)
        base_lbl = baseline_label
        if base_lbl is None:
            bp = int(round(spec.baseline_ploidy))
            base_lbl = f"{(bp + 1) // 2}+{bp // 2}"
        af_labels, af_ll, af_loio_min = compute_allele_channel(
            proxy_calls,
            list(range(len(active_keys))),
            islands=spec.gene_islands,
            ase_nodes=int(spec.options.ase_nodes),
            ase_outlier_probability=float(spec.options.ase_outlier_probability),
            gene_island_pad_bp=int(spec.options.gene_island_pad_bp),
            threads=int(spec.options.threads),
            loio_groups=group_indices,
            loio_baseline=base_lbl,
        )
        af_idx = {str(lbl): i for i, lbl in enumerate(af_labels)}

    log_conflict_bf = float(np.log(conflict_bf))
    x_marg = logsumexp(ll_g + mu_w[:, None, None, None], axis=0)  # (B, R_sub, S)
    bc_info = np.ptp(x_marg, axis=-1)  # (B, R_sub)

    out: dict[tuple[str, int, int], dict | None] = {
        k: None for k in subinterval_requests
    }
    for r, k in enumerate(active_keys):
        posts = np.empty((len(groups), n_st), dtype=np.float64)
        informative = np.zeros(len(groups), dtype=int)
        indep_lbf = np.full(len(groups), np.nan, dtype=float)
        conflict_counts = np.zeros(len(groups), dtype=int)
        conflict_barcodes: list[str] = [""] * len(groups)

        pooled_all = np.stack(
            [ll_g[:, ix_g, r, :].sum(axis=1) for ix_g in group_indices], axis=0
        )  # (K, Q, S)
        marg_q = logsumexp(pooled_all + lp[None, None, :], axis=-1)  # (K, Q)
        for gi, ix_g in enumerate(group_indices):
            if len(mu_w) > 1:
                if len(groups) > 1:
                    other_idx = [j for j in range(len(groups)) if j != gi]
                    w_other = mu_w + marg_q[other_idx].sum(axis=0)
                else:
                    w_other = mu_w.copy()
                lse_w = float(logsumexp(w_other))
                w_other = w_other - lse_w if np.isfinite(lse_w) else mu_w.copy()
            else:
                w_other = mu_w
            pooled_ll = logsumexp(pooled_all[gi] + w_other[:, None], axis=0)
            weights = pooled_ll + lp
            lse_weights = float(logsumexp(weights))
            posts[gi] = softmax(weights)
            informative[gi] = int(np.sum(bc_info[ix_g, r] > 1e-12))

            l_all_indep = float(
                logsumexp(
                    w_other
                    + np.sum(
                        logsumexp(ll_g[:, ix_g, r, :] + lp[None, None, :], axis=-1),
                        axis=1,
                    )
                )
            )
            indep_lbf[gi] = l_all_indep - lse_weights

            conflicts = []
            if len(ix_g) > 1:
                for i in ix_g:
                    peers = ix_g[ix_g != i]
                    peers_q = ll_g[:, peers, r, :].sum(axis=1)
                    l_indep_pair = float(
                        logsumexp(
                            w_other
                            + logsumexp(peers_q + lp[None, :], axis=-1)
                            + logsumexp(ll_g[:, i, r, :] + lp[None, :], axis=-1)
                        )
                    )
                    if l_indep_pair - lse_weights >= log_conflict_bf:
                        conflicts.append(barcodes[i])
            conflict_counts[gi] = len(conflicts)
            conflict_barcodes[gi] = ";".join(conflicts)

        out[k] = {
            "posts": posts,
            "informative": informative,
            "indep_lbf": indep_lbf,
            "conflict_counts": conflict_counts,
            "conflict_barcodes": conflict_barcodes,
            "r_idx": r,
            "af_ll": af_ll,
            "af_loio_min": af_loio_min,
            "af_idx": af_idx,
            "group_indices": group_indices,
        }
    return out


def compose_clone_states(
    source,
    *,
    clonal_profile: ClonalProfileResult | None = None,
    reference=None,
    clonal_options: ClonalHMMOptions | None = None,
    anchor_subclonal_to_clonal: bool = True,
    enforce_clonal_loh: bool = False,
    min_loh_mass: float = 1e-3,
    **state_kwargs,
) -> ComposedCloneStatesResult:
    """Compose clonal HMM calls onto an exact partition of clone-state intervals.

    Accepts either a ``CloneGroupingResult`` or a ``CloneStateCallResult``.
    - **Clonal (non-varying) regions** suppressed under cohort self-reference
      (``state is None``) are partitioned exactly against
      ``clonal_profile.segments`` using half-open intervals, tagging covered
      pieces ``call_source = "clonal_hmm"`` and preserving uncovered gaps as
      ``call_source = "unassessed"`` (``state = None``).
    - **Assessed regions** derive ``call_source`` from evidence of variation
      across clones: ``"subclonal"`` when Layer-2
      ``segment_subclonal_probability >= 0.5`` or clones carry distinct states,
      and ``"clonal_external"`` / ``"clonal_cohort"`` otherwise.
    - When a varying region straddles a clonal HMM breakpoint, clone state
      posteriors are re-scored independently on each intersection piece before
      any optional conditioning.
    - **Clonal LOH conditioning is opt-in** (``enforce_clonal_loh=False``).
      Every dual-mode assessed row preserves ``raw_loh_mass``, ``loh_conflict``,
      and ``loh_conditioned``. Even when ``enforce_clonal_loh=True``, LOH
      conditioning is refused whenever ``raw_loh_mass < min_loh_mass``
      (heterozygous counterevidence), whenever ``ancestral_supported`` is
      ``False``, or whenever allelic status is ``"unresolved"``; when applied,
      uncertainty in the clonal LOH premise is propagated smoothly via
      ``p_final = p_clonal_loh * p_cond_loh + (1 - p_clonal_loh) * p_uncond``.
    """
    from ..grouping.clone_states import (
        CloneStateCallResult,
        _is_self_referenced_grouping,
        call_clone_states,
    )
    from ..io.stages import CloneGroupingResult

    if not 0.0 < min_loh_mass < 1.0:
        raise ValueError("min_loh_mass must lie in (0, 1)")

    if isinstance(source, CloneStateCallResult):
        cs_res = source
        grouping = source.original
    elif isinstance(source, CloneGroupingResult):
        grouping = source
        cs_res = call_clone_states(grouping, **state_kwargs)
    else:
        raise TypeError(
            "compose_clone_states requires CloneGroupingResult or CloneStateCallResult"
        )

    meta_ploidy = grouping.metadata.get("baseline_ploidy")
    model_ploidy = getattr(
        getattr(grouping.calls, "model", None), "baseline_ploidy", None
    )
    grouping_ploidy = float(
        meta_ploidy
        if meta_ploidy is not None
        else (model_ploidy if model_ploidy is not None else 2.0)
    )
    supported_ploidies = (2.0, 3.0)
    if not any(np.isclose(grouping_ploidy, p) for p in supported_ploidies):
        sup_str = ", ".join(f"{p:g}N" for p in supported_ploidies)
        raise ValueError(
            f"compose_clone_states does not support grouping baseline ploidy "
            f"{grouping_ploidy:g}N for {grouping.calls.kind} evidence "
            f"(supported clonal HMM ploidies: {sup_str})"
        )

    if clonal_profile is None:
        base_opts = ClonalHMMOptions() if clonal_options is None else clonal_options
        if not isinstance(base_opts, ClonalHMMOptions):
            raise TypeError(
                "clonal_options must be a ClonalHMMOptions instance or None"
            )
        if base_opts.baseline_ploidy is not None and not np.isclose(
            float(base_opts.baseline_ploidy), grouping_ploidy
        ):
            raise ValueError(
                f"clonal_options.baseline_ploidy ({base_opts.baseline_ploidy:g}N) "
                f"is incompatible with grouping baseline ploidy ({grouping_ploidy:g}N)"
            )
        eff_opts = replace(base_opts, baseline_ploidy=grouping_ploidy)
        clonal_profile = infer_clonal_profile(
            grouping, reference=reference, options=eff_opts
        )
    elif not isinstance(clonal_profile, ClonalProfileResult):
        raise TypeError("clonal_profile must be a ClonalProfileResult or None")
    elif clonal_profile.kind != grouping.calls.kind:
        raise ValueError(
            f"clonal_profile kind ({clonal_profile.kind!r}) is incompatible "
            f"with grouping evidence kind ({grouping.calls.kind!r})"
        )
    elif not np.isclose(float(clonal_profile.ploidy), grouping_ploidy):
        raise ValueError(
            f"clonal_profile ploidy ({clonal_profile.ploidy:g}N) is incompatible "
            f"with grouping baseline ploidy ({grouping_ploidy:g}N)"
        )

    raw_df = cs_res.table()
    is_self_ref = _is_self_referenced_grouping(grouping)
    eff_conflict_bf = float(
        state_kwargs.get(
            "conflict_bf",
            cs_res.metadata.get("conflict_bf", 10.0)
            if isinstance(getattr(cs_res, "metadata", None), dict)
            else 10.0,
        )
    )
    eff_genes = state_kwargs.get("genes")

    # Optionally re-score subclonal rows using clonal-fold-anchored self-reference
    active_sub_res = cs_res
    sub_df = raw_df
    anchored_used = False
    if anchor_subclonal_to_clonal:
        debiased = _debiased_self_ref_calls(grouping, clonal_profile, genes=eff_genes)
        if debiased is not None:
            recall_kwargs = {
                k: v
                for k, v in state_kwargs.items()
                if k not in ("allow_self_ref_clonal", "out")
            }
            recall_kwargs.setdefault("conflict_bf", eff_conflict_bf)
            active_sub_res = call_clone_states(
                debiased, allow_self_ref_clonal=True, **recall_kwargs
            )
            sub_df = active_sub_res.table()
            anchored_used = True

    segs = clonal_profile.segments
    kind = clonal_profile.kind

    segs_by_chrom: dict[str, pd.DataFrame] = {}
    if not segs.empty:
        for ch, grp in segs.groupby("chromosome", sort=False):
            segs_by_chrom[normalize_chromosome(str(ch))] = grp

    # Determine per-region variation provenance from Layer-2 probability & clone calls
    n_regions = active_sub_res.probabilities.shape[1]
    seg_sub_prob = grouping.metadata.get("segment_subclonal_probability")
    sub_prob_by_rid: dict[str, float] = {}
    if isinstance(seg_sub_prob, list) and len(seg_sub_prob) == n_regions:
        for i, v in enumerate(seg_sub_prob):
            sub_prob_by_rid[f"R{i + 1:03d}"] = np.nan if v is None else float(v)

    region_is_subclonal: dict[str, bool] = {}
    for rid, grp_df in raw_df.groupby("region_id", sort=False):
        rid_s = str(rid)
        states_non_null = grp_df["state"].dropna().astype(str).unique()
        varies_states = len(states_non_null) > 1
        sp = sub_prob_by_rid.get(rid_s, float("nan"))
        if np.isfinite(sp):
            region_is_subclonal[rid_s] = bool(sp >= 0.5 or varies_states)
        else:
            region_is_subclonal[rid_s] = bool(varies_states)

    # Precompute exact half-open intersection partition per unique region_id
    uniq_regions = raw_df[["region_id", "chromosome", "start", "end"]].drop_duplicates()
    region_pieces: dict[str, list[_ClonalPiece]] = {}
    split_subintervals: list[tuple[str, int, int]] = []
    seen_split_keys: set[tuple[str, int, int]] = set()
    assessed_rids = set(raw_df.loc[raw_df["state"].notna(), "region_id"].astype(str))

    chrom_hmm_bounds: dict[str, tuple[int, int]] = {}
    for ch_key, grp_sub in segs_by_chrom.items():
        if not grp_sub.empty:
            chrom_hmm_bounds[ch_key] = (
                int(grp_sub["start"].min()),
                int(grp_sub["end"].max()),
            )

    for r in uniq_regions.itertuples(index=False):
        rid_s = str(r.region_id)
        ch = normalize_chromosome(str(r.chromosome))
        sub = segs_by_chrom.get(ch)
        pieces = _intersect_clonal_segments(
            int(r.start), int(r.end), sub, kind, ploidy=clonal_profile.ploidy
        )
        if rid_s in assessed_rids:
            ch_bounds = chrom_hmm_bounds.get(ch)
            pieces = _coalesce_assessed_pieces(
                pieces,
                chrom_hmm_min=ch_bounds[0] if ch_bounds is not None else None,
                chrom_hmm_max=ch_bounds[1] if ch_bounds is not None else None,
            )
        region_pieces[rid_s] = pieces
        if rid_s in assessed_rids and len(pieces) > 1:
            for p in pieces:
                key = (ch, p.start, p.end)
                if key not in seen_split_keys:
                    seen_split_keys.add(key)
                    split_subintervals.append(key)

    ploidy_int = int(round(grouping_ploidy))
    baseline_label = (
        str(ploidy_int)
        if kind == "counts"
        else f"{(ploidy_int + 1) // 2}+{ploidy_int // 2}"
    )

    subinterval_scores = _score_clone_subintervals(
        active_sub_res,
        split_subintervals,
        genes=eff_genes,
        conflict_bf=eff_conflict_bf,
        baseline_label=baseline_label,
    )

    from ..prep.sex_chromosomes import (
        aggregate_haploid_posterior,
        is_haploid_sex_region,
    )

    sex_meta = (
        grouping.calls.metadata.get("sex")
        or getattr(grouping.calls.prepared, "provenance", {}).get("sex")
        or clonal_profile.metadata.get("sex")
        or {}
    )
    sex_karyotype = sex_meta.get("karyotype") if isinstance(sex_meta, dict) else None

    # Precompute LOH state indices for exact Bayesian conditioning (excludes 0+0).
    sub_labels = active_sub_res.state_labels
    loh_idx = np.array(
        [i for i, lbl in enumerate(sub_labels) if _is_loh_label(lbl)],
        dtype=np.int64,
    )
    group_to_idx = {int(g): i for i, g in enumerate(active_sub_res.groups)}
    rid_to_idx = {f"R{i + 1:03d}": i for i in range(n_regions)}
    unsplit_af_cache: dict[int, tuple] = {}
    group_indices_all = [
        np.flatnonzero(grouping.groups == g) for g in active_sub_res.groups
    ]

    def _get_unsplit_allele_channel(r_idx: int):
        if r_idx not in unsplit_af_cache:
            calls_obj = active_sub_res.original.calls
            if (
                kind == "dual"
                and calls_obj.prepared is not None
                and len(calls_obj.segments) > r_idx
            ):
                from .segment_evidence import compute_allele_channel

                spec = active_sub_res.original.model_spec(genes=eff_genes)
                af_labels, af_ll, af_loio_min = compute_allele_channel(
                    calls_obj,
                    [r_idx],
                    islands=spec.gene_islands,
                    ase_nodes=int(spec.options.ase_nodes),
                    ase_outlier_probability=float(spec.options.ase_outlier_probability),
                    gene_island_pad_bp=int(spec.options.gene_island_pad_bp),
                    threads=int(spec.options.threads),
                    loio_groups=group_indices_all,
                    loio_baseline=baseline_label,
                )
                unsplit_af_cache[r_idx] = (
                    af_ll,
                    af_loio_min,
                    {str(lbl): i for i, lbl in enumerate(af_labels)},
                )
            else:
                unsplit_af_cache[r_idx] = (None, None, {})
        return unsplit_af_cache[r_idx]

    out_rows = []
    n_filled = 0
    n_subclonal = 0
    n_clonal_existing = 0
    n_unassessed = 0
    n_loh_conditioned = 0
    n_loh_conflicts = 0

    for idx_row, raw_row in raw_df.iterrows():
        rid = str(raw_row["region_id"])
        pieces = region_pieces[rid]
        multi = len(pieces) > 1
        ch = normalize_chromosome(str(raw_row["chromosome"]))

        if pd.notna(raw_row["state"]):
            src_row = sub_df.loc[idx_row] if anchored_used else raw_row
            is_sub = region_is_subclonal.get(rid, False)
            row_source = (
                "subclonal"
                if is_sub
                else ("clonal_cohort" if is_self_ref else "clonal_external")
            )
            g_i = group_to_idx.get(int(src_row["group"]))
            r_i = rid_to_idx.get(rid)

            for p_idx, piece in enumerate(pieces, start=1):
                rec = src_row.to_dict()
                rec["region_id"] = f"{rid}.{p_idx}" if multi else rid
                rec["start"] = int(piece.start)
                rec["end"] = int(piece.end)
                eff_k = (
                    sex_karyotype
                    if sex_karyotype is not None
                    else ("XY" if ch in ("chrY", "Y") else None)
                )
                piece_is_hap = is_haploid_sex_region(
                    ch,
                    float(piece.start),
                    float(piece.end),
                    eff_k,
                    baseline_ploidy=ploidy_int,
                )

                sub_info = None
                if multi:
                    sub_info = subinterval_scores.get((ch, piece.start, piece.end))
                    if sub_info is None or g_i is None:
                        rec["state"] = None
                        rec["conditional_support"] = float("nan")
                        rec["informative_barcodes"] = 0
                        rec["log_bf_independent_vs_shared"] = float("nan")
                        rec["conflict_count"] = 0
                        rec["conflicting_barcodes"] = ""
                        rec["allele_log_bf"] = float("nan")
                        rec["allele_support"] = (
                            "counts_only" if kind != "dual" else "unassessed"
                        )
                        rec["call_source"] = "unassessed"
                        rec["clonal_background"] = piece.state
                        rec["clonal_support"] = piece.support
                        rec["clonal_caveat"] = piece.caveat
                        rec["clonal_ancestral_supported"] = piece.ancestral_supported
                        rec["clonal_bound_sensitive"] = bool(piece.bound_sensitive)
                        rec["raw_loh_mass"] = float("nan")
                        rec["loh_conflict"] = False
                        rec["loh_conditioned"] = False
                        out_rows.append(rec)
                        n_unassessed += 1
                        continue
                    p_uncond = sub_info["posts"][g_i]
                    rec["informative_barcodes"] = int(sub_info["informative"][g_i])
                    rec["log_bf_independent_vs_shared"] = float(
                        sub_info["indep_lbf"][g_i]
                    )
                    rec["conflict_count"] = int(sub_info["conflict_counts"][g_i])
                    rec["conflicting_barcodes"] = str(
                        sub_info["conflict_barcodes"][g_i]
                    )
                    if piece_is_hap:
                        h_lbl, h_sup, _ = aggregate_haploid_posterior(
                            p_uncond, sub_labels, baseline_ploidy=ploidy_int
                        )
                        rec["state"] = h_lbl
                        rec["conditional_support"] = float(h_sup)
                    else:
                        best_u = int(np.argmax(p_uncond))
                        rec["state"] = str(sub_labels[best_u])
                        rec["conditional_support"] = float(p_uncond[best_u])
                else:
                    p_uncond = (
                        active_sub_res.probabilities[g_i, r_i]
                        if (g_i is not None and r_i is not None)
                        else None
                    )
                    if piece_is_hap and p_uncond is not None:
                        h_lbl, h_sup, _ = aggregate_haploid_posterior(
                            p_uncond, sub_labels, baseline_ploidy=ploidy_int
                        )
                        rec["state"] = h_lbl
                        rec["conditional_support"] = float(h_sup)

                raw_loh = float("nan")
                loh_conf = False
                loh_cond = False
                prev_state_before_loh = rec["state"]
                bg_is_loh = _is_loh_label(piece.state)

                if (
                    kind == "dual"
                    and not piece_is_hap
                    and len(loh_idx) > 0
                    and p_uncond is not None
                ):
                    raw_loh = float(np.sum(p_uncond[loh_idx]))
                    if bg_is_loh and raw_loh < float(min_loh_mass):
                        loh_conf = True
                        n_loh_conflicts += 1

                    if (
                        enforce_clonal_loh
                        and bg_is_loh
                        and not loh_conf
                        and piece.ancestral_supported
                        and piece.allelic_status != "unresolved"
                        and np.isfinite(piece.support)
                        and piece.support >= 0.80
                        and np.isfinite(piece.het_fraction)
                        and piece.het_fraction <= 0.25
                        and raw_loh > 0.0
                    ):
                        pi_loh = float(np.clip(piece.support, 0.0, 1.0))
                        p_cond = np.zeros_like(p_uncond)
                        p_cond[loh_idx] = p_uncond[loh_idx] / raw_loh
                        p_final = pi_loh * p_cond + (1.0 - pi_loh) * p_uncond
                        best_f = int(np.argmax(p_final))
                        rec["state"] = str(sub_labels[best_f])
                        rec["conditional_support"] = float(p_final[best_f])
                        loh_cond = True
                        n_loh_conditioned += 1

                if multi and sub_info is not None and g_i is not None:
                    a_lbf, a_sup = _compute_allele_support_metrics(
                        kind=kind,
                        region_assessed=True,
                        region_haploid=piece_is_hap,
                        state_label=rec["state"],
                        baseline_label=baseline_label,
                        af_ll=sub_info["af_ll"],
                        af_loio_min=sub_info["af_loio_min"],
                        af_idx=sub_info["af_idx"],
                        ix=sub_info["group_indices"][g_i],
                        group_loio_idx=g_i,
                        r_idx=sub_info["r_idx"],
                    )
                    rec["allele_log_bf"] = a_lbf
                    rec["allele_support"] = a_sup
                elif (
                    not multi
                    and loh_cond
                    and rec["state"] != prev_state_before_loh
                    and g_i is not None
                    and r_i is not None
                ):
                    u_af_ll, u_af_loio, u_af_idx = _get_unsplit_allele_channel(r_i)
                    a_lbf, a_sup = _compute_allele_support_metrics(
                        kind=kind,
                        region_assessed=True,
                        region_haploid=piece_is_hap,
                        state_label=rec["state"],
                        baseline_label=baseline_label,
                        af_ll=u_af_ll,
                        af_loio_min=u_af_loio,
                        af_idx=u_af_idx,
                        ix=group_indices_all[g_i],
                        group_loio_idx=g_i,
                        r_idx=0,
                    )
                    rec["allele_log_bf"] = a_lbf
                    rec["allele_support"] = a_sup

                rec["call_source"] = row_source
                rec["clonal_background"] = piece.state
                rec["clonal_support"] = piece.support
                rec["clonal_caveat"] = piece.caveat
                rec["clonal_ancestral_supported"] = piece.ancestral_supported
                rec["clonal_bound_sensitive"] = bool(piece.bound_sensitive)
                rec["raw_loh_mass"] = raw_loh
                rec["loh_conflict"] = bool(loh_conf)
                rec["loh_conditioned"] = bool(loh_cond)
                out_rows.append(rec)
                if row_source == "subclonal":
                    n_subclonal += 1
                else:
                    n_clonal_existing += 1
        else:
            is_ref_free_cp = (
                clonal_profile.metadata.get("reference_mode", "reference_free")
                == "reference_free"
            )
            base_label_cp = (
                ("1+1" if abs(clonal_profile.ploidy - 2.0) < 1e-6 else "2+1")
                if kind == "dual"
                else str(int(round(clonal_profile.ploidy)))
            )
            for p_idx, piece in enumerate(pieces, start=1):
                rec = raw_row.to_dict()
                rec["region_id"] = f"{rid}.{p_idx}" if multi else rid
                rec["start"] = int(piece.start)
                rec["end"] = int(piece.end)
                expr_caveat_blocked = (
                    is_ref_free_cp
                    and piece.state is not None
                    and piece.state != base_label_cp
                    and _has_expression_baseline_caveat(piece.caveat)
                    and _is_expression_only_clonal_state(
                        piece.state, kind, clonal_profile.ploidy
                    )
                )
                can_fill = (
                    piece.state is not None
                    and bool(piece.ancestral_supported)
                    and not expr_caveat_blocked
                )
                rec["state"] = piece.state if can_fill else None
                rec["conditional_support"] = piece.support if can_fill else float("nan")
                rec["call_source"] = "clonal_hmm" if can_fill else "unassessed"
                rec["clonal_background"] = piece.state
                rec["clonal_support"] = piece.support
                rec["clonal_caveat"] = piece.caveat
                rec["clonal_ancestral_supported"] = piece.ancestral_supported
                rec["clonal_bound_sensitive"] = bool(piece.bound_sensitive)
                rec["raw_loh_mass"] = float("nan")
                rec["loh_conflict"] = False
                rec["loh_conditioned"] = False
                out_rows.append(rec)
                if can_fill:
                    n_filled += 1
                else:
                    n_unassessed += 1

    if out_rows:
        out_df = pd.DataFrame(out_rows).reset_index(drop=True)
    else:
        from ..grouping.clone_states import CLONE_COLUMNS

        out_df = pd.DataFrame(
            columns=[
                *CLONE_COLUMNS,
                "call_source",
                "clonal_background",
                "clonal_support",
                "clonal_caveat",
                "clonal_ancestral_supported",
                "clonal_bound_sensitive",
                "raw_loh_mass",
                "loh_conflict",
                "loh_conditioned",
            ]
        )
    return ComposedCloneStatesResult(
        composed=out_df,
        clonal_profile=clonal_profile,
        clone_states=cs_res,
        metadata=dict(
            reference_mode=clonal_profile.metadata.get("reference_mode"),
            loh_density_mode=clonal_profile.metadata.get("loh_density_mode"),
            ploidy=clonal_profile.ploidy,
            anchored_subclonal_to_clonal=anchored_used,
            enforce_clonal_loh=bool(enforce_clonal_loh),
            min_loh_mass=float(min_loh_mass),
            n_rows_subclonal=int(n_subclonal),
            n_rows_clonal_existing=int(n_clonal_existing),
            n_rows_loh_conditioned=int(n_loh_conditioned),
            n_rows_loh_conflicts=int(n_loh_conflicts),
            n_rows_filled_by_clonal_hmm=int(n_filled),
            n_rows_unassessed=int(n_unassessed),
        ),
    )
