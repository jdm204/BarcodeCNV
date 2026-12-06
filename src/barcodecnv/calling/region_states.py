"""Regional heterogeneity evidence, separate from absolute CN marginals.

Comparisons integrate one shared state versus a two-state mixture. Decisions are
heuristic model-evidence categories, not calibrated genetic truth probabilities.
"""

import hashlib
import json
from dataclasses import dataclass, fields, is_dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from numpy.polynomial.legendre import leggauss
from scipy.special import logsumexp, xlogy

REGION_FILTERS = ("supported", "nonclonal", "all")


def validate_region_filter(value):
    if not isinstance(value, str) or value not in REGION_FILTERS:
        raise ValueError("region_filter must be supported, nonclonal or all")


@njit(cache=True)
def _phase_scores(emission, transitions, phase_initial=None):
    """Integrate phase conditional on each constant regional CN state."""
    n, states, _ = emission.shape
    v = emission[0].copy()
    if phase_initial is None:
        v -= np.log(2.0)
    else:
        v += phase_initial
    for i in range(1, n):
        for s in range(states):
            a = (
                np.logaddexp(
                    v[s, 0] + transitions[i - 1, 0, 0],
                    v[s, 1] + transitions[i - 1, 1, 0],
                )
                + emission[i, s, 0]
            )
            b = (
                np.logaddexp(
                    v[s, 0] + transitions[i - 1, 0, 1],
                    v[s, 1] + transitions[i - 1, 1, 1],
                )
                + emission[i, s, 1]
            )
            v[s, 0], v[s, 1] = a, b
    return np.logaddexp(v[:, 0], v[:, 1])


def _two_state_comparison(x):
    n, regions, states = x.shape
    # Exact integration of the degree-N polynomial in mixture frequency.
    nodes, weights = leggauss(max(16, (n + 2) // 2))
    w = (nodes + 1) / 2
    lw = np.log(weights / 2)
    pairs = [(a, b) for a in range(states) for b in range(a + 1, states)]
    scores = []
    for a, b in pairs:
        v = np.zeros((regions, len(w)))
        # Avoid allocating barcode x region x quadrature arrays for large cohorts.
        for barcode in x:
            v += np.logaddexp(
                barcode[:, a, None] + np.log(w), barcode[:, b, None] + np.log1p(-w)
            )
        scores.append(logsumexp(v + lw, axis=-1))
    scores = np.array(scores)
    common = logsumexp(x.sum(0), axis=-1) - np.log(states)
    return (
        logsumexp(scores, axis=0) - np.log(len(pairs)) - common,
        np.asarray(pairs)[scores.argmax(axis=0)],
    )


@dataclass(frozen=True, kw_only=True)
class RegionStateEvidence:
    """Owned regional likelihoods and auditable reporting categories.

    Dual states collapse homolog permutations, but preserve e.g. 2+0 versus 1+1.
    Boundaries are marker intervals; absolute calls and discovery remain unchanged.
    """

    barcodes: tuple[str, ...]
    state_labels: tuple[str, ...]
    chromosomes: tuple[str, ...]
    starts: np.ndarray
    ends: np.ndarray
    marker_starts: np.ndarray
    marker_stops: np.ndarray
    log_likelihoods: np.ndarray
    context_key: tuple | None = None

    def __post_init__(self):
        for key in ("barcodes", "state_labels", "chromosomes"):
            object.__setattr__(self, key, tuple(getattr(self, key)))
        for key in (
            "starts",
            "ends",
            "marker_starts",
            "marker_stops",
            "log_likelihoods",
        ):
            a = np.array(
                getattr(self, key),
                copy=True,
                dtype=float if key == "log_likelihoods" else int,
            )
            a.flags.writeable = False
            object.__setattr__(self, key, a)
        r = len(self.chromosomes)
        x = self.log_likelihoods
        if (
            len(self.state_labels) < 2
            or len(set(self.state_labels)) != len(self.state_labels)
            or x.shape != (len(self.barcodes), r, len(self.state_labels))
            or any(
                getattr(self, k).shape != (r,)
                for k in ("starts", "ends", "marker_starts", "marker_stops")
            )
            or np.any(self.marker_starts < 0)
            or np.any(self.marker_stops <= self.marker_starts)
            or np.any(self.marker_starts[1:] < self.marker_stops[:-1])
            or np.any(self.ends <= self.starts)
            or np.any(self.starts < 0)
            or np.isnan(x).any()
            or np.isposinf(x).any()
            or not np.isfinite(x.max(-1)).all()
        ):
            raise ValueError("invalid regional state-evidence axes or likelihoods")

    @cached_property
    def _metrics(self):
        columns = [
            "region_id",
            "chromosome",
            "start",
            "end",
            "status",
            "common_state",
            "common_state_support",
            "best_state_pair",
            "log_bf_two_state",
            "log_bf_independent",
            "informative_agree",
            "informative_oppose",
            "agree_barcodes",
            "oppose_barcodes",
        ]
        if not self.chromosomes:
            return pd.DataFrame(columns=columns)
        x = self.log_likelihoods
        x = x - x.max(-1, keepdims=True)
        states = x.shape[-1]
        lp = x.sum(0) - np.log(states)
        common = logsumexp(lp, axis=-1)
        post = np.exp(lp - common[:, None])
        independent = logsumexp(x - np.log(states), axis=-1).sum(0) - common
        bf, pairs = _two_state_comparison(x)
        rows = []
        for r, s in enumerate(post.argmax(-1)):
            other = x[:, r].copy()
            other[:, s] = -np.inf
            lr = x[:, r, s] - other.max(-1)
            agree, oppose = lr >= np.log(3), lr <= -np.log(10)
            shared = (
                bf[r] <= -np.log(3)
                and independent[r] <= -np.log(10)
                and post[r, s] >= 0.9
                and agree.sum() >= 2
                and not oppose.any()
            )
            status = (
                "shared_state_supported"
                if shared
                else "difference_supported"
                if bf[r] >= np.log(10)
                else "unresolved"
            )
            rows.append(
                [
                    f"R{r + 1:03d}",
                    self.chromosomes[r],
                    self.starts[r],
                    self.ends[r],
                    status,
                    self.state_labels[s],
                    post[r, s],
                    " / ".join(self.state_labels[k] for k in pairs[r]),
                    bf[r],
                    independent[r],
                    int(agree.sum()),
                    int(oppose.sum()),
                    ";".join(np.asarray(self.barcodes)[agree]),
                    ";".join(np.asarray(self.barcodes)[oppose]),
                ]
            )
        return pd.DataFrame(rows, columns=columns)

    def metrics_table(self):
        """Return all intervals, including unresolved and supported shared states."""
        return self._metrics.copy(deep=True)

    @cached_property
    def likelihood_probabilities(self):
        """Normalize regional likelihoods with equal weight per reported state.

        Dual states have already integrated phase and averaged homolog orientations.
        These are conditional likelihood diagnostics, not the HMM posterior.
        """
        x = self.log_likelihoods
        p = np.exp(x - logsumexp(x, axis=-1, keepdims=True))
        p.flags.writeable = False
        return p

    @cached_property
    def informativeness(self):
        """Barcode × interval likelihood concentration, 1 - entropy / log(K).

        Zero means indistinguishable states; one means concentrated likelihood.
        Conditional on the catalogue, reference and fitted parameters: systematic
        model error can also score highly. This is not probability of correctness.
        """
        p = self.likelihood_probabilities
        value = np.clip(1 + xlogy(p, p).sum(-1) / np.log(p.shape[-1]), 0, 1)
        value.flags.writeable = False
        return value

    def informativeness_table(self):
        """One row per barcode/interval, separating data support from prior support."""
        p = self.likelihood_probabilities
        b, r, _ = p.shape
        top = np.sort(self.log_likelihoods, axis=-1)[..., -2:]
        return pd.DataFrame(
            {
                "barcode": np.repeat(self.barcodes, r),
                "region_id": np.tile([f"R{i + 1:03d}" for i in range(r)], b),
                "chromosome": np.tile(self.chromosomes, b),
                "start": np.tile(self.starts, b),
                "end": np.tile(self.ends, b),
                "informativeness": self.informativeness.ravel(),
                "likelihood_state": np.asarray(self.state_labels)[p.argmax(-1)].ravel(),
                "likelihood_support": p.max(-1).ravel(),
                "log_bf_best_vs_next": (top[..., 1] - top[..., 0]).ravel(),
            }
        )

    def marker_informativeness(self, length, *, markers=None):
        """Expand onto requested markers (all by default); unassessed ones are NaN."""
        self.marker_mask(length, region_filter="all")
        markers = np.arange(length) if markers is None else np.asarray(markers)
        if (
            markers.ndim != 1
            or not np.issubdtype(markers.dtype, np.integer)
            or np.any((markers < 0) | (markers >= length))
        ):
            raise ValueError(
                "requested markers must be integer indices on the marker axis"
            )
        values = np.full((len(self.barcodes), len(markers)), np.nan)
        for r, (a, z) in enumerate(zip(self.marker_starts, self.marker_stops)):
            values[:, (markers >= a) & (markers < z)] = self.informativeness[:, r, None]
        return values

    def plot_informativeness(self):
        """Plot data informativeness, independently of baseline-state preference."""
        from ..plotting.informativeness_plotting import plot_informativeness

        return plot_informativeness(self)

    def marker_mask(self, length, *, region_filter="supported"):
        validate_region_filter(region_filter)
        if np.any(self.marker_stops > length):
            raise ValueError("region-state evidence exceeds marker axis")
        if region_filter == "all":
            keep = np.ones(len(self.chromosomes), bool)
        else:
            status = self._metrics.status
            keep = (
                status != "shared_state_supported"
                if region_filter == "nonclonal"
                else status == "difference_supported"
            )
        mask = np.zeros(length, bool)
        for take, a, z in zip(keep, self.marker_starts, self.marker_stops):
            if take:
                mask[a:z] = True
        return mask

    def plot_scores(self):
        """Show every interval's evidence and reporting category."""
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch

        table = self.metrics_table()
        colors = {
            "difference_supported": "#0072B2",
            "shared_state_supported": "#009E73",
            "unresolved": "#999999",
        }
        fig, ax = plt.subplots(
            figsize=(10, max(3, 0.32 * len(table) + 2)), layout="constrained"
        )
        ax.scatter(
            table.log_bf_two_state.to_numpy(dtype=float) / np.log(10),
            np.arange(len(table)),
            c=table.status.map(colors),
            s=30,
        )
        ax.axvline(0, color="black", lw=0.6)
        ax.axvline(1, color=colors["difference_supported"], ls="--", lw=0.6)
        ax.axvline(
            -np.log10(3), color=colors["shared_state_supported"], ls="--", lw=0.6
        )
        ax.set_yticks(
            np.arange(len(table)),
            [
                f"{r.region_id} {r.chromosome}:{r.start / 1e6:.1f}–{r.end / 1e6:.1f} Mb"
                for r in table.itertuples()
            ],
        )
        ax.invert_yaxis()
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlabel(
            "log10 evidence ratio: two-state mixture / one shared state (symlog axis)"
        )
        ax.set_title(
            "Regional state evidence · shared-state classification also requires informative agreement",
            pad=42,
        )
        ax.legend(
            handles=[
                Patch(color=c, label=k.replace("_", " ")) for k, c in colors.items()
            ],
            loc="lower left",
            bbox_to_anchor=(0, 1.01),
            ncol=3,
            fontsize=8,
        )
        return fig

    def save(self, out):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(
            out / "likelihoods.npz",
            log_likelihoods=self.log_likelihoods,
            starts=self.starts,
            ends=self.ends,
            marker_starts=self.marker_starts,
            marker_stops=self.marker_stops,
        )
        (out / "evidence.json").write_text(
            json.dumps(
                dict(
                    barcodes=self.barcodes,
                    state_labels=self.state_labels,
                    chromosomes=self.chromosomes,
                    comparison="one state vs two states; uniform states and Beta(1,1) frequency",
                    classification_rule="regional_state_evidence_v1",
                    thresholds=dict(
                        difference_bf=10,
                        shared_bf=3,
                        shared_vs_independent_bf=10,
                        common_state_support=0.9,
                        minimum_agreeing_barcodes=2,
                        agreeing_likelihood_ratio=3,
                        opposing_likelihood_ratio=10,
                    ),
                    uncertainty="Model-dependent evidence, not calibrated genetic truth probabilities",
                ),
                indent=2,
            )
            + "\n"
        )
        self.metrics_table().to_csv(out / "regions.tsv", sep="\t", index=False)
        self.informativeness_table().to_csv(
            out / "informativeness.tsv", sep="\t", index=False
        )
        return out


def _state_configuration_groups(model, dual):
    keys = [
        (max(s.h1, s.h2), min(s.h1, s.h2)) if dual else (s.total_cn,)
        for s in model.states
    ]
    unique = list(dict.fromkeys(keys))
    labels = tuple("+".join(map(str, k)) for k in unique)
    indices = [np.flatnonzero([k == v for k in keys]) for v in unique]
    return labels, indices


def _calls_sex_karyotype(metadata, prepared) -> str | None:
    meta = metadata or {}
    sex_meta = meta.get("sex") or getattr(prepared, "provenance", {}).get("sex") or {}
    return sex_meta.get("karyotype") if isinstance(sex_meta, dict) else None


def _calls_depth_options(metadata, *, default_threads: int = 8):
    from .depth_controls import DepthOptions

    meta = metadata or {}
    depth_meta = meta.get("depth_options", {})
    return DepthOptions(
        outlier_probability=depth_meta.get(
            "outlier_probability",
            meta.get("depth_outlier_probability", 0.05),
        ),
        outlier_log_sd=depth_meta.get(
            "outlier_log_sd",
            meta.get("depth_outlier_log_sd", 3.0),
        ),
        likelihood_threads=depth_meta.get("likelihood_threads", default_threads),
    )


def score_marker_intervals(calls, interval_markers):
    """Score per-barcode unordered-state log-likelihoods on explicit marker intervals.

    Returns ``(state_labels, log_likelihoods)`` with shape
    ``(n_barcodes, len(interval_markers), len(state_labels))``, row-shifted so
    each ``(barcode, interval)`` maximum equals 0.
    """
    from .depth_controls import DepthWorkspace
    from .joint import JointWorkspace
    from .phase_paths import compress_phase

    b = calls.prepared.bundle
    dual = calls.kind == "dual"
    labels, state_groups = _state_configuration_groups(calls.model, dual)
    if not interval_markers:
        return labels, np.empty((len(b.barcodes), 0, len(labels)), dtype=np.float64)
    if calls.parameters is None:
        raise ValueError(
            "regional state assessment requires fitted parameters; use fit_shared_boundaries"
        )
    data = b.prepared(
        sex_karyotype=_calls_sex_karyotype(calls.metadata, calls.prepared)
    )
    options = _calls_depth_options(calls.metadata)
    work = (
        JointWorkspace(
            data,
            calls.model,
            calls.parameters,
            depth_options=options,
            shared_phase=calls.shared_phase,
            phase_paths=calls.phase_paths,
        )
        if dual
        else DepthWorkspace(data, calls.model, options)
    )
    initial = np.asarray(calls.model.initial, dtype=np.float64)
    group_log_w = []
    for ids in state_groups:
        weights = initial[ids]
        weights = (
            weights / weights.sum() if weights.sum() else np.ones(len(ids)) / len(ids)
        )
        group_log_w.append(np.log(weights))
    seg_indices = [np.asarray(ix, dtype=int) for ix in interval_markers]
    seg_phase = (
        [compress_phase(work.phase_transitions, ix) for ix in seg_indices]
        if dual
        else None
    )
    x = np.empty((len(b.barcodes), len(seg_indices), len(labels)), dtype=np.float64)
    for i, e in enumerate(work.emissions(calls.parameters)):
        for r, ix in enumerate(seg_indices):
            ll = (
                e[ix].sum(0)
                if not dual
                else _phase_scores(e[ix], seg_phase[r], work.phase_initial[ix[0]])
            )
            for s, (ids, lw) in enumerate(zip(state_groups, group_log_w)):
                x[i, r, s] = logsumexp(ll[ids] + lw)
        x[i] -= x[i].max(-1, keepdims=True)
    return labels, x


def region_evidence_context_key(
    prepared,
    parameters,
    model,
    metadata=None,
    *,
    shared_phase=None,
    phase_paths=None,
):
    """Hashable fingerprint of the inputs determining regional state likelihoods."""
    ref = np.ascontiguousarray(prepared.bundle.reference_fractions, dtype=np.float64)
    ref_hash = hashlib.blake2b(ref.tobytes(), digest_size=16).hexdigest()
    if parameters is None:
        param_key = None
    elif is_dataclass(parameters):
        param_key = tuple(
            (f.name, float(getattr(parameters, f.name))) for f in fields(parameters)
        )
    else:
        param_key = repr(parameters)
    meta = metadata or {}
    depth_meta = meta.get("depth_options", {})
    p_out = float(
        depth_meta.get(
            "outlier_probability", meta.get("depth_outlier_probability", 0.05)
        )
    )
    out_sd = float(
        depth_meta.get("outlier_log_sd", meta.get("depth_outlier_log_sd", 3.0))
    )
    model_key = (
        type(model).__name__,
        int(getattr(model, "baseline_ploidy", 2)),
        str(getattr(model, "depth_family", "")),
        getattr(model, "catalogue_version", None),
        float(getattr(model, "allele_concentration", 0.0)),
        float(getattr(model, "allele_background", 0.0)),
        float(getattr(model, "phase_switch_rate_per_cm", 0.0)),
        float(getattr(model, "baseline_probability", 0.0)),
    )
    sp_hash = (
        hashlib.blake2b(
            np.ascontiguousarray(shared_phase, dtype=np.float64).tobytes(),
            digest_size=16,
        ).hexdigest()
        if shared_phase is not None
        else None
    )
    if phase_paths is not None:
        pp_hasher = hashlib.blake2b(digest_size=16)
        pp_hasher.update(
            np.ascontiguousarray(phase_paths.probabilities, dtype=np.float64).tobytes()
        )
        log_tr = getattr(phase_paths, "log_transitions", None)
        if log_tr is not None:
            pp_hasher.update(np.ascontiguousarray(log_tr, dtype=np.float64).tobytes())
        pp_hash = pp_hasher.hexdigest()
    else:
        pp_hash = None
    sex_karyotype = _calls_sex_karyotype(meta, prepared)
    return (
        ref_hash,
        param_key,
        model_key,
        p_out,
        out_sd,
        sp_hash,
        pp_hash,
        sex_karyotype,
    )


def assess_region_states(calls):
    """Reconstruct segment state evidence for boundary call objects when needed."""
    b = calls.prepared.bundle
    ctx_key = region_evidence_context_key(
        calls.prepared,
        calls.parameters,
        calls.model,
        calls.metadata,
        shared_phase=calls.shared_phase,
        phase_paths=calls.phase_paths,
    )
    segments = list(calls.segments.itertuples())
    seg_indices = [np.asarray(s.marker_indices, dtype=int) for s in segments]
    labels, x = score_marker_intervals(calls, seg_indices)
    return RegionStateEvidence(
        barcodes=b.barcodes,
        state_labels=labels,
        chromosomes=tuple(s.chromosome for s in segments),
        starts=[int(s.start) for s in segments],
        ends=[int(s.end) for s in segments],
        marker_starts=[int(s.marker_indices[0]) for s in segments],
        marker_stops=[int(s.marker_indices[-1]) + 1 for s in segments],
        log_likelihoods=x,
        context_key=ctx_key,
    )
