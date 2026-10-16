"""Regional heterogeneity evidence, separate from absolute CN marginals.

Comparisons integrate one shared state versus a two-state mixture. Decisions are
heuristic model-evidence categories, not calibrated genetic truth probabilities.
"""

import json
from dataclasses import dataclass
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
                    ",".join(np.asarray(self.barcodes)[agree]),
                    ",".join(np.asarray(self.barcodes)[oppose]),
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
        from .informativeness_plotting import plot_informativeness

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


class _StateEvidenceBuilder:
    """Reuse calling emissions, without a second expensive likelihood evaluation."""

    def __init__(self, discovery, model, regions):
        b = discovery.prepared.bundle
        self.bundle = b
        self.intervals = [
            (int(a), int(z))
            for _, _, cuts in regions
            for a, z in zip(cuts[:-1], cuts[1:])
            if z > a
        ]
        keys = [
            (max(s.h1, s.h2), min(s.h1, s.h2))
            if discovery.kind == "dual"
            else (s.total_cn,)
            for s in model.states
        ]
        unique = list(dict.fromkeys(keys))
        self.labels = tuple("+".join(map(str, k)) for k in unique)
        self.indices = [np.flatnonzero([k == v for k in keys]) for v in unique]
        self.x = np.empty((len(b.barcodes), len(self.intervals), len(unique)))
        self.initial = np.asarray(model.initial)

    def add(self, barcode, emission, phase_transitions=None, phase_initial=None):
        for r, (a, z) in enumerate(self.intervals):
            ll = (
                emission[a:z].sum(0)
                if phase_transitions is None
                else _phase_scores(
                    emission[a:z],
                    phase_transitions[a : z - 1],
                    phase_initial[a] if phase_initial is not None else None,
                )
            )
            for s, ix in enumerate(self.indices):
                weights = self.initial[ix]
                weights = (
                    weights / weights.sum()
                    if weights.sum()
                    else np.ones(len(ix)) / len(ix)
                )
                self.x[barcode, r, s] = logsumexp(ll[ix] + np.log(weights))
        if self.intervals:
            self.x[barcode] -= self.x[barcode].max(-1, keepdims=True)

    def finish(self):
        b = self.bundle
        return RegionStateEvidence(
            barcodes=b.barcodes,
            state_labels=self.labels,
            chromosomes=tuple(b.grid.chrom[a] for a, _ in self.intervals),
            starts=[b.grid.start[a] for a, _ in self.intervals],
            ends=[
                max(b.grid.end[z - 1], b.grid.start[z - 1] + 1)
                for _, z in self.intervals
            ],
            marker_starts=[a for a, _ in self.intervals],
            marker_stops=[z for _, z in self.intervals],
            log_likelihoods=self.x,
        )


def assess_region_states(calls):
    """Reconstruct evidence for explicitly created/reloaded call objects if needed."""
    from .depth_controls import DepthOptions, DepthWorkspace
    from .joint import JointWorkspace
    from .regional import _regions

    builder = _StateEvidenceBuilder(
        calls.discovery, calls.model, _regions(calls.discovery)
    )
    if builder.intervals:
        if calls.parameters is None:
            raise ValueError(
                "regional state assessment requires fitted parameters; use call_regions"
            )
        data = calls.discovery.prepared.bundle.prepared()
        options = DepthOptions(
            calls.metadata.get("depth_outlier_probability", 0.05),
            calls.metadata.get("depth_outlier_log_sd", 3.0),
        )
        work = (
            JointWorkspace(
                data,
                calls.model,
                calls.parameters,
                depth_options=options,
                shared_phase=(
                    calls.discovery.shared_phase
                    if calls.metadata.get("absolute_phase")
                    in ("shared_discovery_marginals_v1", "shared_discovery_paths_v1")
                    else None
                ),
                phase_paths=(
                    calls.discovery.phase_paths
                    if calls.metadata.get("absolute_phase")
                    == "shared_discovery_paths_v1"
                    else None
                ),
            )
            if calls.kind == "dual"
            else DepthWorkspace(data, calls.model, options)
        )
        for i, e in enumerate(work.emissions(calls.parameters)):
            builder.add(
                i,
                e,
                work.phase_transitions if calls.kind == "dual" else None,
                work.phase_initial if calls.kind == "dual" else None,
            )
    return builder.finish()
