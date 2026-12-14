"""Owned shared geometry, per-barcode CN calls and conditional event evidence."""

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from ..core.cn_states import state_label
from ..core.genome import DEFAULT_GENOME
from ..core.provenance import ReferenceProvenance, SexProvenance
from ..io.data import Grid, owned
from ..prep.evidence import (
    PreparedCountsEvidence,
    PreparedDualEvidence,
    PreparedEvidence,
    is_self_referenced_prepared,
    load_prepared,
)
from ..stage_io import LoadableStage, write_snapshot
from .allele_genes import removed_gene_spans
from .model import (
    HaplotypeCNModel,
    Parameters,
    class_probabilities,
    copy_number_probabilities,
)
from .phase_paths import PhasePathPosterior
from .region_states import (
    RegionStateEvidence,
    _state_configuration_groups,
    assess_region_states,
    region_evidence_context_key,
    validate_region_filter,
)
from .total_cn import TotalCNModel
from .workspaces import DepthParameters

TABLE_COLUMNS = {
    "boundaries": [
        "boundary_id",
        "block",
        "chromosome",
        "coordinate",
        "kind",
        "gap_start",
        "gap_end",
        "support_intervals",
        "removal_gain",
        "barcode_removal_log_bf",
    ],
    "profiles": [
        "boundary_id",
        "cut_index",
        "gap_start",
        "gap_end",
        "score_drop",
        "in_support",
    ],
    "segments": [
        "segment_id",
        "block",
        "chromosome",
        "start",
        "end",
        "left_boundary",
        "right_boundary",
        "marker_indices",
    ],
    "events": [
        "event_id",
        "block",
        "chromosome",
        "start",
        "end",
        "copy_number",
        "left_boundary",
        "right_boundary",
        "left_censored",
        "right_censored",
        "carriers",
        "carrier_count",
        "sharing",
    ],
    "assignments": [
        "event_id",
        "barcode",
        "event_probability",
        "local_log_bf_vs_best_other",
        "status",
    ],
    "search": [
        "block",
        "iteration",
        "move",
        "score",
        "cuts",
        "converged",
        "boundary_limit_reached",
        "configurations_scored",
        "paired_search_exhaustive",
    ],
}

# Additive diagnostics: older saved prototypes remain loadable without these.
OPTIONAL_TABLE_COLUMNS = {
    "events": ["state_label", "major_copy_number", "minor_copy_number"],
    "boundaries": [
        "reset_probability",
        "barcode_change_probability",
        "removal_log_prior_gain",
        "obs_gap_start",
        "obs_gap_end",
        "boundary_source",
        "logo_status",
        "logo_removal_gain",
        "dominant_flank_gene",
        "dominant_flank_obs_fraction",
    ],
    "search": [
        "reset_probabilities",
        "transition_log_prior",
        "transition_fit_converged",
        "transition_fit_iterations",
        "all_transition_fits_converged",
        "configurations_bounded",
        "configurations_pruned",
        "logo_pruning_completed",
    ],
}


def _hash_csc(h, mat) -> None:
    """Update sha256 hasher with canonical CSC sparse matrix contents."""
    csc = mat.tocsc()
    if not csc.has_sorted_indices or not csc.has_canonical_format:
        csc = csc.copy()
        csc.sum_duplicates()
        csc.eliminate_zeros()
        csc.sort_indices()
    h.update(f"csc:{csc.shape[0]}x{csc.shape[1]}\n".encode())
    h.update(np.ascontiguousarray(csc.indptr, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(csc.indices, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(csc.data, dtype=np.int64).tobytes())


def prepared_fingerprint(prepared: PreparedEvidence) -> str:
    """Deterministic digest of all immutable prepared evidence (excluding reference_fractions).

    Covers cell identities and barcode memberships, genomic grid and gene spans,
    library sizes, sparse expression counts, allele locus coordinates/heterozygosity,
    phased H1/H2 sparse allele matrices, and read-backed physical phase transitions.
    Excludes ``reference_fractions`` so reattaching the original ``prepared.h5`` after
    self-reference fallback or clonal anchoring still succeeds while rejecting any
    change to counts, cell assignments, or haplotype phasing.
    """
    b = prepared.bundle
    h = hashlib.sha256()
    h.update(f"kind={prepared.kind}|genome={prepared.genome}\n".encode())
    h.update(json.dumps(list(b.cell_ids)).encode())
    h.update(b"\n")
    h.update(json.dumps(list(b.barcode_labels)).encode())
    h.update(b"\n")
    h.update(json.dumps(list(b.gene_ids)).encode())
    h.update(b"\n")
    h.update(json.dumps(_rle_chroms(b.grid.chrom)).encode())
    h.update(b"\n")
    h.update(np.ascontiguousarray(b.grid.start, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(b.grid.end, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(b.gene_markers, dtype=np.int64).tobytes())
    if b.gene_starts is not None and b.gene_ends is not None:
        h.update(b"gene_spans=1\n")
        h.update(np.ascontiguousarray(b.gene_starts, dtype=np.int64).tobytes())
        h.update(np.ascontiguousarray(b.gene_ends, dtype=np.int64).tobytes())
    else:
        h.update(b"gene_spans=0\n")
    if prepared.kind == "dual" and (removed := removed_gene_spans(prepared)):
        h.update(b"removed_gene_spans=")
        h.update(json.dumps(dict(removed), sort_keys=True).encode())
    h.update(np.ascontiguousarray(b.libraries, dtype=np.float64).tobytes())
    _hash_csc(h, b.expression)
    h.update(f"loci={len(b.loci)}\n".encode())
    if len(b.loci):
        h.update(np.ascontiguousarray(b.loci.marker, dtype=np.int64).tobytes())
        h.update(np.ascontiguousarray(b.loci.position, dtype=np.int64).tobytes())
        h.update(np.ascontiguousarray(b.loci.genetic_cm, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(b.het, dtype=np.float64).tobytes())
        _hash_csc(h, b.h1)
        _hash_csc(h, b.h2)
        pt = b.loci.physical_transitions
        if pt is not None:
            pt_arr = np.ascontiguousarray(pt, dtype=np.float64)
            h.update(f"pt=1:{pt_arr.shape}\n".encode())
            h.update(pt_arr.tobytes())
        else:
            h.update(b"pt=0\n")
    return h.hexdigest()


def _rle_chroms(chroms) -> list[list]:
    """Run-length encode contiguous chromosome labels for compact persistence."""
    runs: list[list] = []
    for c in chroms:
        s = str(c)
        if runs and runs[-1][0] == s:
            runs[-1][1] += 1
        else:
            runs.append([s, 1])
    return runs


def _decode_rle_chroms(runs) -> tuple[str, ...]:
    out: list[str] = []
    for chrom, count in runs:
        out.extend([str(chrom)] * int(count))
    return tuple(out)


def short_barcode_ids(barcodes, cell_counts) -> tuple[str, ...]:
    """Assign deterministic short IDs (B1..BN) ranked by (-cell_count, barcode).

    Depends strictly on the input cohort (cell counts and raw barcode strings),
    never on inferred clone groupings, so the same barcode keeps the same ID
    across reruns, parameter changes, and reference modes.
    """
    n = len(barcodes)
    order = sorted(range(n), key=lambda i: (-int(cell_counts[i]), str(barcodes[i])))
    out = [""] * n
    for rank, i in enumerate(order, start=1):
        out[i] = f"B{rank}"
    return tuple(out)


def _apply_effective_reference_fractions(
    prepared: PreparedEvidence,
    ref_fracs: np.ndarray | None,
    *,
    is_self_referenced: bool | None = None,
) -> PreparedEvidence:
    """Return prepared evidence with effective reference_fractions & provenance restored.

    Restores reference identity symmetrically in both directions:
    - Snapshot is self-referenced, input is external/raw: sets
      ``cohort_self_reference`` provenance and preserves any prior external
      fractions under ``original_external_reference = {"source": ..., "profile": ...}``.
    - Snapshot is external-referenced, input is self-referenced: clears
      ``cohort_self_reference`` and stale ``original_external_reference``
      provenance so downstream grouping and clonal HMM recognise the restored
      external reference.
    """
    input_is_self = is_self_referenced_prepared(prepared)
    needs_self_prov = (is_self_referenced is True) and not input_is_self
    needs_ext_prov = (is_self_referenced is False) and input_is_self
    needs_prov_update = needs_self_prov or needs_ext_prov

    if ref_fracs is None and not needs_prov_update:
        return prepared
    counts = prepared.counts if isinstance(prepared, PreparedDualEvidence) else prepared
    b = counts.bundle
    if ref_fracs is not None:
        arr = np.asarray(ref_fracs, dtype=np.float64)
        if arr.shape != b.reference_fractions.shape:
            raise ValueError(
                "prepared evidence gene count disagrees with snapshot reference_fractions"
            )
        ref_changed = not np.array_equal(b.reference_fractions, arr)
    else:
        arr = b.reference_fractions
        ref_changed = False
    if not ref_changed and not needs_prov_update:
        return prepared

    shared: dict[str, object] = {}
    remove_keys: tuple[str, ...] = ()
    if needs_self_prov:
        if (
            "original_external_reference" not in counts.provenance
            and float(b.reference_fractions.sum()) > 0
        ):
            prev_ref = counts.reference_provenance
            shared["original_external_reference"] = ReferenceProvenance(
                source=prev_ref.source if prev_ref is not None else None,
                profile={
                    str(g): float(v)
                    for g, v in zip(b.gene_ids, b.reference_fractions)
                    if float(v) > 0
                },
            ).to_dict()
        shared["reference"] = ReferenceProvenance(
            source="cohort_self_reference",
            kind="cohort_self_reference",
        ).to_dict()
    elif needs_ext_prov:
        remove_keys = ("original_external_reference",)
        shared["reference"] = ReferenceProvenance(
            source="snapshot_restored",
            kind="external",
        ).to_dict()

    updated_bundle = replace(b, reference_fractions=arr.copy()) if ref_changed else None
    return prepared._update_provenance(
        shared=shared or None,
        remove_keys=remove_keys,
        bundle=updated_bundle,
        clear_output_directory=False,
    )


def _format_float_seq(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return ";".join(f"{float(v):.6g}" for v in value)


def _format_int_seq(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return ";".join(str(int(v)) for v in value)


def _format_intervals(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return ";".join(f"{int(a)}-{int(b)}" for a, b in value)


def _format_str_seq(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if isinstance(value, str):
        return value
    return ";".join(str(v) for v in value)


def _format_table_for_tsv(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Format Stage-1 tables for clean, tidy TSV output (no Python/NumPy reprs)."""
    out = df.copy(deep=True)
    if name == "boundaries":
        if "support_intervals" in out.columns:
            out["support_intervals"] = out["support_intervals"].map(_format_intervals)
        if "barcode_removal_log_bf" in out.columns:
            out["barcode_removal_log_bf"] = out["barcode_removal_log_bf"].map(
                _format_float_seq
            )
        if "barcode_change_probability" in out.columns:
            out["barcode_change_probability"] = out["barcode_change_probability"].map(
                _format_float_seq
            )
    elif name == "search":
        if "cuts" in out.columns:
            out["cuts"] = out["cuts"].map(_format_int_seq)
        if "reset_probabilities" in out.columns:
            out["reset_probabilities"] = out["reset_probabilities"].map(
                _format_float_seq
            )
    elif name == "events":
        if "carriers" in out.columns:
            out["carriers"] = out["carriers"].map(_format_str_seq)
    elif name == "segments":
        if "marker_indices" in out.columns:
            idx = out.columns.get_loc("marker_indices")
            n_markers = [
                len(ix) if ix is not None else 0 for ix in out["marker_indices"]
            ]
            out = out.drop(columns=["marker_indices"])
            out.insert(idx, "n_markers", n_markers)
    return out


@dataclass(frozen=True, kw_only=True)
class SharedBoundaryResult(LoadableStage):
    """Experimental point-partition calls; profiles are not posterior intervals.

    Tables use zero-based half-open extents and inclusive ranges of possible
    cut coordinates. IDs are stable within this result, not across refits.
    """

    prepared: PreparedEvidence | None = None
    model: object
    parameters: object
    probabilities: np.ndarray
    assessed: np.ndarray
    boundaries: pd.DataFrame
    profiles: pd.DataFrame
    segments: pd.DataFrame
    events: pd.DataFrame
    assignments: pd.DataFrame
    search: pd.DataFrame
    metadata: dict = field(default_factory=dict)
    shared_phase: np.ndarray | None = None
    phase_paths: PhasePathPosterior | None = None
    state_evidence: RegionStateEvidence | None = None
    _kind: str | None = field(default=None, repr=False)
    _genome: str = field(default=DEFAULT_GENOME, repr=False)
    _barcodes: tuple[str, ...] | None = field(default=None, repr=False)
    _barcode_cell_counts: np.ndarray | None = field(default=None, repr=False)
    _grid: Grid | None = field(default=None, repr=False)
    _gene_markers: np.ndarray | None = field(default=None, repr=False)
    _gene_ids: tuple[str, ...] | None = field(default=None, repr=False)
    _effective_reference_fractions: np.ndarray | None = field(default=None, repr=False)
    _prepared_fingerprint: str | None = field(default=None, repr=False)
    _is_self_referenced: bool | None = field(default=None, repr=False)

    @property
    def kind(self):
        return self.prepared.kind if self.prepared is not None else self._kind

    @property
    def genome(self):
        return self.prepared.genome if self.prepared is not None else self._genome

    @property
    def is_self_referenced(self) -> bool | None:
        if self.prepared is not None:
            return is_self_referenced_prepared(self.prepared)
        return self._is_self_referenced

    def _require_prepared(self, operation: str) -> PreparedEvidence:
        if self.prepared is None:
            raise ValueError(
                f"{operation} requires prepared evidence; pass "
                "prepared=<path or PreparedEvidence> to load_result() or call "
                ".with_prepared(prepared)"
            )
        return self.prepared

    def with_prepared(
        self, prepared: str | Path | PreparedEvidence
    ) -> "SharedBoundaryResult":
        """Attach prepared evidence to a detached snapshot, verifying compatibility."""
        if isinstance(prepared, (str, Path)):
            prepared = load_prepared(prepared)
        if not isinstance(prepared, (PreparedCountsEvidence, PreparedDualEvidence)):
            raise TypeError(
                "prepared must be a path, PreparedCountsEvidence, or PreparedDualEvidence"
            )
        if prepared.kind != self.kind:
            raise ValueError(
                f"prepared evidence kind ({prepared.kind!r}) disagrees with "
                f"boundary calls kind ({self.kind!r})"
            )
        if tuple(prepared.bundle.barcodes) != tuple(self.barcodes):
            raise ValueError(
                "prepared evidence barcodes disagree with boundary calls snapshot"
            )
        if self._prepared_fingerprint is not None:
            actual = prepared_fingerprint(prepared)
            if actual != self._prepared_fingerprint:
                raise ValueError(
                    "prepared evidence does not match this snapshot's prepared fingerprint"
                )
        attached = _apply_effective_reference_fractions(
            prepared,
            self._effective_reference_fractions,
            is_self_referenced=self._is_self_referenced,
        )
        return replace(self, prepared=attached)

    def __post_init__(self):
        if self.prepared is not None:
            dual = isinstance(self.prepared, PreparedDualEvidence)
            if not isinstance(
                self.prepared, (PreparedCountsEvidence, PreparedDualEvidence)
            ) or not isinstance(self.model, HaplotypeCNModel if dual else TotalCNModel):
                raise TypeError(
                    "shared-boundary model and prepared evidence must agree"
                )
            b = self.prepared.bundle
            grid = b.grid
            barcodes = tuple(b.barcodes)
            cell_counts = owned(
                np.bincount(b.membership, minlength=len(barcodes)), np.int64
            )
            object.__setattr__(self, "_kind", self.prepared.kind)
            object.__setattr__(self, "_genome", self.prepared.genome)
            object.__setattr__(self, "_barcodes", barcodes)
            object.__setattr__(self, "_barcode_cell_counts", cell_counts)
            object.__setattr__(self, "_grid", grid)
            object.__setattr__(self, "_gene_markers", owned(b.gene_markers, np.int64))
            object.__setattr__(self, "_gene_ids", tuple(b.gene_ids))
            object.__setattr__(
                self,
                "_effective_reference_fractions",
                owned(b.reference_fractions, float),
            )
            object.__setattr__(
                self, "_prepared_fingerprint", prepared_fingerprint(self.prepared)
            )
            object.__setattr__(
                self,
                "_is_self_referenced",
                bool(is_self_referenced_prepared(self.prepared)),
            )
            n_loci = len(b.loci) if dual else None
        else:
            if self._kind not in ("counts", "dual"):
                raise TypeError(
                    "shared-boundary result requires prepared evidence or _kind"
                )
            dual = self._kind == "dual"
            if not isinstance(self.model, HaplotypeCNModel if dual else TotalCNModel):
                raise TypeError("shared-boundary model and evidence kind must agree")
            if self._barcodes is None or self._grid is None:
                raise ValueError(
                    "detached shared-boundary result requires _barcodes and _grid"
                )
            barcodes = tuple(str(x) for x in self._barcodes)
            object.__setattr__(self, "_barcodes", barcodes)
            grid = self._grid
            if not isinstance(grid, Grid):
                raise TypeError("_grid must be a Grid instance")
            cell_counts = (
                owned(self._barcode_cell_counts, np.int64)
                if self._barcode_cell_counts is not None
                else owned(np.zeros(len(barcodes), dtype=np.int64), np.int64)
            )
            if cell_counts.shape != (len(barcodes),):
                raise ValueError("_barcode_cell_counts axis disagrees with barcodes")
            object.__setattr__(self, "_barcode_cell_counts", cell_counts)
            if self._effective_reference_fractions is not None:
                object.__setattr__(
                    self,
                    "_effective_reference_fractions",
                    owned(self._effective_reference_fractions, float),
                )
            if self._gene_markers is not None:
                object.__setattr__(
                    self, "_gene_markers", owned(self._gene_markers, np.int64)
                )
            if self._gene_ids is not None:
                object.__setattr__(
                    self, "_gene_ids", tuple(str(x) for x in self._gene_ids)
                )
            n_loci = None

        if not dual and (self.shared_phase is not None or self.phase_paths is not None):
            raise ValueError("phase inputs require dual evidence")
        if self.shared_phase is not None:
            q = owned(self.shared_phase, float)
            if (
                (n_loci is not None and q.shape != (n_loci,))
                or np.isinf(q).any()
                or np.any((q < 0) | (q > 1))
            ):
                raise ValueError("shared phase must match the prepared SNP axis")
            object.__setattr__(self, "shared_phase", q)
        if self.phase_paths is not None:
            if not isinstance(self.phase_paths, PhasePathPosterior) or (
                n_loci is not None and len(self.phase_paths.log_marginals) != n_loci
            ):
                raise ValueError("phase paths must match the prepared SNP axis")
            if self.shared_phase is not None and not np.allclose(
                self.shared_phase, self.phase_paths.probabilities, equal_nan=True
            ):
                raise ValueError("shared phase disagrees with phase paths")
        p = owned(self.probabilities, float, ndim=3)
        mask = owned(self.assessed, bool)
        if p.shape != (
            len(barcodes),
            len(grid),
            len(self.model.states),
        ) or mask.shape != (len(grid),):
            raise ValueError("shared-boundary probability axes disagree")
        if (
            not np.isfinite(p[:, mask]).all()
            or np.any(p[:, mask] < 0)
            or not np.allclose(p[:, mask].sum(-1), 1)
            or not np.isnan(p[:, ~mask]).all()
        ):
            raise ValueError("invalid assessed shared-boundary probabilities")
        object.__setattr__(self, "probabilities", p)
        object.__setattr__(self, "assessed", mask)
        object.__setattr__(self, "metadata", deepcopy(self.metadata))
        for name, columns in TABLE_COLUMNS.items():
            value = getattr(self, name)
            if not isinstance(value, pd.DataFrame) or (
                len(value) and not set(columns) <= set(value.columns)
            ):
                raise ValueError(f"invalid {name} table")
            object.__setattr__(
                self,
                name,
                value.reindex(
                    columns=columns + OPTIONAL_TABLE_COLUMNS.get(name, [])
                ).copy(deep=True),
            )
        covered = np.zeros(len(grid), bool)
        for row in self.segments.itertuples():
            ix = np.asarray(row.marker_indices, dtype=int)
            if (
                not len(ix)
                or np.any(ix < 0)
                or np.any(ix >= len(grid))
                or np.any(np.diff(ix) <= 0)
                or covered[ix].any()
                or any(grid.chrom[i] != row.chromosome for i in ix)
                or not 0 <= row.start < row.end
            ):
                raise ValueError("invalid count-boundary segment axis")
            covered[ix] = True
        if not np.array_equal(mask, covered):
            raise ValueError("count-boundary segments disagree with assessment mask")
        if mask.any() and not isinstance(
            self.parameters, Parameters if dual else DepthParameters
        ):
            raise ValueError(
                "assessed boundaries require parameters matching their evidence"
            )
        for table, key in ((self.boundaries, "boundary_id"), (self.events, "event_id")):
            if not table[key].is_unique:
                raise ValueError("count-boundary identifiers must be unique")
        edges = self.boundaries.set_index("boundary_id")
        for table in (self.segments, self.events):
            for row in table.itertuples():
                if (
                    row.left_boundary not in edges.index
                    or row.right_boundary not in edges.index
                ):
                    raise ValueError("unknown event/segment boundary")
                left, right = (
                    edges.loc[row.left_boundary],
                    edges.loc[row.right_boundary],
                )
                if (
                    row.start != left.coordinate
                    or row.end != right.coordinate
                    or row.chromosome != left.chromosome
                    or row.chromosome != right.chromosome
                    or not row.start < row.end
                ):
                    raise ValueError(
                        "event/segment coordinates disagree with boundaries"
                    )
        expected = [(e, barcode) for e in self.events.event_id for barcode in barcodes]
        if list(zip(self.assignments.event_id, self.assignments.barcode)) != expected:
            raise ValueError("event-assignment axes disagree with evidence")
        values = self.assignments.event_probability.to_numpy(dtype=float)
        if np.any(~np.isfinite(values)) or np.any((values < 0) | (values > 1)):
            raise ValueError("invalid conditional event probabilities")
        if self.state_evidence is not None:
            if (
                not isinstance(self.state_evidence, RegionStateEvidence)
                or self.state_evidence.barcodes != barcodes
            ):
                raise ValueError("segment state evidence disagrees with barcode axis")
            labels = tuple(
                dict.fromkeys(state_label(s, dual=dual) for s in self.model.states)
            )
            if self.state_evidence.state_labels != labels:
                raise ValueError("segment state evidence disagrees with model states")
            if len(self.state_evidence.starts) != len(self.segments):
                raise ValueError("segment state evidence disagrees with segment count")
            cached_key = getattr(self.state_evidence, "context_key", None)
            if cached_key is not None and self.prepared is not None:
                expected_key = region_evidence_context_key(
                    self.prepared,
                    self.parameters,
                    self.model,
                    self.metadata,
                    shared_phase=self.shared_phase,
                    phase_paths=self.phase_paths,
                )
                if cached_key != expected_key:
                    object.__setattr__(self, "state_evidence", None)

    @property
    def barcodes(self):
        return (
            self.prepared.bundle.barcodes
            if self.prepared is not None
            else self._barcodes
        )

    @property
    def barcode_cell_counts(self):
        if self.prepared is not None:
            b = self.prepared.bundle
            return np.bincount(b.membership, minlength=len(b.barcodes))
        return np.array(self._barcode_cell_counts, dtype=np.int64, copy=True)

    @property
    def barcode_ids(self) -> tuple[str, ...]:
        """Deterministic short barcode IDs (B1..BN) ordered by (-cells, barcode)."""
        return short_barcode_ids(self.barcodes, self.barcode_cell_counts)

    @property
    def grid(self):
        return self.prepared.bundle.grid if self.prepared is not None else self._grid

    @property
    def gene_markers(self):
        if self.prepared is not None:
            return self.prepared.bundle.gene_markers
        if self._gene_markers is not None:
            return self._gene_markers
        return np.arange(len(self.grid), dtype=np.int64)

    @property
    def gene_ids(self) -> tuple[str, ...] | None:
        if self.prepared is not None:
            return self.prepared.bundle.gene_ids
        return self._gene_ids

    @property
    def classes(self):
        return class_probabilities(self.probabilities, self.model)

    @property
    def copy_number_probabilities(self):
        return copy_number_probabilities(self.probabilities, self.model)

    @property
    def haplotype_copy_numbers(self):
        if self.kind != "dual":
            raise AttributeError("counts calls do not have haplotype copy numbers")
        return tuple((state.h1, state.h2) for state in self.model.states)

    def assess_regions(self):
        """One shared state versus between-barcode differences per segment."""
        cached = self.state_evidence
        if cached is not None:
            cached_key = getattr(cached, "context_key", None)
            if cached_key is not None and self.prepared is not None:
                expected_key = region_evidence_context_key(
                    self.prepared,
                    self.parameters,
                    self.model,
                    self.metadata,
                    shared_phase=self.shared_phase,
                    phase_paths=self.phase_paths,
                )
                if cached_key != expected_key:
                    cached = None
        if cached is None:
            self._require_prepared("assess_regions")
            object.__setattr__(self, "state_evidence", assess_region_states(self))
        return self.state_evidence

    def region_status_table(self):
        return self.assess_regions().metrics_table()

    def region_mask(self, *, region_filter="supported"):
        validate_region_filter(region_filter)
        if region_filter == "all":
            return self.assessed.copy()
        return self.assessed & self.assess_regions().marker_mask(
            len(self.assessed), region_filter=region_filter
        )

    @property
    def sex_provenance(self) -> SexProvenance | None:
        meta_sex = SexProvenance.from_dict(self.metadata.get("sex"))
        if meta_sex is not None:
            return meta_sex
        if isinstance(self.prepared, PreparedEvidence):
            return self.prepared.sex_provenance
        if self.prepared is not None:
            return SexProvenance.from_dict(
                getattr(self.prepared, "provenance", {}).get("sex")
                if isinstance(getattr(self.prepared, "provenance", None), dict)
                else None
            )
        return None

    @property
    def sex_karyotype(self) -> str | None:
        sp = self.sex_provenance
        return sp.karyotype if sp is not None else None

    def _resolved_sex_karyotype(self) -> str | None:
        return self.sex_karyotype

    def barcode_cn_table(self):
        from ..core.haploid import (
            haploid_state_physical_cns,
            is_haploid_sex_region,
        )

        b = self._require_prepared("barcode_cn_table").bundle
        ix = b.gene_markers
        ploidy = int(self.model.baseline_ploidy)
        dip_cn = np.asarray([s.total_cn for s in self.model.states], dtype=float)
        cn = self.probabilities[:, ix] @ dip_cn
        if ploidy == 2 and len(ix):
            karyotype = self._resolved_sex_karyotype()
            g_chrom = np.asarray(b.grid.chrom)[ix]
            g_start = (
                np.asarray(b.gene_starts, dtype=float)
                if b.gene_starts is not None
                else np.asarray(b.grid.start, dtype=float)[ix]
            )
            g_end = (
                np.asarray(b.gene_ends, dtype=float)
                if b.gene_ends is not None
                else np.asarray(b.grid.end, dtype=float)[ix]
            )
            is_hap = np.array(
                [
                    is_haploid_sex_region(
                        str(c),
                        float(s),
                        float(e),
                        karyotype
                        if karyotype is not None
                        else ("XY" if str(c) in ("chrY", "Y") else None),
                        baseline_ploidy=2,
                        genome=self.genome,
                    )
                    for c, s, e in zip(g_chrom, g_start, g_end)
                ],
                dtype=bool,
            )
            if np.any(is_hap):
                hap_cn = haploid_state_physical_cns(
                    self.model.states, baseline_ploidy=2
                )
                hap_pos = np.flatnonzero(is_hap)
                cn[:, hap_pos] = self.probabilities[:, ix[hap_pos]] @ hap_cn
        statuses = np.full(len(b.grid), "unassessed", dtype=object)
        evidence = self.assess_regions()
        for status, s in zip(
            evidence.metrics_table().status,
            self.segments.itertuples(),
        ):
            statuses[np.asarray(s.marker_indices, dtype=int)] = status
        info = np.full((len(b.barcodes), len(b.grid)), np.nan)
        for r, s in enumerate(self.segments.itertuples()):
            info[:, np.asarray(s.marker_indices, dtype=int)] = evidence.informativeness[
                :, r, None
            ]
        return pd.DataFrame(
            {
                "barcode": np.repeat(b.barcodes, len(ix)),
                "gene": np.tile(b.gene_ids, len(b.barcodes)),
                "region_status": np.tile(statuses[ix], len(b.barcodes)),
                "assessed": np.tile(self.assessed[ix], len(b.barcodes)),
                "expected_total_cn": cn.ravel(),
                "region_informativeness": info[:, ix].ravel(),
            }
        )

    def informativeness_table(self):
        from ..core.haploid import (
            aggregate_haploid_posterior,
            is_haploid_sex_region,
        )

        evidence = self.assess_regions()
        table = evidence.informativeness_table()
        keys = [state_label(s, dual=(self.kind == "dual")) for s in self.model.states]
        n_bc = len(self.barcodes)
        n_seg = len(self.segments)
        posterior = np.empty((n_bc, n_seg, len(evidence.state_labels)))
        ploidy = int(self.model.baseline_ploidy)
        karyotype = self._resolved_sex_karyotype()
        states_out = np.empty((n_bc, n_seg), dtype=object)
        support_out = np.empty((n_bc, n_seg), dtype=float)
        labels_arr = np.asarray(evidence.state_labels)
        for r, seg in enumerate(self.segments.itertuples()):
            p = self.probabilities[:, np.asarray(seg.marker_indices, dtype=int)].mean(
                axis=1
            )
            for s, label in enumerate(evidence.state_labels):
                posterior[:, r, s] = p[:, np.asarray(keys) == label].sum(-1)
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
                genome=self.genome,
            ):
                for b_idx in range(n_bc):
                    lbl, sup, _ = aggregate_haploid_posterior(
                        posterior[b_idx, r],
                        evidence.state_labels,
                        baseline_ploidy=ploidy,
                    )
                    states_out[b_idx, r] = lbl
                    support_out[b_idx, r] = sup
            else:
                states_out[:, r] = labels_arr[posterior[:, r].argmax(-1)]
                support_out[:, r] = posterior[:, r].max(-1)
        table["posterior_state"] = states_out.ravel()
        table["posterior_support"] = support_out.ravel()
        return table

    def plot_informativeness(self):
        from ..plotting.informativeness_plotting import plot_informativeness

        return plot_informativeness(self.assess_regions(), calls=self)

    def region_genes_table(self, genes, *, region_filter="all"):
        from ..output import region_genes

        return region_genes(self, genes, region_filter=region_filter)

    def gene_cn_table(self, genes, *, region_filter="all"):
        from ..core.haploid import (
            haploid_state_physical_cns,
            is_haploid_sex_region,
        )

        mapping = self.region_genes_table(genes, region_filter=region_filter)
        table = self.informativeness_table()
        ploidy = int(self.model.baseline_ploidy)
        karyotype = self._resolved_sex_karyotype()
        cn = np.asarray([state.total_cn for state in self.model.states], dtype=float)
        hap_cn = haploid_state_physical_cns(self.model.states, baseline_ploidy=ploidy)
        expected = np.empty((len(self.barcodes), len(self.segments)))
        for r, seg in enumerate(self.segments.itertuples()):
            eff_k = (
                karyotype
                if karyotype is not None
                else ("XY" if str(seg.chromosome) in ("chrY", "Y") else None)
            )
            seg_cn = (
                hap_cn
                if is_haploid_sex_region(
                    str(seg.chromosome),
                    float(seg.start),
                    float(seg.end),
                    eff_k,
                    baseline_ploidy=ploidy,
                    genome=self.genome,
                )
                else cn
            )
            expected[:, r] = (
                self.probabilities[:, np.asarray(seg.marker_indices, dtype=int)].mean(
                    axis=1
                )
                @ seg_cn
            )
        table["regional_expected_total_cn"] = expected.ravel()
        table["region_id"] = table.region_id.astype(object)
        return table.merge(
            mapping.drop(columns="chromosome"),
            on="region_id",
            how="inner",
            validate="many_to_many",
        )

    def plot_summary(
        self,
        *,
        region_filter="supported",
        cn_palette="simple",
        cn_opacity="posterior",
        regions_only=True,
        show_labels=False,
    ):
        from ..plotting.stage_plotting import plot_boundary_summary

        return plot_boundary_summary(
            self,
            region_filter=region_filter,
            cn_palette=cn_palette,
            cn_opacity=cn_opacity,
            regions_only=regions_only,
            show_labels=show_labels,
        )

    def boundaries_table(self):
        return self.boundaries.copy(deep=True)

    def events_table(self):
        return self.events.copy(deep=True)

    def assignments_table(self):
        return self.assignments.copy(deep=True)

    def save(
        self,
        out,
        *,
        write_profiles=False,
        write_informativeness=True,
        snapshot=True,
    ):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
        self.assess_regions().metrics_table().to_csv(
            out / "region_evidence.tsv", sep="\t", index=False
        )
        np.savez_compressed(
            out / "posterior.npz",
            probabilities=self.probabilities,
            assessed=self.assessed,
            barcodes=self.barcodes,
        )
        if self.prepared is not None:
            self.barcode_cn_table().to_csv(
                out / "barcode_cn.tsv.gz",
                sep="\t",
                index=False,
                compression="gzip",
            )
        if write_informativeness:
            self.informativeness_table().to_csv(
                out / "informativeness.tsv", sep="\t", index=False
            )
        for name in TABLE_COLUMNS:
            table = getattr(self, name)
            if name == "profiles":
                if write_profiles and not table.empty:
                    table.to_csv(
                        out / "profiles.tsv.gz",
                        sep="\t",
                        index=False,
                        compression="gzip",
                    )
                continue
            _format_table_for_tsv(name, table).to_csv(
                out / f"{name}.tsv", sep="\t", index=False
            )
        if snapshot:
            write_snapshot(self, out / "snapshot", "shared_boundaries")
        return out


def _make_group_local_scorer(search, cuts, groups):
    """Build a memoized segment log-likelihood scorer pooled over ``groups``."""
    cache = {}

    def _local_scores(a: int, z: int):
        key = (a, z)
        cached = cache.get(key)
        if cached is not None:
            return cached
        raw = search.scorer.local_evidence(cuts[a], cuts[z])
        res = np.stack(
            [
                logsumexp(
                    raw[:, ids] + np.log(search.prior[ids] / search.prior[ids].sum()),
                    axis=1,
                )
                for ids in groups
            ],
            axis=1,
        )
        cache[key] = res
        return res

    return _local_scores


def _build_boundary_and_profile_rows(
    ids,
    coordinates,
    cuts,
    m_cuts,
    resolved_interior,
    block_id: str,
    chromosome,
    search,
    score: float,
    evidence,
    transition_fit,
    change_probabilities: np.ndarray,
    logo_info: dict,
    to_marker,
    gap_for,
    compute_profiles: bool,
    options,
):
    """Build boundary summary and local relocation profile rows for one block."""
    boundary_rows = []
    profile_rows = []
    for j, (bid, coordinate) in enumerate(zip(ids, coordinates)):
        if j in (0, len(cuts) - 1):
            boundary_rows.append(
                dict(
                    boundary_id=bid,
                    block=block_id,
                    chromosome=chromosome,
                    coordinate=coordinate,
                    kind="assessment_limit",
                    gap_start=coordinate,
                    gap_end=coordinate,
                    obs_gap_start=coordinate,
                    obs_gap_end=coordinate,
                    boundary_source="",
                    logo_status="",
                    support_intervals=(),
                    removal_gain=np.nan,
                    barcode_removal_log_bf=(),
                    reset_probability=np.nan,
                    barcode_change_probability=(),
                    removal_log_prior_gain=np.nan,
                    logo_removal_gain=np.nan,
                    dominant_flank_gene="",
                    dominant_flank_obs_fraction=np.nan,
                )
            )
            continue
        supported = []
        if compute_profiles:
            for candidate in range(cuts[j - 1] + 1, cuts[j + 1]):
                alternative = cuts[:j] + (candidate,) + cuts[j + 1 :]
                drop = score - search.score(alternative)
                m_cand = (
                    to_marker((candidate,))[0] if to_marker is not None else candidate
                )
                lo, hi = gap_for(candidate)
                keep = drop <= options.profile_drop + 1e-8
                profile_rows.append(
                    dict(
                        boundary_id=bid,
                        cut_index=m_cand,
                        gap_start=lo,
                        gap_end=hi,
                        score_drop=drop,
                        in_support=keep,
                    )
                )
                if keep:
                    if supported and lo <= supported[-1][1] + 1:
                        supported[-1] = (supported[-1][0], hi)
                    else:
                        supported.append((lo, hi))
        deleted = cuts[:j] + cuts[j + 1 :]
        lo, hi, _, obs_lo, obs_hi = resolved_interior[j - 1]
        logo = logo_info.get(j)
        boundary_rows.append(
            dict(
                boundary_id=bid,
                block=block_id,
                chromosome=chromosome,
                coordinate=coordinate,
                kind="inferred_change",
                gap_start=lo,
                gap_end=hi,
                obs_gap_start=obs_lo,
                obs_gap_end=obs_hi,
                boundary_source="",
                logo_status=(
                    str(logo.get("logo_status", "tested")) if logo is not None else ""
                ),
                support_intervals=tuple((int(a), int(b)) for a, b in supported),
                removal_gain=float(score - search.score(deleted)),
                barcode_removal_log_bf=tuple(
                    float(v) for v in (evidence - search.evidence(deleted))
                ),
                reset_probability=float(transition_fit.resets[j - 1]),
                barcode_change_probability=tuple(
                    float(v) for v in change_probabilities[:, j - 1]
                ),
                removal_log_prior_gain=float(
                    transition_fit.log_prior - search.transitions(deleted).log_prior
                ),
                logo_removal_gain=(
                    float(logo["logo_removal_gain"]) if logo is not None else np.nan
                ),
                dominant_flank_gene=(
                    str(logo["dominant_flank_gene"]) if logo is not None else ""
                ),
                dominant_flank_obs_fraction=(
                    float(logo["dominant_flank_obs_fraction"])
                    if logo is not None
                    else np.nan
                ),
            )
        )
    return boundary_rows, profile_rows


def _build_segment_rows_and_posteriors(
    data,
    model,
    ix,
    block_id: str,
    chromosome,
    coordinates,
    ids,
    cuts,
    m_cuts,
    p: np.ndarray,
    local_scores,
    n_state_groups: int,
):
    """Expand chain posteriors to markers and assemble segment rows + log likelihoods."""
    segment_rows = []
    marker_p = np.empty((len(data.group_ids), len(ix), len(model.states)))
    segment_ll = np.empty((len(data.group_ids), len(cuts) - 1, n_state_groups))
    for j, (ma, mz) in enumerate(zip(m_cuts, m_cuts[1:])):
        marker_p[:, ma:mz] = p[:, j, None]
        ll = local_scores(j, j + 1)
        segment_ll[:, j] = ll - ll.max(-1, keepdims=True)
        segment_rows.append(
            dict(
                segment_id=f"{block_id}.S{j + 1:03d}",
                block=block_id,
                chromosome=chromosome,
                start=coordinates[j],
                end=coordinates[j + 1],
                left_boundary=ids[j],
                right_boundary=ids[j + 1],
                marker_indices=tuple(map(int, ix[ma:mz])),
            )
        )
    return segment_rows, marker_p, segment_ll


def _build_event_and_assignment_rows(
    data,
    model,
    dual: bool,
    block_id: str,
    chromosome,
    coordinates,
    ids,
    cuts,
    chains,
    paths,
    configurations,
    state_groups,
    local_scores,
    search,
    options,
):
    """Pool haploid sex states when needed and extract maximal CN event/assignment rows."""
    # Maximal configuration runs; dual integrates homolog permutations just as
    # regional state reporting does, retaining e.g. 2+0 versus 1+1. On haploid
    # sex regions (chrY, XY/X0 chrX_nonPAR), pool internal states by physical
    # haploid copy number so events report physical CN (0, 2, 3) and aggregate
    # carrier support across equivalent internal states (e.g. 0+0 and 1+0 -> 0).
    from ..core.haploid import haploid_physical_cn, is_haploid_sex_region

    karyotype = getattr(data, "sex_karyotype", None)
    eff_k = (
        karyotype
        if karyotype is not None
        else ("XY" if str(chromosome) in ("chrY", "Y") else None)
    )
    block_is_hap = is_haploid_sex_region(
        str(chromosome),
        float(coordinates[0]),
        float(coordinates[-1]),
        eff_k,
        baseline_ploidy=int(model.baseline_ploidy),
        genome=getattr(data, "genome", DEFAULT_GENOME),
    )
    if block_is_hap:
        ev_keys = [
            (
                haploid_physical_cn(
                    int(s.total_cn), baseline_ploidy=int(model.baseline_ploidy)
                ),
            )
            for s in model.states
        ]
        ev_configs = list(dict.fromkeys(ev_keys))
        ev_state_groups = [
            np.flatnonzero([key == c for key in ev_keys]) for c in ev_configs
        ]
        ev_state_map = np.array([ev_configs.index(key) for key in ev_keys])
        ev_paths = np.array([ev_state_map[chain.path] for chain in chains])
        ev_local_scores = _make_group_local_scorer(search, cuts, ev_state_groups)
    else:
        ev_configs = configurations
        ev_state_groups = state_groups
        ev_paths = paths
        ev_local_scores = local_scores

    candidates = set()
    for barcode, path in enumerate(ev_paths):
        bounds = np.r_[0, np.flatnonzero(np.diff(path)) + 1, len(path)]
        for a, z in zip(bounds, bounds[1:]):
            state = int(path[a])
            if block_is_hap:
                if ev_configs[state][0] == 1:
                    continue
            else:
                representative = ev_state_groups[state][0]
                if (
                    model.state_classes[representative] == 0
                    if dual
                    else model.states[representative].total_cn == model.baseline_ploidy
                ):
                    continue
            ll = ev_local_scores(a, z)[barcode]
            if ll[state] > np.delete(ll, state).max():
                candidates.add((int(a), int(z), state))

    event_rows = []
    assignment_rows = []
    for j, (a, z, state) in enumerate(sorted(candidates)):
        event_id = f"{block_id}.E{j + 1:03d}"
        assignments = []
        likelihoods = ev_local_scores(a, z)
        for barcode, chain in enumerate(chains):
            probability = chain.event_probability(a, z, ev_state_groups[state])
            ll = likelihoods[barcode]
            margin = float(ll[state] - np.delete(ll, state).max())
            status = (
                "present"
                if probability >= options.min_state_probability
                and margin >= np.log(options.min_state_bf)
                else "absent"
                if margin <= -np.log(options.min_state_bf)
                else "unresolved"
            )
            assignments.append(
                dict(
                    event_id=event_id,
                    barcode=data.group_ids[barcode],
                    event_probability=probability,
                    local_log_bf_vs_best_other=margin,
                    status=status,
                )
            )
        carriers = tuple(r["barcode"] for r in assignments if r["status"] == "present")
        assignment_rows.extend(assignments)
        event_rows.append(
            dict(
                event_id=event_id,
                block=block_id,
                chromosome=chromosome,
                start=coordinates[a],
                end=coordinates[z],
                copy_number=sum(ev_configs[state]),
                state_label="+".join(map(str, ev_configs[state])),
                major_copy_number=(
                    ev_configs[state][0] if (dual and not block_is_hap) else None
                ),
                minor_copy_number=(
                    ev_configs[state][1] if (dual and not block_is_hap) else None
                ),
                left_boundary=ids[a],
                right_boundary=ids[z],
                left_censored=a == 0,
                right_censored=z == len(cuts) - 1,
                carriers=carriers,
                carrier_count=len(carriers),
                sharing="all_barcodes"
                if len(carriers) == len(data.group_ids)
                else "shared"
                if len(carriers) > 1
                else "single_barcode"
                if carriers
                else "unresolved",
            )
        )
    return event_rows, assignment_rows


def _build_search_trace_rows(
    trace,
    search,
    cuts,
    block_id: str,
    converged: bool,
    logo_pruning_completed: bool,
    to_marker,
    options,
) -> list[dict]:
    """Serialize search move trace rows and convergence diagnostics for one block."""
    search_rows = []
    for row in trace:
        fitted = search.transitions(row["cuts"])
        raw_cuts = to_marker(row["cuts"]) if to_marker is not None else row["cuts"]
        row_out = {**row, "cuts": tuple(int(c) for c in raw_cuts)}
        search_rows.append(
            dict(
                block=block_id,
                **row_out,
                converged=converged,
                logo_pruning_completed=bool(logo_pruning_completed),
                boundary_limit_reached=len(cuts) - 2 >= options.max_boundaries,
                configurations_scored=len(search.cache),
                configurations_bounded=len(search.bound_cache),
                configurations_pruned=len(search.pruned),
                paired_search_exhaustive=search.n - 1 <= options.pair_candidates,
                reset_probabilities=tuple(float(v) for v in fitted.resets),
                transition_log_prior=float(fitted.log_prior),
                transition_fit_converged=fitted.converged,
                transition_fit_iterations=fitted.iterations,
                all_transition_fits_converged=all(
                    t.converged for t in search.transition_cache.values()
                ),
            )
        )
    return search_rows


def build_block_tables(
    data,
    model,
    ix,
    block,
    search,
    cuts,
    trace,
    converged,
    *,
    compute_profiles=True,
    logo_info=None,
    logo_pruning_completed=False,
    fixed_cut_specs=None,
):
    from .shared_boundaries import _cut_gap

    options = search.options
    grid = data.grid
    chromosome = grid.chrom[ix[0]]
    block_id = f"D{block + 1:03d}"
    to_marker = getattr(search.scorer, "marker_cuts", None)
    m_cuts = to_marker(cuts) if to_marker is not None else tuple(int(c) for c in cuts)
    cut_gap_fn = getattr(search.scorer, "cut_gap", None)
    raw_gap_fn = getattr(search.scorer, "raw_cut_gap", None)

    def _gap_for(c):
        if cut_gap_fn is not None:
            return cut_gap_fn(grid, ix, c)
        return _cut_gap(grid, ix, c)

    def _raw_gap_for(c, m_c):
        if raw_gap_fn is not None:
            return raw_gap_fn(grid, ix, c)
        return _cut_gap(grid, ix, m_c)

    def _resolved_cut(c, m_c):
        obs_lo, obs_hi = _raw_gap_for(c, m_c)
        spec = fixed_cut_specs.get(c) if fixed_cut_specs is not None else None
        if spec is not None:
            coord_in, g_lo_in, g_hi_in = spec
            lo = max(obs_lo, int(g_lo_in))
            hi = min(obs_hi, int(g_hi_in))
            if lo <= hi:
                coord = int(coord_in) if lo <= int(coord_in) <= hi else (lo + hi) // 2
                return lo, hi, coord, obs_lo, obs_hi
            return obs_lo, obs_hi, (obs_lo + obs_hi) // 2, obs_lo, obs_hi
        lo, hi = _gap_for(c)
        return lo, hi, (lo + hi) // 2, obs_lo, obs_hi

    resolved_interior = [
        _resolved_cut(cut, m_cut) for cut, m_cut in zip(cuts[1:-1], m_cuts[1:-1])
    ]
    ids = [f"{block_id}.B{j:03d}" for j in range(len(cuts))]
    coordinates = (
        [int(grid.start[ix[0]] - 1)]
        + [item[2] for item in resolved_interior]
        + [int(grid.end[ix[-1]])]
    )
    score = search.score(cuts)
    evidence = search.evidence(cuts)
    transition_fit = search.transitions(cuts)
    if logo_info is None:
        logo_fn = getattr(search.scorer, "cut_logo_sensitivity", None)
        logo_info = logo_fn(cuts, options) if logo_fn is not None else {}
    # Profiles retain exact fitted scores even for positions bounded out of
    # the search. Reuse cached candidates and parallelize the remaining fits.
    if compute_profiles:
        search.score_many(
            cuts[:j] + (candidate,) + cuts[j + 1 :]
            for j in range(1, len(cuts) - 1)
            for candidate in range(cuts[j - 1] + 1, cuts[j + 1])
        )
    chains = search.scorer.chains(cuts, transition_fit.resets)
    change_probabilities = np.array([chain.change_probability() for chain in chains])

    boundary_rows, profile_rows = _build_boundary_and_profile_rows(
        ids,
        coordinates,
        cuts,
        m_cuts,
        resolved_interior,
        block_id,
        chromosome,
        search,
        score,
        evidence,
        transition_fit,
        change_probabilities,
        logo_info,
        to_marker,
        _gap_for,
        compute_profiles,
        options,
    )

    dual = isinstance(model, HaplotypeCNModel)
    state_labels, state_groups = _state_configuration_groups(model, dual)
    configurations = [tuple(map(int, lbl.split("+"))) for lbl in state_labels]
    state_map = np.empty(len(model.states), dtype=int)
    for g_idx, g_ids in enumerate(state_groups):
        state_map[g_ids] = g_idx
    paths = np.array([state_map[chain.path] for chain in chains])
    p = np.stack([chain.probabilities for chain in chains])
    local_scores = _make_group_local_scorer(search, cuts, state_groups)

    segment_rows, marker_p, segment_ll = _build_segment_rows_and_posteriors(
        data,
        model,
        ix,
        block_id,
        chromosome,
        coordinates,
        ids,
        cuts,
        m_cuts,
        p,
        local_scores,
        len(state_groups),
    )
    event_rows, assignment_rows = _build_event_and_assignment_rows(
        data,
        model,
        dual,
        block_id,
        chromosome,
        coordinates,
        ids,
        cuts,
        chains,
        paths,
        configurations,
        state_groups,
        local_scores,
        search,
        options,
    )
    search_rows = _build_search_trace_rows(
        trace,
        search,
        cuts,
        block_id,
        converged,
        logo_pruning_completed,
        to_marker,
        options,
    )
    rows = {
        "boundaries": boundary_rows,
        "profiles": profile_rows,
        "segments": segment_rows,
        "events": event_rows,
        "assignments": assignment_rows,
        "search": search_rows,
    }
    return rows, marker_p, segment_ll
