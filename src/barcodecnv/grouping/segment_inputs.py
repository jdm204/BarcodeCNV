"""One prepared pseudobulk and marker index shared by RNA and allele scoring."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..calling.depth_controls import DepthOptions
from ..calling.shared_boundary_result import SharedBoundaryResult
from ..core.cn_states import state_configuration_groups
from ..core.provenance import resolve_calls_sex_karyotype
from ..io.data import PreparedCounts
from .reference_resolution import _depth_options_from_calls


@dataclass(frozen=True)
class SegmentInputs:
    """Rows and local marker coordinates follow the requested segment order."""

    calls: SharedBoundaryResult
    data: PreparedCounts
    depth_options: DepthOptions
    sex_karyotype: str | None
    rows: tuple[pd.Series, ...]
    markers: tuple[np.ndarray, ...]
    marker_to_segment: np.ndarray
    marker_to_local: np.ndarray
    labels: tuple[str, ...]
    state_groups: tuple[np.ndarray, ...]

    @classmethod
    def build(cls, calls, indices, threads, *, segment_rows=None):
        bundle = calls.prepared.bundle
        sex = resolve_calls_sex_karyotype(calls)
        data = bundle.prepared(sex_karyotype=sex, genome=getattr(calls, "genome", None))
        segments = calls.segments if segment_rows is None else segment_rows
        rows = tuple(segments.iloc[i] for i in indices)
        markers = tuple(np.asarray(row.marker_indices, dtype=int) for row in rows)
        segment = np.full(len(bundle.grid.start), -1, dtype=int)
        local = np.full_like(segment, -1)
        for r, ix in enumerate(markers):
            segment[ix] = r
            local[ix] = np.arange(len(ix), dtype=int)
        labels, groups = state_configuration_groups(calls.model, calls.kind == "dual")
        return cls(
            calls,
            data,
            _depth_options_from_calls(calls, threads),
            sex,
            rows,
            markers,
            segment,
            local,
            labels,
            tuple(groups),
        )
