"""Compatibility re-exports for clone-grouping result types.

Grouping orchestration and result classes now live in
``barcodecnv.grouping.grouping_result``; summary plotting lives in
``barcodecnv.plotting.stage_plotting.plot_boundary_summary``.
"""

from ..grouping.grouping_result import (
    CloneGroupingResult,
    CountsCloneGroupingResult,
    DualCloneGroupingResult,
)

__all__ = [
    "CloneGroupingResult",
    "CountsCloneGroupingResult",
    "DualCloneGroupingResult",
]
