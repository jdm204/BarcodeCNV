"""Compatibility names for saved counts boundary results."""

from .shared_boundary_result import (
    OPTIONAL_TABLE_COLUMNS as OPTIONAL_TABLE_COLUMNS,
)
from .shared_boundary_result import (
    TABLE_COLUMNS as TABLE_COLUMNS,
)
from .shared_boundary_result import SharedBoundaryResult
from .shared_boundary_result import (
    _event_probability as _event_probability,
)
from .shared_boundary_result import (
    build_block_tables as build_block_tables,
)

CountBoundaryResult = SharedBoundaryResult
