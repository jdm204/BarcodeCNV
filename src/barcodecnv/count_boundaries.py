"""Compatibility entry point for the former counts boundary prototype.

All search and result construction now live in the unified shared engine.
"""

from dataclasses import dataclass

from .depth_controls import DepthOptions
from .evidence import PreparedCountsEvidence
from .fitting import FitOptions
from .shared_boundaries import (
    SharedBoundaryOptions,
    fit_shared_boundaries,
)
from .shared_boundaries import (
    _BoundarySearch as _BoundarySearch,
)
from .shared_boundaries import (
    _engine as _engine,
)
from .shared_boundaries import (
    _prefix as _prefix,
)
from .shared_boundaries import (
    _state_evidence as _state_evidence,
)


@dataclass(frozen=True)
class CountBoundaryOptions(SharedBoundaryOptions):
    """Compatibility settings: retain fixed strengths and centromere splitting.

    New code should use SharedBoundaryOptions, which learns strengths by default.
    """

    learn_reset_probabilities: bool = False
    centromere_policy: str = "split"


def fit_count_boundaries(
    prepared,
    *,
    reference=None,
    model=None,
    parameters=None,
    regions=None,
    options=None,
    depth_options=DepthOptions(),
    fit_options=FitOptions(),
    out=None,
):
    """Delegate prepared counts to the shared engine, preserving old defaults."""
    if not isinstance(prepared, PreparedCountsEvidence):
        raise TypeError("fit_count_boundaries requires PreparedCountsEvidence")
    return fit_shared_boundaries(
        prepared,
        reference=reference,
        model=model,
        parameters=parameters,
        regions=regions,
        options=CountBoundaryOptions() if options is None else options,
        depth_options=depth_options,
        fit_options=fit_options,
        out=out,
    )
