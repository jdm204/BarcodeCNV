"""Production clone grouping (subclonal_mixture) and cohort partition options."""

from dataclasses import asdict, dataclass

import numpy as np

from .shared_boundary_result import SharedBoundaryResult
from .subclonal_mixture import SubclonalMixtureOptions, group_subclonal_mixture


def _integer(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class CloneProfileOptions:
    """Partition-search options used by the experimental native cohort APIs.

    The partition prior contributes log(alpha) per clone and
    size_prior_weight * logGamma(n) for a clone of n barcodes. The default
    half-strength size reward reduces merging pressure; weight 1 recovers the
    CRP prior. More groups are permitted without specifying K, including
    singleton clones. Search is bounded, not exhaustive.
    """

    alpha: float = 1.0
    size_prior_weight: float = 0.5
    seed: int = 7311
    restarts: int = 3
    max_passes: int = 100
    max_rounds: int = 30
    random_splits: int = 5
    tolerance: float = 1e-7
    cache_size: int = 100_000
    root_divergence: float | None = None

    def __post_init__(self):
        eta = self.root_divergence
        if eta is not None and (
            isinstance(eta, (bool, np.bool_))
            or not isinstance(eta, (int, float, np.integer, np.floating))
            or not np.isfinite(eta)
            or not 0 <= eta <= 1
        ):
            raise ValueError("root_divergence must be a probability or None")
        for name in ("alpha", "tolerance"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not np.isfinite(self.size_prior_weight) or self.size_prior_weight < 0:
            raise ValueError("size_prior_weight must be finite and nonnegative")
        for name in ("seed", "restarts", "random_splits"):
            _integer(name, getattr(self, name), 0)
        for name in ("max_passes", "max_rounds", "cache_size"):
            _integer(name, getattr(self, name), 1)


def group_clones(
    calls,
    *,
    options=None,
    genes=None,
    out=None,
):
    """Group shared-boundary calls into CN-consistent clones via subclonal_mixture.

    Evaluates all nuclear segments directly with bounded nuisance
    marginalization, an unrooted Felsenstein-1981 variational-Bayes clone tree
    (or optional flat state-sharing mixture), and prior-free leave-one-out
    leaf/clade placement. Group 0 denotes clade-placed or abstained barcodes.
    """
    if not isinstance(calls, SharedBoundaryResult):
        raise TypeError("group_clones requires SharedBoundaryResult")
    if options is None:
        options = SubclonalMixtureOptions()
    if not isinstance(options, SubclonalMixtureOptions):
        raise TypeError("group_clones requires SubclonalMixtureOptions")
    result = group_subclonal_mixture(calls, genes=genes, options=options)
    grouping = result.grouping
    grouping.metadata.update(
        method="subclonal_mixture",
        method_options=asdict(options),
        region_filter="all",
        grouping_scope="all_nuclear_segments",
        support_kind="unavailable",
    )
    if out is not None:
        grouping.save(out)
    return grouping
