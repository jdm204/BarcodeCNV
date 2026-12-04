"""Explicit allele preparation conventions shared by Python and CLI entry points."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class AlleleCountingOptions:
    """Per-cell UMI counting controls, independent of genotype or phase fitting."""

    cell_tag: str = "CB"
    umi_tag: str = "UB"
    cellsnp_min_count: int = 2
    cellsnp_min_mapq: int = 20
    cellsnp_min_length: int = 30
    cellsnp_include_flags: int = 0
    cellsnp_exclude_flags: int = 772  # UNMAP | SECONDARY | QCFAIL (UMI counting)
    cellsnp_min_maf: float = 0.0
    cellsnp_max_pileup: int = 0
    cellsnp_max_depth: int = 0
    cellsnp_count_orphan: bool = False

    def __post_init__(self):
        for name in ("cell_tag", "umi_tag"):
            if not isinstance(getattr(self, name), str) or not re.fullmatch(
                r"[A-Za-z][A-Za-z0-9]", getattr(self, name)
            ):
                raise ValueError(f"{name} must be a two-character SAM tag")
        for name in (
            "cellsnp_max_pileup",
            "cellsnp_max_depth",
            "cellsnp_min_count",
            "cellsnp_min_mapq",
            "cellsnp_min_length",
            "cellsnp_include_flags",
            "cellsnp_exclude_flags",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.cellsnp_max_pileup != 0:
            raise ValueError(
                "cellsnp_max_pileup is unsupported by cellsnp-lite 1.2.3 (--maxPILEUP does not exist); use cellsnp_max_depth instead"
            )
        for name, maximum in (("cellsnp_min_maf", 0.5),):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0 <= value <= maximum
            ):
                raise ValueError(f"{name} must be finite and between 0 and {maximum}")
        if not isinstance(self.cellsnp_count_orphan, bool):
            raise ValueError("cellsnp_count_orphan must be boolean")


@dataclass(frozen=True)
class AllelePreparationOptions(AlleleCountingOptions):
    """UMI counting and single-donor phasing controls.

    Tool defaults are pinned to cellSNP-lite 1.2.3 and Beagle 5.5 conventions.
    Imputation remains disabled. ``beagle_error=None`` requests Beagle's
    data-dependent error estimate; ``beagle_em`` controls subsequent estimation
    of error and effective population size. ``beagle_retry_window_cm=None``
    disables the sparse-window retry.
    """

    pooled_min_het_af: float = 0.1
    pooled_homo_alt_min_depth: int = 10
    pooled_max_other: int = 0
    beagle_burnin: int = 3
    beagle_iterations: int = 12
    beagle_phase_states: int = 280
    beagle_window_cm: float = 40.0
    beagle_retry_window_cm: float | None = 80.0
    beagle_window_markers: int = 4_000_000
    beagle_overlap_cm: float = 2.0
    beagle_ne: float = 100_000.0
    beagle_error: float | None = None  # Beagle estimates this from the data.
    beagle_em: bool = True

    def __post_init__(self):
        super().__post_init__()
        for name in ("pooled_homo_alt_min_depth", "pooled_max_other"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if (
            isinstance(self.pooled_min_het_af, bool)
            or not isinstance(self.pooled_min_het_af, (int, float))
            or not 0 < self.pooled_min_het_af <= 0.5
        ):
            raise ValueError("pooled_min_het_af must be positive and at most 0.5")

        for name in (
            "beagle_burnin",
            "beagle_iterations",
            "beagle_phase_states",
            "beagle_window_markers",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("beagle_em",):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean")
        for name in ("beagle_window_cm", "beagle_ne"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (float, int))
                or not 0 < value < float("inf")
            ):
                raise ValueError(f"{name} must be finite and positive")
        for name in ("beagle_retry_window_cm", "beagle_overlap_cm", "beagle_error"):
            value = getattr(self, name)
            if value is None and name != "beagle_overlap_cm":
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (float, int))
                or not 0 <= value < float("inf")
            ):
                raise ValueError(f"{name} must be finite and nonnegative")
        if (
            self.beagle_retry_window_cm is not None
            and self.beagle_retry_window_cm <= self.beagle_window_cm
        ):
            raise ValueError(
                "beagle_retry_window_cm must exceed beagle_window_cm, or be None"
            )
        if self.beagle_overlap_cm >= self.beagle_window_cm:
            raise ValueError("beagle_overlap_cm must be smaller than beagle_window_cm")
        if self.beagle_error is not None and not 0 < self.beagle_error < 1:
            raise ValueError(
                "beagle_error must be between zero and one, or None for automatic estimation"
            )

    def beagle_arguments(self):
        """Explicit phasing settings; None error retains Beagle's data-dependent rule."""
        values = {
            "impute": "false",
            "burnin": self.beagle_burnin,
            "iterations": self.beagle_iterations,
            "phase-states": self.beagle_phase_states,
            "window-markers": self.beagle_window_markers,
            "overlap": self.beagle_overlap_cm,
            "ne": self.beagle_ne,
            "em": str(self.beagle_em).lower(),
        }
        if self.beagle_error is not None:
            values["err"] = self.beagle_error
        return [f"{key}={value}" for key, value in values.items()]


ALLELE_DEFAULTS = AllelePreparationOptions()
