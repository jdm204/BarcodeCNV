"""Explicit allele preparation conventions shared by Python and CLI entry points."""

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class AlleleCountingOptions:
    """BAM evidence settings. Site support counts distinct (cell, UMI) pairs.

    Length refers to aligned M/=/X bases for counts and query sequence
    length for physical patterns. MAPQ applies to both.
    """

    cell_tag: str = field(
        default="CB",
        metadata={"help": "SAM tag for corrected cell barcodes (default: %(default)s)"},
    )
    umi_tag: str = field(
        default="UB",
        metadata={"help": "SAM tag for corrected UMIs (default: %(default)s)"},
    )
    min_mapq: int = field(
        default=20,
        metadata={
            "help": "minimum mapping quality for counts and read patterns (default: %(default)s)"
        },
    )
    min_read_length: int = field(
        default=30,
        metadata={
            "help": "minimum aligned bases for counts and query bases for read patterns (default: %(default)s)"
        },
    )
    min_site_umis: int = field(
        default=2,
        metadata={
            "help": "minimum distinct cell and UMI pairs at a site, including other bases (default: %(default)s)"
        },
    )

    def __post_init__(self):
        for name in ("cell_tag", "umi_tag"):
            tag = getattr(self, name)
            if not isinstance(tag, str) or not re.fullmatch(
                r"[A-Za-z][A-Za-z0-9]", tag
            ):
                raise ValueError(f"{name} must be a two-character SAM tag")
        if self.cell_tag == self.umi_tag:
            raise ValueError("cell_tag and umi_tag must differ")
        for name, minimum in (
            ("min_mapq", 0),
            ("min_read_length", 0),
            ("min_site_umis", 1),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.min_mapq > 255:
            raise ValueError("min_mapq must be <= 255")

    def counting_settings(self):
        """Record fixed scientific choices alongside the caller's settings."""
        return dict(
            cell_tag=self.cell_tag,
            umi_tag=self.umi_tag,
            min_mapq=self.min_mapq,
            min_read_length=self.min_read_length,
            min_site_umis=self.min_site_umis,
            exclude_flags=0x304,
            count_orphan=False,
            min_maf=0.0,
            max_depth=None,
            pattern_min_baseq=20,
            pattern_exclude_flags=0xB04,
        )


@dataclass(frozen=True)
class AllelePreparationOptions(AlleleCountingOptions):
    """UMI counting and single-donor phasing controls.

    Settings for native counting and Beagle 5.5 phasing.
    Imputation remains disabled. ``pooled_homo_alt_min_depth`` sets the minimum
    pooled UMI depth for homozygous phasing anchors (``0/0`` and ``1/1``).
    ``pooled_max_other_fraction`` caps the pooled non-REF/ALT base fraction
    ``OTH / (DP + OTH)`` (default ``0.01``; ``None`` disables), preventing
    high-depth SNPs from being dropped by rare sequencing errors while still
    excluding multi-allelic/paralogous sites; ``pooled_max_other`` provides an
    optional absolute ``OTH`` count cap (``None`` by default).
    ``beagle_error=None`` uses Beagle's built-in default unless ``beagle_em`` is
    enabled; EM is disabled by default because omitting uncertain/skewed scRNA
    sites inflates estimated switch/error parameters. ``beagle_retry_window_cm=None``
    disables the sparse-window retry.
    """

    pooled_min_het_af: float = 0.1
    pooled_homo_alt_min_depth: int = 10
    pooled_max_other: int | None = None
    pooled_max_other_fraction: float | None = 0.01
    beagle_burnin: int = 3
    beagle_iterations: int = 12
    beagle_phase_states: int = 280
    beagle_window_cm: float = 40.0
    beagle_retry_window_cm: float | None = 80.0
    beagle_window_markers: int = 4_000_000
    beagle_overlap_cm: float = 2.0
    beagle_ne: float = 100_000.0
    beagle_error: float | None = None  # Use Beagle's default unless overridden.
    beagle_em: bool = False

    def __post_init__(self):
        super().__post_init__()
        if (
            isinstance(self.pooled_homo_alt_min_depth, bool)
            or not isinstance(self.pooled_homo_alt_min_depth, int)
            or self.pooled_homo_alt_min_depth < 0
        ):
            raise ValueError("pooled_homo_alt_min_depth must be a nonnegative integer")
        if self.pooled_max_other is not None and (
            isinstance(self.pooled_max_other, bool)
            or not isinstance(self.pooled_max_other, int)
            or self.pooled_max_other < 0
        ):
            raise ValueError("pooled_max_other must be a nonnegative integer or None")
        if self.pooled_max_other_fraction is not None and (
            isinstance(self.pooled_max_other_fraction, bool)
            or not isinstance(self.pooled_max_other_fraction, (int, float))
            or not 0 <= self.pooled_max_other_fraction <= 1
        ):
            raise ValueError(
                "pooled_max_other_fraction must be finite and between 0 and 1, or None"
            )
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
