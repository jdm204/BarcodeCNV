"""Stored barcode-association signal results; inference stages live in stages.py."""

import json
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


def write_signal(out, result):
    """Write signal JSON, null permutation table, and diagnostic plot."""
    from ..plotting.plotting import plot_signal

    values = result.to_dict()
    null = values.pop("null_scores")
    (out / "signal.json").write_text(
        json.dumps(values, indent=2, allow_nan=False) + "\n"
    )
    pd.DataFrame(null, columns=["joint", "depth", "allele"]).to_csv(
        out / "signal_null.csv", index=False
    )
    plot_signal(result, out / "signal.png")


@dataclass(frozen=True)
class SignalScores:
    """Observed statistics; only joint receives a calibrated permutation p-value."""

    joint: float
    depth: float
    allele: float


@dataclass(repr=False)
class SignalResult:
    """Stored barcode association test, with inspectable fields, plot and save.

    null_scores columns are joint, depth, allele; null_table() labels them.
    pvalue is None when there is only one barcode and the test is unassessable.
    """

    status: str
    pvalue: float | None
    scores: SignalScores
    null_scores: np.ndarray
    excess_over_null_median: float | None
    bin_width_bp: int
    permutations: int
    seed: int
    barcode_sizes: list[int]
    metadata: dict = field(default_factory=dict)
    output_directory: Path | None = None

    def __post_init__(self):
        self.null_scores = np.array(self.null_scores, copy=True)
        self.null_scores.flags.writeable = False
        self.barcode_sizes = list(self.barcode_sizes)
        self.metadata = deepcopy(self.metadata)

    def __repr__(self):
        return f"SignalResult(status={self.status!r}, pvalue={self.pvalue!r}, permutations={self.permutations})"

    def to_dict(self):
        """Return a copy of diagnostic values for serialization."""
        values = asdict(self)
        values.pop("metadata")
        values.pop("output_directory")
        return values

    def null_table(self) -> pd.DataFrame:
        """Permutation statistics with named columns, in permutation order."""
        return pd.DataFrame(
            self.null_scores.copy(), columns=["joint", "depth", "allele"]
        )

    def plot(self):
        """Return an open diagnostic Figure without rerunning permutations."""
        from ..plotting.plotting import plot_signal

        return plot_signal(self)

    def save(self, out) -> Path:
        """Save the diagnostic, null table and plot to a new directory."""
        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
        metadata = dict(self.metadata)
        try:
            write_signal(out, self)
            metadata["status"] = "complete"
        except Exception as error:
            metadata.update(status="failed", error=str(error))
            raise
        finally:
            (out / "run.json").write_text(
                json.dumps(metadata, indent=2, allow_nan=False) + "\n"
            )
        self.output_directory = out
        return out
