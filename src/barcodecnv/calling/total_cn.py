"""Total-copy models: no allele configurations or phase states."""

from dataclasses import dataclass

import numpy as np

from .model import CNVModel


@dataclass(frozen=True)
class CopyState:
    total_cn: int


@dataclass(frozen=True)
class TotalCNModel(CNVModel):
    """Family requiring counts evidence and fitting total copy number only."""

    def __post_init__(self):
        if (
            isinstance(self.baseline_ploidy, (bool, np.bool_))
            or self.baseline_ploidy not in (2, 3, 4)
            or self.depth_family not in ("nb", "pln")
            or not np.isfinite(self.correlation_length_bp)
            or self.correlation_length_bp <= 0
            or not 0 < self.baseline_probability < 1
        ):
            raise ValueError(
                "invalid total-CN model configuration (baseline_ploidy: 2, 3 or 4)"
            )

    @property
    def evidence_kind(self):
        return "counts"

    @property
    def initial(self):
        values = np.full(
            len(self.states), (1 - self.baseline_probability) / (len(self.states) - 1)
        )
        values[self.copy_numbers.index(self.baseline_ploidy)] = (
            self.baseline_probability
        )
        return values

    @property
    def class_names(self):
        return ("diploid" if self.baseline_ploidy == 2 else "baseline", "gain", "loss")

    @property
    def class_labels(self):
        return (f"Baseline (CN{self.baseline_ploidy})", "Gain", "Loss")

    @property
    def state_classes(self):
        return np.array(
            [
                0
                if s.total_cn == self.baseline_ploidy
                else 1
                if s.total_cn > self.baseline_ploidy
                else 2
                for s in self.states
            ]
        )

    def compile(self, data, *, depth_options):
        from .workspaces import TotalCNWorkspace

        if len(data.loci):
            raise ValueError(
                "total-CN models require counts evidence; select the counts component explicitly"
            )
        return TotalCNWorkspace(data, self, depth_options)


@dataclass(frozen=True)
class TotalCNModel3States(TotalCNModel):
    """One-copy loss, supplied baseline, and one-copy gain."""

    @property
    def states(self):
        return tuple(
            CopyState(c)
            for c in range(int(self.baseline_ploidy) - 1, int(self.baseline_ploidy) + 2)
        )


@dataclass(frozen=True)
class TotalCNModel6States(TotalCNModel):
    """Absolute CN0 through CN5; baseline is supplied, never estimated."""

    @property
    def states(self):
        return tuple(CopyState(c) for c in range(6))
