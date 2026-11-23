"""Bind the experiment's chr- and SNP-axis checked physical prior to both phase consumers."""

from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
from barcodecnv.discovery_data import DiscoveryData

from barcodecnv.model import HaplotypeCNModel

OUT = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def inputs():
    with h5py.File(OUT / "molecule-input.h5") as f:
        pos = f["snps/position"][:]
        chrom = f["grid/chrom"].asstr()[:][f["snps/marker"][:]]
    return np.load(OUT / "physical-transitions.npy", mmap_mode="r"), pos, chrom


def checked(loci, chrom):
    tr, pos, expected = inputs()
    if not np.array_equal(pos, loci.position) or not np.array_equal(expected, chrom):
        raise ValueError("physical prior and variant axes differ")
    return tr


def discovery_prior(self, ix):
    tr = checked(self.bundle.loci, self.locus_chrom)
    if len(ix) < 2 or np.all(np.diff(ix) == 1):
        return tr[ix[:-1]]
    from barcodecnv.phase_paths import compress_phase

    assert np.all(np.diff(ix) > 0) and np.all(
        self.locus_chrom[ix] == self.locus_chrom[ix[0]]
    )
    return compress_phase(tr, ix)


def model_prior(self, data):
    assert self.phase_switch_rate_per_cm == 1.0
    return checked(data.loci, np.asarray(data.grid.chrom)[data.loci.marker])


def install():
    DiscoveryData.phase_transitions = discovery_prior
    HaplotypeCNModel.phase_transitions = model_prior
