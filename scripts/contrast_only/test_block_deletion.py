"""Check evidence grouping and leave-one-unit scores against direct phase integration."""

import numpy as np
from ase_state_sensitivity import integrated
from check_block_deletion import marker_blocks, omitted_alleles

from barcodecnv.phase_paths import compress_phase


def test_gene_and_shared_cell_units():
    positions = np.array([1, 6, 8, 11, 20, 24, 29, 50])
    spans = (np.array([10]), np.array([21]))
    cells = {0: [2], 1: [3], 2: [2], 3: [2], 5: [2], 6: [3], 7: [3]}
    np.testing.assert_array_equal(
        marker_blocks(positions, spans, cells, 10), [0, 0, 0, 1, 1, 2, 3, 4]
    )


def test_every_omission_matches_reintegrating_retained_sites():
    rng = np.random.default_rng(104)
    states, sites, bins = 4, 11, 32
    emissions = rng.normal(size=(sites, states, 2))
    alternative = rng.normal(size=(sites, bins, 2))
    phase = np.log(rng.dirichlet([1, 1], size=(sites, 2)))
    initial = np.log([0.8, 0.2])
    hosts = np.array([-1, -1, 1, 1, 1, 2, 2, -1, 3, 3, -1])
    units = np.array([0, 0, 1, 1, 1, 1, 1, 2, 3, 3, 4])
    full, omitted = omitted_alleles(
        emissions, alternative, hosts, phase, initial, units, 6
    )
    for unit in range(len(omitted)):
        keep = np.flatnonzero(units != unit)
        transitions = compress_phase(phase, np.r_[0, keep + 1])
        _, expected = integrated(
            emissions[keep], alternative[keep], hosts[keep], transitions, initial, 0.03
        )
        np.testing.assert_allclose(omitted[unit], expected, atol=1e-12)
    np.testing.assert_allclose(full, omitted[5])
