"""Regression controls for molecule counting and the one-bad-block null."""

import subprocess

import numpy as np
import pytest
from molecule_contrast import molecule_counts
from validate_joint_omission import designs, shuffles
from validate_joint_omission import test_design as permutation_p


def test_one_rna_molecule_contributes_to_only_one_site(tmp_path):
    sam = tmp_path / "reads.sam"
    header = "@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:1000\n"
    row = "r{}\t0\tchr1\t10\t60\t4M\t*\t0\t0\t{}\tIIII\tCB:Z:cell\tUB:Z:{}\n"
    sam.write_text(
        header
        + row.format(1, "AAAA", "one")
        + row.format(2, "AAAA", "one")
        + row.format(3, "TATT", "two")
    )
    bam = tmp_path / "reads.bam"
    subprocess.run(["samtools", "view", "-b", "-o", str(bam), str(sam)], check=True)
    subprocess.run(["samtools", "index", str(bam)], check=True)
    bases = {10: ("A", "T"), 13: ("A", "T")}
    for site_only in [True, False]:
        h, d, n = molecule_counts(
            bam, "chr1", bases, {10: 0, 13: 0}, {"cell": 0}, site_only
        )
        np.testing.assert_array_equal(h, [[1, 0]])
        np.testing.assert_array_equal(d, [[2, 0]])
        assert n == 0
        _, d, n = molecule_counts(
            bam, "chr1", bases, {10: 0, 13: 1}, {"cell": 0}, site_only
        )
        assert n == 2 and d.sum() == 0


@pytest.mark.parametrize("channel", [0, 1])
def test_distributed_effect_survives_and_single_block_effect_abstains(channel):
    n = 48
    focal = (np.arange(n) < 24).astype(float)
    strata = [np.arange(n)]
    perm = shuffles(strata, focal, 2047, np.random.default_rng(10))
    for width in (1, 4):
        informative = np.tile(focal[:, None], (1, width))
        channels = [np.zeros_like(informative), np.zeros_like(informative)]
        channels[channel] = informative
        x, h, w, _ = designs(*channels, focal, strata)
        p = permutation_p(x, h, w, perm, focal)
        assert p[0] < 0.01
        assert p.max() == 1 if width == 1 else p.max() < 0.01
