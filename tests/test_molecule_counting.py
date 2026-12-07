"""Unit and integration tests for molecule-aware dual counting and physical phase."""

import shutil
import subprocess
from itertools import product

import numpy as np
import pytest
from _helpers import prepared_args
from _helpers import preprocessing_fixtures as fixtures
from scipy.special import logsumexp

from barcodecnv import api
from barcodecnv.io.bundle import read_bundle
from barcodecnv.prep.measured_alleles import MeasuredAlleles
from barcodecnv.prep.molecule_counting import (
    PHYSICAL_PHASE_ERROR,
    apply_molecule_counting,
    collapse_molecule_counts,
    condition_phase_transitions,
    eliminate,
    records_for_key,
    witnessed_pattern,
)
from barcodecnv.prep.preprocessing import main as preprocess_main
from barcodecnv.prep.preprocessing_settings import AlleleCountingOptions
from barcodecnv.prep.read_patterns import collect_counted_patterns


def test_eliminate_matches_exact_enumeration():
    switch = np.array([0.003, 0.02, 0.4, 0.01])
    prior = np.log(np.stack((1.0 - switch, switch), axis=1))
    factors = [(((0, 0), (2, 0), (4, 1)), 3), (((1, 0), (3, 1)), 1)]
    posterior, width = eliminate(prior, factors)
    assert width >= 1

    bits = np.array(list(product([0, 1], repeat=5)))
    flips = bits[:, 1:] ^ bits[:, :-1]
    logw = prior[np.arange(4), flips].sum(axis=1)
    err = PHYSICAL_PHASE_ERROR
    for pat, count in factors:
        m = sum(bits[:, s] ^ a for s, a in pat)
        logw += count * np.log(
            (1.0 - err) ** (len(pat) - m) * err**m
            + err ** (len(pat) - m) * (1.0 - err) ** m
        )
    exact = [
        np.exp(logsumexp(logw[flips[:, i] == 1]) - logsumexp(logw)) for i in range(4)
    ]
    np.testing.assert_allclose(np.exp(posterior[:, 1]), exact, atol=1e-12)


def test_witnessed_pattern_removes_conflicts_and_breaks_ties_allele_blindly():
    eligible = {10: 0, 20: 1, 30: 2}
    # Site 10 conflicts across two alignments (allele 0 vs 1), so only site 20 survives.
    patterns = [[[10, 0], [20, 1]], [[10, 1]]]
    pat, distinct = witnessed_pattern(patterns, eligible)
    assert distinct == 2
    assert pat == ((1, 1),)

    # Two single-SNP alignments with equal length tie-break on leftmost locus index,
    # regardless of allele value.
    pat2, distinct2 = witnessed_pattern([[[30, 0]], [[20, 1]]], eligible)
    assert distinct2 == 2
    assert pat2 == ((1, 1),)


def test_records_for_key_disambiguates_disjoint_single_genes():
    disjoint = [
        ["chr1", "c1", "u1", "G1", [[[0, 0]]]],
        ["chr1", "c1", "u1", "G2", [[[1, 1]]]],
    ]
    assert len(records_for_key(disjoint)) == 2

    overlapping = [
        ["chr1", "c1", "u1", "G1", [[[0, 0], [1, 0]]]],
        ["chr1", "c1", "u1", "G2", [[[1, 1]]]],
    ]
    assert len(records_for_key(overlapping)) == 1

    ambiguous_gene = [
        ["chr1", "c1", "u1", "G1;G2", [[[0, 0]]]],
        ["chr1", "c1", "u1", "G3", [[[1, 1]]]],
    ]
    assert len(records_for_key(ambiguous_gene)) == 1


def test_condition_phase_transitions_flips_contradicted_beagle_link():
    chroms = ("chr1", "chr1", "chr2")
    cm = np.array([0.0, 0.01, 0.0])
    # 20 molecules directly linking locus 0 and locus 1 with opposite parity (0, 0)-(1, 1)
    links = {((0, 0), (1, 1)): 20}
    tr, audit = condition_phase_transitions(chroms, cm, links)
    assert tr.shape == (2, 2, 2)
    np.testing.assert_allclose(logsumexp(tr, axis=2), 0.0, atol=1e-12)
    # Strong same-read switch evidence flips locus 0 -> 1 to switch probability > 0.999
    assert np.exp(tr[0, 0, 1]) > 0.999
    # Chromosome boundary stays uniform 0.5
    assert np.exp(tr[1, 0, 1]) == pytest.approx(0.5)
    assert audit["switches_below_to_above_half"] == 1
    assert audit["molecules"] == 20


@pytest.mark.skipif(shutil.which("samtools") is None, reason="requires samtools")
def test_molecule_counting_and_physical_phase_end_to_end(tmp_path):
    counts, phase = fixtures(tmp_path)
    # In fixtures:
    # row 0 = chr1:100 A/G, phased GT=0|1 -> h1_is_alt=False (H1=A=0, H2=G=1)
    # row 1 = chr1:200 C/T, phased GT=1|0 -> h1_is_alt=True  (H1=T=1, H2=C=0)
    # Build 5 linked molecules in c1 spanning pos 100 (A=H1) and pos 200 (C=H2),
    # i.e. discordant parity (0, 0), (1, 1) relative to Beagle, plus 1 single-SNP
    # molecule at pos 200 (T=H1) in c2.
    sam = tmp_path / "reads.sam"
    header = "@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:1000\n"

    def record(name, pos, cigar, seq, qual, cell, umi, gene="g1"):
        return (
            "\t".join(
                map(
                    str,
                    [
                        name,
                        0,
                        "chr1",
                        pos,
                        60,
                        cigar,
                        "*",
                        0,
                        0,
                        seq,
                        qual,
                        f"XC:Z:{cell}",
                        f"XM:Z:{umi}",
                        f"GX:Z:{gene}",
                    ],
                )
            )
            + "\n"
        )

    lines = [header]
    for i in range(5):
        # Two PCR duplicates per UMI should still count as ONE molecule vote!
        rec = record(f"m{i}a", 100, "1M99N1M", "AC", "II", "c1", f"u{i}")
        dup = record(f"m{i}b", 100, "1M99N1M", "AC", "II", "c1", f"u{i}")
        lines.extend([rec, dup])
    lines.append(record("s0", 200, "1M", "T", "I", "c2", "u9"))
    sam.write_text("".join(lines))

    bam = tmp_path / "reads.bam"
    subprocess.run(["samtools", "view", "-b", "-o", str(bam), str(sam)], check=True)
    subprocess.run(["samtools", "index", str(bam)], check=True)

    opts = AlleleCountingOptions(cell_tag="XC", umi_tag="XM", cellsnp_min_length=1)
    collect_counted_patterns(
        counts, bam, counts / "cellSNP.samples.tsv", ["chr1"], opts, "samtools"
    )
    measured = MeasuredAlleles.from_cellsnp(counts, cell_ids=["c1", "c2"])
    derived = measured.derive(phase)
    h1, h2, links, audit = collapse_molecule_counts(measured, derived)
    # 5 linked molecules vote ONLY at leftmost anchor (row 0, c1, H1),
    # 1 single-SNP molecule votes at row 1 (c2, H1) -> 6 total molecule votes.
    assert audit["totals"]["molecules"] == 6
    assert audit["totals"]["linked_molecules"] == 5
    np.testing.assert_array_equal(h1.toarray(), [[5, 0], [0, 1]])
    np.testing.assert_array_equal(h2.toarray(), [[0, 0], [0, 0]])
    assert links == {((0, 0), (1, 1)): 5}

    # Run full preprocessing pipeline with BAM -> prepared.h5 must carry molecule
    # counts and physical phase transitions, and survive load_prepared() roundtrip.
    args = prepared_args(tmp_path, counts, phase)
    shutil.copyfile(bam, tmp_path / "outs/possorted_genome_bam.bam")
    shutil.copyfile(str(bam) + ".bai", tmp_path / "outs/possorted_genome_bam.bam.bai")
    assert preprocess_main([*args, "--cell-tag", "XC", "--umi-tag", "XM"]) == 0

    bundle = read_bundle(tmp_path / "output/prepared.h5")
    assert bundle.loci.physical_transitions is not None
    assert bundle.loci.physical_transitions.shape == (1, 2, 2)
    np.testing.assert_array_equal(bundle.h1.toarray(), [[5, 0], [0, 1]])
    np.testing.assert_array_equal(bundle.h2.toarray(), [[0, 0], [0, 0]])
    # 5 discordant reads override close genetic distance -> switch prob > 0.99
    assert np.exp(bundle.loci.physical_transitions[0, 0, 1]) > 0.99

    prepared = api.load_prepared(tmp_path / "output/prepared.h5")
    assert prepared.alleles.physical_transitions is not None
    assert prepared.allele_derivation is not None
    data = prepared.bundle.prepared()
    model = api.HaplotypeCNModel1()
    np.testing.assert_array_equal(
        model.phase_transitions(data), bundle.loci.physical_transitions
    )
    with pytest.raises(ValueError, match="phase_switch_rate_per_cm"):
        api.HaplotypeCNModel1(phase_switch_rate_per_cm=2.0).phase_transitions(data)

    # Also verify direct apply_molecule_counting matches preprocessing output.
    direct, _ = apply_molecule_counting(bundle, measured, derived)
    np.testing.assert_allclose(
        direct.loci.physical_transitions, bundle.loci.physical_transitions
    )


def test_molecule_counting_zero_cm_interval_allows_phase_switch():
    tr, stats = condition_phase_transitions(
        ("chr1", "chr1"),
        np.array([1.0, 1.0], dtype=float),
        {((0, 0), (1, 1)): 10},
    )
    assert np.all(np.isfinite(tr))
    assert float(np.exp(tr[0, 0, 1])) > 0.99
    assert stats["molecules"] == 10
