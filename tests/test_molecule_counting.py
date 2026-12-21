"""Unit and integration tests for molecule-aware dual counting and physical phase."""

import shutil
import subprocess
from itertools import product

import numpy as np
import pytest
from _helpers import count_fixture, prepared_args
from _helpers import preprocessing_fixtures as fixtures
from scipy.special import logsumexp

from barcodecnv import api
from barcodecnv.cli import main as preprocess_main
from barcodecnv.core.numerics.physical_phase import PHYSICAL_PHASE_ERROR, eliminate
from barcodecnv.io.bundle import read_bundle
from barcodecnv.prep.measured_alleles import MeasuredAlleles
from barcodecnv.prep.molecule_counting import (
    apply_molecule_counting,
    collapse_molecule_counts,
    condition_phase_transitions,
    records_for_key,
    witnessed_pattern,
)


def test_eliminate_matches_exact_enumeration():
    switch = np.array([0.003, 0.02, 0.4, 0.01])
    prior = np.log(np.stack((1.0 - switch, switch), axis=1))
    factors = [(((0, 0), (2, 0), (4, 1)), 3), (((1, 0), (3, 1)), 1)]
    posterior, width, dropped = eliminate(prior, factors)
    assert dropped == 0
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
    header = "@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:248956422\n"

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

    output = count_fixture(
        tmp_path,
        ["c1", "c2"],
        "chr1",
        bam=bam,
        target="linked",
        tags=("XC", "XM"),
        length=1,
    )
    measured = MeasuredAlleles.from_native(output)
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
    args = prepared_args(tmp_path, phase)
    shutil.copyfile(bam, tmp_path / "outs/possorted_genome_bam.bam")
    shutil.copyfile(str(bam) + ".bai", tmp_path / "outs/possorted_genome_bam.bam.bai")
    assert (
        preprocess_main(
            [
                "preprocess",
                "--evidence",
                "dual",
                *args,
                "--cell-tag",
                "XC",
                "--umi-tag",
                "XM",
                "--min-read-length",
                "1",
            ]
        )
        == 0
    )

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


def test_phase_frontier_cap():
    """Cap the frontier even for a spliced alignment spanning 26 SNPs."""
    n_sites = 28
    prior = np.tile(np.log([0.99, 0.01]), (n_sites - 1, 1))
    # One ultra-long spliced factor spanning 26 SNPs + local adjacent factors
    long_pat = tuple((i, 0) for i in range(0, 26))
    local_pats = [(((i, 0), (i + 1, 0)), 5) for i in range(n_sites - 1)]
    post, max_f, dropped = eliminate(
        prior, [(long_pat, 1), *local_pats], max_frontier=12
    )
    assert post.shape == (n_sites - 1, 2)
    assert np.isfinite(post).all()
    assert max_f <= 12
    assert dropped == 1
    np.testing.assert_array_equal(post, eliminate(prior, local_pats)[0])


@pytest.mark.skipif(
    not (shutil.which("samtools") and shutil.which("bcftools")),
    reason="BAM and BGZF fixture creation requires samtools and bcftools",
)
def test_native_counter_bam_to_evidence(tmp_path):
    from dataclasses import replace
    from pathlib import Path

    import h5py

    from barcodecnv.prep.allele_counting import (
        ALLELE_COUNTER,
        count_alleles,
        resolve_counter,
    )
    from barcodecnv.prep.measured_alleles import read_layers, write_layers
    from barcodecnv.prep.preprocessing_settings import AlleleCountingOptions
    from barcodecnv.prep.tools import Commands

    try:
        counter = resolve_counter({}, "hg38")
    except ValueError:
        pytest.skip("build bcnv-allele-counter to exercise live counting")

    bam = tmp_path / "input.bam"
    panel = tmp_path / "custom.vcf.gz"
    header = "@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:19\tLN:58617616\n"

    def read(umi, base, *, cell="c1", flag=0, mapq=30, cigar="20M", pos=100):
        return (
            f"r{umi}\t{flag}\t19\t{pos}\t{mapq}\t{cigar}\t*\t0\t0\t"
            f"{base * 20}\t{'I' * 20}\tXC:Z:{cell}\tXM:Z:{umi}\n"
        )

    sam = (
        header
        + read("A", "G", flag=1024)
        + read("A", "A")
        + read("A", "A", cell="c2")
        + read("C", "C")
        + read("D", "G", mapq=29)
        + read("E", "G", flag=1)
        + read("F", "G", cigar="19M1S")
        + read("G", "G", pos=200)
        + read("H", "A", pos=200)
    )
    subprocess.run(
        ["samtools", "view", "-bo", bam, "-"], input=sam, text=True, check=True
    )
    subprocess.run(["samtools", "index", bam], check=True)
    vcf = (
        "##fileformat=VCFv4.2\n##contig=<ID=chr19,length=58617616>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr19\t110\t.\tA\tG\t.\t.\t.\nchr19\t210\t.\tA\tG\t.\t.\t.\n"
    )
    subprocess.run(
        ["bcftools", "view", "-Oz", "-o", panel, "-"], input=vcf, text=True, check=True
    )
    cell_file = tmp_path / "cells"
    cell_file.write_text("c1\nc2\n")
    run = Commands({ALLELE_COUNTER: counter}, tmp_path)
    count_alleles(
        run,
        tmp_path,
        bam=bam,
        cell_file=cell_file,
        snp_vcf=panel,
        chromosomes=("chr19",),
        threads=2,
        options=AlleleCountingOptions(
            cell_tag="XC",
            umi_tag="XM",
            min_mapq=30,
            min_read_length=20,
            min_site_umis=3,
        ),
    )
    directory = tmp_path / "counts"
    measured = MeasuredAlleles.from_native(directory, cell_ids=["c1", "c2"])
    assert [r[1] for r in measured.records] == ["110"]
    np.testing.assert_array_equal(measured.alt.toarray(), [[1, 0]])
    np.testing.assert_array_equal(measured.ref.toarray(), [[0, 1]])
    np.testing.assert_array_equal(measured.other.toarray(), [[1, 0]])
    # The soft-clipped read has sufficient query length for physical evidence.
    assert [(r[1], r[2]) for r in measured.iter_read_patterns()] == [
        ("c1", "A"),
        ("c1", "F"),
        ("c2", "A"),
    ]
    assert not Path(str(panel) + ".tbi").exists()
    assert {f.name for f in directory.iterdir()} == {
        "sites.vcf.gz",
        "counts.bin.gz",
        "patterns.bin.gz",
    }
    reordered = MeasuredAlleles.from_native(directory, cell_ids=["c2", "c1"])
    np.testing.assert_array_equal(reordered.alt.toarray(), [[0, 1]])
    np.testing.assert_array_equal(reordered.ref.toarray(), [[1, 0]])
    expected = list(measured.iter_read_patterns())
    with h5py.File(tmp_path / "layers.h5", "w") as f:
        write_layers(f, measured, None)
    with h5py.File(tmp_path / "layers.h5", "r") as f:
        loaded, _ = read_layers(f)
    assert list(loaded.iter_read_patterns()) == expected
    assert list(reordered.iter_read_patterns()) == expected
    with pytest.raises(ValueError, match="selected cells"):
        MeasuredAlleles.from_native(directory, cell_ids=["c2", "unknown"])
    from barcodecnv.prep.measured_alleles import DerivedAlleles

    derived = DerivedAlleles([0], [True], [1.0], ("known",))
    for mask in (None, [False]):
        left = collapse_molecule_counts(measured, derived, keep_loci=mask)
        right = collapse_molecule_counts(loaded, derived, keep_loci=mask)
        assert (left[0] != right[0]).nnz == (left[1] != right[1]).nnz == 0
        assert left[2:] == right[2:]
        assert left[3]["totals"]["catalogue_entries"] == 3
    # A header-only stream is incomplete even if the gzip checksum is valid.
    import gzip

    with gzip.open(directory / "patterns.bin.gz") as stream:
        header = stream.readline()
    with pytest.raises(ValueError, match="missing native pattern blocks"):
        list(
            replace(measured, read_patterns=gzip.compress(header)).iter_read_patterns()
        )
