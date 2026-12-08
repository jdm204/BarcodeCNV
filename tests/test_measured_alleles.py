"""Raw counting survives changed genotype/phase decisions and artifact export."""

from dataclasses import replace

import h5py
import numpy as np
import pandas as pd
import pytest
from _helpers import preprocessing_fixtures as fixtures
from _helpers import write_vcf

from barcodecnv.prep.measured_alleles import MeasuredAlleles, read_layers, write_layers


def test_measurements_survive_rephasing_and_export(tmp_path):
    source, phase = fixtures(tmp_path)
    m = MeasuredAlleles.from_cellsnp(source, cell_ids=["c1", "c2"])
    assert len(m.records) == 3
    assert m.records[2][3:5] == ("G", "A")  # absent from initial phased view
    before = m.alt.toarray().copy()
    d = m.derive(phase)
    assert d.source_rows.tolist() == [0, 1]
    assert d.het_source == ("assumed_heterozygous", "GP")
    assert not hasattr(d, "phase_probability")
    a, b = d.haplotype_counts(m)
    np.testing.assert_array_equal(a.toarray(), [[3, 3], [2, 5]])
    revised = tmp_path / "revised.vcf.gz"
    write_vcf(
        revised,
        [
            "chr1\t100\t.\tA\tG\t.\tPASS\t.\tGT\t1|0",
            "chr1\t300\t.\tG\tA\t.\tPASS\t.\tGT\t0|1",
        ],
        True,
    )
    other = m.derive(revised)
    assert other.source_rows.tolist() == [0, 2]
    x, y = other.haplotype_counts(m)
    np.testing.assert_array_equal(x.toarray()[0], b.toarray()[0])
    np.testing.assert_array_equal(y.toarray()[0], a.toarray()[0])
    np.testing.assert_array_equal(m.alt.toarray(), before)
    out = tmp_path / "alleles.tsv.gz"
    other.write_alleles(m, out)
    t = pd.read_csv(out, sep="\t")
    assert set(t.position) == {100, 300}
    # Raw export can feed the existing preprocessing/phasing interface again.
    restored = MeasuredAlleles.from_cellsnp(m.write_cellsnp(tmp_path / "recount-input"))
    assert restored.records == m.records and restored.cell_ids == m.cell_ids
    np.testing.assert_array_equal(restored.ref.toarray(), m.ref.toarray())
    np.testing.assert_array_equal(restored.alt.toarray(), m.alt.toarray())
    assert restored.other is None
    assert not m.alt.data.flags.writeable


def test_layer_roundtrip_and_unknown_schema(tmp_path):
    source, phase = fixtures(tmp_path)
    m = MeasuredAlleles.from_cellsnp(source)
    # Optional other-allele counts are measurements, too.
    m = replace(m, other=m.ref * 0)
    d = m.derive(phase)
    path = tmp_path / "layers.h5"
    with h5py.File(path, "w") as f:
        write_layers(f, m, d)
    with h5py.File(path) as f:
        assert f["allele_evidence"].attrs["schema"] == "measured-derived-v2"
        assert "phase_probability" not in f["allele_evidence/derived"]
        assert "phase_source" not in f["allele_evidence/derived"]
        mm, dd = read_layers(f)
    assert mm.records == m.records and mm.cell_ids == m.cell_ids
    assert mm.other is not None
    np.testing.assert_array_equal(mm.alt.toarray(), m.alt.toarray())
    np.testing.assert_array_equal(dd.source_rows, d.source_rows)
    np.testing.assert_array_equal(dd.h1_is_alt, d.h1_is_alt)
    assert dd.het_source == d.het_source
    with h5py.File(path, "a") as f:
        f["allele_evidence"].attrs["schema"] = "future"
    with h5py.File(path) as f:
        with pytest.raises(ValueError, match="schema"):
            read_layers(f)


def test_measurement_validation_and_unsorted_source(tmp_path):
    source, phase = fixtures(tmp_path)
    m = MeasuredAlleles.from_cellsnp(source)
    with pytest.raises(ValueError, match="counts"):
        replace(m, alt=m.alt * -0.5)
    with pytest.raises(ValueError, match="unique"):
        replace(m, cell_ids=["c1", "c1"])
    reorder = [2, 1, 0]
    reverse = replace(
        m,
        records=tuple(m.records[i] for i in reorder),
        ref=m.ref[reorder],
        alt=m.alt[reorder],
    )
    assert reverse.derive(phase).source_rows.tolist() == [2, 1]


def test_derive_parses_phased_vcf_once(tmp_path, monkeypatch):
    from barcodecnv.prep import preprocessing_io as prep_io

    source, phase = fixtures(tmp_path)
    measured = MeasuredAlleles.from_cellsnp(source, cell_ids=["c1", "c2"])
    parse_calls = 0
    orig_vcf_records = prep_io.vcf_records

    def spy_vcf_records(path):
        nonlocal parse_calls
        parse_calls += 1
        return orig_vcf_records(path)

    monkeypatch.setattr(prep_io, "vcf_records", spy_vcf_records)
    derived = measured.derive(phase)
    assert parse_calls == 1
    assert derived.het_source == ("assumed_heterozygous", "GP")
    assert derived.h1_is_alt.tolist() == [False, True]


def test_streaming_pooled_vcf_duplicates_and_conflicts(tmp_path, caplog):
    import logging

    from barcodecnv.prep.preprocessing_io import pooled_vcf

    source = tmp_path / "base.vcf.gz"
    destination = tmp_path / "pooled.vcf"
    write_vcf(
        source,
        [
            "chr1\t100\t.\tA\tG\t.\tPASS\tAD=5;DP=10;OTH=0",
            "chr1\t100\t.\tA\tG\t.\tPASS\tAD=5;DP=10;OTH=0",
            "chr1\t200\t.\tC\tT\t.\tPASS\tAD=4;DP=10;OTH=0",
            "chr1\t200\t.\tC\tA\t.\tPASS\tAD=5;DP=10;OTH=0",
        ],
    )
    with caplog.at_level(logging.INFO, logger="barcodecnv.prep.preprocessing_io"):
        present, count = pooled_vcf(source, destination, {"chr1"})
    assert present == ["chr1"]
    assert count == 1
    assert "removed 1 duplicate records and 2 records at 1 positions" in caplog.text

    conflict = tmp_path / "conflict.vcf.gz"
    write_vcf(
        conflict,
        [
            "chr1\t100\t.\tA\tG\t.\tPASS\tAD=5;DP=10;OTH=0",
            "chr1\t100\t.\tA\tG\t.\tPASS\tAD=6;DP=10;OTH=0",
        ],
    )
    with pytest.raises(ValueError, match="conflicting pooled counts"):
        pooled_vcf(conflict, destination, {"chr1"})


def test_write_alleles_special_chars_matches_csv_writer(tmp_path):
    source, phase = fixtures(tmp_path)
    measured = MeasuredAlleles.from_cellsnp(source, cell_ids=["c1", "c2"])
    plain_measured = replace(measured, cell_ids=('c"1', "c2"))
    derived = plain_measured.derive(phase)
    out = tmp_path / "special.tsv.gz"
    derived.write_alleles(plain_measured, out)
    df = pd.read_csv(out, sep="\t")
    assert set(df["cell"]) == {'c"1', "c2"}
    assert set(df["position"]) == {100, 200}
