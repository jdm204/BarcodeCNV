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
