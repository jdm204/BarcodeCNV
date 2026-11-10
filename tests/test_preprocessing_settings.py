"""Configurable preparation conventions preserve defaults and measured evidence."""

from dataclasses import asdict

import pytest
from test_preprocessing import fixtures, write_vcf

from barcodecnv import api
from barcodecnv.preprocessing import parser
from barcodecnv.preprocessing_io import pooled_vcf, vcf_records
from barcodecnv.preprocessing_settings import AllelePreparationOptions


@pytest.mark.parametrize(
    "setting,value",
    [
        ("cell_tag", "barcode"),
        ("umi_tag", "1U"),
        ("cellsnp_min_count", -1),
        ("cellsnp_min_count", True),
        ("cellsnp_min_maf", float("nan")),
        ("pooled_min_het_af", 0),
        ("pooled_homo_alt_min_depth", 1.5),
        ("pooled_max_other", -1),
    ],
)
def test_settings_validation(setting, value):
    with pytest.raises(ValueError, match=setting):
        api.PreprocessingOptions(**{setting: value})


def test_cli_and_api_defaults_agree():
    args = vars(
        parser().parse_args(["--out", "unused", "--lineage-barcodes", "unused.tsv"])
    )
    for name, value in asdict(AllelePreparationOptions()).items():
        assert args[name] == value == getattr(api.PreprocessingOptions(), name)


def test_phase_assignments_and_qc(tmp_path):
    source, phase = fixtures(tmp_path)
    measured = api.MeasuredAlleles.from_cellsnp(source)
    derived = measured.derive(phase)
    assert not hasattr(derived, "phase_probability")
    assert derived.h1_is_alt.tolist() == [False, True]
    assert derived.het.tolist() == [1.0, 0.8]
    qc = measured.cell_qc(derived)
    assert qc.measured_observed_sites.tolist() == [3, 3]
    assert qc.derived_observed_sites.tolist() == [2, 2]
    assert qc.measured_ref_alt_counts.tolist() == [15, 15]
    assert qc.derived_ref_alt_counts.tolist() == [11, 9]


def test_pooled_filters_are_independently_configurable(tmp_path):
    source = tmp_path / "source.vcf.gz"
    write_vcf(
        source,
        [
            "1\t100\t.\tA\tG\t.\tPASS\tAD=1;DP=10;OTH=0",
            "1\t200\t.\tA\tG\t.\tPASS\tAD=5;DP=10;OTH=1",
            "1\t300\t.\tA\tG\t.\tPASS\tAD=5;DP=5;OTH=0",
            "1\t400\t.\tA\tG\t.\tPASS\tAD=5;DP=10;OTH=0",
        ],
    )
    dest = tmp_path / "pooled.vcf"
    pooled_vcf(source, dest, {"chr1"})
    assert [int(r[1]) for r in vcf_records(dest)] == [100, 400]
    pooled_vcf(
        source, dest, {"chr1"}, min_het_af=0.2, max_other=1, homo_alt_min_depth=5
    )
    assert [int(r[1]) for r in vcf_records(dest)] == [200, 300, 400]


def test_removed_phase_confidence_options_are_rejected():
    with pytest.raises(TypeError, match="default_phase_probability"):
        api.PreprocessingOptions(default_phase_probability=0.99)
    with pytest.raises(TypeError, match="phase_locus_weight"):
        api.HaplotypeCNModel1(phase_locus_weight=1)
