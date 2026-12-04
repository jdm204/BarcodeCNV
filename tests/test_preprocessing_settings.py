"""Configurable preparation conventions preserve defaults and measured evidence."""

from dataclasses import asdict

import pytest
from test_preprocessing import fixtures, write_vcf

from barcodecnv import api
from barcodecnv.prep.measured_alleles import MeasuredAlleles
from barcodecnv.prep.preprocessing import parser
from barcodecnv.prep.preprocessing_io import pooled_vcf, vcf_records
from barcodecnv.prep.preprocessing_settings import AllelePreparationOptions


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
    import inspect

    from barcodecnv.prep.preprocessing import preprocess_bam

    native = inspect.signature(preprocess_bam).parameters
    args = vars(
        parser().parse_args(["--out", "unused", "--lineage-barcodes", "unused.tsv"])
    )
    for name, value in asdict(AllelePreparationOptions()).items():
        assert args[name] == value == getattr(api.PreprocessingOptions(), name)
        assert native[name].default == value


def test_phase_assignments_and_qc(tmp_path):
    source, phase = fixtures(tmp_path)
    measured = MeasuredAlleles.from_cellsnp(source)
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


@pytest.mark.parametrize(
    "setting,value",
    [
        ("cellsnp_max_pileup", 10),
        ("cellsnp_max_depth", -1),
        ("cellsnp_count_orphan", 1),
        ("beagle_iterations", 0),
        ("beagle_em", "true"),
        ("beagle_window_cm", float("nan")),
        ("beagle_ne", 0),
        ("beagle_error", 1),
        ("beagle_overlap_cm", 40),
        ("beagle_retry_window_cm", 20),
    ],
)
def test_external_settings_validation(setting, value):
    with pytest.raises(ValueError, match=setting):
        api.PreprocessingOptions(**{setting: value})


def test_beagle_defaults_and_explicit_automatic_choices():
    options = AllelePreparationOptions()
    args = dict(v.split("=", 1) for v in options.beagle_arguments())
    assert args == {
        "impute": "false",
        "burnin": "3",
        "iterations": "12",
        "phase-states": "280",
        "window-markers": "4000000",
        "overlap": "2.0",
        "ne": "100000.0",
        "em": "true",
    }
    parsed = parser().parse_args(
        [
            "--out",
            "unused",
            "--lineage-barcodes",
            "unused.tsv",
            "--no-beagle-em",
            "--cellsnp-count-orphan",
            "--beagle-error",
            "auto",
            "--beagle-retry-window-cm",
            "none",
        ]
    )
    assert parsed.beagle_error is None and parsed.beagle_retry_window_cm is None
    assert not parsed.beagle_em and parsed.cellsnp_count_orphan


def test_configurable_phasing_retry(tmp_path):
    from barcodecnv.prep.preprocessing import phase_chromosome

    class Runner:
        def __init__(self):
            self.history = []

        def __call__(self, name, *args):
            log = tmp_path / f"attempt-{len(self.history)}.log"
            self.history.append(dict(argv=[name, *args], log=str(log)))
            if args[-1] != "window=100":
                log.write_text("contains no reference markers")
                raise RuntimeError("sparse")

    run = Runner()
    assert phase_chromosome(run, [], "chr1", window_cm=50, retry_window_cm=100) == 100
    assert [c["argv"][-1] for c in run.history] == ["window=50", "window=100"]
    run = Runner()
    with pytest.raises(RuntimeError, match="sparse"):
        phase_chromosome(run, [], "chr1", window_cm=50, retry_window_cm=None)
    assert len(run.history) == 1
