"""Configurable preparation conventions preserve defaults and measured evidence."""

from dataclasses import asdict

import pytest
from _helpers import preprocessing_fixtures as fixtures
from _helpers import write_vcf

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
        ("min_site_umis", -1),
        ("min_site_umis", True),
        ("min_site_umis", 0),
        ("min_mapq", 256),
        ("min_read_length", -1),
        ("umi_tag", "CB"),
        ("pooled_min_het_af", 0),
        ("pooled_homo_alt_min_depth", 1.5),
        ("pooled_max_other", -1),
        ("pooled_max_other", True),
        ("pooled_max_other", 1.5),
        ("pooled_max_other_fraction", -0.01),
        ("pooled_max_other_fraction", 1.1),
        ("pooled_max_other_fraction", float("nan")),
        ("pooled_max_other_fraction", True),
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
    measured = MeasuredAlleles.from_native(source)
    derived = measured.derive(phase)
    assert not hasattr(derived, "phase_probability")
    assert derived.h1_is_alt.tolist() == [False, True]
    assert derived.het.tolist() == [1.0, 0.8]
    qc = measured.cell_qc(derived)
    assert qc.measured_observed_sites.tolist() == [3, 3]
    assert qc.derived_observed_sites.tolist() == [2, 2]
    assert qc.measured_ref_alt_counts.tolist() == [15, 15]
    assert qc.derived_ref_alt_counts.tolist() == [9, 11]


def test_pooled_filters_are_independently_configurable(tmp_path):
    source = tmp_path / "source.vcf.gz"
    write_vcf(
        source,
        [
            "1\t100\t.\tA\tG\t.\tPASS\tAD=1;DP=10;OTH=0",
            "1\t200\t.\tA\tG\t.\tPASS\tAD=5;DP=10;OTH=1",
            "1\t300\t.\tA\tG\t.\tPASS\tAD=5;DP=5;OTH=0",
            "1\t400\t.\tA\tG\t.\tPASS\tAD=5;DP=10;OTH=0",
            "1\t500\t.\tA\tG\t.\tPASS\tAD=0;DP=5;OTH=0",
            "1\t600\t.\tA\tG\t.\tPASS\tAD=100;DP=200;OTH=2",
            "1\t700\t.\tA\tG\t.\tPASS\tAD=100;DP=200;OTH=3",
        ],
    )
    dest = tmp_path / "pooled.vcf"
    # Default: oth / (dp + oth) <= 0.01 keeps 600 (2/202=0.99%), rejects 200 (9.1%) and 700 (1.48%)
    pooled_vcf(source, dest, {"chr1"})
    assert [int(r[1]) for r in vcf_records(dest)] == [100, 400, 600]
    # Disabling fraction cap keeps all OTH sites
    pooled_vcf(source, dest, {"chr1"}, max_other_fraction=None)
    assert [int(r[1]) for r in vcf_records(dest)] == [100, 200, 400, 600, 700]
    # Explicit absolute max_other=0 enforces strict zero-OTH even at high depth
    pooled_vcf(source, dest, {"chr1"}, max_other=0)
    assert [int(r[1]) for r in vcf_records(dest)] == [100, 400]
    # Explicit max_other=1 with fraction cap disabled keeps OTH<=1
    pooled_vcf(
        source,
        dest,
        {"chr1"},
        min_het_af=0.2,
        max_other=1,
        max_other_fraction=None,
        homo_alt_min_depth=5,
    )
    assert [int(r[1]) for r in vcf_records(dest)] == [200, 300, 400, 500]


@pytest.mark.parametrize(
    "setting,value",
    [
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
        "em": "false",
    }
    parsed = parser().parse_args(
        [
            "--out",
            "unused",
            "--lineage-barcodes",
            "unused.tsv",
            "--beagle-em",
            "--min-site-umis",
            "4",
            "--beagle-error",
            "auto",
            "--beagle-retry-window-cm",
            "none",
        ]
    )
    assert parsed.beagle_error is None and parsed.beagle_retry_window_cm is None
    assert parsed.beagle_em and parsed.min_site_umis == 4
    parsed_no_em = parser().parse_args(
        [
            "--out",
            "unused",
            "--lineage-barcodes",
            "unused.tsv",
            "--no-beagle-em",
        ]
    )
    assert not parsed_no_em.beagle_em
    parsed_oth = parser().parse_args(
        [
            "--out",
            "unused",
            "--lineage-barcodes",
            "unused.tsv",
            "--pooled-max-other-fraction",
            "0.02",
            "--pooled-max-other",
            "0",
        ]
    )
    assert parsed_oth.pooled_max_other_fraction == 0.02
    assert parsed_oth.pooled_max_other == 0
    parsed_oth_none = parser().parse_args(
        [
            "--out",
            "unused",
            "--lineage-barcodes",
            "unused.tsv",
            "--pooled-max-other-fraction",
            "none",
            "--pooled-max-other",
            "none",
        ]
    )
    assert parsed_oth_none.pooled_max_other_fraction is None
    assert parsed_oth_none.pooled_max_other is None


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
