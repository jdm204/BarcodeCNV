from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_matrix
from test_discovery import append_zero_genes, constant_bundle

from barcodecnv import api
from barcodecnv.pattern_refinement import segment_pattern, validated_cuts


def test_pattern_change_invisible_to_binary_average_and_singleton():
    y = np.zeros((24, 6))
    y[4:12, 0] = 1
    y[4:12, 1] = -1
    y[12:20, 2] = 1
    y[12:20, 3] = -1
    # Both groups have zero mean throughout, yet the barcode vectors change.
    np.testing.assert_array_equal(y[:, :2].mean(1), y[:, 2:].mean(1))
    p = np.full_like(y, 100)
    assert segment_pattern(y, p, 10, 2) == [0, 4, 12, 20, 24]
    singleton = np.zeros_like(y)
    singleton[5:19, 0] = 1
    singleton -= singleton.mean(1, keepdims=True)
    cuts, gains, _ = validated_cuts([singleton] * 2, [p] * 2, 10, 2, 0)
    assert cuts == [0, 5, 19, 24]
    assert all(min(g) > 0 for g in gains.values())


def test_nonreplicated_changes_and_short_driver_rejected():
    y = np.zeros((20, 4))
    y[5:15, 0] = 1
    p = np.full_like(y, 100)
    assert validated_cuts([y, -y], [p] * 2, 10, 2, 0)[0] == [0, 20]
    assert validated_cuts([y, y * 0], [p] * 2, 10, 2, 0)[0] == [0, 20]
    y[:] = 0
    y[8, 0] = 1
    assert segment_pattern(y, p, 100, 2) == [0, 20]


def seeded(dual=False):
    b = constant_bundle(dual=dual)
    x = np.full(b.expression.shape, 20)
    x[5:13, b.membership == 0] = 80
    x[13:20, b.membership == 1] = 80
    b = replace(b, expression=csc_matrix(x))
    d = api.discover_subclonal(
        api.prepared_from_bundle(b),
        options=api.DiscoveryOptions(bootstraps=8, min_genes=1, centromeres=()),
    )
    return replace(
        d,
        regions=(
            api.SubclonalRegion("chr1", 7_000_000, 12_000_000),
            api.SubclonalRegion("chr1", 15_000_000, 19_000_000),
        ),
    )


def opts(**kw):
    return api.ExtensionOptions(
        expression_method="barcode_pattern", min_genes=1, bootstraps=8, **kw
    )


def test_pattern_pipeline_zero_rows_and_roundtrip(tmp_path):
    d = seeded()
    result = api.extend_regions(d, options=opts())
    assert [(r.start, r.end) for r in result.regions] == [
        (6_000_000, 14_000_000),
        (14_000_000, 21_000_000),
    ]
    assert len(d.regions) == 2 and "extension_options" not in d.metadata
    zero = replace(
        d, prepared=api.prepared_from_bundle(append_zero_genes(d.prepared.bundle))
    )
    z = api.extend_regions(zero, options=opts())
    assert z.regions == result.regions
    pd.testing.assert_frame_equal(z.extensions, result.extensions)
    pd.testing.assert_frame_equal(z.extension_profiles, result.extension_profiles)
    result.save(tmp_path / "result")
    loaded = api.load_result(tmp_path / "result")
    assert loaded.regions == result.regions
    assert loaded.metadata == result.metadata
    pd.testing.assert_frame_equal(loaded.extensions, result.extensions)
    pd.testing.assert_frame_equal(loaded.extension_profiles, result.extension_profiles)
    assessment = api.assess_events(
        loaded, options=api.EventAssessmentOptions(bootstraps=8, shuffles=4)
    )
    assert len(assessment.metrics_table()) == 2


def test_centromere_and_unmeasured_gap_are_not_joined():
    d = seeded()
    d = replace(
        d, metadata={"options": {"centromeres": (("chr1", 10_000_000, 13_000_000),)}}
    )
    r = api.extend_regions(d, options=opts())
    assert all(
        not (x.start < 10_000_000 and x.end > 13_000_000)
        for x in r.regions
        if x not in d.regions
    )
    # No evidence in a long gap must not manufacture a fitted cross-gap event.
    d = seeded()
    x = d.prepared.bundle.expression.toarray()
    x[9:13] = 0
    d = replace(
        d,
        prepared=api.prepared_from_bundle(
            replace(d.prepared.bundle, expression=csc_matrix(x))
        ),
    )
    r = api.extend_regions(d, options=opts(pattern_max_gap_bp=1_000_000))
    assert all(
        not (x.start < 10_000_000 and x.end > 14_000_000)
        for x in r.regions
        if x not in d.regions
    )


@pytest.mark.parametrize(
    "kw",
    [
        {"expression_method": "bad"},
        {"pattern_min_bins": 1},
        {"pattern_penalty": 0},
        {"pattern_min_gain": -1},
        {"pattern_max_gap_bp": -1},
    ],
)
def test_pattern_options_validate(kw):
    with pytest.raises(ValueError):
        api.ExtensionOptions(**kw)


def test_allele_refinement_unchanged_and_no_signal_retains_seed():
    d = seeded(dual=True)
    allele = api.SubclonalRegion("chr1", 0, 5_000_000, channels=("allele",))
    d = replace(d, regions=d.regions + (allele,))
    a = api.extend_regions(d, options=opts())
    b = api.extend_regions(
        d, options=replace(opts(), expression_method="binary_contrast")
    )
    pd.testing.assert_frame_equal(
        a.extensions.loc[:, b.extensions.columns]
        .query("channel=='allele'")
        .reset_index(drop=True),
        b.extensions.query("channel=='allele'").reset_index(drop=True),
        check_like=True,
        check_dtype=False,  # Missing expression-only fields promote integer columns.
    )
    constant = replace(
        d,
        prepared=api.prepared_from_bundle(constant_bundle(dual=True)),
        regions=d.regions[:1],
    )
    c = api.extend_regions(constant, options=opts())
    assert c.regions == constant.regions
    assert not c.extensions.accepted.any()


def test_uncertain_barcode_does_not_override_replicated_pattern():
    y = np.zeros((30, 4))
    y[10:20, 0] = 1
    y[6:24, 3] = 10
    p = np.full_like(y, 100)
    p[:, 3] = 0.001
    cuts, _, _ = validated_cuts([y] * 2, [p] * 2, 10, 2, 0)
    assert cuts == [0, 10, 20, 30]


def test_overlapping_unsupported_seeds_are_both_retained():
    d = seeded()
    d = replace(
        d,
        prepared=api.prepared_from_bundle(constant_bundle()),
        regions=(
            api.SubclonalRegion("chr1", 5_000_000, 10_000_000),
            api.SubclonalRegion("chr1", 8_000_000, 13_000_000),
        ),
    )
    result = api.extend_regions(d, options=opts())
    assert result.regions == d.regions
    assert len(result.extensions) == 2
    assert not result.extensions.accepted.any()


def test_no_eligible_bins_records_failure_without_expansion():
    d = seeded()
    r = api.extend_regions(d, options=replace(opts(), min_genes=100))
    assert r.regions == d.regions
    assert r.extension_profiles.empty
    assert len(r.extensions) == len(d.regions)
    assert not r.extensions.accepted.any()
