from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_cli import example_bundle

from barcodecnv import api
from barcodecnv.discovery_smoothed import smooth_features, smoothing_grid
from barcodecnv.evidence import prepared_from_bundle


def test_smoothing_stops_at_gaps_and_recenters():
    o = api.DiscoveryOptions(smoothing_genes=3, min_genes=1, centromeres=())
    data = SimpleNamespace(
        chrom=np.array(["chr1"] * 4 + ["chr2"] * 2),
        position=np.array([1.0, 2.0, 10e6, 10e6 + 1, 1.0, 2.0]),
    )
    blocks, centers = smoothing_grid(data, o)
    assert [v.tolist() for v in blocks] == [[0, 1], [2, 3], [4, 5]]
    raw = np.array(
        [[0.0, 4.0], [0.0, 4.0], [10.0, 2.0], [10.0, 2.0], [1.0, 1.0], [1.0, 1.0]]
    )
    smoothed = smooth_features(raw, blocks, 3)
    np.testing.assert_allclose(smoothed, raw - np.median(raw, axis=0))
    np.testing.assert_allclose(np.median(smoothed, axis=0), 0)


def test_smoothed_discovery_is_reproducible_reference_free_and_roundtrips(tmp_path):
    b = example_bundle()
    o = api.DiscoveryOptions(
        expression_method="smoothed",
        smoothing_genes=11,
        smoothing_stride=3,
        bootstraps=4,
        centromeres=(),
    )
    a = api.discover_subclonal(prepared_from_bundle(b), options=o)
    changed = replace(b, reference_fractions=np.zeros(len(b.gene_ids)))
    c = api.discover_subclonal(prepared_from_bundle(changed), options=o)
    np.testing.assert_allclose(
        a.windows[["expr_ab", "expr_ba"]],
        c.windows[["expr_ab", "expr_ba"]],
        equal_nan=True,
    )
    assert a.metadata["smoothed_expression"]["status"] == "complete"
    assert a.expression_sampling.empty
    a.save(tmp_path / "seed")
    loaded = api.load_result(tmp_path / "seed")
    assert loaded.metadata["options"]["expression_method"] == "smoothed"


@pytest.mark.parametrize(
    "kw",
    [{"smoothing_genes": 2}, {"smoothing_stride": 0}, {"expression_method": "unknown"}],
)
def test_smoothing_options(kw):
    with pytest.raises(ValueError):
        api.DiscoveryOptions(**kw)
