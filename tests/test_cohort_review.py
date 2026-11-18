from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from test_shared_boundaries import dual_prepared

from barcodecnv import DepthOptions, api
from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
from barcodecnv.model import Parameters


def test_review_uses_measured_signal_and_keeps_all_chains_for_support():
    prep = dual_prepared(
        [[2, 2, 3], [2, 2, 2]],
        [[0, 7, 6], [0, 0, 2]],
        [[0, 3, 4], [0, 0, 8]],
        reference=[0.01, 0, 0.02],
    )
    work = SharedReferenceCohortEvidence.from_data(
        prep.bundle.prepared(),
        api.HaplotypeCNModel1(),
        Parameters(0.1),
        DepthOptions.cohort_robust(),
    )
    post, _, _ = work.infer((0, 1, 3), [0.25])
    full = api.review_cohort_region(prep, work, post)
    ids = prep.bundle.barcodes
    small = api.review_cohort_region(prep, work, post, barcodes=ids[::-1])
    assert small.barcodes == ids[::-1]
    assert small.alleles.depth.tolist() == [10, 10, 10]
    np.testing.assert_allclose(small.alleles.h1_fraction, [0.7, 0.2, 0.6])
    missing = small.genes.loc[small.genes.reference_expected == 0]
    assert len(missing) == 2 and missing.external_relative.isna().all()
    assert missing.cohort_relative.notna().all()
    single = api.review_cohort_region(prep, work, post, barcodes=[ids[1]])
    assert single.evidence.equals(full.evidence)
    assert single.genes.equals(
        full.genes.loc[full.genes.barcode == ids[1]].reset_index(drop=True)
    )
    gap = small.evidence.query("kind == 'cut' and measure == 'total_cn'").iloc[0]
    grid = prep.bundle.grid
    assert (gap.start, gap.end) == (grid.end[0], grid.start[1] - 1)
    for view in (small, api.review_cohort_region(prep, work, post, start=0, end=1)):
        fig = view.plot()
        fig.canvas.draw()
        plt.close(fig)
    with pytest.raises(ValueError, match="prepared alleles"):
        api.review_cohort_region(replace(prep.bundle, h1=prep.bundle.h2), work, post)
    with pytest.raises(ValueError, match="unique barcodes"):
        api.review_cohort_region(prep, work, post, barcodes=[ids[0]] * 2)
