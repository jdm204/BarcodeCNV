"""Known-baseline dosage, allele evidence and baseline-relative reporting."""

import h5py
import numpy as np
import pandas as pd
import pytest
from scipy.stats import poisson

from barcodecnv import HaplotypeCNModel1, Parameters, api
from barcodecnv.data import AlleleCounts, GeneCounts, Grid, Loci, PreparedCounts
from barcodecnv.depth_controls import DepthOptions, DepthWorkspace
from barcodecnv.evidence import prepared_from_bundle
from barcodecnv.joint import infer_joint
from barcodecnv.model import COPY_NUMBERS, STATES, allele_terms, depth_emissions


def triploid_example():
    # AAB background followed by an AB segment: same library normalization,
    # three-to-two dosage and movement towards balanced allelic counts.
    n = 32
    ix = np.arange(n)
    pos = ix * 1_000_000 + 1
    return PreparedCounts(
        Grid(("chr1",) * n, pos, pos),
        ("barcode",),
        GeneCounts(
            np.zeros(n, int),
            ix,
            np.r_[np.full(16, 150), np.full(16, 100)],
            np.full(n, 150.0),
            np.ones(n),
        ),
        AlleleCounts(
            np.zeros(n, int),
            ix,
            np.r_[np.full(16, 60), np.full(16, 30)],
            np.full(n, 30),
            np.ones(n),
        ),
        Loci(ix, pos, np.full(n, 0.95), ix * 0.01),
    )


@pytest.mark.parametrize("baseline", [2, 3])
def test_dosage_and_orientation_priors(baseline):
    d = triploid_example()
    m = HaplotypeCNModel1(baseline_ploidy=baseline, depth_family="nb")
    emission = depth_emissions(d, Parameters(0.0), m)[0]
    for k, state in enumerate(STATES):
        # bdel has a deliberate small nonzero rate; other folds equal CN / 2.
        dosage = (
            (state.h1 + state.h2) / baseline
            if state.label != "bdel"
            else 0.1 / baseline
        )
        np.testing.assert_allclose(
            emission[:, k], poisson.logpmf(d.genes.count, 150 * dosage), atol=1e-11
        )
    selected = np.array(
        [s.h1 + s.h2 == baseline and min(s.h1, s.h2) > 0 for s in STATES]
    )
    assert m.initial[selected].sum() == pytest.approx(0.8)
    assert m.initial.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(np.exp(m.cn_transitions(d.grid)).sum(-1), 1.0)


def test_ploidy_changes_dosage_not_allele_model_or_contamination():
    d = triploid_example()
    p = Parameters(0.2)
    two, three = HaplotypeCNModel1(), HaplotypeCNModel1(baseline_ploidy=3)
    np.testing.assert_array_equal(allele_terms(d, two, p), allele_terms(d, three, p))
    # Contaminants remain centred on normalized reference abundance, not on a
    # particular absolute CN state; their likelihood must be state-independent.
    work = [DepthWorkspace(d, m, DepthOptions(0.5)) for m in [two, three]]
    for w in work:
        w.emissions(p)
    np.testing.assert_array_equal(work[0]._outlier, work[1]._outlier)


@pytest.mark.parametrize("baseline", [2, 3])
def test_inference_and_summaries_follow_model_state_order(baseline):
    from barcodecnv.fitting import infer_cn

    class ReorderedModel(HaplotypeCNModel1):
        @property
        def states(self):
            return tuple(reversed(super().states))

    data, parameters = triploid_example(), Parameters(0.1)
    models = [
        cls(baseline_ploidy=baseline, depth_family="nb")
        for cls in (HaplotypeCNModel1, ReorderedModel)
    ]
    for infer in (infer_cn, infer_joint):
        original, reordered = [infer(data, m, parameters) for m in models]
        np.testing.assert_allclose(original.log_evidence, reordered.log_evidence)
        np.testing.assert_allclose(
            original.probabilities, reordered.probabilities[..., ::-1], atol=1e-12
        )
        np.testing.assert_allclose(original.classes, reordered.classes, atol=1e-12)
        np.testing.assert_allclose(
            original.copy_number_probabilities,
            reordered.copy_number_probabilities,
            atol=1e-12,
        )


@pytest.mark.parametrize("family", ["nb", "pln"])
def test_triploid_to_diploid_segment_is_two_copy_loss(family):
    d = triploid_example()
    m = HaplotypeCNModel1(baseline_ploidy=3, depth_family=family)
    post = infer_joint(d, m, Parameters(0.03), depth_options=DepthOptions(0.05))
    absolute = post.copy_number_probabilities[0]
    assert np.min(absolute[:15, COPY_NUMBERS.index(3)]) > 0.95
    assert np.min(absolute[17:, COPY_NUMBERS.index(2)]) > 0.95
    assert np.min(post.classes[0, :15, 0]) > 0.95
    assert np.min(post.classes[0, 17:, 2]) > 0.95
    np.testing.assert_allclose(post.classes.sum(-1), 1.0)
    np.testing.assert_allclose(absolute.sum(-1), 1.0)
    # The finite existing catalogue has no three-copy LOH configuration.
    assert np.all(post.classes[..., 3] == 0)


@pytest.mark.parametrize("value", [0, 1, 4, 2.5, float("nan"), True])
def test_unsupported_baseline_fails_before_processing(value, tmp_path):
    with pytest.raises(ValueError, match="baseline_ploidy"):
        api.infer(
            "/nonexistent/prepared.h5",
            out=tmp_path / "run",
            model=api.HaplotypeCNModel1(baseline_ploidy=value),
        )
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize(
    "model_type", [api.HaplotypeCNModel1, api.HaplotypeCNModelLarge]
)
def test_triploid_api_propagates_to_all_fits_and_exports(tmp_path, model_type):
    from test_cli import example_bundle

    r = api.infer(
        prepared_from_bundle(example_bundle(), kind="dual"),
        model=model_type(baseline_ploidy=3),
        options=api.InferenceOptions(
            bootstraps=20,
            draws=16,
            skip_signal=True,
            hf_refinement=False,
            cn_refinement=False,
        ),
    )
    for post in [
        r.fit.posterior,
        r.fit.pooled_fit.initial_phase.posterior,
        r.fit.pooled_fit.final_phase.posterior,
    ]:
        assert post.model.baseline_ploidy == 3
    assert r.group_calls.model.baseline_ploidy == 3
    assert r.baseline_ploidy == 3 and r.class_names[0] == "baseline"
    r.save(tmp_path / "result")
    with h5py.File(tmp_path / "result/result.h5") as h:
        assert h.attrs["baseline_ploidy"] == 3
        assert h["classes"].asstr()[0] == "baseline"
        np.testing.assert_allclose(
            h["copy_number_probabilities"][:], r.copy_number_probabilities
        )
    genes = r.barcode_cn_table(barcode=r.bundle.barcodes[0])
    disk = pd.read_csv(
        tmp_path / "result/barcode_cn_genes.csv.gz", dtype={"barcode": str}
    )
    pd.testing.assert_frame_equal(
        genes,
        disk[disk.barcode == r.bundle.barcodes[0]].reset_index(drop=True),
        check_dtype=False,
        check_exact=False,
    )
    assert set(genes.baseline_ploidy) == {3}
    assert "p_baseline" in genes and "p_diploid" not in genes
    assert set(genes.map_copy_number) <= set(model_type().copy_numbers)
    assert "pooled_p_baseline" in r.group_cn_table()
    figure = r.plot_summary()
    try:
        assert any(
            "Baseline (CN3)" in text.get_text()
            for legend in figure.legends
            for text in legend.texts
        )
    finally:
        from matplotlib import pyplot as plt

        plt.close(figure)
