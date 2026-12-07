"""Known-baseline dosage, allele evidence and baseline-relative reporting."""

import numpy as np
import pytest
from _helpers import _synthetic_dual_bundle
from scipy.stats import poisson

from barcodecnv import (
    HaplotypeCNModel1,
    HaplotypeCNModelLarge,
    InferenceOptions,
    api,
    infer,
    with_reference,
)
from barcodecnv.calling.depth_controls import DepthOptions, DepthWorkspace
from barcodecnv.calling.joint import infer_joint
from barcodecnv.calling.model import (
    Parameters,
    allele_terms,
    depth_emissions,
)
from barcodecnv.io.data import AlleleCounts, GeneCounts, Grid, Loci, PreparedCounts
from barcodecnv.prep.evidence import prepared_from_bundle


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
        Loci(ix, pos, ix * 0.01),
    )


@pytest.mark.parametrize("baseline", [2, 3])
def test_dosage_and_orientation_priors(baseline):
    d = triploid_example()
    m = HaplotypeCNModel1(baseline_ploidy=baseline, depth_family="nb")
    emission = depth_emissions(d, Parameters(0.0), m)[0]
    for k, state in enumerate(m.states):
        # bdel / CN0 has a deliberate small nonzero rate; other folds equal CN / baseline.
        dosage = (
            (state.h1 + state.h2) / baseline
            if (state.h1 + state.h2) > 0
            else 0.1 / baseline
        )
        np.testing.assert_allclose(
            emission[:, k], poisson.logpmf(d.genes.count, 150 * dosage), atol=1e-11
        )
    selected = np.array(
        [s.h1 + s.h2 == baseline and min(s.h1, s.h2) > 0 for s in m.states]
    )
    assert m.initial[selected].sum() == pytest.approx(0.8)
    assert m.initial.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(np.exp(m.cn_transitions(d.grid)).sum(-1), 1.0)


def test_ploidy_changes_dosage_not_allele_model_or_contamination():
    d = triploid_example()
    p = Parameters(0.2)
    two, three = HaplotypeCNModel1(), HaplotypeCNModel1(baseline_ploidy=3)
    # Shared allele-copy configurations have identical allele likelihoods across baselines.
    idx2 = {(s.h1, s.h2): i for i, s in enumerate(two.states)}
    idx3 = {(s.h1, s.h2): i for i, s in enumerate(three.states)}
    shared = sorted(set(idx2) & set(idx3))
    a2, a3 = allele_terms(d, two, p), allele_terms(d, three, p)
    for cfg in shared:
        np.testing.assert_array_equal(a2[:, idx2[cfg], :], a3[:, idx3[cfg], :])
    # Contaminants remain centred on normalized reference abundance, not on a
    # particular absolute CN state; their likelihood must be state-independent.
    work = [DepthWorkspace(d, m, DepthOptions(0.5)) for m in [two, three]]
    for w in work:
        w.emissions(p)
    np.testing.assert_array_equal(work[0]._outlier, work[1]._outlier)


@pytest.mark.parametrize("baseline", [2, 3])
def test_inference_and_summaries_follow_model_state_order(baseline):
    from barcodecnv.calling.fitting import infer_cn

    class ReorderedModel(HaplotypeCNModel1):
        @property
        def states(self):
            return tuple(reversed(super().states))

    data, parameters = triploid_example(), Parameters(0.1)
    models = [
        cls(baseline_ploidy=baseline, depth_family="nb")
        for cls in (HaplotypeCNModel1, ReorderedModel)
    ]
    for infer_fn in (infer_cn, infer_joint):
        original, reordered = [infer_fn(data, m, parameters) for m in models]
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
    assert np.min(absolute[:15, m.copy_numbers.index(3)]) > 0.95
    assert np.min(absolute[17:, m.copy_numbers.index(2)]) > 0.95
    assert np.min(post.classes[0, :15, 0]) > 0.95
    assert np.min(post.classes[0, 17:, 2]) > 0.95
    np.testing.assert_allclose(post.classes.sum(-1), 1.0)
    np.testing.assert_allclose(absolute.sum(-1), 1.0)
    # 3N catalogue includes +1 copy gain (CN=4: 2+2, 3+1) and triploid CN-LOH (3+0).
    pairs = {(max(s.h1, s.h2), min(s.h1, s.h2)) for s in m.states}
    assert {(2, 1), (1, 1), (2, 0), (3, 0), (2, 2), (3, 1), (5, 1), (0, 0)}.issubset(
        pairs
    )


def test_triploid_single_copy_gain_calls_cn4():
    # AAB (CN=3) background followed by AAAB (CN=4, 1.33x gain, 3:1 alleles).
    n = 32
    ix = np.arange(n)
    pos = ix * 1_000_000 + 1
    d = PreparedCounts(
        Grid(("chr1",) * n, pos, pos),
        ("barcode",),
        GeneCounts(
            np.zeros(n, int),
            ix,
            np.r_[np.full(16, 150), np.full(16, 200)],
            np.full(n, 150.0),
            np.ones(n),
        ),
        AlleleCounts(
            np.zeros(n, int),
            ix,
            np.r_[np.full(16, 60), np.full(16, 90)],
            np.r_[np.full(16, 30), np.full(16, 30)],
            np.ones(n),
        ),
        Loci(ix, pos, ix * 0.01),
    )
    m = HaplotypeCNModel1(baseline_ploidy=3, depth_family="nb")
    post = infer_joint(d, m, Parameters(0.03), depth_options=DepthOptions(0.05))
    absolute = post.copy_number_probabilities[0]
    assert np.min(absolute[:14, m.copy_numbers.index(3)]) > 0.95
    assert np.min(absolute[18:, m.copy_numbers.index(4)]) > 0.95
    assert np.min(post.classes[0, 18:, 1]) > 0.95


@pytest.mark.parametrize("value", [0, 1, 5, 2.5, float("nan"), True])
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
@pytest.mark.parametrize("ploidy", [3, 4])
def test_supplied_ploidy_api_propagates_to_all_fits_and_exports(
    tmp_path, model_type, ploidy
):
    from test_cli import example_bundle

    r = api.infer(
        prepared_from_bundle(example_bundle(), kind="dual"),
        model=model_type(baseline_ploidy=ploidy),
    )
    assert r.calls.model.baseline_ploidy == ploidy
    r.save(tmp_path / "result")
    loaded = api.load_result(tmp_path / "result")
    assert loaded.calls.model.baseline_ploidy == ploidy
    np.testing.assert_allclose(loaded.calls.probabilities, r.calls.probabilities)
    assert loaded.calls.probabilities.shape[-1] == len(
        model_type(baseline_ploidy=ploidy).states
    )


def test_legacy_v040_triploid_snapshot_loads_with_10_state_catalogue(tmp_path):
    """Cross-version fixture: 0.4.0 3N snapshots (no catalogue_version) restore cleanly."""
    import hashlib
    import json

    from test_cli import example_bundle

    legacy_model = api.HaplotypeCNModel1(baseline_ploidy=3, catalogue_version=1)
    assert len(legacy_model.states) == 10
    assert len(api.HaplotypeCNModel1(baseline_ploidy=3).states) == 15

    r = api.infer(
        prepared_from_bundle(example_bundle(), kind="dual"),
        model=legacy_model,
    )
    out_dir = tmp_path / "legacy_3n"
    r.save(out_dir)

    # Strip catalogue_version from snapshot/calls/stage.json (exact 0.4.0 format) and update parent digest
    calls_manifest = out_dir / "snapshot/calls/stage.json"
    spec = json.loads(calls_manifest.read_text())

    def _strip_key(obj, key):
        if isinstance(obj, dict):
            if obj.get("type") == "dict" and isinstance(obj.get("items"), list):
                obj["items"] = [pair for pair in obj["items"] if pair[0] != key]
            for v in obj.values():
                _strip_key(v, key)
        elif isinstance(obj, list):
            for v in obj:
                _strip_key(v, key)

    _strip_key(spec["payload"], "catalogue_version")
    assert "catalogue_version" not in json.dumps(spec["payload"])
    calls_manifest.write_text(json.dumps(spec, indent=2) + "\n")

    grp_manifest = out_dir / "snapshot/stage.json"
    gspec = json.loads(grp_manifest.read_text())
    with calls_manifest.open("rb") as h:
        gspec["files"]["calls/stage.json"] = hashlib.file_digest(
            h, "sha256"
        ).hexdigest()
    grp_manifest.write_text(json.dumps(gspec, indent=2) + "\n")

    loaded = api.load_result(out_dir)
    assert loaded.calls.model.baseline_ploidy == 3
    assert loaded.calls.model.catalogue_version == 1
    assert len(loaded.calls.model.states) == 10
    assert loaded.calls.assess_regions().state_labels == (
        "1+1",
        "1+0",
        "2+0",
        "2+1",
        "5+1",
        "0+0",
    )
    np.testing.assert_allclose(loaded.calls.probabilities, r.calls.probabilities)


def test_triploid_model_logs_native_baseline_ploidy_inferred():
    prep = with_reference(_synthetic_dual_bundle(seed=106), "self")
    res = infer(
        prep,
        model=HaplotypeCNModelLarge(baseline_ploidy=3),
        options=InferenceOptions(
            shared_phase=False, search_threads=2, likelihood_threads=2
        ),
    )
    assert res.metadata["resolved"]["baseline_ploidy"] == 3
    assert res.metadata["resolved"]["baseline_ploidy_inferred"] == pytest.approx(3.0)
