from dataclasses import replace

import numpy as np
import pytest
from test_cohort_boundary import TinyHaplotype, mirrored_data
from test_reference_depth import _make_counts_bundle

from barcodecnv import DepthOptions, api
from barcodecnv.cohort_calibration import fit_cohort_depth_step
from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
from barcodecnv.model import Parameters
from barcodecnv.reference_variational import SharedReferenceFactors


def test_dual_depth_update_matches_full_expected_log_likelihood_with_missing_reference():
    data = mirrored_data()
    g = data.genes
    data = replace(
        data, genes=replace(g, expected=np.where(g.gene == 0, 0, g.expected))
    )
    model = TinyHaplotype(depth_family="nb")
    initial = Parameters(0.04, mu=-0.1, allele_logit_bias=0.05)
    opts = DepthOptions(0, reference_error_sd=0.10, rescue_zero_reference=True)
    work = SharedReferenceCohortEvidence.from_data(data, model, initial, opts)
    post, _, ok = work.infer((0, 2, 4), [0.13])
    assert ok
    domains = [(work, post, [0.13])]
    update = fit_cohort_depth_step(domains)
    assert (
        update.converged
        and update.parameters.allele_logit_bias == initial.allele_logit_bias
    )

    def direct(p):
        ref = SharedReferenceFactors(data, model, p, opts, work.marker_indices)
        value = 0.0
        for mass, chains, factors in zip(
            post.component_weights, post.cn_chains, post.reference_factors, strict=True
        ):
            for f in factors.genes:
                active, terms, *_ = ref._terms(f.gene)
                seg = np.searchsorted(
                    post.cuts[1:], ref.depth.markers[f.gene], side="right"
                )
                states = np.stack([c.probabilities[seg] for c in chains])[active]
                value += mass * np.einsum(
                    "n,nbs,bs->", f.weights, terms(f.nodes), states
                )
        return value

    assert update.objective_gain == pytest.approx(
        direct(update.parameters) - direct(initial), abs=2e-8
    )
    fit = api.calibrate_cohort_depth(domains, max_iterations=2)
    scores = [r["score"] for r in fit.history]
    assert scores[1] >= scores[0] + update.objective_gain - 1e-7
    assert np.all(np.diff(scores) >= -1e-7)
    assert work.reference.parameters == initial
    assert fit.domains[0][0].reference.parameters == fit.parameters


def test_native_cli_without_supplied_depth_calibrates_and_replays(tmp_path):
    import json

    from barcodecnv.cli import main
    from barcodecnv.workspaces import DepthParameters

    rng = np.random.default_rng(469)
    counts = rng.negative_binomial(30, 30 / (30 + 90), (5, 12))
    prep = _make_counts_bundle(counts, np.full(12, 0.001), [80000] * 5)
    source = tmp_path / "prepared.h5"
    prep.write(source)
    config = dict(
        model=dict(type="TotalCNModel3States", fields=dict(depth_family="nb")),
        depth_options=dict(
            reference_error_sd=0,
            reference_outlier_probability=0,
            outlier_probability=0,
            likelihood_threads=1,
        ),
        options=dict(search_threads=1, focal_candidates=0),
    )
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    out = tmp_path / "result"
    assert (
        main(["infer-cohort", str(source), "--config", str(path), "--out", str(out)])
        == 0
    )
    result = api.load_result(out)
    pars = DepthParameters(**result.settings["parameters"])
    assert pars.mu == pytest.approx(np.log(90 / 80), abs=0.09)
    assert 0.005 < pars.alpha < 0.09
    history = result.settings["depth_calibration"]["history"]
    assert len(history) >= 2 and np.all(np.diff([r["score"] for r in history]) >= -1e-7)
    replay = api.infer_cohort(
        prep,
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=pars,
        depth_options=DepthOptions(**config["depth_options"]),
        options=api.SharedBoundaryOptions(**config["options"]),
    )
    assert result.score == pytest.approx(replay.score, abs=1e-9)
    assert result.memberships.equals(replay.memberships)


def test_reference_free_calibration_leaves_absolute_offset_unidentified():
    from test_cohort_reference import counts_data

    from barcodecnv.workspaces import DepthParameters

    data = counts_data([[21, 44, 63], [45, 100, 110]], reference=False)
    opts = DepthOptions(0, rescue_zero_reference=True, likelihood_threads=1)
    model = api.TotalCNModel3States(depth_family="nb")
    outputs = []
    for mu in (-3.1, 0.9):
        work = SharedReferenceCohortEvidence.from_data(
            data, model, DepthParameters(0.1, mu), opts
        )
        post, _, ok = work.infer((0, 3), [])
        assert ok
        update = fit_cohort_depth_step([(work, post, [])])
        assert update.converged and update.parameters.mu == mu
        outputs.append((update.parameters.alpha, update.objective_gain))
    np.testing.assert_allclose(outputs[0], outputs[1], atol=1e-8)


def test_translating_shared_scales_preserves_rates_and_matches_gaussian_prior_optimum():
    from test_cohort_reference import counts_data

    from barcodecnv.cohort_calibration import _shift_reference_scales
    from barcodecnv.workspaces import DepthParameters

    data = counts_data([[151, 88], [137, 77]])
    pars = DepthParameters(0.04, mu=-0.30)
    model = api.TotalCNModel3States(depth_family="nb")
    sd = 0.35
    opts = DepthOptions(0, reference_error_sd=sd)
    w = SharedReferenceCohortEvidence.from_data(data, model, pars, opts)
    p, _, ok = w.infer((0, 2), [])
    assert ok
    domains = [(w, p, [])]
    shift, gain = _shift_reference_scales(domains, pars.mu, (-2, 2))
    mean = (
        sum(
            mass * sum(g.weights @ g.nodes for g in ref.genes)
            for mass, ref in zip(p.component_weights, p.reference_factors, strict=True)
        )
        / 2
    )
    assert shift == pytest.approx(mean + sd**2 / 2, abs=1e-7)
    assert gain == pytest.approx(2 * shift**2 / (2 * sd**2), abs=1e-7)
    updated = SharedReferenceFactors(
        data, model, replace(pars, mu=pars.mu + shift), opts, w.marker_indices
    )
    for gene in p.reference_factors[0].genes:
        original_terms = w.reference._terms(gene.gene)[1]
        new_terms = updated._terms(gene.gene)[1]
        np.testing.assert_allclose(
            original_terms(gene.nodes), new_terms(gene.nodes - shift), atol=1e-10
        )
