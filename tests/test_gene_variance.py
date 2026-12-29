"""Local RNA variance used by discovery, centering and clone grouping."""

from dataclasses import replace

import numpy as np
import pytest
from _helpers import count_boundary_prepared

from barcodecnv.core.numerics.gene_variance import dispersion_batches, gene_variance


def test_coherent_dosage_changes_and_shared_bias_are_retained():
    cn = np.full((6, 80), 2.0)
    cn[:3, 20:60] = 1.0
    cn[:, 40] *= 4
    data = count_boundary_prepared(cn).bundle.prepared()
    variance = gene_variance(data, 0.05).reshape(cn.shape)
    np.testing.assert_array_equal(variance[:, 30:50], 0)
    cn[1, 39] *= 16
    data = count_boundary_prepared(cn).bundle.prepared()
    v = gene_variance(data, 0.05).reshape(cn.shape)
    assert np.all(v[:, 39] > 1)
    np.testing.assert_array_equal(v, np.broadcast_to(v[0], cn.shape))
    np.testing.assert_array_equal(v[:, 40], 0)
    weight = data.genes.weight.copy()
    weight[80 + 39] = 0
    masked = replace(data, genes=replace(data.genes, weight=weight))
    np.testing.assert_array_equal(
        gene_variance(masked, 0.05).reshape(cn.shape)[:, 39], 0
    )


def test_genomic_order_and_exact_poisson():
    cn = np.full((5, 36), 2.0)
    cn[:3, :17] = 1
    cn[0, 9] = 20
    data = count_boundary_prepared(cn).bundle.prepared()
    assert gene_variance(data, 0) is None
    assert (
        gene_variance(count_boundary_prepared(cn[:1]).bundle.prepared(), 0.05) is None
    )
    perm = np.random.default_rng(31).permutation(36)
    ix = np.arange(cn.size).reshape(cn.shape)[:, perm].ravel()
    shuffled = replace(
        data,
        genes=replace(
            data.genes,
            **{
                k: getattr(data.genes, k)[ix]
                for k in ("count", "expected", "gene", "marker", "weight")
            },
        ),
    )
    np.testing.assert_allclose(
        gene_variance(shuffled, 0.05), gene_variance(data, 0.05)[ix]
    )


@pytest.mark.parametrize("family", ["pln", "nb"])
@pytest.mark.parametrize("alpha", [0.0, 0.05])
def test_inlier_mean_and_gene_variance(family, alpha):
    mu = -0.28
    var = np.array([0.0, 0.01, 1.0, 0.01])
    seen = np.zeros(len(var), int)
    for rows, shift, sd, dispersion in dispersion_batches(family, mu, alpha, var):
        seen[rows] += 1
        assert dispersion == pytest.approx(np.expm1(sd**2))
        if family == "pln":
            assert shift + sd**2 / 2 == pytest.approx(mu + np.log1p(alpha) / 2)
        else:
            assert shift == mu
        np.testing.assert_allclose(
            sd, np.sqrt(np.log1p(alpha) + np.log1p(var[rows])), rtol=0.08
        )
    assert np.all(seen == 1)


@pytest.mark.parametrize("dual", [False, True])
def test_discovery_and_grouping_use_same_variance(dual, monkeypatch, tmp_path):
    from _helpers import constant_bundle
    from scipy.sparse import csc_matrix

    from barcodecnv import api
    from barcodecnv.calling import region_states, shared_boundaries
    from barcodecnv.grouping import segment_evidence
    from barcodecnv.prep.evidence import prepared_from_bundle

    bundle = constant_bundle(dual)
    y = bundle.expression.toarray()
    y[10, bundle.membership == 0] = 400
    data = prepared_from_bundle(replace(bundle, expression=csc_matrix(y)))
    seen = []

    def record(data, alpha):
        v = gene_variance(data, alpha)
        seen.append(v)
        return v

    monkeypatch.setattr(shared_boundaries, "gene_variance", record)
    calls = api.fit_shared_boundaries(
        data, options=api.SharedBoundaryOptions(centromeres=()), min_alpha=0.05
    )
    assert seen and seen[0][10] > 0
    discovery = seen.pop()
    # Composition and uncached regional calls must reproduce discovery when
    # the requested intervals coincide with the original segments.
    rescored = region_states.assess_region_states(calls)
    np.testing.assert_allclose(
        rescored.log_likelihoods, calls.state_evidence.log_likelihoods, atol=1e-9
    )
    opts = api.SubclonalMixtureOptions(threads=1, restarts=1)
    monkeypatch.setattr(segment_evidence, "gene_variance", record)
    fitted = api.group_clones(calls, options=opts)
    np.testing.assert_allclose(seen[-1], discovery)
    fitted.save(tmp_path / "fit")
    restored = api.load_result(tmp_path / "fit")
    np.testing.assert_allclose(
        restored.segment_log_likelihoods, fitted.segment_log_likelihoods
    )
    monkeypatch.setattr(segment_evidence, "gene_variance", lambda data, alpha: None)
    baseline = api.group_clones(calls, options=opts)
    assert not np.allclose(
        fitted.segment_log_likelihoods, baseline.segment_log_likelihoods, equal_nan=True
    )
