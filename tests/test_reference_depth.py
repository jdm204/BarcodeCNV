"""Gene-shared reference error model and zero-reference gene rescue tests."""

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from barcodecnv import DepthOptions, Grid, Loci, api
from barcodecnv.calibration_checkpoint import fingerprint
from barcodecnv.fitting import FitOptions
from barcodecnv.model import depth_emissions
from barcodecnv.reference_depth import ReferenceDepthCache, gene_shared_emissions
from barcodecnv.region_states import assess_region_states
from barcodecnv.shared_boundaries import SharedBoundaryOptions
from barcodecnv.workspaces import DepthParameters


def _make_counts_bundle(
    counts_bg,
    ext_rho,
    exposures_cells,
    *,
    chrom="chr1",
    spacing=150_000,
):
    b_count, g_count = counts_bg.shape
    positions = np.arange(1, g_count + 1) * spacing
    bundle = api.CellBundle(
        Grid((chrom,) * g_count, positions, positions + 1000),
        Loci([], [], []),
        tuple(f"g{i}" for i in range(g_count)),
        np.arange(g_count),
        np.asarray(ext_rho, dtype=float),
        tuple(f"c{i}" for i in range(b_count)),
        tuple(f"b{i:02d}" for i in range(b_count)),
        np.asarray(exposures_cells, dtype=float),
        csc_matrix(np.asarray(counts_bg, dtype=int).T),
        csc_matrix((0, b_count)),
        csc_matrix((0, b_count)),
        np.array([]),
    )
    return api.prepared_from_bundle(bundle)


def _simulate_cohort(
    rng,
    cn_bg,
    true_rho,
    ext_rho,
    *,
    alpha=0.05,
    exposures=None,
):
    b_count, g_count = cn_bg.shape
    if exposures is None:
        exposures = rng.uniform(40_000.0, 120_000.0, size=b_count)
    sigma = float(np.sqrt(np.log1p(alpha)))
    folds = cn_bg / 2.0
    means = exposures[:, None] * true_rho[None, :] * folds
    z = rng.normal(-0.5 * sigma**2, sigma, size=(b_count, g_count))
    counts = rng.poisson(np.maximum(means * np.exp(z), 0.0))
    return _make_counts_bundle(counts, ext_rho, exposures)


def test_depth_options_validation_and_checkpoint_fingerprint():
    robust = DepthOptions.cohort_robust()
    assert robust.uses_gene_shared_reference
    assert robust.reference_error_sd == pytest.approx(0.35)
    assert robust.reference_outlier_probability == pytest.approx(0.05)
    assert robust.rescue_zero_reference is True
    assert not DepthOptions().uses_gene_shared_reference

    for bad in (
        {"reference_error_sd": -0.1},
        {"reference_error_sd": np.inf},
        {"reference_outlier_probability": -0.01},
        {"reference_outlier_probability": 1.0},
        {"reference_outlier_log_sd": 0.0},
        {"rescue_zero_reference": 1},
    ):
        with pytest.raises(ValueError):
            DepthOptions(**bad)

    rng = np.random.default_rng(1001)
    prep = _simulate_cohort(
        rng,
        np.full((4, 10), 2.0),
        np.full(10, 0.002),
        np.full(10, 0.002),
    )
    data = prep.bundle.prepared()
    model = api.TotalCNModel3States()
    init = DepthParameters(0.05)
    fit_opts = FitOptions()
    base_fp = fingerprint(data, model, init, robust, fit_opts)
    assert base_fp != fingerprint(
        data,
        model,
        init,
        DepthOptions.cohort_robust(reference_error_sd=0.5),
        fit_opts,
    )
    assert base_fp != fingerprint(
        data,
        model,
        init,
        DepthOptions.cohort_robust(reference_outlier_probability=0.1),
        fit_opts,
    )
    assert base_fp != fingerprint(
        data,
        model,
        init,
        DepthOptions.cohort_robust(rescue_zero_reference=False),
        fit_opts,
    )


@pytest.mark.parametrize("family", ["pln", "nb"])
def test_single_barcode_exact_reduction(family):
    rng = np.random.default_rng(1002)
    counts = rng.poisson(25.0, size=(1, 14))
    ext_rho = np.full(14, 0.001)
    ext_rho[5] = 0.0
    prep = _make_counts_bundle(counts, ext_rho, [30_000.0])
    data = prep.bundle.prepared()
    model = api.TotalCNModel6States(depth_family=family)
    params = DepthParameters(alpha=0.08, mu=-0.04)

    exact = depth_emissions(data, params, model, outlier_probability=0.0)
    opts = DepthOptions(
        outlier_probability=0.0,
        reference_error_sd=0.0,
        reference_outlier_probability=0.0,
        rescue_zero_reference=True,
    )
    shared = gene_shared_emissions(ReferenceDepthCache(data, opts), params, model)
    np.testing.assert_allclose(shared, exact, atol=1e-12)


@pytest.mark.parametrize("b_count", [20, 60])
def test_misreferenced_diploid_gene_cluster_resists_false_cuts_across_cohort_sizes(
    b_count,
):
    rng = np.random.default_rng(2000 + b_count)
    g_count = 80
    ext_rho = np.full(g_count, 0.001)
    true_rho = ext_rho.copy()
    true_rho[35:38] *= 2.2
    prep = _simulate_cohort(
        rng,
        np.full((b_count, g_count), 2.0),
        true_rho,
        ext_rho,
        exposures=np.full(b_count, 80_000.0),
    )
    model = api.TotalCNModel6States(depth_family="pln")
    params = DepthParameters(alpha=0.05, mu=0.0)
    b_opts = SharedBoundaryOptions(centromeres=(), search_threads=2)

    legacy = api.fit_shared_boundaries(
        prep,
        model=model,
        parameters=params,
        options=b_opts,
        depth_options=DepthOptions(0.05, likelihood_threads=2),
    )
    assert len(legacy.search.iloc[-1].cuts) > 2

    robust = api.fit_shared_boundaries(
        prep,
        model=model,
        parameters=params,
        options=b_opts,
        depth_options=DepthOptions.cohort_robust(likelihood_threads=2),
    )
    assert robust.search.iloc[-1].cuts == (0, g_count)


def test_subclonal_cna_recovers_boundaries_and_carriers_under_severe_reference_mismatch():
    rng = np.random.default_rng(3001)
    b_count, g_count = 17, 80
    ext_rho = rng.uniform(0.0005, 0.002, size=g_count)
    true_rho = ext_rho.copy()
    mis_idx = rng.choice(g_count, size=24, replace=False)
    true_rho[mis_idx] *= np.exp(
        rng.choice([-1.0, 1.0], size=24) * rng.uniform(1.2, 2.1, size=24)
    )
    cn = np.full((b_count, g_count), 2.0)
    cn[:7, 25:55] = 3.0
    prep = _simulate_cohort(rng, cn, true_rho, ext_rho)

    model = api.TotalCNModel6States(depth_family="pln")
    params = DepthParameters(alpha=0.05, mu=0.0)
    calls = api.fit_shared_boundaries(
        prep,
        model=model,
        parameters=params,
        options=SharedBoundaryOptions(centromeres=(), search_threads=2),
        depth_options=DepthOptions.cohort_robust(likelihood_threads=2),
    )
    cuts = calls.search.iloc[-1].cuts
    assert len(cuts) == 4
    assert abs(cuts[1] - 25) <= 2
    assert abs(cuts[2] - 55) <= 2

    mid_states = [
        model.states[k].total_cn for k in calls.probabilities[:, 40].argmax(axis=1)
    ]
    assert mid_states == [3] * 7 + [2] * 10

    grouped = api.group_clones(calls)
    assert len(set(grouped.groups[:7])) == 1
    assert len(set(grouped.groups[7:])) == 1
    assert grouped.groups[0] != grouped.groups[7]


def test_zero_reference_gene_rescue_recovers_subclonal_cna_without_clonal_bias():
    rng = np.random.default_rng(4001)
    b_count, g_count = 12, 80
    true_rho = np.full(g_count, 0.001)
    ext_rho = np.zeros(g_count)
    ext_rho[:15] = 0.001
    cn = np.full((b_count, g_count), 2.0)
    cn[:5, 30:50] = 3.0
    prep = _simulate_cohort(
        rng,
        cn,
        true_rho,
        ext_rho,
        exposures=np.full(b_count, 80_000.0),
    )
    # Mark gene 75 completely unexpressed as well as zero-reference
    expr = prep.bundle.expression.tolil()
    expr[75, :] = 0
    prep = api.prepared_from_bundle(
        api.CellBundle(
            prep.bundle.grid,
            prep.bundle.loci,
            prep.bundle.gene_ids,
            prep.bundle.gene_markers,
            prep.bundle.reference_fractions,
            prep.bundle.cell_ids,
            prep.bundle.barcode_labels,
            prep.bundle.libraries,
            expr.tocsc(),
            prep.bundle.h1,
            prep.bundle.h2,
            prep.bundle.het,
        )
    )

    model = api.TotalCNModel6States(depth_family="pln")
    params = DepthParameters(alpha=0.05, mu=0.0)
    b_opts = SharedBoundaryOptions(centromeres=(), search_threads=2)

    unrescued = api.fit_shared_boundaries(
        prep,
        model=model,
        parameters=params,
        options=b_opts,
        depth_options=DepthOptions(0.05, rescue_zero_reference=False),
    )
    assert not unrescued.assessed[30:50].any()

    rescued = api.fit_shared_boundaries(
        prep,
        model=model,
        parameters=params,
        options=b_opts,
        depth_options=DepthOptions.cohort_robust(likelihood_threads=2),
    )
    assert rescued.assessed[30:50].all()
    assert not rescued.assessed[75]
    cuts = rescued.search.iloc[-1].cuts
    # Note: cut indices are over usable markers (79 markers since marker 75 is unexpressed)
    assert len(cuts) == 4
    mid_states = [
        model.states[k].total_cn for k in rescued.probabilities[:, 40].argmax(axis=1)
    ]
    assert mid_states == [3] * 5 + [2] * 7

    # Clonal doubling on zero-reference genes must NOT create clonal gain calls
    cn_clonal = np.full((b_count, g_count), 2.0)
    cn_clonal[:, 30:50] = 4.0
    prep_clonal = _simulate_cohort(
        rng,
        cn_clonal,
        true_rho,
        ext_rho,
        exposures=np.full(b_count, 80_000.0),
    )
    clonal_zero_ref = api.fit_shared_boundaries(
        prep_clonal,
        model=model,
        parameters=params,
        options=b_opts,
        depth_options=DepthOptions.cohort_robust(likelihood_threads=2),
    )
    assert clonal_zero_ref.search.iloc[-1].cuts == (0, g_count)
    assert all(
        model.states[k].total_cn == 2
        for k in clonal_zero_ref.probabilities[:, 40].argmax(axis=1)
    )


def test_clonal_deletion_with_outliers_and_majority_carrier_subclonal_gain():
    rng = np.random.default_rng(5001)
    b_count, g_count = 17, 90
    ext_rho = np.full(g_count, 0.001)
    true_rho = ext_rho.copy()
    # Lineage-silenced cluster outside deletion + 10x mis-referenced gene inside deletion
    true_rho[10:12] = 0.0
    true_rho[45] *= 10.0
    cn_del = np.full((b_count, g_count), 2.0)
    cn_del[:, 30:65] = 1.0
    prep_del = _simulate_cohort(
        rng,
        cn_del,
        true_rho,
        ext_rho,
        exposures=np.full(b_count, 70_000.0),
    )
    model = api.TotalCNModel6States(depth_family="pln")
    params = DepthParameters(alpha=0.05, mu=0.0)
    b_opts = SharedBoundaryOptions(centromeres=(), search_threads=2)

    calls_del = api.fit_shared_boundaries(
        prep_del,
        model=model,
        parameters=params,
        options=b_opts,
        depth_options=DepthOptions.cohort_robust(likelihood_threads=2),
    )
    assert calls_del.search.iloc[-1].cuts == (0, 30, 65, g_count)
    assert [
        model.states[k].total_cn for k in calls_del.probabilities[:, 45].argmax(axis=1)
    ] == [1] * b_count
    assert [
        model.states[k].total_cn for k in calls_del.probabilities[:, 10].argmax(axis=1)
    ] == [2] * b_count

    # Majority-carrier (14/17) subclonal gain does not invert baseline
    cn_maj = np.full((b_count, g_count), 2.0)
    cn_maj[:14, 25:65] = 3.0
    prep_maj = _simulate_cohort(
        rng,
        cn_maj,
        ext_rho,
        ext_rho,
        exposures=np.full(b_count, 70_000.0),
    )
    calls_maj = api.fit_shared_boundaries(
        prep_maj,
        model=model,
        parameters=params,
        options=b_opts,
        depth_options=DepthOptions.cohort_robust(likelihood_threads=2),
    )
    cuts_maj = calls_maj.search.iloc[-1].cuts
    assert len(cuts_maj) == 4
    assert abs(cuts_maj[1] - 25) <= 2
    assert abs(cuts_maj[2] - 65) <= 2
    assert [
        model.states[k].total_cn for k in calls_maj.probabilities[:, 45].argmax(axis=1)
    ] == [3] * 14 + [2] * 3


def test_calibration_assess_region_states_and_cli_flags(tmp_path, monkeypatch):
    from barcodecnv.cli import main

    rng = np.random.default_rng(6001)
    b_count, g_count = 10, 60
    ext_rho = np.full(g_count, 0.001)
    true_rho = ext_rho * np.exp(rng.normal(0.0, 0.35, size=g_count))
    true_rho[5:7] = 0.0
    cn = np.full((b_count, g_count), 2.0)
    cn[:4, 20:40] = 3.0
    prep = _simulate_cohort(
        rng,
        cn,
        true_rho,
        ext_rho,
        alpha=0.06,
        exposures=np.full(b_count, 60_000.0),
    )
    calls = api.fit_shared_boundaries(
        prep,
        model=api.TotalCNModel3States(depth_family="nb"),
        options=SharedBoundaryOptions(centromeres=(), search_threads=2),
        depth_options=DepthOptions.cohort_robust(likelihood_threads=2),
    )
    assert calls.parameters.alpha < 0.25
    assert abs(calls.parameters.mu) < 0.35
    rebuilt = assess_region_states(calls)
    np.testing.assert_allclose(
        rebuilt.log_likelihoods,
        calls.state_evidence.log_likelihoods,
        atol=1e-10,
    )

    prep.save(tmp_path / "prepared")
    captured = []
    monkeypatch.setattr(
        api,
        "infer",
        lambda prepared, **kwargs: captured.append(kwargs["options"]),
    )
    rc = main(
        [
            "infer",
            str(tmp_path / "prepared/prepared.h5"),
            "--out",
            str(tmp_path / "out"),
            "--depth-reference-error-sd",
            "0.45",
            "--depth-reference-outlier-probability",
            "0.08",
            "--no-rescue-zero-reference",
        ]
    )
    assert rc == 0
    assert captured[0].depth_reference_error_sd == pytest.approx(0.45)
    assert captured[0].depth_reference_outlier_probability == pytest.approx(0.08)
    assert captured[0].rescue_zero_reference is False


def test_small_quadrature_oracle_agreement_for_clonal_and_subclonal_log_bfs():
    from numpy.polynomial.hermite import hermgauss
    from scipy.special import logsumexp

    from barcodecnv.model import nb_logpmf

    rng = np.random.default_rng(7001)
    exposures = np.array([15_000.0, 30_000.0, 90_000.0, 180_000.0])
    b_count, g_count = len(exposures), 12
    ext_rho = np.full(g_count, 0.001)
    alpha = 0.05

    def exact_quadrature_ll(counts_bg, folds_bg, tau):
        nodes, weights = hermgauss(64)
        q_vals = -0.5 * tau**2 + np.sqrt(2.0) * tau * nodes
        log_w = np.log(weights) - 0.5 * np.log(np.pi)
        total = 0.0
        for g_i in range(counts_bg.shape[1]):
            base_means = exposures * ext_rho[g_i] * folds_bg[:, g_i]
            # shape (64, b_count)
            rates = np.exp(q_vals)[:, None] * base_means[None, :]
            ll_q = nb_logpmf(counts_bg[:, g_i][None, :], rates, alpha).sum(axis=1)
            total += float(logsumexp(log_w + ll_q))
        return total

    # 1. Subclonal [CN3, CN3, CN2, CN2] under a shared 3.5x reference error across unequal exposures
    true_rho = ext_rho * 3.5
    cn_sub = np.array([[3.0], [3.0], [2.0], [2.0]]) * np.ones((1, g_count))
    prep_sub = _simulate_cohort(
        rng, cn_sub, true_rho, ext_rho, alpha=alpha, exposures=exposures
    )
    data_sub = prep_sub.bundle.prepared()
    counts_sub = data_sub.genes.count.reshape(b_count, g_count)
    tau = 0.8
    model = api.TotalCNModel3States(depth_family="nb")
    params = DepthParameters(alpha=alpha, mu=0.0)
    opts = DepthOptions(
        outlier_probability=0.0,
        reference_error_sd=tau,
        reference_outlier_probability=0.0,
        rescue_zero_reference=False,
    )
    em_work = gene_shared_emissions(ReferenceDepthCache(data_sub, opts), params, model)
    em_legacy = depth_emissions(data_sub, params, model, outlier_probability=0.0)

    # State indices in TotalCNModel3States: 0 -> CN1 (0.5), 1 -> CN2 (1.0), 2 -> CN3 (1.5)
    z_true = np.array([2, 2, 1, 1])
    z_dip = np.array([1, 1, 1, 1])
    z_all_gain = np.array([2, 2, 2, 2])

    bf_quad_sub_vs_dip = exact_quadrature_ll(
        counts_sub, cn_sub / 2.0, tau
    ) - exact_quadrature_ll(counts_sub, np.ones_like(cn_sub), tau)
    bf_work_sub_vs_dip = float(
        sum(em_work[b, :, z_true[b]].sum() for b in range(b_count))
        - sum(em_work[b, :, z_dip[b]].sum() for b in range(b_count))
    )
    assert bf_quad_sub_vs_dip > 10.0
    assert bf_work_sub_vs_dip > 10.0

    # Under 3.5x reference error, exact quadrature and working model both prefer true [3,3,2,2]
    # over clonal [3,3,3,3] on the diploid carriers, whereas legacy independent model strongly
    # mis-assigns the diploid barcodes to CN3!
    bf_quad_sub_vs_allgain = exact_quadrature_ll(
        counts_sub, cn_sub / 2.0, tau
    ) - exact_quadrature_ll(counts_sub, np.full_like(cn_sub, 1.5), tau)
    bf_work_sub_vs_allgain = float(
        sum(em_work[b, :, z_true[b]].sum() for b in range(b_count))
        - sum(em_work[b, :, z_all_gain[b]].sum() for b in range(b_count))
    )
    bf_legacy_sub_vs_allgain = float(
        sum(em_legacy[b, :, z_true[b]].sum() for b in range(b_count))
        - sum(em_legacy[b, :, z_all_gain[b]].sum() for b in range(b_count))
    )
    assert bf_quad_sub_vs_allgain > 0.0
    assert bf_work_sub_vs_allgain > 0.0
    assert bf_legacy_sub_vs_allgain < -50.0


def test_reference_rescaling_barcode_specific_outliers_and_unequal_exposures():
    rng = np.random.default_rng(7002)
    exposures = np.linspace(15_000.0, 150_000.0, 12)
    g_count = 50
    ext_rho = np.full(g_count, 0.001)
    cn = np.full((12, g_count), 2.0)
    prep = _simulate_cohort(rng, cn, ext_rho, ext_rho, exposures=exposures)

    # Inject a single-barcode 40x bursty outlier in barcode 0 at gene 22
    expr = prep.bundle.expression.tolil()
    expr[22, 0] = int(exposures[0] * ext_rho[22] * 40)
    prep_burst = api.prepared_from_bundle(
        api.CellBundle(
            prep.bundle.grid,
            prep.bundle.loci,
            prep.bundle.gene_ids,
            prep.bundle.gene_markers,
            prep.bundle.reference_fractions,
            prep.bundle.cell_ids,
            prep.bundle.barcode_labels,
            prep.bundle.libraries,
            expr.tocsc(),
            prep.bundle.h1,
            prep.bundle.h2,
            prep.bundle.het,
        )
    )
    model = api.TotalCNModel6States(depth_family="pln")
    opts = DepthOptions.cohort_robust(likelihood_threads=2)
    calls = api.fit_shared_boundaries(
        prep_burst,
        model=model,
        parameters=DepthParameters(alpha=0.05, mu=0.0),
        options=SharedBoundaryOptions(centromeres=(), search_threads=2),
        depth_options=opts,
    )
    assert calls.search.iloc[-1].cuts == (0, g_count)
    assert all(
        model.states[k].total_cn == 2 for k in calls.probabilities[:, 22].argmax(axis=1)
    )

    # Exact invariance of inlier cohort + within-cohort contrast under inverse
    # rescaling (rho -> c * rho, mu -> mu - log(c)); note reference_outlier_probability=0
    # here because outlier contamination is deliberately anchored at mu=0 exposure.
    scale = 2.75
    prep_scaled = api.prepared_from_bundle(
        api.CellBundle(
            prep_burst.bundle.grid,
            prep_burst.bundle.loci,
            prep_burst.bundle.gene_ids,
            prep_burst.bundle.gene_markers,
            prep_burst.bundle.reference_fractions * scale,
            prep_burst.bundle.cell_ids,
            prep_burst.bundle.barcode_labels,
            prep_burst.bundle.libraries,
            prep_burst.bundle.expression,
            prep_burst.bundle.h1,
            prep_burst.bundle.h2,
            prep_burst.bundle.het,
        )
    )
    opts_inlier = DepthOptions.cohort_robust(
        reference_outlier_probability=0.0, likelihood_threads=2
    )
    em_orig = gene_shared_emissions(
        ReferenceDepthCache(prep_burst.bundle.prepared(), opts_inlier),
        DepthParameters(alpha=0.05, mu=0.1),
        model,
    )
    em_scaled = gene_shared_emissions(
        ReferenceDepthCache(prep_scaled.bundle.prepared(), opts_inlier),
        DepthParameters(alpha=0.05, mu=0.1 - float(np.log(scale))),
        model,
    )
    np.testing.assert_allclose(em_scaled, em_orig, atol=1e-10)


def test_flat_uninformative_barcode_preserves_uniform_likelihood_and_prior_posterior():
    from dataclasses import replace

    rng = np.random.default_rng(7003)
    b_count, g_count = 9, 50
    ext_rho = np.full(g_count, 0.001)
    ext_rho[20:30] = 0.0  # Include rescued zero-reference genes as well
    true_rho = np.full(g_count, 0.001)
    exposures = np.full(b_count, 70_000.0)
    exposures[-1] = 1.0  # Ultra-sparse 1-UMI barcode alongside informative cohort
    cn = np.full((b_count, g_count), 2.0)
    cn[:4, 15:35] = 3.0
    prep = _simulate_cohort(rng, cn, true_rho, ext_rho, exposures=exposures)

    model = api.TotalCNModel6States(depth_family="pln")
    params = DepthParameters(alpha=0.05, mu=0.0)
    opts = DepthOptions.cohort_robust(likelihood_threads=2)

    # 1. Zero-weight barcode in PreparedCounts has identically flat emissions across states
    data = prep.bundle.prepared()
    wt = data.genes.weight.copy()
    wt[data.genes.group == b_count - 1] = 0.0
    data_zero_wt = replace(data, genes=replace(data.genes, weight=wt))
    em_zero = gene_shared_emissions(
        ReferenceDepthCache(data_zero_wt, opts), params, model
    )
    assert np.ptp(em_zero[-1], axis=-1).max() == 0.0

    # 2. End-to-end boundary fit with a 1-UMI zero-count barcode preserves near-zero
    # data informativeness and keeps its posterior anchored at the baseline prior
    expr = prep.bundle.expression.tolil()
    expr[:, -1] = 0
    prep_sparse = api.prepared_from_bundle(
        replace(prep.bundle, expression=expr.tocsc())
    )
    calls = api.fit_shared_boundaries(
        prep_sparse,
        model=model,
        parameters=params,
        options=SharedBoundaryOptions(centromeres=(), search_threads=2),
        depth_options=opts,
    )
    assert calls.state_evidence.informativeness[-1].max() < 1e-2
    assert all(
        model.states[k].total_cn == 2
        for k in calls.probabilities[-1, calls.assessed].argmax(axis=1)
    )
