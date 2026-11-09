"""Reference independence, shared phase, and sparse-boundary behaviour."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from scipy.sparse import csc_matrix
from scipy.special import logsumexp
from test_cli import example_bundle

from barcodecnv import api
from barcodecnv.data import Loci
from barcodecnv.discovery_phase import phase
from barcodecnv.evidence import prepared_from_bundle
from barcodecnv.region_extension import _interval


def options(**kwargs):
    return api.DiscoveryOptions(bootstraps=8, centromeres=(), **kwargs)


def constant_bundle(dual=False):
    b = example_bundle()
    b = replace(b, expression=csc_matrix(np.full(b.expression.shape, 20)))
    if dual:
        # Broad allele-only difference on chr1, balanced expression everywhere.
        a = np.full(b.expression.shape, 5)
        bb = a.copy()
        selected = np.ix_(np.arange(20), np.flatnonzero(b.membership < 4))
        a[selected] = 9
        bb[selected] = 1
        b = replace(
            b,
            loci=Loci(
                np.arange(60),
                b.grid.start,
                np.full(60, 0.5),
                np.tile(np.arange(20) * 0.01, 3),
            ),
            het=np.ones(60),
            h1=csc_matrix(a),
            h2=csc_matrix(bb),
        )
    return b


def test_counts_discovery_is_reference_free_and_never_uses_alleles(
    monkeypatch, tmp_path
):
    import barcodecnv.discovery_phase as hf

    def forbidden(*args, **kwargs):
        pytest.fail("counts discovery used allele code")

    monkeypatch.setattr(hf, "fit", forbidden)
    b = example_bundle()
    a = api.discover_subclonal(prepared_from_bundle(b), options=options())
    other = api.discover_subclonal(
        prepared_from_bundle(replace(b, reference_fractions=np.zeros(len(b.gene_ids)))),
        options=options(),
    )
    np.testing.assert_allclose(
        a.windows[["expr_ab", "expr_ba"]],
        other.windows[["expr_ab", "expr_ba"]],
        equal_nan=True,
    )
    assert a.regions == other.regions
    assert not hasattr(a, "shared_phase")
    x = api.extend_regions(a, options=api.ExtensionOptions(bootstraps=8))
    assert isinstance(x, api.CountsSubclonalDiscoveryResult)
    assert all(r.channels == ("expression",) for r in x.regions)
    assert not list(tmp_path.iterdir())
    x.save(tmp_path / "discovery")
    assert (tmp_path / "discovery/extensions.tsv").is_file()
    assert (tmp_path / "discovery/expression_sampling.tsv").is_file()
    assert x.expression_sampling.equals(a.expression_sampling)


def test_identical_counts_produce_no_seeds_or_fake_extension():
    d = api.discover_subclonal(
        prepared_from_bundle(constant_bundle()), options=options()
    )
    assert not d.regions
    sampling = d.expression_sampling_table()
    assert len(sampling) > 0
    np.testing.assert_allclose(sampling.half_difference, 0, atol=1e-12)
    np.testing.assert_allclose(
        sampling[["half1_bootstrap_sd", "half2_bootstrap_sd"]], 0, atol=1e-12
    )
    sampling.loc[:, "half_difference"] = 99
    assert (d.expression_sampling.half_difference == 0).all()
    x = api.extend_regions(d, options=api.ExtensionOptions(bootstraps=8))
    assert not x.regions
    assert x.metadata["extension_status"] == "no_seeds"


def test_dual_finds_and_extends_expression_neutral_allele_event(tmp_path):
    d = api.discover_subclonal(
        prepared_from_bundle(constant_bundle(dual=True)), options=options()
    )
    assert not d.windows.expression_supported.any()
    assert d.regions and all(r.channels == ("allele",) for r in d.regions)
    assert {r.chromosome for r in d.regions} == {"chr1"}
    x = api.extend_regions(d, options=api.ExtensionOptions(bootstraps=8))
    assert all(r.end >= 20_000_000 for r in x.regions)
    assert x.extensions.accepted.all()
    assert isinstance(x, api.DualSubclonalDiscoveryResult)
    assert np.isfinite(x.shared_phase).any()
    x.save(tmp_path / "dual")
    from barcodecnv.phase_paths import PhasePathPosterior

    restored_paths = PhasePathPosterior.load(tmp_path / "dual/phase_paths.npz")
    np.testing.assert_allclose(
        restored_paths.probabilities, x.shared_phase, equal_nan=True
    )
    # Extension keeps the same phase law, including resets between seed windows.
    np.testing.assert_array_equal(
        x.phase_paths.log_transitions, d.phase_paths.log_transitions
    )
    linked = ~np.isnan(x.phase_paths.log_transitions).any((1, 2))
    b = x.prepared.bundle
    for left, right in zip(b.loci.position[:-1][linked], b.loci.position[1:][linked]):
        assert left // 5_000_000 == right // 5_000_000
    np.testing.assert_allclose(
        np.load(tmp_path / "dual/shared_phase.npy"), x.shared_phase, equal_nan=True
    )
    with pytest.raises(ValueError, match="already extended"):
        api.extend_regions(x)


def test_unreplicated_barcodes_are_reported_not_treated_as_zero_evidence():
    b = example_bundle()
    labels = tuple(f"unique-{i}" for i in range(len(b.cell_ids)))
    d = api.discover_subclonal(
        prepared_from_bundle(replace(b, barcode_labels=labels)), options=options()
    )
    assert not d.regions
    assert len(d.metadata["excluded_barcodes"]) == len(labels)
    assert d.metadata["status"] == "insufficient_replicated_barcodes"


def test_sparse_allele_boundaries_retain_flat_endpoint_ranges():
    edges = np.arange(11) * 1_000_000
    precision = np.zeros(10)
    precision[[2, 5, 8]] = 1
    contrast = np.zeros(10)
    contrast[[2, 5, 8]] = 0.4
    fit = _interval(contrast, precision, edges, 2_000_000, 3_000_000, zero_outside=True)
    assert fit["start_range"] == (0, 2_000_000)
    assert fit["end_range"] == (9_000_000, 10_000_000)
    # Entirely missing data cannot choose even a seed-sized interval.
    assert (
        _interval(
            contrast, np.zeros(10), edges, 2_000_000, 3_000_000, zero_outside=True
        )
        is None
    )


def test_shared_phase_matches_independent_enumeration_and_label_swap():
    e = np.array([[-0.2, -2.0], [-1.0, -0.1], [-0.3, -1.2]])
    transition = np.log(np.array([[[0.9, 0.1], [0.1, 0.9]], [[0.8, 0.2], [0.2, 0.8]]]))
    paths = np.array(list(product(range(2), repeat=3)))
    logs = np.array(
        [
            -np.log(2)
            + e[0, a]
            + e[1, b]
            + e[2, c]
            + transition[0, a, b]
            + transition[1, b, c]
            for a, b, c in paths
        ]
    )
    norm = logsumexp(logs)
    weights = np.exp(logs - norm)
    expected = np.array(
        [[weights[paths[:, i] == s].sum() for s in range(2)] for i in range(3)]
    )
    score, p = phase(e, transition)
    np.testing.assert_allclose(score, norm, atol=1e-12)
    np.testing.assert_allclose(p, expected, atol=1e-12)
    flipped, q = phase(e[:, ::-1].copy(), transition)
    np.testing.assert_allclose(flipped, score)
    np.testing.assert_allclose(q[:, ::-1], p)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bootstraps": 1},
        {"allele_threshold": float("nan")},
        {"window_bp": 0},
        {"centromeres": (("chr1", 5, 2),)},
    ],
)
def test_discovery_options_reject_invalid_controls(kwargs):
    with pytest.raises(ValueError):
        api.DiscoveryOptions(**kwargs)


def test_missing_expression_does_not_disable_dual_allele_discovery():
    b = constant_bundle(dual=True)
    b = replace(b, expression=csc_matrix(b.expression.shape))
    d = api.discover_subclonal(prepared_from_bundle(b), options=options())
    assert d.metadata["expression_status"] == "insufficient_expression_for_centering"
    assert d.regions and all(r.channels == ("allele",) for r in d.regions)
    assert d.windows.expr_ab.isna().all()


def test_unknown_phase_is_preserved_and_diagnostics_are_not_recomputed_on_save(
    tmp_path, monkeypatch
):
    import barcodecnv.discovery_phase as hf

    b = constant_bundle(dual=True)
    d = api.discover_subclonal(
        prepared_from_bundle(b), options=options(excluded_chromosomes=("chr3",))
    )
    assert np.isnan(d.shared_phase[40:]).all()

    def forbidden(*args, **kwargs):
        pytest.fail("saving a result reran phase inference")

    monkeypatch.setattr(hf, "fit", forbidden)
    d.save(tmp_path / "saved")
    scores = d.windows_table()
    scores.loc[:, "af_ab"] = -999
    assert not (d.windows.af_ab == -999).all()
    np.testing.assert_allclose(
        np.load(tmp_path / "saved/shared_phase.npy"), d.shared_phase, equal_nan=True
    )


@pytest.mark.parametrize("zero_outside", [False, True])
def test_refinement_can_contract_expand_and_move_both_seed_edges(zero_outside):
    edges = np.arange(11)
    y = np.zeros(10)
    y[3:6] = 0.4
    for lo, hi in [(1, 8), (4, 5), (2, 5)]:
        fit = _interval(y, np.ones(10), edges, lo, hi, zero_outside=zero_outside)
        assert (fit["start"], fit["end"]) == (3, 6)


def test_refinement_cannot_relocate_to_disconnected_stronger_event():
    y = np.array([0.0, 0.4, 0.4, -10.0, -10.0, -10.0, 2.0, 2.0, 0.0])
    fit = _interval(y, np.ones(len(y)), np.arange(len(y) + 1), 0, 3, zero_outside=True)
    assert (fit["start"], fit["end"]) == (1, 3)


def test_refinement_reports_smallest_tied_extent_and_full_uncertainty():
    y = np.array([0.0, 0.0, 0.5, 0.0, 0.0])
    fit = _interval(
        y, np.array([1.0, 0.0, 1.0, 0.0, 1.0]), np.arange(6), 1, 4, zero_outside=True
    )
    assert (fit["start"], fit["end"]) == (2, 3)
    assert fit["start_range"] == (1, 2)
    assert fit["end_range"] == (3, 4)


def append_zero_genes(bundle):
    """Add rows inside windows, beyond chromosome ends, and on a new chromosome."""
    from scipy.sparse import vstack

    from barcodecnv import Grid

    additions = [("chr1", p) for p in range(500_000, 20_000_000, 1_000_000)]
    additions += [("chr1", 80_000_000), ("chr4", 100_000_000)]
    coordinates = list(zip(bundle.grid.chrom, bundle.grid.start, bundle.grid.end))
    coordinates += [(chrom, pos, pos) for chrom, pos in additions]
    order = sorted(range(len(coordinates)), key=coordinates.__getitem__)
    remap = np.argsort(order)
    grid = Grid(*zip(*(coordinates[i] for i in order)))
    markers = np.r_[bundle.gene_markers, np.arange(len(bundle.grid), len(grid))]
    genes = np.argsort(remap[markers])
    ids = bundle.gene_ids + tuple(f"zero-{i}" for i in range(len(additions)))
    expression = vstack(
        [bundle.expression, csc_matrix((len(additions), len(bundle.cell_ids)))],
        format="csc",
    )
    return replace(
        bundle,
        grid=grid,
        loci=replace(bundle.loci, marker=remap[bundle.loci.marker]),
        gene_ids=tuple(ids[i] for i in genes),
        gene_markers=remap[markers][genes],
        reference_fractions=np.r_[bundle.reference_fractions, np.zeros(len(additions))][
            genes
        ],
        expression=expression[genes],
    )


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("minimum_bin_genes", [1, 2])
def test_discovery_and_refinement_ignore_appended_zero_genes(dual, minimum_bin_genes):
    import pandas as pd

    b = example_bundle()
    if dual:
        b = replace(constant_bundle(dual=True), expression=b.expression)
    original = prepared_from_bundle(b)
    padded = prepared_from_bundle(append_zero_genes(b))
    config = options(min_genes=2)
    a = api.discover_subclonal(original, options=config)
    z = api.discover_subclonal(padded, options=config)
    assert a.regions  # Exercise real seeds and fitted extensions, not empty results.
    assert a.regions == z.regions
    pd.testing.assert_frame_equal(a.windows, z.windows, check_exact=True)
    pd.testing.assert_frame_equal(
        a.expression_sampling, z.expression_sampling, check_exact=True
    )
    if dual:
        np.testing.assert_array_equal(a.shared_phase, z.shared_phase)
        np.testing.assert_array_equal(
            a.phase_paths.log_transitions, z.phase_paths.log_transitions
        )
        pd.testing.assert_frame_equal(
            a.hf_confirmation, z.hf_confirmation, check_exact=True
        )
    extension = api.ExtensionOptions(bootstraps=8, min_genes=minimum_bin_genes)
    x = api.extend_regions(a, options=extension)
    y = api.extend_regions(z, options=extension)
    if minimum_bin_genes == 1:
        assert x.extensions.accepted.any()
    elif not dual:
        assert not x.extensions.accepted.any()
    assert x.regions == y.regions
    pd.testing.assert_frame_equal(x.extensions, y.extensions, check_exact=True)
    pd.testing.assert_frame_equal(
        x.extension_profiles, y.extension_profiles, check_exact=True
    )
    assert y.prepared is padded  # Filtering is internal; source evidence stays intact.


def test_zero_gene_rows_cannot_satisfy_minimum_gene_threshold():
    import pandas as pd

    b = example_bundle()
    # Each five-Mb window has at most five measured genes; padding must not
    # promote it past the six-gene eligibility threshold.
    config = options(min_genes=6)
    a = api.discover_subclonal(prepared_from_bundle(b), options=config)
    z = api.discover_subclonal(
        prepared_from_bundle(append_zero_genes(b)), options=config
    )
    assert not a.windows.expression_supported.any()
    pd.testing.assert_frame_equal(a.windows, z.windows, check_exact=True)


def test_gene_mask_is_fixed_before_splitting_or_resampling():
    from barcodecnv.discovery_data import DiscoveryData

    b = example_bundle()
    counts = b.expression.toarray()
    counts[0] = 0
    counts[0, 0] = 1  # A measured gene, even though most barcodes have zero counts.
    counts[1] = 0
    d = DiscoveryData(
        prepared_from_bundle(replace(b, expression=csc_matrix(counts))), 42
    )
    assert d.expression.shape[0] == len(b.gene_ids) - 1
    weights = d.weights(d.members)
    weights[0] = 0  # Its only observation is absent in this resample.
    sampled, _ = d.pool(weights)
    assert sampled.shape[0] == len(b.gene_ids) - 1
    assert not sampled[0].any()


def test_zero_expression_rows_preserve_allele_only_discovery_and_refinement():
    import pandas as pd

    b = constant_bundle(dual=True)
    b = replace(b, expression=csc_matrix(b.expression.shape))
    a = api.discover_subclonal(prepared_from_bundle(b), options=options())
    z = api.discover_subclonal(
        prepared_from_bundle(append_zero_genes(b)), options=options()
    )
    assert a.regions and all(r.channels == ("allele",) for r in a.regions)
    assert (a.windows.genes == 0).all()
    assert a.regions == z.regions
    pd.testing.assert_frame_equal(a.windows, z.windows, check_exact=True)
    np.testing.assert_array_equal(a.shared_phase, z.shared_phase)
    config = api.ExtensionOptions(bootstraps=8)
    x, y = api.extend_regions(a, options=config), api.extend_regions(z, options=config)
    assert x.regions == y.regions
    pd.testing.assert_frame_equal(x.extensions, y.extensions, check_exact=True)
