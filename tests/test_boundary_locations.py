from dataclasses import replace
from itertools import combinations, product

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp
from test_cohort_reference import counts_data

from barcodecnv import DepthOptions, Grid, api
from barcodecnv.boundary_locations import cohort_boundary_locations
from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
from barcodecnv.model import nb_logpmf
from barcodecnv.workspaces import DepthParameters


def counts_fit(cuts=(0, 2, 4, 5), resets=(0.2, 0.45)):
    counts = np.array([[80, 65, 55, 90, 110], [78, 75, 64, 86, 100]])
    marks = np.array([10, 12, 15, 16, 20])
    data = replace(counts_data(counts), grid=Grid(("chr1",) * 5, marks, marks))
    model = api.TotalCNModel3States(depth_family="nb")
    w = SharedReferenceCohortEvidence.from_data(
        data,
        model,
        DepthParameters(0.1),
        DepthOptions(
            reference_error_sd=0, reference_outlier_probability=0, outlier_probability=0
        ),
    )
    p, _, converged = w.infer(cuts, resets)
    assert converged
    return w, p, resets, counts


@pytest.mark.parametrize("prior", ["base", "gap"])
@pytest.mark.parametrize("labels", [[1, 1], [1, 2]])
def test_complete_layouts_and_gene_states_match_integer_coordinate_path_enumeration(
    prior, labels
):
    w, post, resets, counts = counts_fit()
    model = w.reference.depth.model
    ix = w.reference.marker_indices
    marks = w.reference.depth.data.grid.start[ix]
    result = cohort_boundary_locations(w, post, resets, location_prior=prior).condition(
        labels
    )
    genes = pd.DataFrame(
        dict(
            gene=[f"g{i}" for i in range(7)],
            chromosome="chr1",
            start=[10, 11, 11, 12, 15, 16, 19],
            end=[20, 11, 14, 16, 16, 20, 20],
        )
    )
    summary = result.gene_probabilities(genes)
    # Sum exact NB observation likelihoods over every CN trajectory, then
    # place every physical breakpoint and inspect the states of all gene bases.
    observed = nb_logpmf(counts[..., None], 80 * model.depth_folds, 0.1)
    paths = np.array(list(product(range(len(model.states)), repeat=3)))
    chain = np.log(model.initial[paths[:, 0]])
    for j, r in enumerate(resets, 1):
        chain += np.log(
            (1 - r) * (paths[:, j - 1] == paths[:, j]) + r * model.initial[paths[:, j]]
        )
    entries = []
    for c1, c2 in combinations(range(1, len(marks)), 2):
        layout = (0, c1, c2, len(marks))
        seg = np.searchsorted([c1, c2], np.arange(len(marks)), side="right")
        copies = paths[:, seg]
        clone_laws = {}
        log_mass = 0.0
        for group in set(labels):
            pooled = observed[np.array(labels) == group].sum(0)
            logw = chain + pooled[np.arange(len(marks)), copies].sum(1)
            norm = logsumexp(logw)
            log_mass += norm
            clone_laws[group] = np.exp(logw - norm)
        positions = list(
            product(range(marks[c1 - 1], marks[c1]), range(marks[c2 - 1], marks[c2]))
        )
        prior_weight = len(positions) if prior == "base" else 1
        entries.append((layout, log_mass, clone_laws, positions, prior_weight))
    normalizer = logsumexp([v + np.log(h) for _, v, _, _, h in entries])
    evidence = normalizer - np.log(sum(row[-1] for row in entries))
    assert result.log_evidence_lower_bound == pytest.approx(evidence, abs=1e-8, rel=0)
    expected = np.zeros((len(genes), len(labels), 4))
    for layout, v, laws, coords, h in entries:
        prob = np.exp(v + np.log(h) - normalizer)
        assert result.probabilities[
            result.locations.layouts.index(layout)
        ] == pytest.approx(prob)
        for a, z in coords:
            for i, g in enumerate(genes.itertuples()):
                seg = np.unique(
                    np.searchsorted([a, z], np.arange(g.start - 1, g.end), side="right")
                )
                altered = model.state_classes[paths[:, seg]] != 0
                for b, label in enumerate(labels):
                    mass = laws[label]
                    baseline = mass[~altered.any(1)].sum()
                    gain = mass[altered.all(1)].sum()
                    expected[i, b] += (
                        prob
                        / len(coords)
                        * np.array([len(seg) == 1, baseline, gain, 1 - baseline - gain])
                    )
    fields = [
        "p_one_segment",
        "p_wholly_baseline",
        "p_whole_gene_altered",
        "p_mixed_within_gene",
    ]
    np.testing.assert_allclose(
        summary[fields].to_numpy().reshape(expected.shape), expected, atol=1e-9
    )
    np.testing.assert_allclose(result.gaps_table().groupby("cut").probability.sum(), 1)
    assert len(result.locations.layouts) == 6


def test_fixed_geometry_unresolved_and_empty_domains():
    w, post, resets, _ = counts_fit()
    fixed = cohort_boundary_locations(w, post, resets, radius=0)
    result = fixed.condition()
    assert fixed.layouts == (post.cuts,)
    assert result.log_evidence_lower_bound == pytest.approx(
        post.log_evidence_lower_bound
    )
    annotations = pd.DataFrame(
        dict(gene=["edge", "inside"], chromosome="chr1", start=[9, 11], end=[12, 15])
    )
    table = fixed.condition([0, 1]).gene_probabilities(annotations)
    assert table.gene.tolist() == ["inside", "inside"]
    assert np.isnan(table.loc[table.group == 0, "p_whole_gene_altered"]).all()
    assert table.p_one_segment.notna().all()
    for kwargs in (
        dict(radius=-1),
        dict(max_layouts=5),
        dict(max_bytes=3),
        dict(location_prior="other"),
    ):
        with pytest.raises(ValueError):
            cohort_boundary_locations(w, post, resets, **kwargs)
    w, p, r, _ = counts_fit((0, 5), ())
    uncut = cohort_boundary_locations(w, p, r).condition()
    assert uncut.gaps_table().empty and uncut.locations.layouts == ((0, 5),)
    out = uncut.gene_probabilities(annotations)
    np.testing.assert_allclose(out.p_one_segment, 1)
    np.testing.assert_allclose(out.p_mixed_within_gene, 0, atol=1e-10)


def test_sparse_barcode_inherits_the_gap_supported_by_its_neighbors():
    data = counts_data([[80, 80, 40, 40, 40]] * 5)
    gene = data.genes
    sparse = gene.group == 4
    endpoints = np.isin(gene.marker, [0, 4])
    model = api.TotalCNModel3States(depth_family="nb")
    opts = DepthOptions(
        reference_error_sd=0, reference_outlier_probability=0, outlier_probability=0
    )

    def estimate(mask):
        observations = replace(data, genes=replace(gene, weight=mask.astype(float)))
        work = SharedReferenceCohortEvidence.from_data(
            observations, model, DepthParameters(0.005), opts
        )
        post, _, ok = work.infer((0, 2, 5), [0.75])
        assert ok
        return cohort_boundary_locations(work, post, [0.75]).condition()

    alone = estimate(sparse & endpoints)
    together = estimate(~sparse | endpoints)
    assert alone.groups[:4] == (0, 0, 0, 0) and alone.groups[4] > 0
    np.testing.assert_allclose(alone.probabilities, 0.25, atol=1e-9)
    mass = together.gaps_table().set_index("gap").probability
    assert mass.loc[2] > 0.95


def test_dual_phase_layout_mixture_is_shared_across_all_clones():
    from test_cohort_boundary import TinyHaplotype, mirrored_data

    from barcodecnv.model import Parameters

    data = mirrored_data()
    w = SharedReferenceCohortEvidence.from_data(
        data,
        TinyHaplotype(depth_family="nb"),
        Parameters(0),
        DepthOptions(reference_error_sd=0.35, outlier_probability=0),
        phase_initial=np.log([0.8, 0.2]),
        allele_hosts=[1, 1, 2, 2],
        ase_probability=0.03,
    )
    cuts = (0, 2, 4)
    reset = 0.4
    post, _, ok = w.infer(cuts, [reset])
    assert ok and len(post.phase_chains) == 2
    loc = cohort_boundary_locations(w, post, [reset])
    cur = w._restore(post)
    ph = post.phase_chains
    cond = cur._conditional(ph, cur._phase_constants(ph))
    paths = np.array(list(product(range(len(w.prior)), repeat=2)))
    logp = np.log(w.prior[paths[:, 0]]) + np.log(
        (1 - reset) * (paths[:, 0] == paths[:, 1]) + reset * w.prior[paths[:, 1]]
    )
    for groups in ([1, 1], [1, 2]):
        joint = []
        for _, cut, _ in loc.layouts:
            comp = cond.constants.copy()
            for h, c in enumerate(cond.components):
                marker_ll = np.diff(c.prefix, axis=1)
                for g in set(groups):
                    obs = marker_ll[np.array(groups) == g].sum(0)
                    terms = (
                        obs[:cut].sum(0)[paths[:, 0]] + obs[cut:].sum(0)[paths[:, 1]]
                    )
                    comp[h] += logsumexp(logp + terms)
            joint.append(comp)
        joint = np.array(joint) - np.log(3)
        result = loc.condition(groups)
        np.testing.assert_allclose(
            result.component_weights, np.exp(joint - logsumexp(joint)), atol=1e-10
        )
        assert result.log_evidence_lower_bound == pytest.approx(
            logsumexp(joint), abs=1e-9, rel=0
        )


def test_public_location_grouping_matches_all_three_barcode_partitions():
    from scipy.special import gammaln
    from test_reference_depth import _make_counts_bundle

    counts = np.array([[121, 120, 80, 82], [122, 118, 77, 80], [41, 39, 84, 82]])

    def bundle(counts):
        return _make_counts_bundle(counts, np.full(4, 0.001), [80000] * 3)

    prepared = bundle(counts)
    model = api.TotalCNModel3States(depth_family="nb")
    w = SharedReferenceCohortEvidence.from_data(
        prepared.bundle.prepared(),
        model,
        DepthParameters(0.015),
        DepthOptions(
            reference_error_sd=0, reference_outlier_probability=0, outlier_probability=0
        ),
    )
    post, _, ok = w.infer((0, 2, 4), [0.55])
    assert ok
    loc = api.cohort_boundary_locations(w, post, [0.55])
    assert loc.layouts[0] == post.cuts
    options = api.CloneProfileOptions(alpha=1.1, size_prior_weight=0.5)
    result = api.group_cohort_locations(prepared, [loc], grouping_options=options)
    obs = nb_logpmf(counts[..., None], 80 * model.depth_folds, 0.015)
    transition = 0.45 * np.eye(3) + 0.55 * model.initial
    path = np.log(model.initial[:, None] * transition)
    partitions = [(1, 1, 1), (1, 2, 2), (1, 2, 1), (1, 1, 2), (1, 2, 3)]
    scores = []
    for partition in partitions:
        z = np.array(partition)
        evidences = []
        for _, cut, _ in loc.layouts:
            joint = 0.0
            for clone in set(partition):
                data = obs[z == clone].sum(0)
                joint += logsumexp(
                    path + data[:cut].sum(0)[:, None] + data[cut:].sum(0)
                )
            evidences.append(joint)
        raw = logsumexp(evidences) - np.log(len(evidences))
        conditioned = loc.condition(z)
        np.testing.assert_allclose(
            conditioned.probabilities, np.exp(evidences - logsumexp(evidences))
        )
        sizes = np.unique(z, return_counts=True)[1]
        scores.append(
            raw
            + len(sizes) * np.log(options.alpha)
            + options.size_prior_weight * gammaln(sizes).sum()
        )
    labels = result.memberships.group
    assert labels.tolist() == list(partitions[np.argmax(scores)]) == [1, 1, 2]
    assert result.score == pytest.approx(max(scores), abs=1e-8, rel=0)
    assert len(result.domains) == 1 and not result.budget_exhausted
    assert result.domains[0].groups == tuple(labels)
    assert result.memberships.barcode.tolist() == list(prepared.bundle.barcodes)
    with pytest.raises(ValueError, match="overlap"):
        api.group_cohort_locations(prepared, [loc, loc])
    with pytest.raises(ValueError, match="observations differ"):
        api.group_cohort_locations(bundle(counts + 1), [loc])
    with pytest.raises(ValueError, match="integer label"):
        api.group_cohort_locations(prepared, [loc], initial=[1, 1])
    empty = api.group_cohort_locations(prepared, [])
    assert empty.memberships.group.tolist() == [0, 0, 0] and empty.score is None
