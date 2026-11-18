from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp
from test_cohort_boundary import TinyHaplotype, mirrored_data
from test_cohort_reference import counts_data

from barcodecnv import DepthOptions
from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
from barcodecnv.data import AlleleCounts, Loci
from barcodecnv.gene_ase import locus_hosts
from barcodecnv.model import Parameters


def build(hosts, *, probability=0.05):
    data = mirrored_data()
    data = replace(
        data, genes=replace(data.genes, weight=np.zeros_like(data.genes.weight))
    )
    model = TinyHaplotype(depth_family="nb")
    work = SharedReferenceCohortEvidence.from_data(
        data,
        model,
        Parameters(0),
        DepthOptions(outlier_probability=0),
        phase_initial=[0, -np.inf],
        allele_hosts=hosts,
        ase_probability=probability,
        ase_bins=8,
    )
    return data, work


def test_one_gene_one_mixture_across_snps_and_phase():
    _, work = build([1, 1, 1, 1])
    ase = work.ase
    assert ase.units.tolist() == [[0, 1], [1, 1]]
    phase = np.eye(2)[[0, 0, 1, 1]]
    cn = np.eye(3)[[1, 2]][:, None, :]
    post = ase.update(cn, phase, [0, 4])
    # At known CN and orientation the optimal variational gene factor is exact.
    exact = 0.0
    for b in range(2):
        mask = ase.barcode == b
        markers = ase.marker[mask]
        orientation = phase[markers].argmax(1)
        idx = np.arange(len(markers))
        state = cn[b, 0].argmax()
        ll = np.r_[
            ase.inlier[mask][idx, state, orientation].sum(),
            ase.alternative[mask][idx, :, orientation].sum(0),
        ]
        weights = np.log(ase.prior) + ll
        exact += logsumexp(weights)
        np.testing.assert_allclose(
            post.probabilities[b], np.exp(weights - logsumexp(weights))
        )
    effective = ase.emission(work.emission, post)
    actual = (
        np.einsum("bmks,bk,ms->", effective, cn[:, 0], phase)
        + work.offset
        + post.constant
    )
    assert actual == pytest.approx(exact, abs=1e-9)


def test_partitioned_native_phase_ase_bound_and_refinement_against_enumeration():
    _, source = build([4, 4, 4, 4])
    work = source.with_partition([7, 7])
    result, trace, converged = work.infer((0, 4), [], max_phase_components=8)
    assert converged and np.all(np.diff(trace) >= -1e-7)
    ase = work.ase
    joint = []
    for states in product(range(2), repeat=3):
        path = np.array([0, *states])
        log_phase = work.phases[0].transitions[np.arange(3), path[:-1], path[1:]].sum()
        for k in range(3):
            score = np.log(work.prior[k]) + log_phase
            for b in range(2):
                mask = ase.barcode == b
                ph = path[ase.marker[mask]]
                idx = np.arange(mask.sum())
                likelihood = np.r_[
                    ase.inlier[mask][idx, k, ph].sum(),
                    ase.alternative[mask][idx, :, ph].sum(0),
                ]
                score += logsumexp(np.log(ase.prior) + likelihood)
            joint.append(score)
    truth = logsumexp(joint)
    assert result.log_evidence_lower_bound <= truth + 1e-8
    refined, diagnostics = work.refine_dosage(result, [], anchor=(1, 0))
    assert all(row["converged"] for row in diagnostics)
    assert (
        result.log_evidence_lower_bound - 1e-8
        <= refined.log_evidence_lower_bound
        <= truth + 1e-8
    )
    assert len(refined.ase_factors) == len(refined.cn_chains)
    assert all(np.allclose(p.probabilities.sum(-1), 1) for p in refined.ase_factors)


def test_unassigned_alleles_retain_ordinary_likelihood_and_overlaps_count_once():
    data, work = build([-1] * 4)
    _, ordinary = build(None, probability=0)
    a = work.infer((0, 4), [])[0]
    b = ordinary.infer((0, 4), [])[0]
    assert a.log_evidence_lower_bound == pytest.approx(
        b.log_evidence_lower_bound, abs=1e-9
    )
    np.testing.assert_allclose(a.barcode_probabilities, b.barcode_probabilities)
    pos = data.loci.position
    genes = pd.DataFrame(
        dict(
            gene=["A", "B"],
            chromosome=[data.grid.chrom[0]] * 2,
            start=[pos[0], pos[1]],
            end=[pos[1], pos[2]],
        )
    )
    hosts, names = locus_hosts(data, np.arange(4), genes)
    assert hosts.tolist() == [0, 0, 0, -1] and names == (("A", "B"),)


@pytest.mark.parametrize("depth", [30, 300])
def test_multigene_allelic_contrast_retains_support_at_equal_total_depth(depth):
    n = 12
    data = counts_data(np.ones((2, n), int))
    h1 = np.repeat([round(2 * depth / 3), round(depth / 2)], n)
    data = replace(
        data,
        genes=replace(data.genes, weight=np.zeros_like(data.genes.weight)),
        loci=Loci(np.arange(n), data.grid.start, np.zeros(n)),
        alleles=AlleleCounts(
            np.repeat([0, 1], n),
            np.tile(np.arange(n), 2),
            h1,
            depth - h1,
            np.ones(2 * n),
        ),
    )

    def split_score(genes):
        work = SharedReferenceCohortEvidence.from_data(
            data,
            TinyHaplotype(depth_family="nb"),
            Parameters(0),
            DepthOptions(outlier_probability=0),
            phase_initial=[0, -np.inf],
            allele_hosts=np.arange(n) % max(genes, 1),
            ase_probability=0.03 if genes else 0,
        )
        shared, separate = [
            work.with_partition(z).infer((0, n), [])[0].log_evidence_lower_bound
            for z in ([1, 1], [1, 2])
        ]
        return separate - shared

    ordinary, one_gene, several_genes = map(split_score, (0, 1, n))
    assert one_gene + 1 < several_genes
    assert several_genes > ordinary - 0.5
