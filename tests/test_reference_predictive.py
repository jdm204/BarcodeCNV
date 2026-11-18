from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logsumexp
from test_cohort_reference import counts_data

from barcodecnv import DepthOptions, api
from barcodecnv.reference_predictive import gene_predictive_score
from barcodecnv.reference_variational import SharedReferenceFactors
from barcodecnv.workspaces import DepthParameters


@pytest.mark.parametrize(
    "referenced,sd,tail",
    [(True, 0, 0), (True, 0, 0.15), (True, 0.35, 0.15), (False, 0.35, 0.15)],
)
def test_predictive_mass_matches_explicit_shared_clone_and_sector_enumeration(
    referenced, sd, tail
):
    data = counts_data([[60], [90], [100]], reference=referenced)
    model = api.TotalCNModel3States(depth_family="nb")
    pars = DepthParameters(0.025, mu=0.1)
    opts = DepthOptions(
        reference_error_sd=sd,
        reference_outlier_probability=tail,
        outlier_probability=0,
        likelihood_threads=1,
    )
    reference = SharedReferenceFactors(data, model, pars, opts, np.array([0]))
    q = np.array([[[0, 0.3, 0.7], [0.4, 0.6, 0]], [[0.8, 0.1, 0.1], [0.1, 0.1, 0.8]]])
    weights = np.array([0.35, 0.65])
    members = (0, 0, 1)
    post = SimpleNamespace(
        component_weights=weights,
        barcode_to_clone=members,
        cuts=(0, 1),
        cn_chains=tuple(
            tuple(SimpleNamespace(probabilities=[p]) for p in sector) for sector in q
        ),
    )
    predicted = gene_predictive_score(reference, 0, post, 0)
    terms = []
    for first, second in product(range(3), repeat=2):
        mass = weights @ (q[:, 0, first] * q[:, 1, second])
        if mass:
            term = reference.depth.gene_log_likelihood(
                0, model.depth_folds[[first, first, second]], pars
            )
            terms.append(np.log(mass) + term)
    assert predicted == pytest.approx(logsumexp(terms), abs=1e-7)
