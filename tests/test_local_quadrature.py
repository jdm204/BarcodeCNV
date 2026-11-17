"""Shared-effect factorization must preserve the log-space reference integral."""

import numpy as np
import pytest
from scipy.special import logsumexp

from barcodecnv.local_clone_evidence import SharedGeneEvidence


def reference(terms, left, right, lw):
    lhs = terms[:, list(left)].sum(1)
    rhs = terms[:, list(right)].sum(1)
    return (
        logsumexp(lhs + rhs + lw, axis=-1),
        logsumexp(lhs[:, :, None, :] + rhs[:, None, :, :] + lw, axis=-1),
    )


@pytest.mark.parametrize("states", [6, 7])
@pytest.mark.parametrize("scale", [0.01, 1.0, 100.0, 10000.0])
def test_factorized_shared_quadrature_matches_log_space(states, scale):
    rng = np.random.default_rng(918)
    local = SharedGeneEvidence.__new__(SharedGeneEvidence)
    local.k = states
    q = np.arange(-175, 176) * 0.04
    local.lw = -(q**2) / 2 - logsumexp(-(q**2) / 2)
    terms = -rng.exponential(scale, (35, 5, states, len(q)))
    left, right = (0, 3), (1, 2, 4)
    m, s = local.assemble(terms, left, right)
    expected_m, expected_s = reference(terms, left, right, local.lw)
    np.testing.assert_array_equal(m, expected_m)
    np.testing.assert_allclose(s, expected_s.reshape(s.shape), rtol=0, atol=1e-8)
    np.testing.assert_array_equal(
        s.reshape(35, states, states).diagonal(axis1=1, axis2=2), m
    )


def test_disjoint_quadrature_peaks_and_impossible_states_use_log_space():
    local = SharedGeneEvidence.__new__(SharedGeneEvidence)
    local.k = 3
    local.lw = np.log([0.1, 0.2, 0.4, 0.2, 0.1])
    terms = np.full((2, 2, 3, 5), -2000.0)
    terms[:, 0, :, 0] = 0
    terms[:, 1, :, -1] = 0
    terms[1, 0, 0] = -np.inf
    terms[1, 1, 1] = -np.inf
    m, s = local.assemble(terms, (0,), (1,))
    expected_m, expected_s = reference(terms, (0,), (1,), local.lw)
    np.testing.assert_array_equal(m, expected_m)
    np.testing.assert_array_equal(s, expected_s.reshape(s.shape))
    assert not np.isnan(s).any()
    m, s = local.assemble(terms[:0], (0,), (1,))
    assert m.shape == (0, 3) and s.shape == (0, 9)
