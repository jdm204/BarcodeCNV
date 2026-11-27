"""Validate the structured recursion against the generic dense numerical engine."""

import numpy as np
import pytest

from barcodecnv.calling.hmm import HMMEngine
from barcodecnv.calling.joint_forward import log_evidence, marginals


@pytest.mark.parametrize("k", [3, 10, 28])
@pytest.mark.parametrize("scale", [1.0, 1000.0])
@pytest.mark.parametrize("phase_initial", [[0.5, 0.5], [0.999, 0.001]])
def test_factorization_preserves_tiny_paths_zero_transitions_and_resets(
    k, scale, phase_initial
):
    rng = np.random.default_rng(818)
    n = 20
    initial = rng.dirichlet(np.ones(k))
    persistence = np.r_[1.0, 0.0, 1 - 1e-14, rng.uniform(0.1, 0.99, n - 4)]
    reset = 1 - persistence
    phase = np.array(
        [
            [[1.0, 0.0], [0.0, 1.0]] if i % 3 == 0 else [[0.999, 0.001], [0.001, 0.999]]
            for i in range(n - 1)
        ]
    )
    phase[1] = 0.5
    cn = (
        persistence[:, None, None] * np.eye(k)
        + reset[:, None, None] * initial[None, None, :]
    )
    emission = -rng.exponential(scale, (n, k, 2))
    phase_initial = np.log(phase_initial)
    joint_initial = (np.log(initial)[:, None] + phase_initial).ravel()
    with np.errstate(divide="ignore"):
        tr = np.log(cn[:, :, None, :, None] * phase[:, None, :, None, :]).reshape(
            n - 1, 2 * k, 2 * k
        )
        expected = HMMEngine(tr, joint_initial).infer(
            emission.reshape(n, 2 * k), marginals=False
        )
        actual = log_evidence(
            emission,
            np.log(persistence),
            np.log(reset),
            np.log(phase),
            np.log(initial),
            phase_initial,
        )
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-10)
    with np.errstate(divide="ignore"):
        actual_p = marginals(
            emission,
            np.log(persistence),
            np.log(reset),
            np.log(phase),
            np.log(initial),
            phase_initial,
        )
    dense_p = (
        HMMEngine(tr, joint_initial).infer(emission.reshape(n, 2 * k)).probabilities
    )
    np.testing.assert_allclose(
        actual_p.reshape(n, 2 * k), dense_p, atol=1e-11, rtol=1e-10
    )


def test_custom_cn_transition_prior_uses_general_engine():
    from test_ploidy import triploid_example

    from barcodecnv.calling.joint import JointWorkspace
    from barcodecnv.calling.model import HaplotypeCNModel1, Parameters

    class UniformCN(HaplotypeCNModel1):
        def cn_transitions(self, grid):
            k = len(self.states)
            return np.full((len(grid) - 1, k, k), -np.log(k))

    data = triploid_example()
    model = UniformCN(baseline_ploidy=3, depth_family="nb")
    parameters = Parameters(0.1)
    workspace = JointWorkspace(data, model, parameters)
    assert not workspace.factorized
    score = workspace.infer(parameters, marginals=False)
    expected = sum(
        workspace.engine.infer(e.reshape(len(data.grid), -1), marginals=False)
        for e in workspace.emissions(parameters)
    )
    assert score == expected
