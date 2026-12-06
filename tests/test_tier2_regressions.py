"""Targeted regression tests for Tier 2 numerical, plotting, IO, and scalability fixes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def test_poilog_logpmf_wrightomega_underflow_extremes():
    """Tiny median or variance must never produce -55.76 or -1e270 underflow errors."""
    from barcodecnv.calling.depth import poilog_logpmf

    # Extreme tiny median with count=0: P(Y=0 | rate -> 0) -> 1 => logpmf -> 0.0
    ll_tiny_mu = poilog_logpmf(np.array([0]), np.array([1e-320]), sigma=1.0)
    assert np.isfinite(ll_tiny_mu).all()
    assert float(ll_tiny_mu[0]) == pytest.approx(0.0, abs=1e-9)

    # Extreme tiny sigma (variance ~ 1e-150): approaches exact Poisson logpmf
    ll_tiny_sig = poilog_logpmf(np.array([0, 3]), np.array([2.0, 2.0]), sigma=1e-75)
    assert np.isfinite(ll_tiny_sig).all()
    from scipy.stats import poisson

    np.testing.assert_allclose(ll_tiny_sig, poisson.logpmf([0, 3], 2.0), atol=1e-6)


def test_nb_invert_detection_caps_extreme_dispersion_without_overflow():
    """Ubiquitous genes with tiny NB dispersion must stay finite and bounded."""
    from barcodecnv.calling.clonal_hmm import _nb_invert_detection

    lam, log_lam = _nb_invert_detection(np.array([1.0, 0.9999]), 0.01, 1000)
    assert np.isfinite(lam).all()
    assert np.isfinite(log_lam).all()
    assert np.all(lam <= 1e6 + 1e-6)

    lam2, log_lam2 = _nb_invert_detection(np.array([1.0]), 0.05, 10_000)
    assert np.isfinite(lam2).all() and float(log_lam2[0]) <= 15.0


def test_calibration_and_dispersion_accept_zero_initial_alpha(tmp_path):
    """initial.alpha == 0.0 must not emit -inf into calibration checkpoints or crash."""
    from barcodecnv.calling.calibration import fit_offset_and_noise
    from barcodecnv.calling.calibration_checkpoint import ObjectiveCheckpoint
    from barcodecnv.calling.fitting import FitOptions, _fit_dispersion_objective
    from barcodecnv.calling.model import Parameters

    def score(p):
        return -50.0 * ((p.mu - 0.1) ** 2 + (p.alpha - 0.2) ** 2)

    ckpt = ObjectiveCheckpoint(tmp_path / "ckpt.json", "test-key")
    fit = fit_offset_and_noise(
        Parameters(0.0, mu=0.0), score, FitOptions(), observations=100, checkpoint=ckpt
    )
    assert fit.converged
    assert np.isfinite(fit.parameters.alpha)

    dfit = _fit_dispersion_objective(Parameters(0.0), score, FitOptions())
    assert dfit.converged
    assert dfit.parameters.alpha == pytest.approx(0.2, abs=1e-2)


def test_region_evidence_context_key_includes_allele_and_phase_transition_params():
    """Changing allele concentration, switch rate, or phase log_transitions invalidates cache key."""
    from types import SimpleNamespace

    from barcodecnv.calling.model import HaplotypeCNModel1, Parameters
    from barcodecnv.calling.phase_paths import PhasePathPosterior
    from barcodecnv.calling.region_states import region_evidence_context_key

    prep_stub = SimpleNamespace(
        bundle=SimpleNamespace(reference_fractions=np.array([0.5, 0.5])),
        provenance={},
    )
    params = Parameters(0.1)
    m1 = HaplotypeCNModel1(allele_concentration=10.0, phase_switch_rate_per_cm=0.01)
    m2 = HaplotypeCNModel1(allele_concentration=25.0, phase_switch_rate_per_cm=0.01)
    m3 = HaplotypeCNModel1(allele_concentration=10.0, phase_switch_rate_per_cm=0.05)

    lm = np.log(np.array([[0.5, 0.5], [0.5, 0.5]]))
    pp1 = PhasePathPosterior(
        log_marginals=lm,
        log_transitions=np.log(np.array([[[0.99, 0.01], [0.01, 0.99]]])),
    )
    pp2 = PhasePathPosterior(
        log_marginals=lm,
        log_transitions=np.log(np.array([[[0.80, 0.20], [0.20, 0.80]]])),
    )

    k1 = region_evidence_context_key(prep_stub, params, m1, phase_paths=pp1)
    k2 = region_evidence_context_key(prep_stub, params, m2, phase_paths=pp1)
    k3 = region_evidence_context_key(prep_stub, params, m3, phase_paths=pp1)
    k4 = region_evidence_context_key(prep_stub, params, m1, phase_paths=pp2)
    assert len({k1, k2, k3, k4}) == 4


def test_write_panel_toml_nested_array_tables_and_zero_prediction_fit(tmp_path):
    """write_panel round-trips nested dicts in provenance.sources, and global/regional survive zero rows."""
    from barcodecnv.prep.reference import (
        ReferencePanel,
        fit_reference,
        read_panel,
        write_panel,
    )

    panel = ReferencePanel(
        id="nested-toml-test",
        genome="hg38",
        annotation="test",
        genes=("G1", "G2", "G3", "G4"),
        profiles=("P0", "P1"),
        expression=np.array(
            [
                [0.0, 0.4],  # P0 is strictly zero on G1
                [0.5, 0.3],
                [0.3, 0.2],
                [0.2, 0.1],
            ],
            dtype=float,
        ),
        metadata=pd.DataFrame({"id": ["P0", "P1"]}),
        provenance={
            "sources": [
                {"name": "studyA", "filters": {"min_umi": 500, "tissue": "lung"}},
                {"name": "studyB", "filters": {"min_umi": 1000, "tissue": "blood"}},
            ]
        },
    )
    out_dir = write_panel(tmp_path / "panel", panel)
    reloaded = read_panel(out_dir)
    assert reloaded.id == panel.id
    sources = reloaded.provenance["source_provenance"]["sources"]
    assert len(sources) == 2
    assert sources[0]["filters"]["tissue"] == "lung"
    assert sources[1]["filters"]["min_umi"] == 1000

    # Counts strictly matching P0 (except tiny count on G1 where P0=0): neither global nor regional crashes!
    genes_df = pd.DataFrame(
        {
            "gene": ["G1", "G2", "G3", "G4"],
            "chromosome": ["chr1", "chr1", "chr1", "chr1"],
            "position": [100, 200, 300, 400],
        }
    )
    counts = np.array([1.0, 5000.0, 3000.0, 2000.0])
    for method in ("global", "regional_consensus"):
        fit = fit_reference(
            panel,
            ["G1", "G2", "G3", "G4"],
            counts,
            genes_df,
            genome="hg38",
            method=method,
            min_cpm=0,
        )
        assert np.isfinite(fit.audit["mean_squared_log_error"])


def test_composed_events_excludes_chry_and_handles_male_haploid_baseline():
    """events(include_sex=False) excludes chrY; include_sex=True treats male chrY '1' as baseline."""
    from barcodecnv.calling.clonal_hmm import ClonalProfileResult
    from barcodecnv.grouping.compose import ComposedCloneStatesResult

    cp = ClonalProfileResult(
        segments=pd.DataFrame(),
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        kind="dual",
        metadata={},
    )
    df = pd.DataFrame(
        [
            dict(
                group=1,
                region_id="R001",
                chromosome="chr1",
                start=0,
                end=1_000_000,
                state="2+1",
            ),
            dict(
                group=1,
                region_id="R002",
                chromosome="chrY",
                start=0,
                end=1_000_000,
                state="1",
            ),
            dict(
                group=1,
                region_id="R003",
                chromosome="chrY",
                start=1_000_000,
                end=2_000_000,
                state="0",
            ),
            dict(
                group=1,
                region_id="R004",
                chromosome="chrX",
                start=10_000_000,
                end=20_000_000,
                state="1",
            ),
        ]
    )
    res = ComposedCloneStatesResult(
        composed=df, clonal_profile=cp, clone_states=None, metadata={}
    )
    # include_sex=False excludes both chrX and chrY
    ev_auto = res.events(include_sex=False)
    assert list(ev_auto["chromosome"]) == ["chr1"]

    # include_sex=True recognizes intact male haploid "1" on chrY and chrX non-PAR as baseline,
    # flagging only chr1 "2+1" and chrY loss "0"!
    ev_sex = res.events(include_sex=True)
    assert list(ev_sex["region_id"]) == ["R001", "R003"]
