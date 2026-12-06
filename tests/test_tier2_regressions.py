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


def test_plotting_edge_cases_nested_genes_cn_colors_symbolic_states_and_snapshot_order(
    tmp_path, monkeypatch
):
    """Nested genes, >5/1-class _cn_colors, NaN null scores, symbolic states, and snapshot-before-plots."""
    from types import SimpleNamespace

    import matplotlib.pyplot as plt

    from barcodecnv.plotting.clone_state_plotting import _state_total_and_loh
    from barcodecnv.plotting.genomic_plot import genome_layout, marker_heatmap
    from barcodecnv.plotting.plotting import _cn_colors, plot_signal

    # 1. marker_heatmap handles nested GENCODE spans ([100, 500] followed by [200, 220])
    nested_grid = SimpleNamespace(
        chrom=("chr1", "chr1", "chr1"),
        start=np.array([100, 200, 600], dtype=np.int64),
        end=np.array([500, 220, 700], dtype=np.int64),
    )
    layout = genome_layout(nested_grid)
    fig, ax = plt.subplots()
    try:
        marker_heatmap(
            ax, np.array([[1.0, 2.0, 3.0]]), nested_grid, np.array([0, 1, 2]), layout
        )
    finally:
        plt.close(fig)

    # 2. _cn_colors handles >5 classes and 1 class without IndexError or NaN
    p7 = np.zeros((2, 3, 7), dtype=float)
    p7[:, :, 6] = 1.0
    rgb7 = _cn_colors(p7)
    assert rgb7.shape == (2, 3, 3) and np.isfinite(rgb7).all()

    p1 = np.ones((2, 3, 1), dtype=float)
    rgb1 = _cn_colors(p1)
    assert rgb1.shape == (2, 3, 3) and np.isfinite(rgb1).all()

    # 3. plot_signal handles NaN/Inf in null_scores without crashing ax.hist
    sig_stub = SimpleNamespace(
        null_scores=np.array([[np.nan], [np.inf], [1.0], [2.0]]),
        scores=SimpleNamespace(joint=1.5),
        pvalue=0.25,
    )
    fig_s = plot_signal(sig_stub)
    plt.close(fig_s)

    # 4. _state_total_and_loh handles symbolic and NaN states cleanly
    st = np.array([["loss", "neutral", "gain", None, np.nan, "2+0"]], dtype=object)
    tot, loh = _state_total_and_loh(st, is_dual=True, baseline_ploidy=2)
    assert list(tot[0]) == [1, 2, 3, -1, -1, 2]
    assert list(loh[0]) == [False, False, False, False, False, True]

    # 5. CloneGroupingResult.save() writes snapshot BEFORE rendering plots so plot failures never lose snapshot
    from test_stage_io import source_calls

    import barcodecnv as bc

    calls = source_calls(dual=False)
    grp = bc.group_clones(calls, options=bc.SubclonalMixtureOptions(restarts=1))
    monkeypatch.setattr(
        grp,
        "plot_summary",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("plot boom")),
    )
    out = tmp_path / "plot_fail_save"
    with pytest.raises(RuntimeError, match="plot boom"):
        grp.save(out, plots=True, snapshot=True)
    # Snapshot is ALREADY written and loadable even though plotting crashed!
    assert (out / "snapshot" / "stage.json").is_file()
    reloaded = bc.load_result(out)
    np.testing.assert_array_equal(reloaded.groups, grp.groups)


def test_tier2_batch3_io_cli_prep_and_with_prepared_fixes(tmp_path, monkeypatch):
    """Covers Resources.__fspath__, PreprocessingOptions ValueError, table(), GTF/NaN, publish(), read_patterns, with_prepared()."""
    import errno
    import os
    from pathlib import Path

    import h5py

    import barcodecnv as bc
    from barcodecnv.io import prepared_io
    from barcodecnv.io.loading import normalize_gene_annotation, table
    from barcodecnv.prep.read_patterns import alleles_in_alignment

    # 1. Resources.from_paths().__fspath__ raises TypeError instead of returning "None"
    mem_res = bc.Resources.from_paths(genes=tmp_path / "g.tsv")
    with pytest.raises(TypeError, match="no config_path"):
        os.fspath(mem_res)
    with pytest.raises(TypeError):
        Path(mem_res)

    # 2. PreprocessingOptions raises ValueError (not argparse.ArgumentTypeError) on bad chromosomes
    with pytest.raises(ValueError):
        bc.PreprocessingOptions(chromosomes="chr99")

    # 3. table() on 1-column .txt file does not sniff 'l' in "cell"
    one_col = tmp_path / "cells.txt"
    one_col.write_text("cell\ncell1\ncell2\n")
    df_txt = table(one_col)
    assert list(df_txt.columns) == ["cell"]
    assert list(df_txt["cell"]) == ["cell1", "cell2"]

    # 4. normalize_gene_annotation: uppercase .GTF, ignores parent_gene_id, rejects NaN
    gtf_up = tmp_path / "GENES.GTF"
    gtf_up.write_text(
        'chr1\ttest\tgene\t100\t200\t.\t+\t.\tparent_gene_id "BAD"; gene_id "ENSG00001.1"; gene_name "G1";\n'
    )
    ann = normalize_gene_annotation(gtf_up)
    assert list(ann["gene"]) == ["ENSG00001"]
    with pytest.raises(ValueError, match="missing or empty"):
        normalize_gene_annotation(
            pd.DataFrame(
                {"gene": [np.nan], "chromosome": ["chr1"], "start": [1], "end": [10]}
            )
        )

    # 5. alleles_in_alignment matches lowercase bases case-insensitively
    hits = list(
        alleles_in_alignment(
            start=100,
            cigar="5M",
            seq="acgtt",
            qual="IIIII",
            positions=[100, 102],
            bases={100: ("A", "C"), 102: ("T", "G")},
        )
    )
    assert hits == [(100, 0), (102, 1)]

    # 6. prepared_io.publish falls back cleanly when os.link (EOPNOTSUPP) and dir fsync (EINVAL) fail
    orig_fsync = os.fsync

    def fake_link(src, dst):
        raise OSError(errno.EOPNOTSUPP, "hardlink unsupported")

    def fake_fsync(fd):
        if os.fstat(fd).st_mode & 0o040000:  # directory fd
            raise OSError(errno.EINVAL, "dir fsync unsupported")
        return orig_fsync(fd)

    monkeypatch.setattr(os, "link", fake_link)
    monkeypatch.setattr(os, "fsync", fake_fsync)

    def _write_dummy(p):
        with h5py.File(p, "w") as fh:
            fh.attrs["evidence_kind"] = "counts"
            fh.create_dataset("preparation_provenance", data="{}")
            fh.create_dataset("x", data=np.array([1, 2, 3]))

    published = prepared_io.publish(tmp_path / "fuse_test.h5", _write_dummy)
    assert published.is_file()
    monkeypatch.undo()

    # 7. CloneGroupingResult.with_prepared reattaches nested subclonal_states & composed_clone_states
    from test_stage_io import source_calls

    calls = source_calls(dual=False)
    res = bc.infer(
        calls.prepared,
        options=bc.InferenceOptions(search_threads=1, likelihood_threads=1),
    )
    out = tmp_path / "detach_reattach"
    res.save(out, plots=False)
    detached = bc.load_result(out)
    assert detached.calls.prepared is None
    reattached = detached.with_prepared(calls.prepared)
    assert reattached.calls.prepared is calls.prepared
    assert reattached.subclonal_states.original.calls.prepared is calls.prepared
    assert (
        reattached.composed_clone_states.clone_states.original.calls.prepared
        is calls.prepared
    )


def test_tier2_batch4_scalability_uninformative_cells_and_phase_frontier_cap():
    """Covers O(N log N) calibration, uninformative cell zero-leaks, and frontier-capped elimination."""
    from dataclasses import replace
    from time import perf_counter

    from test_cell_assignment import grouping, targets

    from barcodecnv import api
    from barcodecnv.cells.cell_assignment import calibrate_cell_assignment
    from barcodecnv.prep.molecule_counting import eliminate

    # 1. Physical phase elimination caps frontier on pathological 26-SNP spliced alignment (no OOM!)
    n_sites = 28
    prior = np.tile(np.log([0.99, 0.01]), (n_sites - 1, 1))
    # One ultra-long spliced factor spanning 26 SNPs + local adjacent factors
    long_pat = tuple((i, 0) for i in range(0, 26))
    local_pats = [(((i, 0), (i + 1, 0)), 5) for i in range(n_sites - 1)]
    post, max_f = eliminate(prior, [(long_pat, 1), *local_pats], max_frontier=12)
    assert post.shape == (n_sites - 1, 2)
    assert np.isfinite(post).all()
    assert max_f <= 12

    # 2. Uninformative zero-count cells do not leak clones[0] into evidence_preference / runner_up / prior_changed
    g = replace(grouping(), groups=np.array([2] + [7] * 7))
    m = g.fit_cell_assigner(options=api.CellAssignmentOptions(prior="cell_frequency"))
    o = m.project(targets(g))
    empty = replace(
        o,
        expression=o.expression * 0,
        haplotype=o.haplotype * 0,
        allele_total=o.allele_total * 0,
    )
    tbl = m.predict(empty, decision="selective").table()
    assert (tbl["preference"] == 0).all()
    assert (tbl["evidence_preference"] == 0).all()
    assert (tbl["runner_up"] == 0).all()
    assert (~tbl["prior_changed_preference"]).all()

    # 3. O(N log N) calibrate_cell_assignment handles 50,000 cells in < 1 second
    rng = np.random.default_rng(7)
    n_cells = 50_000
    margins = rng.uniform(0.05, 10.0, size=n_cells)
    true_grp = np.where(margins > 1.5, 2, 7)
    df_big = pd.DataFrame(
        {
            "cell_id": [f"c{i}" for i in range(n_cells)],
            "preference": np.full(n_cells, 2, dtype=int),
            "margin": margins,
            "informative": np.ones(n_cells, dtype=bool),
            "true_group": true_grp,
            "barcode": np.where(np.arange(n_cells) % 2 == 0, "B0", "B1"),
        }
    )
    t0 = perf_counter()
    cal = calibrate_cell_assignment(
        m, df_big, max_error=0.05, min_cells=20, min_barcodes=2, ood_mode="none"
    )
    elapsed = perf_counter() - t0
    assert elapsed < 3.0, f"calibration took too long: {elapsed:.2f}s"
    assert 2 in cal.thresholds
    assert 0.5 < cal.thresholds[2] < 2.0
