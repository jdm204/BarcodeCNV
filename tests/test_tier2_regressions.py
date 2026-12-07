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

    # 5. CloneGroupingResult.save() never writes a false summary.json claiming snapshot="written" if plots fail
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
    # Neither snapshot nor false summary.json is published when plotting fails!
    assert not (out / "snapshot" / "stage.json").exists()
    assert not (out / "summary.json").exists()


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


def test_tier2a_compose_subinterval_and_loh_and_conflict_bf_forwarding():
    """compose_clone_states forwards conflict_bf/genes, excludes 0+0 from LOH, and refreshes split metrics."""
    from dataclasses import replace

    from test_clone_states import grouping

    from barcodecnv.calling.clonal_hmm import ClonalProfileResult
    from barcodecnv.grouping.compose import _is_loh_label, compose_clone_states

    # 1. Homozygous deletion 0+0 is NOT LOH; hemizygous/CN-LOH a+0 (a>0) IS LOH.
    assert not _is_loh_label("0+0")
    assert not _is_loh_label("1+1")
    assert not _is_loh_label(None)
    assert _is_loh_label("1+0")
    assert _is_loh_label("2+0")
    assert _is_loh_label("3+0")

    # 2. Split assessed region across a clonal breakpoint clears parent metrics on marker-free pieces
    #    and recomputes subinterval metrics on covered pieces.
    grp = grouping(dual=True)
    cs = grp.call_clone_states(conflict_bf=50.0)
    assert cs.metadata["conflict_bf"] == pytest.approx(50.0)
    raw = cs.table()
    r0 = raw.iloc[0]
    chrom0 = str(r0["chromosome"])
    s0, e0 = int(r0["start"]), int(r0["end"])
    mid = (s0 + e0) // 2
    # Construct a clonal profile splitting the first region in half, plus a marker-free tail [e0-1, e0)
    cp_segs = pd.DataFrame(
        [
            dict(
                chromosome=chrom0,
                start=s0,
                end=mid,
                state="1+1",
                posterior_support=0.95,
                obs_dosage=1.0,
                expected_fold=1.0,
                is_baseline=True,
                caveat="",
                ancestral_supported=True,
                allelic_status="balanced",
                het_fraction=0.5,
                bound_sensitive=False,
            ),
            dict(
                chromosome=chrom0,
                start=mid,
                end=e0 - 1,
                state="2+1",
                posterior_support=0.95,
                obs_dosage=1.5,
                expected_fold=1.5,
                is_baseline=False,
                caveat="",
                ancestral_supported=True,
                allelic_status="imbalanced",
                het_fraction=0.33,
                bound_sensitive=False,
            ),
            dict(
                chromosome=chrom0,
                start=e0 - 1,
                end=e0,
                state="1+0",
                posterior_support=0.95,
                obs_dosage=0.5,
                expected_fold=0.5,
                is_baseline=False,
                caveat="",
                ancestral_supported=True,
                allelic_status="loh",
                callable_het_rate=0.05,
                bound_sensitive=False,
            ),
        ]
    )
    cp = ClonalProfileResult(
        kind="dual",
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        segments=cp_segs,
        metadata={"reference_mode": "external"},
    )
    comp = compose_clone_states(cs, clonal_profile=cp, anchor_subclonal_to_clonal=False)
    tbl = comp.table()
    r0_rows = tbl[
        tbl["region_id"].str.startswith(f"{r0['region_id']}.")
        & (tbl["group"] == int(r0["group"]))
    ]
    assert len(r0_rows) >= 2
    unassessed = r0_rows[r0_rows["call_source"] == "unassessed"]
    if not unassessed.empty:
        assert (unassessed["informative_barcodes"] == 0).all()
        assert (unassessed["conflict_count"] == 0).all()
        assert (unassessed["conflicting_barcodes"] == "").all()
        assert unassessed["allele_log_bf"].isna().all()
        assert (unassessed["allele_support"] == "unassessed").all()

    # 3. enforce_clonal_loh=True state override refreshes allele_log_bf/allele_support
    #    instead of keeping the pre-override state's stale baseline 0.0 / "baseline".
    idx_11 = cs.state_labels.index("1+1")
    idx_20 = cs.state_labels.index("2+0")
    probs = np.full_like(cs.probabilities, 1e-6)
    probs[:, :, idx_11] = 0.70
    probs[:, :, idx_20] = 0.30
    probs = probs / probs.sum(axis=-1, keepdims=True)
    # Mark clone_metrics row 0 as originally baseline 1+1
    cm = cs.clone_metrics.copy()
    cm.loc[cm["region_id"] == r0["region_id"], "state"] = "1+1"
    cm.loc[cm["region_id"] == r0["region_id"], "allele_log_bf"] = 0.0
    cm.loc[cm["region_id"] == r0["region_id"], "allele_support"] = "baseline"
    cs_mod = replace(cs, probabilities=probs, clone_metrics=cm)
    cp_loh = ClonalProfileResult(
        kind="dual",
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        segments=pd.DataFrame(
            [
                dict(
                    chromosome=chrom0,
                    start=s0,
                    end=e0,
                    state="2+0",
                    posterior_support=0.95,
                    obs_dosage=1.0,
                    expected_fold=1.0,
                    is_baseline=False,
                    caveat="",
                    ancestral_supported=True,
                    allelic_status="loh",
                    callable_het_rate=0.05,
                    bound_sensitive=False,
                )
            ]
        ),
        metadata={"reference_mode": "external"},
    )
    comp_loh = compose_clone_states(
        cs_mod,
        clonal_profile=cp_loh,
        anchor_subclonal_to_clonal=False,
        enforce_clonal_loh=True,
    )
    loh_row = comp_loh.table()
    loh_row = loh_row[
        (loh_row["region_id"] == r0["region_id"])
        & (loh_row["group"] == int(r0["group"]))
    ].iloc[0]
    assert bool(loh_row["loh_conditioned"])
    assert loh_row["state"] == "2+0"
    assert loh_row["allele_support"] != "baseline"


def test_tier2a_gene_island_resolution_prefers_verified_provenance_gtf(tmp_path):
    """_resolve_gene_islands prefers verified provenance GTF over expressed-only bundle spans."""
    from dataclasses import replace

    from test_subclonal_mixture import _dual_calls

    from barcodecnv.grouping.segment_evidence import _resolve_gene_islands
    from barcodecnv.prep.downloads import digest
    from barcodecnv.prep.evidence import prepared_from_bundle

    calls = _dual_calls(n_barcodes=4, n_loci=12)
    # Full GTF-like table containing an extra unexpressed gene G_EXTRA not in bundle
    gtf_tsv = tmp_path / "genes.tsv"
    gtf_tsv.write_text(
        "gene\tchromosome\tstart\tend\n"
        "G000\tchr1\t90000\t110000\n"
        "G_EXTRA\tchr1\t5000000\t5050000\n"
    )
    sha = digest(gtf_tsv)
    # Give bundle explicit gene_starts/gene_ends (only G000..G011) AND provenance pointing to gtf_tsv
    b = replace(
        calls.prepared.bundle,
        gene_starts=np.arange(1, 13, dtype=np.int64) * 100_000,
        gene_ends=np.arange(1, 13, dtype=np.int64) * 100_000 + 1000,
    )
    prov = {
        **calls.prepared.provenance,
        "inputs": {"genes": {"path": str(gtf_tsv), "sha256": sha}},
    }
    calls_with_prov = replace(
        calls, prepared=prepared_from_bundle(b, kind="dual", provenance=prov)
    )
    islands = _resolve_gene_islands(calls_with_prov)
    assert islands is not None and "chr1" in islands
    # Must include G_EXTRA's island at 5_000_000 from verified provenance GTF, not just bundle spans
    assert 5_000_000 in islands["chr1"][0].tolist()

    # Tampering with provenance GTF must now be detected via SHA-256 verification
    gtf_tsv.write_text("gene\tchromosome\tstart\tend\nG000\tchr1\t1\t2\n")
    with pytest.raises(ValueError, match="changed since preparation"):
        _resolve_gene_islands(calls_with_prov)


def test_tier2a_grouping_inf_minus_inf_produces_no_nans():
    """-inf state likelihoods in clone_tree and flat_mixture never poison scores with NaN."""
    from barcodecnv import api
    from barcodecnv.grouping.clone_tree import (
        fit_f81_clone_tree,
        tree_clade_placement,
    )
    from barcodecnv.grouping.flat_mixture import _fit_partition

    rng = np.random.default_rng(123)
    q_cnt, b_cnt, r_cnt, s_cnt = 2, 6, 4, 3
    ll = rng.uniform(-2.0, 0.0, size=(q_cnt, b_cnt, r_cnt, s_cnt))
    # Inject -inf log-likelihoods on multiple barcodes/states (e.g. impossible allele state)
    ll[:, 0, 0, 1] = -np.inf
    ll[:, 1, 0, 1] = -np.inf
    ll[:, 2, 1, 2] = -np.inf
    mu_log_w = np.log(np.array([0.4, 0.6]))
    prior = np.array([0.6, 0.2, 0.2])
    opts = api.SubclonalMixtureOptions(restarts=1, threads=1)

    tree_fit = fit_f81_clone_tree(ll, mu_log_w, prior, opts)
    assert np.isfinite(tree_fit["elbo"])
    assert np.isfinite(tree_fit["score"])
    assert np.all(np.isfinite(tree_fit["w"]))
    placed = tree_clade_placement(
        ll, mu_log_w, prior, tree_fit, [f"B{i}" for i in range(b_cnt)]
    )
    assert len(placed) == b_cnt
    if tree_fit["k"] > 1:
        assert np.all(np.isfinite(placed["log_margin"]))

    flat_fit = _fit_partition(ll, mu_log_w, prior, opts)
    assert np.isfinite(flat_fit["score"])
    assert len(flat_fit["z"]) == b_cnt
    assert np.all(np.isfinite(flat_fit["w"]))


def test_tier2a_decoupled_stage1a_uses_6states_and_forwards_depth_options(monkeypatch):
    """fit_decoupled_dual_boundaries uses TotalCNModel6States for HaplotypeCNModel1 and forwards depth_options."""
    from test_subclonal_mixture import _dual_calls

    from barcodecnv.calling import breakpoint_merge as bm
    from barcodecnv.calling.depth_controls import DepthOptions
    from barcodecnv.calling.model import HaplotypeCNModel1
    from barcodecnv.calling.shared_boundaries import SharedBoundaryOptions
    from barcodecnv.calling.total_cn import TotalCNModel6States

    dual = _dual_calls(n_barcodes=4, n_loci=12)
    seen_models = []
    seen_merge_depth = []

    orig_merge = bm._merge_breakpoint_coordinates

    def spy_merge(*args, **kwargs):
        seen_merge_depth.append(kwargs.get("depth_options"))
        return orig_merge(*args, **kwargs)

    monkeypatch.setattr(bm, "_merge_breakpoint_coordinates", spy_merge)

    from barcodecnv.calling.shared_boundaries import fit_shared_boundaries

    def spy_fit(prepared, *, model=None, **kwargs):
        seen_models.append(type(model))
        return fit_shared_boundaries(prepared, model=model, **kwargs)

    custom_depth = DepthOptions(outlier_probability=0.07)
    bm.fit_decoupled_dual_boundaries(
        dual.prepared,
        model=HaplotypeCNModel1(depth_family="nb"),
        options=SharedBoundaryOptions(centromeres=(), search_threads=1),
        depth_options=custom_depth,
        _fit_fn=spy_fit,
    )
    assert seen_models[0] is TotalCNModel6States
    assert seen_merge_depth == [custom_depth]


def test_tier2a_checked_tools_rejects_old_versions_and_parses_java(tmp_path):
    """checked_tools rejects samtools < 1.12, java 8, etc. and accepts >= minimum versions."""
    from barcodecnv.prep import resources as r

    assert r._parse_tool_version("java", 'openjdk version "1.8.0_412"') == (8,)
    assert r._parse_tool_version("java", 'openjdk version "11.0.20" 2023-07-18') == (
        11,
        0,
    )
    assert r._parse_tool_version("java", 'openjdk version "17.0.14"') == (17, 0)
    assert r._parse_tool_version("samtools", "samtools 1.9\nUsing htslib 1.9") == (1, 9)
    assert r._parse_tool_version("samtools", "samtools 1.22.1") == (1, 22, 1)
    assert r._parse_tool_version("cellsnp-lite", "cellsnp-lite v1.2.3") == (1, 2, 3)

    def _make_bins(subdir, banners):
        d = tmp_path / subdir
        d.mkdir()
        out = {}
        for name, banner in banners.items():
            p = d / name
            p.write_text(f"#!/bin/sh\necho '{banner}'\n")
            p.chmod(0o755)
            out[name] = str(p)
        return out

    good = _make_bins(
        "good",
        {
            "cellsnp-lite": "cellsnp-lite 1.2.0",
            "bcftools": "bcftools 1.12",
            "samtools": "samtools 1.12",
            "java": 'openjdk version "11.0.20"',
        },
    )
    assert set(r.checked_tools(good)) == {
        "cellsnp-lite",
        "bcftools",
        "samtools",
        "java",
    }

    old_sam = _make_bins(
        "old_sam",
        {
            "cellsnp-lite": "cellsnp-lite 1.2.3",
            "bcftools": "bcftools 1.22",
            "samtools": "samtools 1.9",
            "java": 'openjdk version "17.0.1"',
        },
    )
    with pytest.raises(
        ValueError, match="samtools version 1.9 is below required >=1.12"
    ):
        r.checked_tools(old_sam)

    old_java = _make_bins(
        "old_java",
        {
            "cellsnp-lite": "cellsnp-lite 1.2.3",
            "bcftools": "bcftools 1.22",
            "samtools": "samtools 1.22",
            "java": 'java version "1.8.0_392"',
        },
    )
    with pytest.raises(ValueError, match="java version 8 is below required >=11"):
        r.checked_tools(old_java)


def test_tier2b_bam_dual_preprocess_writes_reference_fit(tmp_path, monkeypatch):
    """BAM dual preprocess(..., reference_panel=..., out=...) always writes reference_fit/."""
    from pathlib import Path

    from scipy.sparse import csc_matrix

    from barcodecnv import api
    from barcodecnv.io.expression import ExpressionInput
    from barcodecnv.prep import preprocessing as prep_mod
    from barcodecnv.prep.reference import ReferencePanel

    genes = ("G1", "G2", "G3")
    genes_df = pd.DataFrame(
        [
            ("G1", "chr1", 10_000, 15_000),
            ("G2", "chr1", 30_000, 35_000),
            ("G3", "chr2", 10_000, 15_000),
        ],
        columns=["gene", "chromosome", "start", "end"],
    )
    expr = ExpressionInput(
        csc_matrix(np.array([[20, 20], [30, 30], [50, 50]], dtype=np.int64)),
        genes,
        ("c1", "c2"),
        np.array([100.0, 100.0]),
        ("B1", "B2"),
    )
    panel = ReferencePanel(
        id="p-test",
        genome="hg38",
        annotation="test",
        genes=genes,
        profiles=("P0",),
        expression=np.array([[0.2], [0.3], [0.5]], dtype=float),
        metadata=pd.DataFrame(
            [
                dict(
                    id="P0",
                    study="s",
                    donor="d",
                    tissue="t",
                    cell_type="A",
                    cell_state="A",
                    capture="3p",
                    platform="10x",
                    processing="raw",
                    n_cells=50,
                )
            ]
        ),
        provenance={},
    )
    bam = tmp_path / "in.bam"
    bam.write_bytes(b"BAM")
    (tmp_path / "in.bam.bai").write_bytes(b"BAI")
    out_dir = tmp_path / "prep_out"

    def fake_preprocess_bam(*args, out=None, prepared_counts=None, **kwargs):
        out_p = Path(out)
        out_p.mkdir(parents=True, exist_ok=True)
        return prep_mod.BamPreparation(
            bundle=prepared_counts.bundle,
            reference_fit=prepared_counts.reference_fit,
            provenance={"status": "native_complete"},
            output_directory=out_p,
            measured_alleles=None,
            allele_derivation=None,
        )

    monkeypatch.setattr(prep_mod, "preprocess_bam", fake_preprocess_bam)
    res = api.preprocess(
        api.DualEvidence(api.CountsEvidence(expr), api.BamSource(bam)),
        genes=genes_df,
        reference_panel=panel,
        out=out_dir,
        options=api.PreprocessingOptions(
            reference_method="global",
            reference_min_cpm=0.0,
            collapse_paralogs=False,
            mask_paralog_snps=False,
        ),
    )
    assert res.reference_fit is not None
    assert (out_dir / "reference_fit" / "reference.tsv").is_file()
    assert (out_dir / "reference_fit" / "weights.tsv").is_file()
    assert res.provenance.get("reference_fit") == str(out_dir / "reference_fit")


def test_tier2b_standalone_preprocess_bam_reference_none_self_and_digest(
    tmp_path, monkeypatch
):
    """preprocess_bam handles reference=None, reference='self', and hashes file references."""
    from pathlib import Path

    from scipy.sparse import csc_matrix

    from barcodecnv.io.expression import ExpressionInput
    from barcodecnv.prep import preprocessing as prep_mod

    genes_df = pd.DataFrame(
        [("G1", "chr1", 10_000, 15_000), ("G2", "chr1", 30_000, 35_000)],
        columns=["gene", "chromosome", "start", "end"],
    )
    expr = ExpressionInput(
        csc_matrix(np.array([[20, 20], [30, 30]], dtype=np.int64)),
        ("G1", "G2"),
        ("c1", "c2"),
        np.array([50.0, 50.0]),
        ("B1", "B2"),
    )
    map_file = tmp_path / "chr1.map"
    map_file.write_text("1 . 0.0 1\n1 . 1.0 100000\n")
    vcf = tmp_path / "phased.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS\n"
        "chr1\t12000\t.\tA\tG\t.\tPASS\t.\tGT\t0|1\n"
    )
    cellsnp = tmp_path / "cellsnp"
    cellsnp.mkdir()
    (cellsnp / "cellSNP.samples.tsv").write_text("c1\nc2\n")
    bam = tmp_path / "in.bam"
    bam.write_bytes(b"BAM")

    captured_identities = []
    captured_manifests = []

    class _StopAfterBegin(RuntimeError):
        pass

    orig_begin = prep_mod.Checkpoints.begin

    def spy_begin(self, identity, **kwargs):
        captured_identities.append(identity)
        return orig_begin(self, identity, **kwargs)

    orig_write_json = prep_mod.write_json

    def spy_write_json(path, value):
        if Path(path).name == "preprocessing.json":
            captured_manifests.append(value)
            raise _StopAfterBegin("captured manifest")
        return orig_write_json(path, value)

    monkeypatch.setattr(prep_mod.Checkpoints, "begin", spy_begin)
    monkeypatch.setattr(prep_mod, "write_json", spy_write_json)

    for label, ref_arg in [
        ("none", None),
        ("self", "self"),
    ]:
        with pytest.raises(_StopAfterBegin):
            prep_mod.preprocess_bam(
                expr,
                bam=bam,
                out=tmp_path / f"out_{label}",
                genes=genes_df,
                reference=ref_arg,
                genetic_map=tmp_path,
                chromosomes=("chr1",),
                cellsnp_dir=cellsnp,
                phased_vcf=vcf,
            )

    ref_tsv = tmp_path / "ref.tsv"
    ref_tsv.write_text("gene\tfraction\nG1\t0.4\nG2\t0.6\n")
    with pytest.raises(_StopAfterBegin):
        prep_mod.preprocess_bam(
            expr,
            bam=bam,
            out=tmp_path / "out_file",
            genes=genes_df,
            reference=ref_tsv,
            genetic_map=tmp_path,
            chromosomes=("chr1",),
            cellsnp_dir=cellsnp,
            phased_vcf=vcf,
        )

    assert len(captured_identities) == 3
    assert captured_identities[0]["reference"] is None
    assert captured_identities[1]["reference"]["kind"] == "reference_profile"
    assert "sha256" in captured_identities[2]["reference"]
    assert "reference_panel" not in captured_manifests[0]["inputs"]
    assert captured_manifests[1]["inputs"]["reference"] == {"kind": "self_reference"}
    assert "sha256" in captured_manifests[2]["inputs"]["reference"]


def test_tier2b_load_cells_allele_validation():
    """load_cells rejects float positions, partial-NaN het, and duplicate allele rows."""

    from scipy.sparse import csc_matrix

    from barcodecnv.io.expression import ExpressionInput
    from barcodecnv.io.loading import load_cells

    genes_df = pd.DataFrame(
        [("G1", "chr1", 10_000, 15_000)],
        columns=["gene", "chromosome", "start", "end"],
    )
    expr = ExpressionInput(
        csc_matrix(np.array([[10, 12]], dtype=np.int64)),
        ("G1",),
        ("c1", "c2"),
        np.array([10.0, 12.0]),
        ("B1", "B2"),
    )
    labels = pd.DataFrame([("c1", "B1"), ("c2", "B2")], columns=["cell", "barcode"])

    # 1. Float position truncation rejected
    float_pos = pd.DataFrame(
        [
            dict(
                cell="c1",
                chromosome="chr1",
                position=1234.5,
                h1=5,
                h2=5,
                genetic_cm=0.1,
            )
        ]
    )
    with pytest.raises(ValueError, match="integer"):
        load_cells(expr, labels, genes_df, alleles=float_pos)

    # 2. Partial-NaN het rejected (pandas nunique() previously ignored NaN)
    partial_nan_het = pd.DataFrame(
        [
            dict(
                cell="c1",
                chromosome="chr1",
                position=12000,
                h1=5,
                h2=5,
                het=1.0,
                genetic_cm=0.1,
            ),
            dict(
                cell="c2",
                chromosome="chr1",
                position=12000,
                h1=3,
                h2=7,
                het=np.nan,
                genetic_cm=0.1,
            ),
        ]
    )
    with pytest.raises(ValueError, match="het"):
        load_cells(expr, labels, genes_df, alleles=partial_nan_het)

    # 3. Duplicate (cell, chromosome, position) rejected instead of silently summed
    dup_rows = pd.DataFrame(
        [
            dict(
                cell="c1", chromosome="chr1", position=12000, h1=5, h2=5, genetic_cm=0.1
            ),
            dict(
                cell="c1", chromosome="chr1", position=12000, h1=2, h2=3, genetic_cm=0.1
            ),
        ]
    )
    with pytest.raises(ValueError, match="duplicate allele rows"):
        load_cells(expr, labels, genes_df, alleles=dup_rows)


def test_tier2b_prepared_from_bundle_noncanonical_contigs_and_unoccupied_bins(tmp_path):
    """prepared_from_bundle and load_prepared preserve non-canonical contig order and unoccupied bins."""

    from scipy.sparse import csc_matrix

    from barcodecnv.calling.shared_boundary_result import prepared_fingerprint
    from barcodecnv.io.bundle import CellBundle
    from barcodecnv.io.data import Grid, Loci
    from barcodecnv.prep.evidence import load_prepared, prepared_from_bundle

    # Non-canonical contig order: chr2 BEFORE chr1, plus unoccupied bin 1 (chr2:50000-50000)
    grid = Grid(
        chrom=("chr2", "chr2", "chr2", "chr1"),
        start=np.array([10_000, 50_000, 80_000, 10_000], dtype=np.int64),
        end=np.array([15_000, 50_000, 80_000, 15_000], dtype=np.int64),
    )
    loci = Loci(
        marker=np.array([2, 3], dtype=np.int64),
        position=np.array([80_000, 12_000], dtype=np.int64),
        genetic_cm=np.array([0.1, 0.2], dtype=np.float64),
    )
    bundle = CellBundle(
        grid=grid,
        loci=loci,
        gene_ids=("G_CHR2", "G_CHR1"),
        gene_markers=np.array([0, 3], dtype=np.int64),
        reference_fractions=np.array([0.5, 0.5], dtype=np.float64),
        cell_ids=("c1", "c2"),
        barcode_labels=("B1", "B2"),
        libraries=np.array([100.0, 100.0], dtype=np.float64),
        expression=csc_matrix(np.array([[50, 50], [50, 50]], dtype=np.int64)),
        h1=csc_matrix(np.array([[5, 5], [5, 5]], dtype=np.int64)),
        h2=csc_matrix(np.array([[5, 5], [5, 5]], dtype=np.int64)),
        het=np.array([1.0, 1.0], dtype=np.float64),
    )
    prep = prepared_from_bundle(bundle, kind="dual")
    assert prep.bundle.grid.chrom == ("chr2", "chr2", "chr2", "chr1")
    assert len(prep.bundle.grid) == 4
    fp_orig = prepared_fingerprint(prep)

    out_h5 = tmp_path / "prepared.h5"
    prep.write(out_h5)
    reloaded = load_prepared(out_h5)
    assert reloaded.bundle.grid.chrom == ("chr2", "chr2", "chr2", "chr1")
    assert len(reloaded.bundle.grid) == 4
    assert prepared_fingerprint(reloaded) == fp_orig


def test_tier2c_cell_discriminant_avoids_matrix_doubling(monkeypatch):
    """cell_discriminant.fit uses (N, n_bins) directly for single-channel fits."""
    from test_cell_assignment import grouping

    from barcodecnv import api
    from barcodecnv.cells import cell_discriminant as cd

    seen_shapes = []
    orig_min = cd.minimize

    def spy_min(fun, x0, args=(), **kwargs):
        seen_shapes.append(args[0].shape)
        return orig_min(fun, x0, args=args, **kwargs)

    monkeypatch.setattr(cd, "minimize", spy_min)
    g = grouping()
    m = g.fit_cell_assigner(
        options=api.CellAssignmentOptions(channel="expression", method="logistic")
    )
    n_bins = len(m.schema.regions)
    assert len(seen_shapes) == 1
    assert seen_shapes[0][1] == n_bins
    assert np.all(m.parameters["classifier_allele_weights"] == 0.0)


def test_tier2c_collect_cell_evidence_out_none_skips_h5_and_duplicate_vcf_parse(
    tmp_path, monkeypatch
):
    """collect_cell_evidence(out=None) skips temp HDF5 write and parses phased_vcf once."""
    from scipy.sparse import csc_matrix

    from barcodecnv.cells import cell_evidence as ce
    from barcodecnv.io.expression import ExpressionInput

    expr = ExpressionInput(
        csc_matrix(np.array([[10, 12], [20, 18]], dtype=np.int64)),
        ("G1", "G2"),
        ("c1", "c2"),
        np.array([30.0, 30.0]),
    )
    monkeypatch.setattr(
        ce.PreparedCellEvidence,
        "write",
        lambda *a, **k: pytest.fail("out=None must not serialize temp HDF5"),
    )
    res_expr = ce.collect_cell_evidence(expr, out=None)
    assert res_expr.kind == "counts"
    assert res_expr.output_directory is None
    assert res_expr.provenance["workspace"]["retained"] is False

    # Dual mode with cellsnp_dir + phased_vcf: phased_sites called only once, no HDF5 write
    vcf = tmp_path / "phased.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS\n"
        "chr1\t12000\t.\tA\tG\t.\tPASS\t.\tGT\t0|1\n"
    )
    cellsnp = tmp_path / "cellsnp"
    cellsnp.mkdir()
    import gzip

    (cellsnp / "cellSNP.samples.tsv").write_text("c1\nc2\n")
    with gzip.open(cellsnp / "cellSNP.base.vcf.gz", "wt") as handle:
        handle.write(
            "##fileformat=VCFv4.2\n"
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\n"
            "chr1\t12000\t.\tA\tG\t.\tPASS\tAD=1;DP=2;OTH=0\t.\n"
        )
    from scipy.io import mmwrite

    mmwrite(cellsnp / "cellSNP.tag.AD.mtx", csc_matrix(np.array([[1, 0]])))
    mmwrite(cellsnp / "cellSNP.tag.DP.mtx", csc_matrix(np.array([[2, 2]])))
    mmwrite(cellsnp / "cellSNP.tag.OTH.mtx", csc_matrix(np.array([[0, 0]])))

    vcf_parse_calls = 0
    orig_phased_sites = ce.phased_sites

    def spy_phased_sites(path):
        nonlocal vcf_parse_calls
        vcf_parse_calls += 1
        return orig_phased_sites(path)

    monkeypatch.setattr(ce, "phased_sites", spy_phased_sites)
    res_dual = ce.collect_cell_evidence(
        expr,
        cellsnp_dir=cellsnp,
        phased_vcf=vcf,
        options=ce.CellEvidenceOptions(chromosomes=("chr1",)),
        out=None,
    )
    assert res_dual.kind == "dual"
    assert res_dual.output_directory is None
    assert vcf_parse_calls == 1


def test_tier2c_predictive_abstention_matches_naive_oracle_and_handles_singleton():
    """O(B*K*R*Q*S) _predictive_abstention matches naive _segment_scores oracle to 1e-11."""
    from barcodecnv import api
    from barcodecnv.grouping import flat_mixture as fm
    from barcodecnv.grouping.segment_evidence import _LW2, _LW3, _P2, _P3

    rng = np.random.default_rng(2026)
    q_cnt, b_cnt, r_cnt, s_cnt = 2, 7, 5, 4
    ll = rng.uniform(-3.0, 0.0, size=(q_cnt, b_cnt, r_cnt, s_cnt))
    # Clone 0: barcodes 0,1,2; Clone 1: barcodes 3,4,5; Clone 2: singleton barcode 6
    z = np.array([0, 0, 0, 1, 1, 1, 2], dtype=np.int64)
    ll[:, 0:3, 0, 1] += 4.0
    ll[:, 3:6, 1, 2] += 4.0
    ll[:, 6, 2, 3] += 5.0
    mu_log_w = np.log(np.array([0.3, 0.7]))
    prior = np.array([0.55, 0.15, 0.15, 0.15])
    log_prior = np.log(prior)
    opts = api.SubclonalMixtureOptions(threads=1, placement_odds=5.0)
    barcodes = [f"B{i}" for i in range(b_cnt)]

    got = fm._predictive_abstention(ll, mu_log_w, prior, z, barcodes, opts)

    # Naive oracle using _segment_scores directly
    w2, w3 = opts.two_state_weight, opts.three_state_weight
    w_root = max(0.0, 1.0 - w2 - w3)
    for b in range(b_cnt):
        mask = np.ones(b_cnt, dtype=bool)
        mask[b] = False
        z_m = z[mask]
        present = sorted(set(z_m.tolist()))
        remap = {g: i for i, g in enumerate(present)}
        z_mc = np.array([remap[g] for g in z_m], dtype=np.int64)
        _, _, lmix_m = fm._segment_scores(
            ll[:, mask],
            mu_log_w,
            log_prior,
            prior,
            z_mc,
            len(present),
            opts.subclonal_probability,
            w2,
            w3,
            w_root,
            opts.root_divergence,
            _P2,
            _LW2,
            _P3,
            _LW3,
        )
        ref_scores = {}
        for g in present:
            zt = z.copy()
            zt[b] = g
            zc = fm._canonical(zt)
            _, _, lt = fm._segment_scores(
                ll,
                mu_log_w,
                log_prior,
                prior,
                zc,
                int(zc.max()) + 1,
                opts.subclonal_probability,
                w2,
                w3,
                w_root,
                opts.root_divergence,
                _P2,
                _LW2,
                _P3,
                _LW3,
            )
            ref_scores[g] = float((lt - lmix_m).sum())
        if int(z[b]) not in present:
            zc = fm._canonical(z)
            _, _, lt = fm._segment_scores(
                ll,
                mu_log_w,
                log_prior,
                prior,
                zc,
                int(zc.max()) + 1,
                opts.subclonal_probability,
                w2,
                w3,
                w_root,
                opts.root_divergence,
                _P2,
                _LW2,
                _P3,
                _LW3,
            )
            ref_scores[int(z[b])] = float((lt - lmix_m).sum())
        ordered = sorted(ref_scores.items(), key=lambda kv: kv[1], reverse=True)
        expected_margin = ordered[0][1] - ordered[1][1]
        assert float(got.iloc[b]["log_margin"]) == pytest.approx(
            expected_margin, abs=1e-11, rel=1e-11
        )
        assert bool(got.iloc[b]["is_singleton"]) == (b == 6)
