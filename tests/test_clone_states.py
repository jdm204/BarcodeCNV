"""Shared clone calls must expose, rather than erase, local contradictions."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from _helpers import _synthetic_dual_bundle, constant_bundle
from _helpers import clone_states_grouping as grouping
from scipy.special import softmax

from barcodecnv import (
    HaplotypeCNModelLarge,
    InferenceOptions,
    api,
    infer,
    with_reference,
)
from barcodecnv.calling.model import Parameters
from barcodecnv.grouping.grouping_result import (
    DualCloneGroupingResult,
)
from barcodecnv.prep.evidence import prepared_from_bundle


@pytest.mark.parametrize("dual", [False, True])
def test_exact_shared_likelihood_and_local_conflict(dual):
    g = grouping(dual)
    original = g.calls.probabilities.copy()
    result = g.call_clone_states()
    e = g.calls.assess_regions()
    x = e.log_likelihoods[:6]
    lp = np.log(result.state_prior)
    np.testing.assert_allclose(result.probabilities[0], softmax(x.sum(0) + lp, axis=-1))
    conflicts = result.conflicts_table()
    assert conflicts.barcode.tolist() == [e.barcodes[4]]
    assert not conflicts.used_for_grouping.any()  # excluded region remains visible
    assert conflicts.individual_state.iloc[0] == ("2+1" if dual else "2")
    assert conflicts.clone_state.iloc[0] == ("3+0" if dual else "3")
    flat = result.members_table().query("barcode == @e.barcodes[5]")
    np.testing.assert_allclose(flat.leave_one_out_split_log_bf, 0, atol=1e-12)
    m = result.members_table()
    assert m.loc[m.group.isin([0, 2]), "leave_one_out_split_log_bf"].isna().all()
    np.testing.assert_allclose(
        result.probabilities[1], softmax(e.log_likelihoods[6] + lp, axis=-1)
    )
    np.testing.assert_equal(g.calls.probabilities, original)
    np.testing.assert_equal(g.groups, [1] * 6 + [2, 0])
    assert not result.probabilities.flags.writeable
    t = result.table()
    t.loc[:, "state"] = "changed"
    assert "changed" not in result.table().state.tolist()


@pytest.mark.parametrize("dual", [False, True])
def test_save_load(dual, tmp_path):
    out = tmp_path / "clone_states"
    result = grouping(dual).call_clone_states(out=out)
    loaded = api.CloneStateCallResult.load(out)
    assert isinstance(api.load_result(out), api.CloneStateCallResult)
    np.testing.assert_array_equal(loaded.probabilities, result.probabilities)
    np.testing.assert_array_equal(loaded.original.groups, result.original.groups)
    pd.testing.assert_frame_equal(loaded.table(), result.table())
    pd.testing.assert_frame_equal(loaded.members_table(), result.members_table())
    assert loaded.metadata == result.metadata


def test_empty_and_unassigned():
    g = grouping(empty=True)
    result = g.call_clone_states()
    assert result.table().empty and result.conflicts_table().empty
    g = replace(grouping(), groups=np.zeros(8, dtype=int))
    result = g.call_clone_states()
    assert result.table().empty and result.conflicts_table().empty
    assert result.members_table().clone_state.isna().all()


def test_invalid_or_reused_input():
    g = grouping()
    with pytest.raises(TypeError):
        api.call_clone_states(g.calls)
    for bad in [0, 1, np.nan, np.inf]:
        with pytest.raises(ValueError, match="conflict_bf"):
            g.call_clone_states(conflict_bf=bad)
    e = g.calls.assess_regions()
    x = np.full_like(e.log_likelihoods, -np.inf)
    x[:4, :, 0] = 0
    x[4:, :, 1] = 0
    impossible = replace(
        g, calls=replace(g.calls, state_evidence=replace(e, log_likelihoods=x))
    )
    with pytest.raises(ValueError, match="no possible shared state"):
        impossible.call_clone_states()


@pytest.mark.parametrize("dual", [False, True])
def test_plot_states_support_and_conflicts(dual):
    import matplotlib.pyplot as plt

    result = grouping(dual).call_clone_states()
    # Default genome layout aligns segments to physical chromosome coordinates
    fig = result.plot(
        region_filter="all",
        barcode_labels={
            b: f"B{i}" for i, b in enumerate(result.original.calls.barcodes)
        },
    )
    state_ax, support_ax = fig.axes[:2]
    p = result.probabilities
    expected = np.array(
        [
            [sum(map(int, result.state_labels[k].split("+"))) for k in row]
            for row in p.argmax(-1)
        ]
    )
    e = result.original.calls.assess_regions()
    arr = state_ax.collections[0].get_array()
    finite_vals = (
        arr.compressed() if np.ma.isMaskedArray(arr) else arr[np.isfinite(arr)]
    )
    np.testing.assert_array_equal(finite_vals.reshape(expected.shape), expected)
    sup_arr = support_ax.collections[0].get_array()
    sup_vals = (
        sup_arr.compressed()
        if np.ma.isMaskedArray(sup_arr)
        else sup_arr[np.isfinite(sup_arr)]
    )
    np.testing.assert_allclose(sup_vals.reshape(p.shape[:2]), p.max(-1))
    assert len([line for line in state_ax.lines if line.get_marker() == "D"]) == 1
    coords = state_ax.collections[0].get_coordinates()[0, :, 0]
    np.testing.assert_allclose(coords[0], e.starts[0] / 1e6)
    np.testing.assert_allclose(coords[-1], e.ends[-1] / 1e6)
    plt.close(fig)

    # Equal-width regions layout avoids narrow-segment squishing
    reg_all = result.plot(layout="regions", region_filter="all")
    reg_coords = reg_all.axes[0].collections[0].get_coordinates()[0, :, 0]
    np.testing.assert_allclose(np.diff(reg_coords), np.ones(len(e.starts)))
    plt.close(reg_all)

    filtered = result.plot(layout="regions")
    varying = [r for r in range(p.shape[1]) if len(set(p.argmax(-1)[:, r])) > 1]
    if varying:
        assert filtered.axes[0].collections[0].get_array().size == len(
            result.groups
        ) * len(varying)
    else:
        assert not filtered.axes[0].collections
    plt.close(filtered)
    plt.close(result.plot(chromosome="chr1"))
    with pytest.raises(ValueError, match="no assessed intervals"):
        result.plot(chromosome="chrUnknown")
    with pytest.raises(ValueError, match="layout"):
        result.plot(layout="invalid")
    plt.close(grouping(dual, empty=True).call_clone_states().plot())


def test_ascn_physical_coordinates_and_states():
    import matplotlib.pyplot as plt

    r = grouping().call_clone_states()
    fig = r.plot_ascn(group=1)
    ax = fig.axes[0]
    e = r.original.calls.assess_regions()
    major = [line for line in ax.lines if line.get_color() == "#be4b26"]
    minor = [line for line in ax.lines if line.get_color() == "#176a97"]
    assert len(major) == len(minor) == len(e.starts)
    for j, line in enumerate(major):
        np.testing.assert_allclose(
            line.get_xdata(), [e.starts[j] / 1e6, e.ends[j] / 1e6]
        )
        pair = list(map(int, e.state_labels[r.probabilities[0, j].argmax()].split("+")))
        np.testing.assert_allclose(line.get_ydata(), [pair[0] + 0.07] * 2)
        np.testing.assert_allclose(minor[j].get_ydata(), [pair[1] - 0.07] * 2)
    assert ax.get_yscale() == "linear"
    plt.close(fig)
    with pytest.raises(ValueError, match="dual evidence"):
        grouping(False).call_clone_states().plot_ascn()
    with pytest.raises(ValueError, match="unknown clone"):
        r.plot_ascn(group=999)
    plt.close(grouping(empty=True).call_clone_states().plot_ascn())


def test_estimate_parameters_zeroes_phased_allele_logit_bias():
    from barcodecnv.calling.model import estimate_parameters

    bundle = constant_bundle(dual=True)
    # Strongly skew h1 vs h2 counts across all loci; phased bias must stay 0.0.
    skewed = replace(bundle, h1=bundle.h1 * 5, h2=bundle.h2 * 0)
    params = estimate_parameters(skewed.prepared())
    assert params.allele_logit_bias == 0.0


def test_clone_states_allele_support_columns_and_legacy_backfill():
    from scipy.sparse import csc_matrix

    from barcodecnv.grouping.clone_states import (
        CLONE_COLUMNS,
        CloneStateCallResult,
    )
    from barcodecnv.io.bundle import CellBundle
    from barcodecnv.io.data import Grid, Loci

    # Counts mode reports counts_only and NaN allele_log_bf.
    res_counts = grouping(dual=False).call_clone_states()
    tbl_c = res_counts.table()
    assert list(tbl_c.columns) == CLONE_COLUMNS
    assert set(tbl_c["independent_phase_allele_support"]) == {"counts_only"}
    assert tbl_c["independent_phase_allele_log_bf"].isna().all()

    # Dual mode with 3 distinct chromosomes:
    # chr1: strong LOH (h1=20, h2=0 across 8 SNPs) -> allele_supported for 2+0
    # chr2: balanced (h1=10, h2=10 across 8 SNPs) -> allele_opposed for 2+0
    # chr3: zero SNP reads -> rna_only for 2+0
    n_bc = 4
    chroms = ("chr1",) * 8 + ("chr2",) * 8 + ("chr3",) * 8
    starts = np.tile(np.arange(1, 9, dtype=np.int64) * 50_000, 3)
    ends = starts + 1_000
    grid = Grid(chroms, starts, ends)
    loci = Loci(
        np.arange(24, dtype=np.int64), starts, np.tile(np.linspace(0.0, 0.4, 8), 3)
    )
    h1 = np.zeros((24, n_bc), dtype=np.int64)
    h2 = np.zeros((24, n_bc), dtype=np.int64)
    h1[:8, :] = 20
    h2[:8, :] = 0
    h1[8:16, :] = 10
    h2[8:16, :] = 10
    bundle = CellBundle(
        grid=grid,
        loci=loci,
        gene_ids=tuple(f"G{i}" for i in range(24)),
        gene_markers=np.arange(24, dtype=np.int64),
        reference_fractions=np.full(24, 40.0 / 2000.0),
        cell_ids=tuple(f"c{i}" for i in range(n_bc)),
        barcode_labels=tuple(f"b{i}" for i in range(n_bc)),
        libraries=np.full(n_bc, 2000.0),
        expression=csc_matrix(np.full((24, n_bc), 40, dtype=np.int64)),
        h1=csc_matrix(h1),
        h2=csc_matrix(h2),
        het=np.ones(24, dtype=float),
    )
    prep = prepared_from_bundle(bundle, kind="dual")
    calls = api.fit_shared_boundaries(
        prep,
        model=api.HaplotypeCNModel1(depth_family="nb"),
        parameters=Parameters(0.05),
        options=api.SharedBoundaryOptions(centromeres=(), search_threads=1),
    )
    e = calls.assess_regions()
    idx_20 = e.state_labels.index("2+0")
    idx_11 = e.state_labels.index("1+1")
    x = np.full_like(e.log_likelihoods, -40.0)
    # Group 1 calls 2+0 on all 3 chromosomes; Group 2 calls baseline 1+1.
    x[:2, :, idx_20] = 0.0
    x[2:, :, idx_11] = 0.0
    calls = replace(calls, state_evidence=replace(e, log_likelihoods=x))
    grp = DualCloneGroupingResult(
        calls=calls,
        groups=np.array([1, 1, 2, 2]),
        support=np.ones(n_bc),
        method="subclonal_mixture",
        metadata={},
    )
    res_dual = grp.call_clone_states()
    tbl = res_dual.table()
    g1 = tbl[tbl["group"] == 1].set_index("chromosome")
    g2 = tbl[tbl["group"] == 2].set_index("chromosome")
    assert g1.loc["chr1", "independent_phase_allele_support"] == "allele_supported"
    assert g1.loc["chr1", "independent_phase_allele_log_bf"] >= 2.0
    assert g1.loc["chr2", "independent_phase_allele_support"] == "allele_opposed"
    assert g1.loc["chr2", "independent_phase_allele_log_bf"] <= -2.0
    assert g1.loc["chr3", "independent_phase_allele_support"] == "rna_only"
    assert abs(float(g1.loc["chr3", "independent_phase_allele_log_bf"])) < 2.0
    assert set(g2["independent_phase_allele_support"]) == {"baseline"}

    # Legacy 13-column clone_metrics loads cleanly with unavailable backfill.
    legacy_df = tbl.drop(
        columns=["independent_phase_allele_log_bf", "independent_phase_allele_support"]
    )
    reconstructed = CloneStateCallResult(
        original=res_dual.original,
        groups=res_dual.groups,
        probabilities=res_dual.probabilities,
        state_prior=res_dual.state_prior,
        clone_metrics=legacy_df,
        member_metrics=res_dual.member_metrics,
        metadata=res_dual.metadata,
    )
    assert list(reconstructed.table().columns) == CLONE_COLUMNS
    assert set(reconstructed.table()["independent_phase_allele_support"]) == {
        "unavailable"
    }


def test_loio_allele_segment_matches_bruteforce_and_guards_single_island():
    """O(U) prefix-suffix LOIO matches brute-force island dropping and demotes single-island spikes."""
    from barcodecnv.core.numerics.segment_evidence_kernels import (
        robust_allele_segment as _robust_allele_segment,
    )
    from barcodecnv.core.numerics.segment_evidence_kernels import (
        robust_allele_segment_loio as _robust_allele_segment_loio,
    )

    rng = np.random.default_rng(7)
    b_cnt, m_len, k_or = 3, 9, 4
    from barcodecnv.core.numerics.quadrature_rules import ase_quadrature

    p_ase, ase_log_w = ase_quadrature(5)
    al_em = rng.normal(-2.0, 1.0, size=(b_cnt, m_len, k_or, 2))
    as_em = rng.normal(-2.0, 1.0, size=(b_cnt, m_len, len(p_ase), 2))
    # Zero out middle island on barcode 1 to exercise the empty-island branch
    al_em[1, 3:6] = 0.0
    as_em[1, 3:6] = 0.0
    ph = np.zeros((m_len, 2, 2))
    ph[0] = np.array([[0.0, -np.inf], [-np.inf, 0.0]])
    for i in range(1, m_len):
        sw = 0.05 if i % 3 else 0.35
        ph[i] = np.log(np.array([[1.0 - sw, sw], [sw, 1.0 - sw]]))
    ph_init = np.log(np.array([0.5, 0.5]))
    u_starts = np.array([0, 3, 6], dtype=np.int64)
    u_ends = np.array([3, 6, 9], dtype=np.int64)

    out_fast, loio_fast = _robust_allele_segment_loio(
        al_em, as_em, ase_log_w, ph, ph_init, u_starts, u_ends, 0.05
    )
    out_ref = _robust_allele_segment(
        al_em, as_em, ase_log_w, ph, ph_init, u_starts, u_ends, 0.05
    )
    np.testing.assert_allclose(out_fast, out_ref, rtol=1e-12, atol=1e-12)

    for u, (lo, hi) in enumerate(zip(u_starts, u_ends)):
        al_drop = al_em.copy()
        as_drop = as_em.copy()
        al_drop[:, lo:hi] = 0.0
        as_drop[:, lo:hi] = 0.0
        ref_drop = _robust_allele_segment(
            al_drop, as_drop, ase_log_w, ph, ph_init, u_starts, u_ends, 0.05
        )
        np.testing.assert_allclose(loio_fast[:, u, :], ref_drop, rtol=1e-12, atol=1e-12)


def test_provenance_gene_annotation_digest_blocks_silent_rescore_drift(
    tmp_path, caplog
):
    """Overwriting a recorded gene annotation file must not silently alter allele scoring."""
    from dataclasses import replace

    import pandas as pd
    from _helpers import _dual_calls

    from barcodecnv.grouping.allele_channel import compute_allele_channel
    from barcodecnv.grouping.clone_states import call_clone_states
    from barcodecnv.grouping.grouping_result import DualCloneGroupingResult
    from barcodecnv.grouping.segment_evidence import _resolve_gene_islands
    from barcodecnv.grouping.segment_inputs import SegmentInputs
    from barcodecnv.io.fs import file_digest
    from barcodecnv.prep.evidence import prepared_from_bundle

    genes_path = tmp_path / "genes.tsv"
    orig_rows = [
        ("chr1", 10_000 + i * 200_000, 15_000 + i * 200_000, f"G{i}") for i in range(6)
    ]
    pd.DataFrame(orig_rows, columns=["chromosome", "start", "end", "gene"]).to_csv(
        genes_path, sep="\t", index=False
    )
    orig_copy = tmp_path / "genes_backup.tsv"
    orig_copy.write_bytes(genes_path.read_bytes())
    orig_sha = file_digest(genes_path)

    base_calls = _dual_calls()
    # Build a legacy bundle without embedded gene_starts/gene_ends, relying on provenance.
    legacy_bundle = replace(
        base_calls.prepared.bundle, gene_starts=None, gene_ends=None
    )
    legacy_prep = prepared_from_bundle(
        legacy_bundle,
        kind="dual",
        provenance={"inputs": {"genes": {"path": str(genes_path), "sha256": orig_sha}}},
    )
    calls = replace(base_calls, prepared=legacy_prep)
    grouping = DualCloneGroupingResult(
        calls=calls,
        groups=np.ones(len(calls.barcodes), dtype=int),
        method="subclonal_mixture",
        support=np.full(len(calls.barcodes), np.nan),
        fitted_options=api.SubclonalMixtureOptions(
            nuisance=api.SegmentNuisanceOptions(ase_nodes=9, gene_island_pad_bp=25_000)
        ),
    )

    # 1. Intact provenance file matches digest and reproduces explicit genes= scoring.
    inputs = SegmentInputs.build(calls, range(len(calls.segments)), 1)
    nuisance = grouping.fitted_options.nuisance
    af_orig = compute_allele_channel(
        inputs, _resolve_gene_islands(calls), nuisance
    ).log_likelihoods
    af_explicit = compute_allele_channel(
        inputs, _resolve_gene_islands(calls, genes=orig_copy), nuisance
    ).log_likelihoods
    np.testing.assert_allclose(af_orig, af_explicit, rtol=1e-12, atol=1e-12)
    cs_orig = call_clone_states(grouping)

    # 2. Overwrite the provenance file with one giant merged interval: must raise ValueError.
    pd.DataFrame(
        [("chr1", 1, 50_000_000, "MERGED")],
        columns=["chromosome", "start", "end", "gene"],
    ).to_csv(genes_path, sep="\t", index=False)
    with pytest.raises(ValueError, match="changed since preparation"):
        _resolve_gene_islands(calls)
    with pytest.raises(ValueError, match="changed since preparation"):
        call_clone_states(grouping)

    # 3. Supplying the matching annotation explicitly via genes= recovers identical scores.
    cs_recovered = call_clone_states(grouping, genes=orig_copy)
    pd.testing.assert_frame_equal(cs_orig.table(), cs_recovered.table())

    # 4. Missing or unhashed provenance files log an explicit warning and fall back cleanly.
    genes_path.unlink()
    with caplog.at_level("WARNING", logger="barcodecnv"):
        _resolve_gene_islands(calls)
    assert "unavailable" in caplog.text

    unhashed_prep = prepared_from_bundle(
        legacy_bundle,
        kind="dual",
        provenance={"inputs": {"genes": {"path": str(orig_copy)}}},
    )
    unhashed_calls = replace(base_calls, prepared=unhashed_prep)
    caplog.clear()
    with caplog.at_level("WARNING", logger="barcodecnv"):
        _resolve_gene_islands(unhashed_calls)
    assert "no SHA-256 digest" in caplog.text


def test_corroborate_segments_rejects_mirrored_subclonal_loh():
    """Mirrored LOH (2+0 maternal vs 0+2 paternal across barcodes) must not be ancestral."""
    from types import SimpleNamespace

    from scipy.sparse import csc_matrix

    from barcodecnv.calling.clonal_corroboration import (
        ClonalSegmentation,
        corroborate_clonal_segments,
    )
    from barcodecnv.calling.clonal_hmm import ClonalHMMOptions
    from barcodecnv.core.numerics.clonal_hmm import ClonalState

    n_genes = 20
    n_cells = 40  # 20 cells in barcode 0, 20 cells in barcode 1
    entity_labels = np.array(["BC0"] * 20 + ["BC1"] * 20)
    expr = csc_matrix(np.full((n_genes, n_cells), 5, dtype=np.int64))
    act_idx = np.arange(n_genes, dtype=np.int64)
    a_auto = np.ones(n_genes, dtype=bool)
    a_u = np.full(n_genes, np.log(5.0), dtype=np.float64)
    rep_snp_idx = np.arange(n_genes, dtype=np.int64)
    has_rep = np.ones(n_genes, dtype=bool)
    states = (
        ClonalState("1+1", 2.0, 0.5, False, 0.8),
        ClonalState("2+0", 2.0, 0.99, True, 0.1),
        ClonalState("2+1", 3.0, 2.0 / 3.0, False, 0.1),
    )
    sl = np.arange(n_genes, dtype=np.int64)
    ph_seg = np.zeros(n_genes, dtype=np.int64)
    opts = ClonalHMMOptions()

    def corroborate(h1, h2):
        ctx = SimpleNamespace(
            expr=expr,
            dual=True,
            min_cell_fraction=0.10,
            bundle=SimpleNamespace(
                h1=csc_matrix(h1), h2=csc_matrix(h2), barcode_labels=entity_labels
            ),
            act_idx=act_idx,
            a_auto=a_auto,
            a_u=a_u,
            r_hat=1.0,
            mu0=float(np.log(5.0)),
            sig0=0.4,
            alleles=SimpleNamespace(rep_snp_idx=rep_snp_idx, has_rep=has_rep),
            loh=SimpleNamespace(
                measured_alleles=None,
                gene_ma_rows=None,
                loh_density_mode="off",
                q_site_het=0.5,
                q_site_loh=0.02,
            ),
            shrunk_ref=SimpleNamespace(
                use_shrunk_ref=False,
                u_pred=np.zeros(n_genes),
                has_ref=np.zeros(n_genes, dtype=bool),
                sig_res_eff=0.4,
            ),
        )
        fit = ClonalSegmentation(2.0, states, [{"state": "2+0"}], [sl], [ph_seg])
        corroborate_clonal_segments(ctx, fit, opts)
        return fit.rows

    # 1. Mirrored subclonal LOH: BC0 is maternal (h1=2, h2=0/cell), BC1 is paternal (h1=0, h2=2/cell).
    h1_mir = np.zeros((n_genes, n_cells), dtype=np.int64)
    h2_mir = np.zeros((n_genes, n_cells), dtype=np.int64)
    h1_mir[:, :20] = 2
    h2_mir[:, 20:] = 2
    rec_mir = corroborate(h1_mir, h2_mir)
    assert rec_mir[0]["ancestral_supported"] is False
    assert rec_mir[0]["corroboration_status"] == "rejected"
    assert rec_mir[0]["n_barcodes_conflicting"] >= 1
    assert rec_mir[0]["ancestral_log_bf"] < 0.0

    # 2. Concordant clonal maternal LOH: both BC0 and BC1 carry h1=2, h2=0/cell.
    h1_con = np.full((n_genes, n_cells), 2, dtype=np.int64)
    h2_con = np.zeros((n_genes, n_cells), dtype=np.int64)
    rec_con = corroborate(h1_con, h2_con)
    assert rec_con[0]["ancestral_supported"] is True
    assert rec_con[0]["corroboration_status"] == "supported"
    assert rec_con[0]["n_barcodes_conflicting"] == 0
    assert rec_con[0]["ancestral_log_bf"] > 0.0


def test_call_clone_states_and_cohort_table_use_fitted_3n_baseline_ploidy(monkeypatch):
    """Fitted 3N baseline_ploidy in metadata must override default 2N model.baseline_ploidy."""
    from _helpers import _dual_calls

    from barcodecnv.grouping import allele_channel as ac
    from barcodecnv.grouping.clone_states import call_clone_states
    from barcodecnv.grouping.grouping_result import DualCloneGroupingResult

    base_calls = _dual_calls()
    # Model has baseline_ploidy=2, while metadata records fitted 3N baseline_ploidy=3.0.
    assert base_calls.model.baseline_ploidy == 2
    n_bc = len(base_calls.barcodes)
    n_seg = len(base_calls.segments)
    labels = tuple(base_calls.assess_regions().state_labels)
    assert "2+1" in labels and "1+1" in labels
    idx_21 = labels.index("2+1")

    # Strongly favour 2+1 on every segment so 3N baseline classifies segments as all_baseline.
    grid_ll = np.full((1, n_bc, n_seg, len(labels)), -50.0, dtype=float)
    grid_ll[:, :, :, idx_21] = 0.0
    mu_w = np.array([0.0], dtype=float)

    seen_loio_baselines = []
    orig_compute_allele_channel = ac.compute_allele_channel

    def spy_compute_allele_channel(*args, **kwargs):
        seen_loio_baselines.append(kwargs["omission"].baseline)
        return orig_compute_allele_channel(*args, **kwargs)

    monkeypatch.setattr(ac, "compute_allele_channel", spy_compute_allele_channel)
    prior = np.full(len(labels), 1.0 / len(labels), dtype=float)
    monkeypatch.setattr(
        DualCloneGroupingResult,
        "effective_segment_offset_grid",
        lambda self: (labels, grid_ll, mu_w, prior),
    )

    grp_3n = DualCloneGroupingResult(
        calls=base_calls,
        groups=np.ones(n_bc, dtype=int),
        method="subclonal_mixture",
        support=np.ones(n_bc, dtype=float),
        metadata={"baseline_ploidy": 3.0},
        fitted_options=api.SubclonalMixtureOptions(restarts=1),
    )
    cs = call_clone_states(grp_3n)
    assert seen_loio_baselines == ["2+1"]
    cohort_tbl = cs.cohort_table()
    assert not cohort_tbl.empty
    assert (cohort_tbl["p_all_baseline"] > 0.99).all()
    assert (cohort_tbl["p_common_altered"] < 0.01).all()


def test_self_reference_suppresses_clonal_calls_while_external_keeps_them():
    prep_self = with_reference(_synthetic_dual_bundle(seed=108), "self")
    res_self = infer(
        prep_self,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            shared_phase=False, search_threads=2, likelihood_threads=2
        ),
    )
    cs_self = res_self.call_clone_states()
    assert cs_self.metadata["clonal_calls_suppressed"] is True
    # Clonal regions (all clones agree) must have state=None and NaN support
    t_self = cs_self.table()
    assessed = cs_self.metadata["assessed_region_mask"]
    for r, is_ok in enumerate(assessed):
        sub = t_self[t_self["region_id"] == f"R{r + 1:03d}"]
        if not is_ok:
            assert sub["state"].isna().all()
            assert sub["conditional_support"].isna().all()
    # Explicit override restores clonal calls
    cs_override = res_self.call_clone_states(allow_self_ref_clonal=True)
    assert cs_override.metadata["clonal_calls_suppressed"] is False
    assert cs_override.table()["state"].notna().all()

    # External reference retains clonal calls and uses decoupled_external with p_out=0.05
    prep_ext = _synthetic_dual_bundle(seed=108)
    res_ext = infer(
        prep_ext,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            reference_mode="external",
            shared_phase=False,
            search_threads=2,
            likelihood_threads=2,
        ),
    )
    resolved_ext = res_ext.metadata["resolved"]
    assert resolved_ext["reference_mode_used"] == "external"
    assert resolved_ext["stage1_mode"] == "decoupled_external"
    assert resolved_ext["stage1_depth_outlier_probability_used"] == pytest.approx(0.05)
    assert resolved_ext["layer1_depth_outlier_probability_used"] == pytest.approx(0.05)
    cs_ext = res_ext.call_clone_states()
    assert cs_ext.metadata["clonal_calls_suppressed"] is False
    assert cs_ext.table()["state"].notna().all()


def test_self_ref_cohort_table_and_ascn_plot_agree_with_suppressed_clonal_calls():
    import matplotlib.pyplot as plt

    prep = with_reference(_synthetic_dual_bundle(seed=109), "self")
    res = infer(
        prep,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            shared_phase=False, search_threads=2, likelihood_threads=2
        ),
    )
    # Decoupled merged calls must not claim joint-search convergence
    assert (
        res.calls.metadata["search"]
        == "merged fixed cuts (no joint relocation/deletion)"
    )
    assert not res.calls.search["converged"].any()

    cs = res.call_clone_states()
    assert cs.metadata["clonal_calls_suppressed"] is True
    ct = cs.cohort_table()
    assert ct["p_all_baseline"].isna().all()
    assert ct["p_common_altered"].isna().all()
    assert ct["log_bf_common_altered_vs_baseline"].isna().all()

    fig = cs.plot_ascn(group=int(cs.groups[0]))
    try:
        ax = fig.axes[0]
        major = [line for line in ax.lines if line.get_color() == "#be4b26"]
        n_assessed = sum(cs.metadata["assessed_region_mask"])
        assert len(major) == n_assessed
    finally:
        plt.close(fig)


def test_call_clone_states_out_forwards_genes_to_save(tmp_path):
    g = grouping(dual=False)
    e = g.calls.assess_regions()
    b = g.calls.prepared.bundle
    a = e.marker_starts[0]
    genes_df = pd.DataFrame(
        {
            "gene": [str(gid) for gid in b.gene_ids],
            "chromosome": ["chr1"] * len(b.gene_ids),
            "start": [int(b.grid.start[a]) + i * 1_000 for i in range(len(b.gene_ids))],
            "end": [
                int(b.grid.start[a]) + i * 1_000 + 500 for i in range(len(b.gene_ids))
            ],
        }
    )
    out = tmp_path / "clone_states_with_genes"
    res = g.call_clone_states(genes=genes_df, out=out)
    assert not (out / "subclonal_states.tsv").exists()
    assert len(pd.read_table(out / "segment_states.tsv")) == len(res.table())
    assert (out / "segment_gene_states.tsv").is_file()
    assert (out / "clone_regions_annotated.tsv").is_file()
    saved_genes = pd.read_csv(
        out / "segment_gene_states.tsv", sep="\t", dtype={"state": str}
    )
    pd.testing.assert_frame_equal(
        saved_genes.fillna(""),
        res.gene_table(genes_df).fillna(""),
        check_dtype=False,
    )
    saved_ann = pd.read_csv(out / "clone_regions_annotated.tsv", sep="\t")
    assert len(saved_ann) == len(res.annotated_table(genes_df))


def test_haploid_log_lr_against_clone_uses_haploid_state_class():
    from types import SimpleNamespace

    from barcodecnv.grouping.clone_states import (
        MEMBER_COLUMNS,
        _build_clone_and_member_metric_rows,
        _CloneMemberScores,
    )

    labels = ("0", "1+0", "1+1", "2+0", "2+1", "2+2", "3+1", "4+0")
    s_11 = labels.index("1+1")
    s_22 = labels.index("2+2")
    s_31 = labels.index("3+1")
    s_40 = labels.index("4+0")

    # Region 0 is haploid ("1+1" -> "1"; {"2+2", "3+1", "4+0"} -> "3").
    # Single raw state "1+1" has the largest single-state posterior (0.37), while
    # the three CN=4 diploid states sum to haploid class "3" with mass 0.63.
    post = np.array([[0.0, 0.0, 0.37, 0.0, 0.0, 0.22, 0.21, 0.20]])
    x = np.full((2, 1, len(labels)), -20.0)
    # Barcode 0 peaks in "3+1" (same haploid class "3") -> log_lr_against_clone == 0.0
    x[0, 0, s_31] = -1.0
    x[0, 0, s_22] = -3.0
    x[0, 0, s_40] = -4.0
    x[0, 0, s_11] = -5.0
    # Barcode 1 peaks in "1+1" (class "1"), well above max class-"3" (-6.0)
    x[1, 0, s_11] = -0.5
    x[1, 0, s_22] = -6.0
    x[1, 0, s_31] = -7.0
    x[1, 0, s_40] = -8.0

    scores = _CloneMemberScores(
        clone_post=post[None, :, :],
        clone_indep=np.zeros((1, 1)),
        member_own_ll=x,
        member_peer_post=softmax(x[::-1], axis=-1),
        member_gain=np.zeros((2, 1)),
        used_fine=False,
    )
    lp = np.zeros(len(labels))
    e = SimpleNamespace(
        barcodes=("B1", "B2"),
        chromosomes=("chrX",),
        starts=(3_000_000,),
        ends=(10_000_000,),
        informativeness=np.ones((2, 1)),
    )
    mock_grouping = SimpleNamespace(
        kind="counts",
        groups=np.array([1, 1]),
    )
    clone_rows, member_rows = _build_clone_and_member_metric_rows(
        mock_grouping,
        e,
        np.array([1]),
        labels,
        scores,
        lp,
        assessed_mask=[True],
        haploid_mask=[True],
        conflict_bf=10.0,
        baseline_label="1+1",
        channel=None,
    )
    assert clone_rows[0][6] == "3"
    m_df = pd.DataFrame(member_rows, columns=MEMBER_COLUMNS).set_index("barcode")
    assert m_df.loc["B1", "clone_state"] == "3"
    assert np.isclose(m_df.loc["B1", "log_lr_against_clone"], 0.0)
    assert np.isclose(m_df.loc["B2", "log_lr_against_clone"], -0.5 - (-6.0))


def test_members_table_uses_explicit_loo_offset_for_assigned_and_full_prior_for_unassigned():
    """Astra 864c2d5 regression: assigned member reports must explicitly integrate
    over the leave-one-clone-out regional reference-offset posterior (evaluated on
    the fine uniform offset grid rather than the cohort-compressed Q-node subset),
    whilst unassigned barcodes and single-clone partitions integrate over the full
    unconditioned reference-offset prior.
    """
    from numpy.polynomial.legendre import leggauss
    from scipy.sparse import csc_matrix
    from scipy.special import logsumexp

    from barcodecnv.api import SharedBoundaryOptions, SubclonalMixtureOptions
    from barcodecnv.calling.shared_boundaries import fit_shared_boundaries
    from barcodecnv.calling.total_cn import TotalCNModel3States
    from barcodecnv.calling.workspaces import DepthParameters
    from barcodecnv.core.numerics.quadrature_rules import (
        leave_one_clone_out_offset_weights,
    )
    from barcodecnv.grouping.segment_evidence import _build_evidence_channels
    from barcodecnv.grouping.subclonal_mixture import group_clones
    from barcodecnv.io.bundle import CellBundle, Grid, Loci

    rng = np.random.default_rng(404)
    n_bc = 30
    n_genes_per_chr = 40
    chroms = ("chr1", "chr2", "chr3", "chr4", "chr5")
    n_genes = len(chroms) * n_genes_per_chr
    grid = Grid(
        chrom=tuple(ch for ch in chroms for _ in range(n_genes_per_chr)),
        start=np.tile(
            np.arange(n_genes_per_chr, dtype=np.int64) * 1_000_000 + 1_000_000,
            len(chroms),
        ),
        end=np.tile(
            np.arange(n_genes_per_chr, dtype=np.int64) * 1_000_000 + 1_050_000,
            len(chroms),
        ),
    )
    loci = Loci(
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=float),
    )

    # 30 barcodes across two clones:
    # - BC00..BC23 (24 barcodes): baseline on chr2 (~1.0x), gained on chr3 (~1.5x)
    # - BC24..BC29 (6 barcodes): gained on chr2 (~1.45x), baseline on chr3 (~1.0x)
    base_rate = np.full(n_genes, 120.0, dtype=np.float64)
    chr2_mask = np.array([c == "chr2" for c in grid.chrom])
    chr3_mask = np.array([c == "chr3" for c in grid.chrom])
    expr = np.empty((n_genes, n_bc), dtype=np.int64)
    for bi in range(n_bc):
        rates = base_rate.copy()
        if bi < 24:
            rates[chr3_mask] *= 1.50
        else:
            rates[chr2_mask] *= 1.45
        expr[:, bi] = rng.poisson(rates)

    # Shift reference on chr2 upward (~1.25x) so the regional offset is non-zero.
    ref_frac = np.full(n_genes, 0.5 / n_genes, dtype=np.float64)
    ref_frac[chr2_mask] *= 1.25
    libraries = np.full(n_bc, float(n_genes * 240.0), dtype=np.float64)
    bundle = CellBundle(
        grid=grid,
        loci=loci,
        gene_ids=tuple(f"G{i}" for i in range(n_genes)),
        gene_markers=np.arange(n_genes, dtype=np.int64),
        reference_fractions=ref_frac,
        cell_ids=tuple(f"C{i:02d}" for i in range(n_bc)),
        barcode_labels=tuple(f"BC{i:02d}" for i in range(n_bc)),
        libraries=libraries,
        expression=csc_matrix(expr),
        h1=csc_matrix((0, n_bc), dtype=np.int64),
        h2=csc_matrix((0, n_bc), dtype=np.int64),
        het=np.empty(0, dtype=float),
    )
    prep = prepared_from_bundle(bundle, kind="counts")
    calls = fit_shared_boundaries(
        prep,
        model=TotalCNModel3States(),
        parameters=DepthParameters(alpha=0.05, mu=0.0),
        options=SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    opts = SubclonalMixtureOptions(restarts=1, clonal_anchor=False)
    grp = group_clones(calls, options=opts)
    # Mark BC00 unassigned so the same partition exercises both assigned LOO and unassigned full-prior paths.
    groups_mod = grp.groups.copy()
    groups_mod[0] = 0
    grp_mod = replace(grp, groups=groups_mod)
    assert len(set(groups_mod) - {0}) >= 2

    cs = grp_mod.call_clone_states(allow_self_ref_clonal=True)
    assert cs.metadata["reference_offset_quadrature"] == "fine_uniform_grid"
    mem = cs.members_table()

    # Independently integrate the exact same Stage-2 spline over 301 Gauss-Legendre nodes
    inc = np.arange(len(calls.segments), dtype=int)
    ch = _build_evidence_channels(calls, inc, None, opts, ploidy_grid=(2.0,))
    sd = float(opts.nuisance.reference_bias_sd)
    bound = float(opts.nuisance.reference_bias_bound)
    t_d, w_d = leggauss(301)
    mu_d = bound * t_d
    lw_d = np.log(w_d) - 0.5 * (mu_d / sd) ** 2
    lw_d -= logsumexp(lw_d)
    spline = ch.grid.spline
    xi_lo, xi_hi = ch.grid.xi[0], ch.grid.xi[-1]
    log_folds = ch.grid.dosage.log_folds
    delta_nodes = ch.grid.drift
    delta_log_w = ch.grid.drift_log_weights
    raw_d = np.empty(
        (301, len(calls.barcodes), len(inc), len(log_folds)), dtype=np.float64
    )
    for qi, mq in enumerate(mu_d):
        for fi, lf in enumerate(log_folds):
            vals = spline(np.clip(lf + mq + delta_nodes, xi_lo, xi_hi))
            raw_d[qi, :, :, fi] = logsumexp(vals + delta_log_w[None, None, :], axis=-1)
    raw_d = raw_d[:, :, :, ch.grid.dosage.inverse]
    lp = np.log(ch.state_prior)
    labels = list(ch.state_labels)

    # Reference posteriors: LOO conditional for assigned clones, full-prior for unassigned
    active_groups = sorted(set(groups_mod) - {0})
    cm_d = np.stack(
        [
            logsumexp(
                raw_d[:, groups_mod == g, :, :].sum(axis=1) + lp[None, None, :],
                axis=-1,
            )
            for g in active_groups
        ],
        axis=0,
    )
    post_ref = softmax(
        logsumexp(raw_d + lw_d[:, None, None, None], axis=0) + lp[None, None, :],
        axis=-1,
    )
    for gi, g in enumerate(active_groups):
        ix = np.flatnonzero(groups_mod == g)
        w_other = leave_one_clone_out_offset_weights(cm_d, lw_d, gi)
        for i in ix:
            ll_i = logsumexp(raw_d[:, i, :, :] + w_other[:, :, None], axis=0)
            post_ref[i] = softmax(ll_i + lp[None, :], axis=-1)

    bc_to_idx = {b: i for i, b in enumerate(calls.barcodes)}
    for row in mem.itertuples(index=False):
        bi = bc_to_idx[row.barcode]
        ri = int(str(row.region_id)[1:]) - 1
        dense_p = post_ref[bi, ri]
        dense_best = int(np.argmax(dense_p))
        assert row.individual_state == labels[dense_best]
        assert abs(float(row.individual_support) - float(dense_p[dense_best])) < 1e-3

    # Single-clone partition has no other clones -> must match full-prior 301-node marginal.
    grp_single = replace(grp, groups=np.ones(n_bc, dtype=int))
    mem_single = grp_single.call_clone_states(
        allow_self_ref_clonal=True
    ).members_table()
    post_prior = softmax(
        logsumexp(raw_d + lw_d[:, None, None, None], axis=0) + lp[None, None, :],
        axis=-1,
    )
    for row in mem_single.itertuples(index=False):
        bi = bc_to_idx[row.barcode]
        ri = int(str(row.region_id)[1:]) - 1
        dense_p = post_prior[bi, ri]
        dense_best = int(np.argmax(dense_p))
        assert row.individual_state == labels[dense_best]
        assert abs(float(row.individual_support) - float(dense_p[dense_best])) < 1e-3

    # Manually swapping segment_offset_log_likelihoods invalidates the digest and
    # must honour the supplied custom grid rather than re-evaluating prepared data.
    custom_off = np.full_like(grp.segment_offset_log_likelihoods, -50.0)
    custom_off[:, :, :, 0] = 0.0
    grp_custom = replace(grp, segment_offset_log_likelihoods=custom_off)
    cs_custom = grp_custom.call_clone_states(allow_self_ref_clonal=True)
    assert cs_custom.metadata["reference_offset_quadrature"] == "stored_offset_grid"
    assert (cs_custom.table()["state"] == labels[0]).all()


def test_clone_reporting_validates_grid_once_and_collects_only_assigned_phase(
    monkeypatch,
):
    from unittest.mock import Mock

    from _helpers import _synthetic_subclonal_dual_calls

    from barcodecnv import SubclonalMixtureOptions, group_clones
    from barcodecnv.grouping import allele_channel as ac

    fit = group_clones(
        _synthetic_subclonal_dual_calls(),
        options=SubclonalMixtureOptions(threads=2, restarts=1),
    )
    groups = fit.groups.copy()
    groups[0] = 0
    fit = replace(fit, groups=groups)
    from barcodecnv.grouping import segment_evidence as se

    digest = Mock(wraps=se.offset_grid_fingerprint)
    alleles = Mock(wraps=ac.compute_allele_channel)
    monkeypatch.setattr(se, "offset_grid_fingerprint", digest)
    monkeypatch.setattr(ac, "compute_allele_channel", alleles)

    result = fit.call_clone_states()
    assert result.metadata["reference_offset_quadrature"] == "fine_uniform_grid"
    assert result.metadata["input"] == "assigned_shared_phase_tree"
    digest.assert_called_once()
    collected = [
        call.kwargs
        for call in alleles.call_args_list
        if call.kwargs.get("collect_phase")
    ]
    assert len(collected) == 1
    np.testing.assert_array_equal(collected[0]["phase_members"], groups > 0)

    # Replacing the grid must disable both paths even with the same metadata.
    grid = fit.segment_offset_log_likelihoods.copy()
    grid.flat[np.flatnonzero(np.isfinite(grid))[0]] += 1.0
    fit = replace(fit, segment_offset_log_likelihoods=grid)
    result = fit.call_clone_states()
    assert digest.call_count == 2
    assert result.metadata["reference_offset_quadrature"] == "stored_offset_grid"
    assert result.metadata["shared_phase_segments"] == []


def test_omission_support_marginalizes_each_member_before_pooling():
    from barcodecnv.core.numerics.segment_grid import (
        marginalize_orientations,
        minimum_omission_support,
    )

    # Each member contributes one independent unit. The third unit has no
    # observations and must not set the minimum. State 1 is the baseline.
    likelihood = np.array(
        [
            [[2, 2, 1], [1, 5, 1], [1, 1, 1]],
            [[8, 4, 2], [1, 1, 1], [1, 1, 1]],
        ]
    )
    scores = marginalize_orientations(
        np.log(likelihood), [[0, 1], [2]], np.array([0.1, 0.3, 0.6])
    )
    active = np.array([[True, False, False], [False, True, False]])
    result = minimum_omission_support(scores, active, [[0, 1], [0], []], 1)
    # The two active omissions give pooled odds of 2 * 5/2 and 4 * 1.
    np.testing.assert_allclose(result, [[np.log(4), 0], [0, 0], [0, 0]])


def test_clone_allele_channel_replays_fitted_settings_in_requested_segment_order():
    from _helpers import _synthetic_subclonal_dual_calls

    from barcodecnv.grouping.allele_channel import clone_allele_support
    from barcodecnv.grouping.segment_evidence import _build_evidence_channels

    calls = _synthetic_subclonal_dual_calls()
    options = api.SubclonalMixtureOptions(
        threads=1,
        restarts=1,
        nuisance=api.SegmentNuisanceOptions(
            ase_nodes=5, ase_outlier_probability=0.17, gene_island_pad_bp=0
        ),
    )
    fit = api.group_clones(calls, options=options)
    spec = fit.model_spec()
    regions = range(len(fit.calls.segments))
    full = _build_evidence_channels(fit.calls, regions, spec.gene_islands, options)
    selected = [3, 0]
    groups = [np.flatnonzero(fit.groups == g) for g in np.unique(fit.groups) if g > 0]
    channel = clone_allele_support(
        fit.calls, selected, spec, groups, "1+1", phase_members=fit.groups > 0
    )
    assert channel.labels == full.state_labels
    assert channel.omission_min.shape == (len(groups), 2, len(channel.labels))
    assert len(channel.phase_records) == 2
    assert not np.array_equal(full.grid.alleles[:, 0], full.grid.alleles[:, 3])
    np.testing.assert_allclose(
        channel.log_likelihoods, full.grid.alleles[:, selected], atol=1e-11, rtol=1e-12
    )


def test_variation_bound_uses_physical_states_and_all_clones():
    from barcodecnv.core.numerics.cohort_root import variation_lower_bound

    labels = ["1", "1", "2"]  # 1+1 and 2+0 both represent haploid CN1.
    p = np.array(
        [
            [[0.9, 0.1, 0], [0.45, 0.55, 0], [0.5, 0.5, 0]],
            [[0.1, 0.9, 0], [0.55, 0.45, 0], [0, 0.5, 0.5]],
            [[0.9, 0.1, 0], [0.45, 0.55, 0], [0.5, 0, 0.5]],
        ]
    )
    np.testing.assert_allclose(
        variation_lower_bound(p, labels, [False] * 3), [0.8, 0.1, 1]
    )
    np.testing.assert_allclose(
        variation_lower_bound(p, labels, [True, False, False]), [0, 0.1, 1]
    )
    for k in (0, 1):
        assert not variation_lower_bound(p[:k], labels, [False] * 3).any()
