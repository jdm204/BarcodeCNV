"""Supplied 4N baseline: inference, neutral imbalance, genes and reporting."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from scipy.sparse import csc_matrix

from barcodecnv import api
from barcodecnv.calling.depth_controls import DepthOptions
from barcodecnv.calling.model import Parameters, allele_terms
from barcodecnv.io.bundle import CellBundle
from barcodecnv.io.data import Grid, Loci
from barcodecnv.prep.evidence import prepared_from_bundle


def _make_counts_bundle(
    counts_bg,
    ext_rho,
    exposures_cells,
    *,
    chrom="chr1",
    spacing=150_000,
):
    b_count, g_count = counts_bg.shape
    positions = np.arange(1, g_count + 1) * spacing
    bundle = CellBundle(
        Grid((chrom,) * g_count, positions, positions + 1000),
        Loci([], [], []),
        tuple(f"g{i}" for i in range(g_count)),
        np.arange(g_count),
        np.asarray(ext_rho, dtype=float),
        tuple(f"c{i}" for i in range(b_count)),
        tuple(f"b{i:02d}" for i in range(b_count)),
        np.asarray(exposures_cells, dtype=float),
        csc_matrix(np.asarray(counts_bg, dtype=int).T),
        csc_matrix((0, b_count)),
        csc_matrix((0, b_count)),
        np.array([]),
    )
    return prepared_from_bundle(bundle)


@pytest.mark.parametrize(
    "model_type", [api.HaplotypeCNModel1, api.HaplotypeCNModelLarge]
)
def test_four_copy_catalogue_has_correct_folds_classes_and_configuration_prior(
    model_type,
):
    model = model_type(baseline_ploidy=4)
    pairs = [(max(s.h1, s.h2), min(s.h1, s.h2)) for s in model.states]
    assert model.initial.sum() == pytest.approx(1)
    assert model.initial[pairs.index((2, 2))] == pytest.approx(0.8)
    for pair, fold, label in (
        ((2, 2), 1, "baseline"),
        ((3, 1), 1, "cnimbalance"),
        ((4, 0), 1, "cnloh"),
        ((2, 1), 0.75, "loss"),
        ((3, 2), 1.25, "gain"),
    ):
        indices = [i for i, p in enumerate(pairs) if p == pair]
        assert indices
        np.testing.assert_allclose(model.depth_folds[indices], fold)
        assert {model.class_names[model.state_classes[i]] for i in indices} == {label}
        if pair[0] != pair[1]:
            assert len(indices) == 2
            assert model.initial[indices[0]] == model.initial[indices[1]]
    assert model.class_labels[0] == "Baseline (CN4)"
    assert model.class_labels[-1] == "CN-neutral imbalance"


def prepared_tetraploid():
    n = 16
    counts = np.array(
        [np.r_[np.full(8, 200), np.full(4, 150), np.full(4, 250)], np.full(n, 200)]
    )
    bundle = _make_counts_bundle(counts, np.full(n, 0.001), [200_000, 200_000]).bundle
    h1 = np.array(
        [
            np.r_[np.full(4, 200), np.full(4, 300), np.full(4, 267), np.full(4, 240)],
            np.full(n, 200),
        ]
    )
    bundle = replace(
        bundle,
        loci=Loci(np.arange(n), bundle.grid.start, np.arange(n) * 0.001),
        h1=csc_matrix(h1.T),
        h2=csc_matrix((400 - h1).T),
        het=np.ones(n),
    )
    return prepared_from_bundle(bundle, kind="dual")


@pytest.mark.parametrize(
    "model_type", [api.HaplotypeCNModel1, api.HaplotypeCNModelLarge]
)
def test_shared_calls_export_neutral_imbalance_as_event_and_correct_gene_states(
    model_type, tmp_path
):
    prepared = prepared_tetraploid()
    model = model_type(baseline_ploidy=4, depth_family="nb", allele_concentration=200)
    calls = api.fit_shared_boundaries(
        prepared,
        model=model,
        parameters=Parameters(0.005),
        depth_options=DepthOptions(outlier_probability=0),
        options=api.SharedBoundaryOptions(search_threads=1, centromeres=()),
    )
    assert [tuple(s.marker_indices) for s in calls.segments.itertuples()] == [
        tuple(range(i, i + 4)) for i in range(0, 16, 4)
    ]
    assert {"3+1", "2+1", "3+2"} <= set(calls.events.state_label)
    imbalance = calls.events[calls.events.state_label == "3+1"].iloc[0]
    assert imbalance.copy_number == 4
    assert imbalance.minor_copy_number == 1
    genes = pd.DataFrame(
        dict(
            gene=prepared.bundle.gene_ids,
            chromosome=prepared.bundle.grid.chrom,
            start=prepared.bundle.grid.start,
            end=prepared.bundle.grid.end,
        )
    )
    table = calls.gene_cn_table(genes).set_index(["barcode", "gene"])
    barcode = prepared.bundle.barcodes[0]
    for j, label, total in (
        (0, "2+2", 4),
        (4, "3+1", 4),
        (8, "2+1", 3),
        (12, "3+2", 5),
    ):
        gene = prepared.bundle.gene_ids[j]
        row = table.loc[barcode, gene]
        assert row.posterior_state == label
        assert row.regional_expected_total_cn == pytest.approx(total, abs=0.03)
    calls.save(tmp_path / "calls")
    restored = api.load_result(tmp_path / "calls")
    np.testing.assert_allclose(restored.classes, calls.classes)
    assert restored.classes.shape[-1] == 5
    assert set(restored.events.state_label) == set(calls.events.state_label)
    for palette in ("simple", "cn_allele_symbols"):
        fig = restored.plot_summary(region_filter="all", cn_palette=palette)
        fig.canvas.draw()
        plt.close(fig)


def test_four_copy_allele_ratios_follow_absolute_configuration():
    prepared = prepared_tetraploid()
    model = api.HaplotypeCNModelLarge(baseline_ploidy=4, allele_concentration=200)
    terms = allele_terms(prepared.bundle.prepared(), model, Parameters(0.01))
    pairs = [(s.h1, s.h2) for s in model.states]
    # Balanced reads distinguish 2+2 from 3+1 despite equal total CN/fold.
    assert terms[0, pairs.index((2, 2)), 0] > terms[0, pairs.index((3, 1)), 0]
    # A 2:1 allelic ratio remains a three-copy loss at a supplied 4N baseline.
    assert model.class_names[model.state_classes[pairs.index((2, 1))]] == "loss"
