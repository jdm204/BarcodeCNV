"""CNA annotation respects full gene spans, missing expression and boundaries."""

import gzip
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from test_clone_summary import grouped

from barcodecnv import api
from barcodecnv.loading import read_gene_coordinates


def annotation(calls):
    e = calls.assess_regions()
    b = calls.prepared.bundle
    a, z = e.marker_starts[0], e.marker_stops[0]
    left, right = int(b.grid.start[a]), int(b.grid.end[z - 1])
    return pd.DataFrame(
        {
            "gene": [
                b.gene_ids[0],
                "unmeasured",
                "partial",
                "before",
                "after",
                "other_chr",
            ],
            "gene_name": [
                "Measured",
                "Silent",
                "Crossing",
                "Before",
                "After",
                "Elsewhere",
            ],
            "gene_type": ["protein_coding"] * 6,
            "chromosome": ["1"] * 5 + ["X"],
            "start": [left, left + 10, left - 10, left - 10, right + 1, left],
            "end": [left + 5, left + 20, left, left - 1, right + 10, right],
        }
    )


def test_gtf_preserves_symbols_biotype_strand_and_par_ids(tmp_path):
    path = tmp_path / "genes.gtf.gz"
    with gzip.open(path, "wt") as f:
        f.write(
            'chr1\tx\tgene\t10\t20\t.\t-\t.\tgene_id "ENSG000001.3"; gene_name "ABC"; gene_type "protein_coding";\n'
        )
        f.write(
            'chrY\tx\tgene\t30\t40\t.\t+\t.\tgene_id "ENSG000001.3_PAR_Y"; gene_biotype "lncRNA";\n'
        )
        f.write('chr1\tx\texon\t10\t11\t.\t-\t.\tgene_id "ENSG000001.3";\n')
    t = read_gene_coordinates(path)
    assert list(t.gene) == ["ENSG000001", "ENSG000001_PAR_Y"]
    assert t.gene_name.iloc[0] == "ABC"
    assert pd.isna(t.gene_name.iloc[1])
    assert list(t.gene_biotype) == ["protein_coding", "lncRNA"]
    assert list(t.strand) == ["-", "+"]
    assert list(t.position) == [15, 35]


def test_interval_overlap_includes_unmeasured_and_single_base_boundary():
    r = grouped()
    genes = annotation(r.calls)
    before = genes.copy(deep=True)
    t = r.calls.region_genes_table(genes)
    assert set(t.gene_name) == {"Measured", "Silent", "Crossing"}
    assert t.set_index("gene_name").loc["Crossing", "overlap_bp"] == 1
    assert not t.set_index("gene_name").loc["Crossing", "fully_contained"]
    assert not t.set_index("gene_name").loc["Silent", "in_expression"]
    assert t.set_index("gene_name").loc["Measured", "used_in_region"]
    pd.testing.assert_frame_equal(genes, before)
    counts = r.calls.gene_cn_table(genes)
    assert len(counts) == len(t) * len(r.calls.barcodes)
    assert {
        "posterior_state",
        "posterior_support",
        "informativeness",
        "regional_expected_total_cn",
    } <= set(counts)
    resources = api.Resources.from_paths(genes=genes)
    pd.testing.assert_frame_equal(resources.load_genes(), read_gene_coordinates(genes))
    pd.testing.assert_frame_equal(r.calls.region_genes_table(resources), t)
    with pytest.raises(ValueError, match="genomes disagree"):
        r.calls.region_genes_table(replace(resources, genome="hg19"))


@pytest.mark.parametrize("dual", [False, True])
def test_clone_annotations_preserve_support_and_gene_free_regions(dual, tmp_path):
    r = grouped(dual)
    s = r.summarize_clones()
    genes = annotation(r.calls)
    t = s.gene_table(genes)
    assert t.vote_share.iloc[0] == s.table().vote_share.iloc[0]
    assert t.information_weight.iloc[0] == s.table().information_weight.iloc[0]
    annotated = s.annotated_table(genes)
    assert len(annotated) == len(s.table())
    assert tuple(annotated.gene_names.iloc[0]) == ("Measured", "Silent", "Crossing")
    assert annotated.gene_count.iloc[1] == 0
    assert annotated.gene_ids.iloc[1] == ()
    s.save(tmp_path, genes=genes, region_filter="all")
    assert (tmp_path / "clone_gene_states.tsv").exists()
    import json

    saved = pd.read_csv(tmp_path / "clone_regions_annotated.tsv", sep="\t")
    assert json.loads(saved.gene_ids.iloc[1]) == []
    # No genes or no assessed regions must return useful empty schemas.
    assert s.gene_table(genes.iloc[:0]).empty
    empty = grouped(empty=True).calls
    assert empty.gene_cn_table(genes).empty
    with pytest.raises(ValueError, match="full start/end"):
        r.calls.region_genes_table(
            genes.drop(columns=["start", "end"]).assign(position=100)
        )
    with pytest.raises(ValueError, match="integer"):
        r.calls.region_genes_table(genes.assign(start=1.5))


def test_native_annotation_assigns_whole_spans_and_keeps_breakpoint_gaps_unresolved():
    from test_reference_depth import _make_counts_bundle

    from barcodecnv import DepthOptions
    from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
    from barcodecnv.workspaces import DepthParameters

    prep = _make_counts_bundle(
        np.array([[1, 3, 5], [1, 2, 6], [3, 1, 2]]), [0.01, 0.01, 0.01], [100, 120, 100]
    )
    work = SharedReferenceCohortEvidence.from_data(
        prep.bundle.prepared(),
        api.TotalCNModel3States(),
        DepthParameters(0.1),
        DepthOptions.cohort_robust(),
    )
    post, _, _ = work.with_partition([2, 2, 1]).infer((0, 1, 3), [0.3])
    annotation = pd.DataFrame(
        {
            "gene": ["g0", "unmeasured", "gap", "edge", "bridge", "flank", "outside"],
            "chromosome": ["chr1"] * 7,
            "start": [150000, 300000, 151001, 299998, 150999, 149950, 500000],
            "end": [151000, 300001, 299999, 300001, 300001, 150030, 501000],
        }
    )
    calls = api.cohort_gene_calls(prep, work, post, annotation)
    assert calls.assessment == (149999, 451000)
    t = calls.overlaps
    assert set(t.gene) == set(annotation.gene) - {"outside"}
    assert set(t.loc[t.whole_gene_resolved, "gene"]) == {"g0", "unmeasured"}
    gap = t[t.gene == "gap"].iloc[0]
    assert (
        gap.kind == "breakpoint_gap"
        and pd.isna(gap.segment)
        and gap.overlap_bp == 148999
    )
    assert list(t[t.gene == "edge"].overlap_bp) == [2, 2]
    assert list(t[t.gene == "bridge"].kind) == [
        "segment_core",
        "breakpoint_gap",
        "segment_core",
    ]
    assert not t[t.gene == "flank"].fully_assessed.any()
    assert not t[t.gene == "unmeasured"].in_expression.any()
    whole = calls.whole_gene_calls()
    assert len(whole) == 6 and whole.state_probability.between(0, 1).all()
    np.testing.assert_allclose(
        post.barcode_segment_probabilities, post.barcode_probabilities[:, [0, 1]]
    )
    for _, group in whole.groupby("gene"):
        assert group.iloc[0].state == group.iloc[1].state
    from dataclasses import replace

    grouped = replace(post, inferred_groups=(2, 2, 0))
    reported = api.cohort_gene_calls(prep, work, grouped, annotation).whole_gene_calls()
    assert (
        reported.loc[reported.group == 0, ["state", "state_probability"]]
        .isna()
        .all()
        .all()
    )
    assert reported[reported.group > 0].state_probability.notna().all()
    review = api.review_cohort_region(prep, work, grouped)
    assert (review.evidence.assessed_chains == 1).all()
    assert (
        review.segments.loc[
            review.segments.barcode == prep.bundle.barcodes[-1], "mean_cn"
        ]
        .isna()
        .all()
    )
    empty = api.cohort_gene_calls(prep, work, post, annotation.iloc[[-1]])
    assert empty.overlaps.empty and empty.whole_gene_calls().empty
