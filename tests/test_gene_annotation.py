"""CNA annotation respects full gene spans, missing expression and boundaries."""

import gzip
from dataclasses import replace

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


def test_conditional_cut_profile_flags_only_the_genes_whose_full_span_is_ambiguous():
    result = grouped()
    calls = result.calls
    genes = annotation(calls)
    seg = calls.segments.iloc[0]
    key = seg.right_boundary
    boundaries = calls.boundaries.copy()
    boundaries.loc[boundaries.boundary_id == key, "kind"] = "inferred_change"
    # The "Measured" gene ends exactly at the innermost supported right cut.
    # "Silent" lies farther into the same fitted segment.
    end = int(genes.end.iloc[0])
    profile = pd.DataFrame(
        [
            dict(
                boundary_id=key,
                cut_index=i,
                gap_start=a,
                gap_end=a + 1,
                score_drop=drop,
                in_support=keep,
            )
            for i, (a, drop, keep) in enumerate(
                [(end - 3, 9.0, False), (end, 1.0, True), (end + 25, 0.0, True)]
            )
        ]
    )
    modified = replace(calls, boundaries=boundaries, profiles=profile)
    rows = modified.region_genes_table(genes).set_index("gene_name")
    assert rows.loc["Measured", "fully_contained_across_profile"]
    assert rows.loc["Silent", "fully_contained"]
    assert not rows.loc["Silent", "fully_contained_across_profile"]
    assert not rows.loc["Crossing", "fully_contained_across_profile"]
