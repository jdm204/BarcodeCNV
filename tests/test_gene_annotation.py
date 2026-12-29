"""CNA annotation respects full gene spans, missing expression and boundaries."""

import gzip
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from _helpers import clone_states_grouping as grouped

from barcodecnv import api
from barcodecnv.core.genome import (
    HG38_CHRX_NONPAR_REGION,
    HG38_PAR1_END,
    HG38_PAR2_START,
    chromosome_key,
    is_chrx,
    is_chrx_nonpar_position,
    is_chry,
    is_mitochondrial,
    locus_unit_spans,
    normalize_chromosome,
)
from barcodecnv.io.loading import read_gene_coordinates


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
    s = r.call_clone_states()
    genes = annotation(r.calls)
    t = s.gene_table(genes)
    assert t.conditional_support.iloc[0] == s.table().conditional_support.iloc[0]
    annotated = s.annotated_table(genes)
    assert len(annotated) == len(s.table())
    assert tuple(annotated.gene_names.iloc[0]) == ("Measured", "Silent", "Crossing")
    assert annotated.gene_count.iloc[1] == 0
    assert annotated.gene_ids.iloc[1] == ()
    out = tmp_path / "clone_states"
    s.save(out, genes=genes)
    assert (out / "segment_gene_states.tsv").exists()
    import json

    saved = pd.read_csv(out / "clone_regions_annotated.tsv", sep="\t")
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


def test_genome_case_insensitive_and_empty_locus_unit_spans():
    assert normalize_chromosome("CHR1") == "chr1"
    assert normalize_chromosome("CHRM") == "chrMT"
    assert normalize_chromosome("chrx") == "chrX"
    assert normalize_chromosome("chry") == "chrY"
    assert chromosome_key("CHR1") == (1, "1")
    assert chromosome_key("CHRM") == (1003, "MT")
    assert (
        chromosome_key("CHR1")
        < chromosome_key("CHR22")
        < chromosome_key("chrX")
        < chromosome_key("chrY")
        < chromosome_key("CHRM")
    )
    assert is_chrx("chrx")
    assert is_chry("CHRY")
    assert is_mitochondrial("CHRM")

    # 1-based closed non-PAR region matches open bounds (HG38_PAR1_END, HG38_PAR2_START).
    assert HG38_CHRX_NONPAR_REGION == f"chrX:{HG38_PAR1_END + 1}-{HG38_PAR2_START - 1}"
    assert is_chrx_nonpar_position("chrX", HG38_PAR2_START - 1)
    assert not is_chrx_nonpar_position("chrX", HG38_PAR2_START)

    starts, ends = locus_unit_spans(
        np.array([], dtype=np.int64),
        "chr1",
        {"chr1": (np.array([100], dtype=np.int64), np.array([200], dtype=np.int64))},
    )
    assert len(starts) == 0 and len(ends) == 0


def test_allele_intervals_extend_only_outer_genes_and_cluster_residual_snps():
    from barcodecnv.core.genome import allele_intervals

    # Nested gene, overlapping gene and separate neighbour. Ties go left.
    rows, left, right = allele_intervals(
        [100, 110, 115, 160],
        [120, 114, 140, 180],
        [90, 150, 151, 200, 210, 221, 221],
        flank_bp=10,
    )
    assert list(zip(rows, left, right)) == [
        (0, 90, 120),
        (1, 110, 114),
        (2, 115, 150),
        (3, 151, 180),
        (-1, 200, 210),
        (-1, 221, 221),
    ]
    rows, left, right = allele_intervals([], [], [50002, 1, 25001])
    assert list(zip(rows, left, right)) == [(-1, 1, 25001), (-1, 50002, 50002)]


def test_marker_spanning_two_snp_islands_links_both():
    islands = {"chr1": (np.array([10, 30, 50]), np.array([20, 40, 60]))}
    first, end = locus_unit_spans(
        np.array([10, 20, 40, 50]),
        "chr1",
        islands,
        last_positions=np.array([10, 30, 40, 50]),
    )
    assert list(zip(first, end)) == [(0, 3), (3, 4)]
