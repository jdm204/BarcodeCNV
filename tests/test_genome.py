"""Unit tests for GenomeSpec, genome registry, and multi-species abstraction."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from barcodecnv.calling.shared_boundaries import SharedBoundaryOptions, _blocks
from barcodecnv.core import genome as genome_mod
from barcodecnv.core.genome import (
    DEFAULT_GENOME,
    GENOME_REGISTRY,
    GRCH38_CHROM_LENGTHS,
    HG38_CENTROMERES,
    HG38_CHRX_NONPAR_REGION,
    HG38_PAR1_END,
    HG38_PAR2_START,
    HG38_SPEC,
    MM10_SPEC,
    MM39_SPEC,
    ClonalCaveatRule,
    GenomeSpec,
    canonical_gene,
    canonical_genome_build,
    chromosome_key,
    get_genome,
    is_chrx_nonpar_position,
    is_supported_genome,
    mask_sex_nonpar_het,
    sex_region_kind,
    supported_genomes,
)
from barcodecnv.core.haploid import is_haploid_sex_region
from barcodecnv.core.numerics.clonal_hmm import segment_caveat
from barcodecnv.io.bundle import CellBundle
from barcodecnv.io.data import Grid, Loci
from barcodecnv.io.expression import ExpressionInput
from barcodecnv.plotting.genomic_plot import genome_layout, genome_layout_with_fallback
from barcodecnv.prep.evidence import BamSource, CountsEvidence, DualEvidence
from barcodecnv.prep.paralogs import load_bundled_paralogs
from barcodecnv.prep.sex_chromosomes import infer_donor_sex


def _synthetic_mouse_like_spec() -> GenomeSpec:
    """Synthetic acrocentric, single-PAR, counts-only GenomeSpec (mouse-like)."""
    autosomes = tuple(f"chr{i}" for i in range(1, 20))
    lengths = {c: 100_000_000 for c in autosomes}
    lengths["chrX"] = 170_000_000
    lengths["chrY"] = 90_000_000
    lengths["chrM"] = 16_300
    lengths["chrMT"] = 16_300
    return GenomeSpec(
        name="mm_synth",
        aliases=("mm_synth", "grcm_synth"),
        species="mouse",
        default_annotation="GENCODE M35",
        autosomes=autosomes,
        chrom_lengths=MappingProxyType(lengths),
        centromeres=(),  # acrocentric chromosomes
        par_regions=(("chrX_PAR", 169_000_000, 170_000_000),),
        chry_centromere_start=None,
        xist_ensembl="ENSMUSG00000086503",
        xist_symbol="Xist",
        chry_yp_markers=MappingProxyType({}),
        chry_yq_markers=MappingProxyType(
            {
                "ENSMUSG00000069045": "Ddx3y",
                "ENSMUSG00000069049": "Eif2s3y",
            }
        ),
        supports_dual=False,
        bundled_paralogs=None,
        clonal_caveats=(),
    )


def _register_temp_spec(monkeypatch, spec: GenomeSpec) -> None:
    monkeypatch.setitem(genome_mod._REGISTRY, spec.name, spec)


def test_native_hg38_table_matches_genome_spec():
    # The standalone counter embeds a snapshot so it can run without Python.
    table = Path(__file__).resolve().parents[1] / "native/src/count/hg38.json"
    acrocentric = {"chr13", "chr14", "chr15", "chr21", "chr22"}
    expected = [
        [
            ch,
            HG38_SPEC.chrom_lengths[ch],
            None if ch in acrocentric else sum(HG38_SPEC.centromere_map[ch]) // 2,
        ]
        for ch in HG38_SPEC.dual_chromosomes
    ]
    assert json.loads(table.read_text()) == expected


def test_hg38_spec_registry_and_backwards_compat_constants():
    assert DEFAULT_GENOME == "hg38"
    assert "hg38" in GENOME_REGISTRY
    assert supported_genomes() == ("hg38", "mm39", "mm10")
    assert supported_genomes(dual_only=True) == ("hg38",)
    assert is_supported_genome("hg38")
    assert is_supported_genome("GRCh38")
    assert not is_supported_genome("mm_unknown")

    assert get_genome("hg38") is HG38_SPEC
    assert get_genome("GRCh38") is HG38_SPEC
    assert get_genome(None) is HG38_SPEC
    assert get_genome(HG38_SPEC) is HG38_SPEC
    assert canonical_genome_build("GRCh38") == "hg38"
    assert canonical_genome_build("GRCm39") == "mm39"

    assert GRCH38_CHROM_LENGTHS["chr1"] == HG38_SPEC.chrom_lengths["chr1"]
    assert HG38_CENTROMERES == HG38_SPEC.centromeres
    assert HG38_PAR1_END == 2_781_479
    assert HG38_PAR2_START == 155_701_383
    assert HG38_CHRX_NONPAR_REGION == f"chrX:{HG38_PAR1_END + 1}-{HG38_PAR2_START - 1}"
    assert HG38_SPEC.bare_dual_chromosomes == tuple(map(str, range(1, 23))) + ("X",)
    assert HG38_SPEC.dual_chromosomes == tuple(f"chr{i}" for i in range(1, 23)) + (
        "chrX",
    )

    with pytest.raises(ValueError, match="unsupported genome"):
        get_genome("totally_unknown_build")


def test_chromosome_key_and_canonical_gene_multi_species():
    # Autosomes above 22 (e.g. dog chr38) sort naturally before X, Y, MT.
    ordered = sorted(
        ["chrMT", "chrY", "chrX", "chr38", "chr23", "chr19", "chr2", "chr1"],
        key=chromosome_key,
    )
    assert ordered == [
        "chr1",
        "chr2",
        "chr19",
        "chr23",
        "chr38",
        "chrX",
        "chrY",
        "chrMT",
    ]

    # Ensembl version stripping works for mouse (ENSMUSG) as well as human (ENSG).
    assert canonical_gene("ENSMUSG00000086503.14") == "ENSMUSG00000086503"
    assert canonical_gene("ENSG00000229807.12") == "ENSG00000229807"
    assert canonical_gene("ENSMUSG00000069045.5_PAR_Y") == "ENSMUSG00000069045_PAR_Y"
    assert canonical_gene("Xist") == "Xist"


def test_mouse_like_spec_sex_regions_blocks_and_caveats(monkeypatch):
    spec = _synthetic_mouse_like_spec()
    _register_temp_spec(monkeypatch, spec)

    assert is_supported_genome("mm_synth")
    assert is_supported_genome("GRCm_synth")
    assert not is_supported_genome("mm_synth", dual_only=True)
    assert "mm_synth" in supported_genomes()
    assert "mm_synth" not in supported_genomes(dual_only=True)
    with pytest.raises(ValueError, match="counts-only"):
        get_genome("mm_synth", dual_only=True)

    # Single distal PAR on chrX; non-PAR starts at 1, unlike human PAR1.
    assert sex_region_kind("chrX", 100_000, 200_000, genome=spec) == "chrX_nonPAR"
    assert sex_region_kind("chrX", 169_100_000, 169_500_000, genome=spec) == "chrX_PAR"
    # Acrocentric chrY maps uniformly to chrYq.
    assert sex_region_kind("chrY", 1_000_000, 2_000_000, genome=spec) == "chrYq"
    assert sex_region_kind("chrY", 50_000_000, 51_000_000, genome=spec) == "chrYq"

    assert is_chrx_nonpar_position("chrX", 1_000_000, genome=spec)
    assert not is_chrx_nonpar_position("chrX", 169_500_000, genome=spec)
    assert is_haploid_sex_region("chrX", 100_000, 200_000, "XY", genome=spec)
    assert not is_haploid_sex_region(
        "chrX", 169_100_000, 169_500_000, "XY", genome=spec
    )

    # Sex block zones: 2 zones on 1-PAR chrX, None on acrocentric chrY.
    x_zones = spec.sex_block_zones("chrX", np.array([1_000_000, 169_500_000]))
    assert x_zones is not None
    assert x_zones[0] != x_zones[1]
    assert spec.sex_block_zones("chrY", np.array([1_000_000, 50_000_000])) is None

    # mask_sex_nonpar_het preserves distal PAR SNP and masks proximal non-PAR chrX SNP.
    grid = Grid(
        np.array(["chrX", "chrX", "chrY"]),
        np.array([1_000_000, 169_500_000, 5_000_000]),
        np.array([1_000_100, 169_500_100, 5_000_100]),
    )
    loci = Loci(
        np.array([0, 1, 2]),
        np.array([1_000_050, 169_500_050, 5_000_050]),
        np.array([0.0, 1.0, 0.0]),
    )
    masked = mask_sex_nonpar_het(
        np.array([1.0, 1.0, 1.0]), grid.chrom, loci, genome=spec
    )
    np.testing.assert_array_equal(masked, np.array([0.0, 1.0, 0.0]))

    # Human chr19 KRAB-ZNF and chr22 caveats do NOT leak onto mouse-like genome.
    assert "KRAB-ZNF" in segment_caveat("chr19", 45_000_000, 55_000_000, genome="hg38")
    assert segment_caveat("chr19", 45_000_000, 55_000_000, genome=spec) == ""
    assert (
        segment_caveat("chr22", 1, 40_000_000, counts_only_ref_free=True, genome=spec)
        == ""
    )

    # Bundled paralogs raises clearly when spec.bundled_paralogs is None.
    with pytest.raises(ValueError, match="No bundled paralog resource"):
        load_bundled_paralogs("mm_synth")


def test_mouse_like_spec_layout_blocks_sex_inference_and_dual_rejection(
    monkeypatch, tmp_path
):
    spec = _synthetic_mouse_like_spec()
    _register_temp_spec(monkeypatch, spec)

    # Layout uses mouse-like chromosome lengths.
    grid = Grid(
        np.array(["chr1", "chr19", "chrX"]),
        np.array([1_000_000, 50_000_000, 10_000_000]),
        np.array([1_001_000, 50_001_000, 10_001_000]),
    )
    layout = genome_layout(grid, genome="mm_synth")
    assert layout["chr1"] == (0, 100_000_000)
    assert layout["chr19"] == (100_000_000, 100_000_000)
    assert layout["chrX"] == (200_000_000, 170_000_000)
    assert genome_layout_with_fallback(grid, genome="mm_synth") == layout

    # SharedBoundaryOptions(centromeres=None) resolves from data.genome (no human
    # chr1 centromere at 121-125 Mb applied to mouse-like spec!).
    assert SharedBoundaryOptions().centromeres is None
    g_cent = Grid(
        np.array(["chr1", "chr1"]),
        np.array([121_500_000, 125_500_000]),
        np.array([121_501_000, 125_501_000]),
    )
    expr = csc_matrix(np.full((2, 4), 10, dtype=np.int64))
    bundle = CellBundle(
        grid=g_cent,
        cell_ids=("c1", "c2", "c3", "c4"),
        barcode_labels=("b1", "b1", "b2", "b2"),
        libraries=np.full(4, 1000.0),
        gene_markers=np.array([0, 1]),
        gene_ids=("g1", "g2"),
        reference_fractions=np.array([0.5, 0.5]),
        expression=expr,
        loci=Loci([], [], []),
        het=np.array([]),
        h1=csc_matrix((0, 4)),
        h2=csc_matrix((0, 4)),
    )
    # Gap between 121.501 Mb and 125.500 Mb is 3.999 Mb:
    # Under hg38 centromere_policy="split", human chr1 centromere splits the two markers;
    # under mm_synth (no centromeres), they stay in one block!
    opts_split = SharedBoundaryOptions(centromere_policy="split")
    blocks_hg38 = list(_blocks(bundle.prepared(genome="hg38"), None, opts_split))
    blocks_mm = list(_blocks(bundle.prepared(genome="mm_synth"), None, opts_split))
    assert len(blocks_hg38) == 2
    assert len(blocks_mm) == 1

    # infer_donor_sex recognises mouse Xist and acrocentric chrY markers (Ddx3y).
    sex_grid = Grid(
        np.array(["chr1", "chrX", "chrY"]),
        np.array([1_000_000, 100_000_000, 1_000_000]),
        np.array([1_001_000, 100_001_000, 1_001_000]),
    )
    male_counts = csc_matrix(
        np.array(
            [
                [100, 100, 100, 100],  # autosome
                [0, 0, 0, 0],  # Xist absent
                [50, 50, 50, 50],  # Ddx3y high
            ],
            dtype=np.int64,
        )
    )
    male_bundle = CellBundle(
        grid=sex_grid,
        cell_ids=("c1", "c2", "c3", "c4"),
        barcode_labels=("b1", "b1", "b2", "b2"),
        libraries=np.full(4, 10_000.0),
        gene_markers=np.array([0, 1, 2]),
        gene_ids=("ENSMUSG00000000001", "ENSMUSG00000086503", "ENSMUSG00000069045"),
        reference_fractions=np.array([0.5, 0.25, 0.25]),
        expression=male_counts,
        loci=Loci([], [], []),
        het=np.array([]),
        h1=csc_matrix((0, 4)),
        h2=csc_matrix((0, 4)),
    )
    sex_info = infer_donor_sex(male_bundle, genome="mm_synth")
    assert sex_info.karyotype == "XY"
    assert sex_info.y_present
    assert not sex_info.xist_present
    assert sex_info.used_canonical_y_markers
    assert sex_info.yp_intact_barcodes == ()
    assert set(sex_info.yq_intact_barcodes) == {"b1", "b2"}

    # In WildSeq, Gm47283 can be the only retained chrY gene.
    for xist, expected in [(0, "unknown"), (50, "XX")]:
        counts = male_counts.toarray()
        counts[1] = xist
        bundle = replace(
            male_bundle,
            gene_ids=(*male_bundle.gene_ids[:2], "ENSMUSG00000096768"),
            expression=csc_matrix(counts),
        )
        info = infer_donor_sex(bundle, genome="mm10")
        assert info.karyotype == expected
        assert not info.y_present
        assert not info.y_genes_present
        assert info.yq_intact_barcodes == ()

    # CountsEvidence accepts counts-only genome, DualEvidence rejects it.
    expr_in = ExpressionInput(
        counts=csc_matrix(np.ones((2, 2), dtype=np.int64)),
        genes=("ENSMUSG00000000001", "ENSMUSG00000000002"),
        cells=("c1", "c2"),
        libraries=np.array([100.0, 100.0]),
        barcode_labels=("b1", "b2"),
    )
    ce = CountsEvidence(expr_in, genome="GRCm_synth")
    assert ce.genome == "mm_synth"
    with pytest.raises(ValueError, match="counts-only"):
        DualEvidence(ce, BamSource(tmp_path / "dummy.bam"))


def test_clonal_caveat_rule_matching():
    rule = ClonalCaveatRule(
        chromosome="chr19",
        start=40_000_000,
        end=59_000_000,
        message="test caveat",
    )
    assert rule.matches("chr19", 45_000_000, 50_000_000)
    assert rule.matches("19", 35_000_000, 40_000_000)
    assert not rule.matches("chr19", 1, 39_999_999)
    assert not rule.matches("chr1", 45_000_000, 50_000_000)


def test_resolve_resource_prefers_matching_build_and_rejects_conflict(tmp_path):
    from barcodecnv.prep.tools import resolve_resource

    # When both GRCh37 and GRCh38 maps exist, hg38 must select GRCh38 (not alphabetical GRCh37).
    both = tmp_path / "both"
    both.mkdir()
    (both / "plink.chrchr1.GRCh37.map").write_text("chr1 . 0 100\n")
    (both / "plink.chrchr1.GRCh38.map").write_text("chr1 . 0 100\n")
    chosen = resolve_resource(both, "chr1", "map", genome="hg38")
    assert chosen.name == "plink.chrchr1.GRCh38.map"

    # A lone map explicitly labelled for a conflicting build must be rejected.
    wrong = tmp_path / "wrong"
    wrong.mkdir()
    (wrong / "plink.chrchr1.GRCh37.map").write_text("chr1 . 0 100\n")
    with pytest.raises(ValueError, match="does not match requested genome"):
        resolve_resource(wrong, "chr1", "map", genome="hg38")

    # Unlabelled chr1.map remains accepted.
    unlabelled = tmp_path / "unlabelled"
    unlabelled.mkdir()
    (unlabelled / "chr1.map").write_text("chr1 . 0 100\n")
    assert resolve_resource(unlabelled, "chr1", "map", genome="hg38").name == "chr1.map"


def test_setup_cli_and_discover_config_respect_genome(monkeypatch, tmp_path, capsys):
    import json

    from barcodecnv.cli import main as cli_main
    from barcodecnv.prep import resources as res_mod
    from barcodecnv.prep.tools import discover_config

    spec = _synthetic_mouse_like_spec()
    _register_temp_spec(monkeypatch, spec)

    # Without a genes asset configured for mm_synth, setup must fail rather than
    # publishing a config with genes=None.
    with pytest.raises(ValueError, match="no provisioned genes asset"):
        res_mod.setup(
            resource_dir=tmp_path / "no_asset",
            genome="mm_synth",
            requirements=CountsEvidence.requirements(),
        )

    # With a genes asset registered, counts-only CLI dry-run succeeds without
    # passing human chromosomes 20..22.
    monkeypatch.setitem(
        res_mod.GENOME_ASSETS,
        "mm_synth",
        {
            "genes": (
                "https://example.test/mm_synth.gtf.gz",
                "mm_synth.gtf.gz",
                "0" * 64,
            )
        },
    )
    rc = cli_main(
        [
            "setup",
            "--genome",
            "mm_synth",
            "--evidence",
            "counts",
            "--resource-dir",
            str(tmp_path / "cache"),
            "--dry-run",
        ]
    )
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["genome"] == "mm_synth"
    assert list(plan["assets"]) == ["genes"]
    assert plan["panels"] == {}

    # discover_config resolves the requested genome's config rather than always hg38.
    cache = tmp_path / "xdg_cache"
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BARCODECNV_PREPROCESS_CONFIG", raising=False)
    monkeypatch.setenv("BARCODECNV_RESOURCE_DIR", str(cache))
    (cache / "hg38").mkdir(parents=True)
    (cache / "hg38" / "config.json").write_text("{}")
    assert discover_config(genome="hg38") == cache / "hg38" / "config.json"
    assert discover_config(genome="mm_synth") is None
    (cache / "mm_synth").mkdir(parents=True)
    (cache / "mm_synth" / "config.json").write_text("{}")
    assert discover_config(genome="mm_synth") == cache / "mm_synth" / "config.json"


def test_allele_table_import_and_prepared_dual_reject_counts_only_genome(
    monkeypatch, tmp_path
):
    import pandas as pd

    from barcodecnv.prep.evidence import (
        AlleleObservations,
        PreparedCountsEvidence,
        PreparedDualEvidence,
    )
    from barcodecnv.prep.pipeline import preprocess

    spec = _synthetic_mouse_like_spec()
    _register_temp_spec(monkeypatch, spec)

    expr_in = ExpressionInput(
        counts=csc_matrix(np.full((2, 2), 10, dtype=np.int64)),
        genes=("ENSMUSG00000000001", "ENSMUSG00000000002"),
        cells=("c1", "c2"),
        libraries=np.array([100.0, 100.0]),
        barcode_labels=("b1", "b2"),
    )
    genes_df = pd.DataFrame(
        {
            "gene": ["ENSMUSG00000000001", "ENSMUSG00000000002"],
            "chromosome": ["chr1", "chr1"],
            "start": [100_000, 200_000],
            "end": [110_000, 210_000],
        }
    )
    alleles_df = pd.DataFrame(
        {
            "cell": ["c1", "c2"],
            "chromosome": ["chr1", "chr1"],
            "position": [105_000, 105_000],
            "h1": [5, 5],
            "h2": [5, 5],
            "genetic_cm": [0.1, 0.1],
        }
    )
    ce = CountsEvidence(expr_in, genome="mm_synth")
    with pytest.raises(ValueError, match="counts-only"):
        preprocess(ce, genes=genes_df, alleles=alleles_df)

    # Direct PreparedDualEvidence construction also enforces supports_dual.
    grid = Grid(
        np.array(["chr1", "chr1"]),
        np.array([100_000, 200_000]),
        np.array([110_000, 210_000]),
    )
    cb = CellBundle(
        grid=grid,
        cell_ids=("c1", "c2"),
        barcode_labels=("b1", "b2"),
        libraries=np.array([100.0, 100.0]),
        gene_markers=np.array([0, 1]),
        gene_ids=("ENSMUSG00000000001", "ENSMUSG00000000002"),
        reference_fractions=np.array([0.5, 0.5]),
        expression=csc_matrix(np.full((2, 2), 10, dtype=np.int64)),
        loci=Loci([], [], []),
        het=np.array([]),
        h1=csc_matrix((0, 2)),
        h2=csc_matrix((0, 2)),
    )
    pc = PreparedCountsEvidence(bundle=cb, genome="mm_synth")
    obs = AlleleObservations(
        cell_ids=("c1", "c2"),
        chromosomes=("chr1",),
        positions=np.array([105_000], dtype=np.int64),
        genetic_cm=np.array([0.1], dtype=np.float64),
        h1=csc_matrix(np.array([[5, 5]], dtype=np.int64)),
        h2=csc_matrix(np.array([[5, 5]], dtype=np.int64)),
        het=np.array([1.0], dtype=np.float64),
    )
    with pytest.raises(ValueError, match="counts-only"):
        PreparedDualEvidence(counts=pc, alleles=obs)


def test_panel_alias_canonicalisation_grch38_matches_hg38():
    import pandas as pd

    from barcodecnv.prep.panel_builder import merge_panels, panel_from_table
    from barcodecnv.prep.pipeline import preprocess
    from barcodecnv.prep.reference import fit_reference

    tbl = pd.DataFrame(
        {
            "gene": ["ENSG00000000001", "ENSG00000000002", "ENSG00000000003"],
            "p1": [0.4, 0.3, 0.3],
            "p2": [0.2, 0.5, 0.3],
        }
    )
    panel = panel_from_table(tbl, id="alias_test", genome="GRCh38")
    assert panel.genome == "hg38"

    genes_df = pd.DataFrame(
        {
            "gene": ["ENSG00000000001", "ENSG00000000002", "ENSG00000000003"],
            "chromosome": ["chr1", "chr1", "chr1"],
            "start": [10_000, 20_000, 30_000],
            "end": [15_000, 25_000, 35_000],
        }
    )
    fitted = fit_reference(
        panel,
        list(tbl["gene"]),
        [400.0, 300.0, 300.0],
        genes_df,
        genome="GRCh38",
        min_cpm=0.0,
    )
    assert fitted.panel.genome == "hg38"

    expr_in = ExpressionInput(
        counts=csc_matrix(np.array([[40, 40], [30, 30], [30, 30]], dtype=np.int64)),
        genes=tuple(tbl["gene"]),
        cells=("c1", "c2"),
        libraries=np.array([100.0, 100.0]),
        barcode_labels=("b1", "b2"),
    )
    prep = preprocess(
        CountsEvidence(expr_in, genome="GRCh38"),
        genes=genes_df,
        reference_panel=panel,
    )
    assert prep.genome == "hg38"

    panel2 = panel_from_table(tbl, id="alias_test_2", genome="hg38")
    merged = merge_panels([panel, panel2], genome="GRCh38")
    assert merged.genome == "hg38"


def test_mouse_like_xy_counts_end_to_end_self_ref_and_regional_rescoring(monkeypatch):
    """End-to-end XY counts test on synthetic single-PAR acrocentric mouse-like genome.

    Verifies:
    1. Cohort self-reference anchors BOTH chrY (1 Mb, acrocentric -> chrYq) and
       distal chrX PAR (169.5 Mb -> yq arm) to the Y-intact barcode subset,
       matching hand-calculated fractions rather than human Yp/PAR1 rules.
    2. Regional rescoring via score_marker_intervals propagates genome so a
       proximal chrX (1 Mb) non-PAR gene with 2x depth prefers catalogue state 3
       (haploid 2 copies on 1N background, matching Stage 1) rather than diploid 4.
    """
    import pandas as pd

    from barcodecnv import InferenceOptions, SharedBoundaryOptions, infer
    from barcodecnv.calling.region_states import score_marker_intervals
    from barcodecnv.prep.pipeline import preprocess
    from barcodecnv.prep.reference import cohort_self_reference

    spec = _synthetic_mouse_like_spec()
    _register_temp_spec(monkeypatch, spec)

    # 8 genes: 5 autosomal on chr1, 1 proximal chrX non-PAR at 1 Mb (human PAR1
    # coordinate!), 1 distal chrX PAR at 169.5 Mb, 1 acrocentric chrY Ddx3y at 1 Mb
    # (human Yp coordinate!).
    gene_ids = (
        "ENSMUSG00000000001",
        "ENSMUSG00000000002",
        "ENSMUSG00000000003",
        "ENSMUSG00000000004",
        "ENSMUSG00000000005",
        "ENSMUSG00000000100",  # chrX 1 Mb (non-PAR in mouse, PAR1 in human)
        "ENSMUSG00000000200",  # chrX 169.5 Mb (distal PAR in mouse)
        "ENSMUSG00000069045",  # Ddx3y chrY 1 Mb (acrocentric chrYq in mouse, Yp in human)
    )
    genes_df = pd.DataFrame(
        {
            "gene": list(gene_ids),
            "chromosome": [
                "chr1",
                "chr1",
                "chr1",
                "chr1",
                "chr1",
                "chrX",
                "chrX",
                "chrY",
            ],
            "start": [
                1_000_000,
                2_000_000,
                3_000_000,
                4_000_000,
                5_000_000,
                1_000_000,
                169_500_000,
                1_000_000,
            ],
            "end": [
                1_010_000,
                2_010_000,
                3_010_000,
                4_010_000,
                5_010_000,
                1_010_000,
                169_510_000,
                1_010_000,
            ],
        }
    )

    # 4 equally deep barcodes (2 cells each, 500 UMI/cell -> 1000 UMI/barcode):
    # - b1, b2: Y-intact (Ddx3y = 100/1000 = 0.10, distal PAR = 80/1000 = 0.08,
    #           proximal chrX = 50/1000 = 0.05)
    # - b3: Y-loss (Ddx3y = 0, distal PAR = 40/1000 = 0.04, proximal chrX = 50/1000)
    # - b4: Y-loss + chrX_nonPAR gain 2x (Ddx3y = 0, distal PAR = 40/1000,
    #           proximal chrX = 150/1000 vs cohort self-ref ~0.075 -> 2.0x!)
    bc_profiles = {
        "b1": [70, 70, 70, 70, 70, 25, 40, 50],  # per-cell counts (2 cells = 2x)
        "b2": [70, 70, 70, 70, 70, 25, 40, 50],
        "b3": [70, 70, 70, 70, 70, 25, 20, 0],
        "b4": [70, 70, 70, 70, 70, 75, 20, 0],
    }
    cols = []
    cells = []
    bcs = []
    for bc, vals in bc_profiles.items():
        for ci in range(2):
            cols.append(vals)
            cells.append(f"{bc}_c{ci}")
            bcs.append(bc)
    mat = csc_matrix(np.asarray(cols, dtype=np.int64).T)
    libs = np.full(len(cells), 500.0)
    expr_in = ExpressionInput(
        counts=mat,
        genes=gene_ids,
        cells=tuple(cells),
        libraries=libs,
        barcode_labels=tuple(bcs),
    )

    prepared = preprocess(
        CountsEvidence(expr_in, genome="mm_synth"),
        genes=genes_df,
        reference="self",
    )
    assert prepared.genome == "mm_synth"

    # 1) Hand-calculated pseudocount=0 cohort self-reference:
    # Ddx3y (chrY 1 Mb) must anchor to Y-intact (b1, b2): 100 / 1000 = 0.10 (NOT 0.05!)
    # Distal chrX PAR (169.5 Mb) must anchor to Y-intact (b1, b2): 80 / 1000 = 0.08 (NOT 0.06!)
    # Proximal chrX non-PAR (1 Mb) is NOT anchored to Y-intact: mean(50, 50, 50, 150)/1000 = 0.075.
    ref0 = cohort_self_reference(prepared, pseudocount=0.0)
    assert ref0["ENSMUSG00000069045"] == pytest.approx(0.10, abs=1e-9)
    assert ref0["ENSMUSG00000000200"] == pytest.approx(0.08, abs=1e-9)
    assert ref0["ENSMUSG00000000100"] == pytest.approx(0.075, abs=1e-9)

    # Same check starting from a bare CellBundle + explicit genome="mm_synth":
    ref0_bare = cohort_self_reference(
        prepared.bundle, pseudocount=0.0, genome="mm_synth"
    )
    assert ref0_bare["ENSMUSG00000069045"] == pytest.approx(0.10, abs=1e-9)
    assert ref0_bare["ENSMUSG00000000200"] == pytest.approx(0.08, abs=1e-9)

    # 2) Run public infer() and verify regional rescoring on proximal chrX (1 Mb)
    # agrees with haploid background: observed depth in b4 is 150 / (1000 * 0.075) = 2.0x.
    # On haploid chrX_nonPAR, catalogue state "3" has fold = 2.0x (physical CN=2),
    # whereas on diploid PAR1, catalogue state "4" has fold = 2.0x.
    res = infer(
        prepared,
        options=InferenceOptions(
            boundary_options=SharedBoundaryOptions(search_threads=1),
            reference_mode="self",
        ),
    )
    prox_x_idx = list(prepared.bundle.gene_ids).index("ENSMUSG00000000100")
    prox_x_marker = np.array([int(prepared.bundle.gene_markers[prox_x_idx])])
    labels, ll = score_marker_intervals(res.calls, [prox_x_marker])
    b4_idx = list(res.calls.barcodes).index("b4")
    best_label = labels[int(np.argmax(ll[b4_idx, 0]))]
    assert best_label == "3", (
        f"Expected haploid 2x catalogue state '3' on mouse proximal chrX_nonPAR, "
        f"got {best_label!r} (labels={labels}, ll={ll[b4_idx, 0]})"
    )


def test_genetic_map_single_selection_distinguishable_cm_both_routes(tmp_path):
    """Both allele-table and BAM-assembly routes use build-selected cM values."""
    import pandas as pd

    from barcodecnv.io.loading import read_map
    from barcodecnv.prep.bam_pipeline import _alleles_from_derived
    from barcodecnv.prep.measured_alleles import DerivedAlleles, MeasuredAlleles
    from barcodecnv.prep.pipeline import preprocess
    from barcodecnv.prep.tools import resolve_resource

    # Mixed directory: GRCh37 has 6.0 cM at pos 105_000, GRCh38 has 0.1 cM.
    mixed = tmp_path / "mixed_maps"
    mixed.mkdir()
    (mixed / "plink.chrchr1.GRCh37.map").write_text(
        "chr1 . 6.0 100000\nchr1 . 6.0 110000\n"
    )
    (mixed / "plink.chrchr1.GRCh38.map").write_text(
        "chr1 . 0.1 100000\nchr1 . 0.1 110000\n"
    )

    # Wrong-build-only directory: only GRCh37 map (6.0 cM).
    wrong = tmp_path / "wrong_maps"
    wrong.mkdir()
    (wrong / "plink.chrchr1.GRCh37.map").write_text(
        "chr1 . 6.0 100000\nchr1 . 6.0 110000\n"
    )

    # Unlabelled multi-chromosome map file remains supported.
    multi = tmp_path / "custom_all.map"
    multi.write_text(
        "chr1 . 0.25 100000\nchr1 . 0.25 110000\n"
        "chr2 . 1.50 100000\nchr2 . 1.50 110000\n"
    )
    multi_maps = read_map(multi, genome="hg38")
    assert set(multi_maps) == {"chr1", "chr2"}

    expr_in = ExpressionInput(
        counts=csc_matrix(np.full((2, 2), 20, dtype=np.int64)),
        genes=("ENSG00000000001", "ENSG00000000002"),
        cells=("c1", "c2"),
        libraries=np.array([100.0, 100.0]),
        barcode_labels=("b1", "b2"),
    )
    genes_df = pd.DataFrame(
        {
            "gene": ["ENSG00000000001", "ENSG00000000002"],
            "chromosome": ["chr1", "chr1"],
            "start": [100_000, 200_000],
            "end": [110_000, 210_000],
        }
    )
    alleles_df = pd.DataFrame(
        {
            "cell": ["c1", "c2"],
            "chromosome": ["chr1", "chr1"],
            "position": [105_000, 105_000],
            "h1": [5, 5],
            "h2": [5, 5],
        }
    )
    ce = CountsEvidence(expr_in, genome="hg38")

    # 1) Allele-table route on mixed dir uses GRCh38 (0.1 cM), not GRCh37 (6.0 cM).
    prep_mixed = preprocess(
        ce, genes=genes_df, alleles=alleles_df, genetic_map=mixed, reference="self"
    )
    assert float(prep_mixed.alleles.genetic_cm[0]) == pytest.approx(0.1)

    # 2) Allele-table route rejects wrong-build dir, direct file, and mapping dict.
    wrong_file = wrong / "plink.chrchr1.GRCh37.map"
    for bad_map in (wrong, wrong_file, {"chr1": wrong_file}):
        with pytest.raises(ValueError, match="does not match requested genome"):
            preprocess(
                ce,
                genes=genes_df,
                alleles=alleles_df,
                genetic_map=bad_map,
                reference="self",
            )

    # 3) Allele-table route on unlabelled custom multi-chrom file works.
    prep_custom = preprocess(
        ce, genes=genes_df, alleles=alleles_df, genetic_map=multi, reference="self"
    )
    assert float(prep_custom.alleles.genetic_cm[0]) == pytest.approx(0.25)

    # 4) Native BAM assembly route with pre-resolved maps dict uses GRCh38 (0.1 cM).
    resolved_maps = {"chr1": resolve_resource(mixed, "chr1", "map", genome="hg38")}
    measured = MeasuredAlleles(
        cell_ids=("c1", "c2"),
        records=(("chr1", "105000", ".", "A", "G", ".", "PASS", "."),),
        ref=csc_matrix(np.array([[5, 5]], dtype=np.int64)),
        alt=csc_matrix(np.array([[5, 5]], dtype=np.int64)),
    )
    derivation = DerivedAlleles(
        source_rows=np.array([0], dtype=np.int64),
        h1_is_alt=np.array([False], dtype=bool),
        het=np.array([1.0], dtype=np.float64),
        het_source=("test",),
    )
    obs = _alleles_from_derived(
        measured,
        derivation,
        cell_ids=("c1", "c2"),
        genetic_map=resolved_maps,
        genome="hg38",
    )
    assert float(obs.genetic_cm[0]) == pytest.approx(0.1)


def test_public_setup_cell_collection_and_resources_alias_canonicalisation(
    monkeypatch, tmp_path
):
    import hashlib

    from barcodecnv import api
    from barcodecnv.cells.cell_evidence import (
        CellEvidenceOptions,
        collect_cell_evidence,
    )
    from barcodecnv.prep import resources as res_mod
    from barcodecnv.prep.resource_set import Resources, ResourceStore

    spec = _synthetic_mouse_like_spec()
    _register_temp_spec(monkeypatch, spec)

    # Pre-seed a checksum-verified gene annotation in cache for mm_synth.
    cache_root = tmp_path / "cache"
    gene_dir = cache_root / "mm_synth"
    gene_dir.mkdir(parents=True)
    gtf_bytes = b'chr1\t.\tgene\t100\t200\t.\t+\t.\tgene_id "ENSMUSG00000000001";\n'
    gtf_path = gene_dir / "mm_synth.gtf"
    gtf_path.write_bytes(gtf_bytes)
    gtf_sha = hashlib.sha256(gtf_bytes).hexdigest()
    monkeypatch.setitem(
        res_mod.GENOME_ASSETS,
        "mm_synth",
        {"genes": ("https://example.test/mm_synth.gtf", "mm_synth.gtf", gtf_sha)},
    )

    expr_in = ExpressionInput(
        counts=csc_matrix(np.ones((2, 2), dtype=np.int64)),
        genes=("ENSMUSG00000000001", "ENSMUSG00000000002"),
        cells=("c1", "c2"),
        libraries=np.array([100.0, 100.0]),
        barcode_labels=("b1", "b2"),
    )
    counts_ev = CountsEvidence(expr_in, genome="mm_synth")

    # 1) Public api.setup(counts_ev, store=...) works with default chromosomes=None.
    res = api.setup(counts_ev, store=ResourceStore(cache_root))
    assert res.genome == "mm_synth"
    assert res.genes == gtf_path
    assert res.satisfies(counts_ev.requirements())

    # 2) Counts-only cell evidence collection does NOT record human chr20..22.
    assert CellEvidenceOptions().chromosomes is None
    cell_ev = collect_cell_evidence(expr_in, genome="mm_synth")
    assert cell_ev.genome == "mm_synth"
    assert cell_ev.provenance["chromosomes"] == []

    # 3) Resources.from_paths canonicalises GRCh38 -> hg38.
    res_alias = Resources.from_paths(genes=gtf_path, genome="GRCh38")
    assert res_alias.genome == "hg38"


@pytest.mark.parametrize(
    (
        "genome",
        "alias",
        "expected_annotation",
        "expected_gtf",
        "expected_par_start",
        "expected_par_end",
        "chrx_len",
    ),
    [
        (
            "mm39",
            "GRCm39",
            "GENCODE M39",
            "gencode.vM39.annotation.gtf.gz",
            168_752_755,
            169_376_592,
            169_476_592,
        ),
        (
            "mm10",
            "GRCm38",
            "GENCODE M25",
            "gencode.vM25.annotation.gtf.gz",
            169_969_759,
            170_931_299,
            171_031_299,
        ),
    ],
)
def test_builtin_mouse_builds_mm39_and_mm10(
    tmp_path,
    capsys,
    genome,
    alias,
    expected_annotation,
    expected_gtf,
    expected_par_start,
    expected_par_end,
    chrx_len,
):
    """End-to-end verification of registered mm39 and mm10 mouse builds."""
    import json

    import matplotlib
    import pandas as pd

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from barcodecnv import InferenceOptions, SharedBoundaryOptions, infer
    from barcodecnv.cli import main as cli_main
    from barcodecnv.prep.pipeline import preprocess

    spec = get_genome(genome)
    assert get_genome(alias) is spec
    assert spec is (MM39_SPEC if genome == "mm39" else MM10_SPEC)
    assert spec.species == "mouse"
    assert spec.default_annotation == expected_annotation
    assert spec.supports_dual is False
    assert len(spec.autosomes) == 19
    assert spec.centromeres == ()
    assert spec.chry_centromere_start is None
    assert spec.chrom_lengths["chrX"] == chrx_len
    assert spec.par_regions == (("chrX_PAR", expected_par_start, expected_par_end),)
    assert spec.sex_region_kind("chrX", 1_000_000, 1_010_000) == "chrX_nonPAR"
    assert (
        spec.sex_region_kind(
            "chrX", expected_par_start + 10_000, expected_par_start + 20_000
        )
        == "chrX_PAR"
    )
    # Exact published PAR stop: final PAR base is PAR; immediate successor is non-PAR.
    assert (
        spec.sex_region_kind("chrX", expected_par_end, expected_par_end) == "chrX_PAR"
    )
    assert not spec.is_chrx_nonpar_position("chrX", expected_par_end)
    assert (
        spec.sex_region_kind("chrX", expected_par_end + 1, expected_par_end + 1)
        == "chrX_nonPAR"
    )
    assert spec.is_chrx_nonpar_position("chrX", expected_par_end + 1)
    assert (
        spec.sex_reference_arm(
            "chrX", expected_par_start + 10_000, expected_par_start + 20_000
        )
        == "yq"
    )
    assert spec.sex_reference_arm("chrY", 1_260_000, 1_286_000) == "yq"

    # Counts-only gate rejects dual evidence & CLI dual setup cleanly.
    with pytest.raises(ValueError, match="counts-only"):
        get_genome(genome, dual_only=True)

    # CLI dry-run setup (default --evidence counts) plans the GENCODE mouse GTF.
    rc = cli_main(
        [
            "setup",
            "--genome",
            genome,
            "--resource-dir",
            str(tmp_path / f"cache_{genome}"),
            "--dry-run",
        ]
    )
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["genome"] == genome
    assert list(plan["assets"]) == ["genes"]
    assert plan["assets"]["genes"][1] == expected_gtf
    assert plan["panels"] == {}

    # Rejecting human expression panel early before download.
    from barcodecnv.prep import resources as res_mod

    with pytest.raises(ValueError, match="built for genome"):
        res_mod.setup(
            resource_dir=tmp_path / f"bad_panel_{genome}",
            genome=genome,
            expression_panel="b-cells-v2",
            requirements=CountsEvidence.requirements(),
            dry_run=True,
        )

    # Bundled mouse paralog & coregulated-cluster tables load cleanly.
    par = load_bundled_paralogs(genome)
    assert par.genome == genome
    assert par.source == f"bundled:ensembl_{genome}"
    assert len(par.tandem_pairs) > 40_000
    assert par.high_id_genes == {}
    assert par.coregulated_clusters is not None
    cluster_ids = set(par.coregulated_clusters["cluster_id"])
    assert {
        "H2_CLASS_I",
        "H2_CLASS_II",
        "HIST1",
        "HIST2",
        "IGH",
        "IGK",
        "IGL",
        "KLK",
        "MALAT1_NEAT1",
        "TRA_TRD",
        "TRB",
    }.issubset(cluster_ids)

    # Full counts-only preprocess (including bundled mouse Malat1/Neat1 collapsing)
    # -> infer -> plot_calls on real mm39 / mm10 build via alias.
    malat1_row = par.coregulated_clusters[
        par.coregulated_clusters["gene_name"] == "Malat1"
    ].iloc[0]
    neat1_row = par.coregulated_clusters[
        par.coregulated_clusters["gene_name"] == "Neat1"
    ].iloc[0]
    gene_ids = (
        "ENSMUSG00000000001",
        "ENSMUSG00000000002",
        "ENSMUSG00000000003",
        "ENSMUSG00000000004",
        str(malat1_row["gene_id"]),
        str(neat1_row["gene_id"]),
        "ENSMUSG00000000100",  # proximal chrX non-PAR
        "ENSMUSG00000000200",  # distal chrX PAR
        "ENSMUSG00000069045",  # Ddx3y on chrY
    )
    genes_df = pd.DataFrame(
        {
            "gene": list(gene_ids),
            "chromosome": [
                "chr1",
                "chr1",
                "chr1",
                "chr1",
                "chr19",
                "chr19",
                "chrX",
                "chrX",
                "chrY",
            ],
            "start": [
                1_000_000,
                2_000_000,
                3_000_000,
                4_000_000,
                int(malat1_row["start"]),
                int(neat1_row["start"]),
                1_000_000,
                expected_par_start + 10_000,
                1_260_715,
            ],
            "end": [
                1_010_000,
                2_010_000,
                3_010_000,
                4_010_000,
                int(malat1_row["end"]),
                int(neat1_row["end"]),
                1_010_000,
                expected_par_start + 20_000,
                1_286_663,
            ],
        }
    )
    cols, cells, bcs = [], [], []
    for bc, vals in {
        "b1": [60, 60, 60, 60, 20, 20, 30, 40, 50],
        "b2": [60, 60, 60, 60, 20, 20, 30, 40, 50],
        "b3": [60, 60, 60, 60, 20, 20, 30, 20, 0],
    }.items():
        for ci in range(2):
            cols.append(vals)
            cells.append(f"{bc}_c{ci}")
            bcs.append(bc)
    expr_in = ExpressionInput(
        counts=csc_matrix(np.asarray(cols, dtype=np.int64).T),
        genes=gene_ids,
        cells=tuple(cells),
        libraries=np.full(len(cells), 500.0),
        barcode_labels=tuple(bcs),
    )
    ce = CountsEvidence(expr_in, genome=alias)
    assert ce.genome == genome
    with pytest.raises(ValueError, match="counts-only"):
        DualEvidence(ce, BamSource(tmp_path / f"{genome}.bam"))

    prep = preprocess(ce, genes=genes_df, reference="self")
    assert prep.genome == genome
    # Malat1 + Neat1 were collapsed into 1 cluster via bundled mouse coregulated table.
    assert prep.paralog_provenance is not None
    assert prep.paralog_provenance.clusters_collapsed == 1
    assert len(prep.bundle.gene_ids) == len(gene_ids) - 1

    res = infer(
        prep,
        options=InferenceOptions(
            boundary_options=SharedBoundaryOptions(search_threads=1),
            reference_mode="self",
        ),
    )
    assert res.calls.genome == genome
    fig_sum = res.plot_summary()
    fig_sig = res.plot_signals()
    plt.close(fig_sum)
    plt.close(fig_sig)

    # Distant chr6 Gm20730 (~43 Mb) must NOT be pooled with Igkc (~70.7 Mb) under default options.
    igk_df = par.coregulated_clusters[par.coregulated_clusters["cluster_id"] == "IGK"]
    assert "Gm20730" not in set(igk_df["gene_name"])
    assert "Gm17472" not in set(igk_df["gene_name"])
    igkc_row = igk_df[igk_df["gene_name"] == "Igkc"].iloc[0]
    sep_ids = ("ENSMUSG00000076500", str(igkc_row["gene_id"]))  # Gm20730 vs Igkc
    sep_genes = pd.DataFrame(
        {
            "gene": list(sep_ids),
            "chromosome": ["chr6", "chr6"],
            "start": [43_000_000, int(igkc_row["start"])],
            "end": [43_001_000, int(igkc_row["end"])],
        }
    )
    sep_expr = ExpressionInput(
        counts=csc_matrix(np.array([[10, 10], [100, 100]], dtype=np.int64)),
        genes=sep_ids,
        cells=("c1", "c2"),
        libraries=np.array([200.0, 200.0]),
        barcode_labels=("b1", "b2"),
    )
    sep_prep = preprocess(
        CountsEvidence(sep_expr, genome=genome), genes=sep_genes, reference="self"
    )
    assert len(sep_prep.bundle.gene_ids) == 2
    assert set(sep_prep.bundle.gene_ids) == set(sep_ids)


def test_bundled_coregulated_clusters_are_physically_local():
    """Every bundled coregulated cluster across all builds must have <= 2 Mb adjacent gaps."""
    for genome_name in supported_genomes():
        spec = get_genome(genome_name)
        if not spec.bundled_paralogs:
            continue
        par = load_bundled_paralogs(genome_name)
        assert par.coregulated_clusters is not None
        for cid, grp in par.coregulated_clusters.groupby("cluster_id"):
            g = grp.sort_values("start")
            assert g["chrom"].nunique() == 1, (
                f"{genome_name} {cid} spans multiple chroms"
            )
            if len(g) > 1:
                gaps = g["start"].to_numpy()[1:] - g["end"].to_numpy()[:-1]
                assert int(gaps.max()) <= 2_000_000, (
                    f"{genome_name} cluster {cid} has {int(gaps.max()):,} bp gap"
                )
