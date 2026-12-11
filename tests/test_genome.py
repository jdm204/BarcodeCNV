"""Unit tests for GenomeSpec, genome registry, and multi-species abstraction."""

from __future__ import annotations

from types import MappingProxyType

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from barcodecnv.calling.clonal_hmm_math import _segment_caveat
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
    for alias in spec.aliases:
        monkeypatch.setitem(genome_mod._GENOME_BUILD_ALIASES, alias.lower(), spec.name)


def test_hg38_spec_registry_and_backwards_compat_constants():
    assert DEFAULT_GENOME == "hg38"
    assert "hg38" in GENOME_REGISTRY
    assert supported_genomes() == ("hg38",)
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
    assert "KRAB-ZNF" in _segment_caveat("chr19", 45_000_000, 55_000_000, genome="hg38")
    assert _segment_caveat("chr19", 45_000_000, 55_000_000, genome=spec) == ""
    assert (
        _segment_caveat("chr22", 1, 40_000_000, counts_only_ref_free=True, genome=spec)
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
