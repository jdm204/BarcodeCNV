"""Read immutable dbbff36 artifacts; never rebuild fixtures with the current writer.

A failure requires a loader fix or an explicit migration, not replacement of the
baseline. Add separate fixtures when new schemas are introduced.
"""

import hashlib
import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest

from barcodecnv import api
from barcodecnv.evidence import PreparedEvidence

FIXTURE = Path(__file__).parent / "fixtures/prepared_dbbff36"
COMMIT = "dbbff36f295443fa0220410fb8f3a1ffe2e21015"
HASHES = {
    "counts": "0ffe448ea72b0734e8d1412ff67830af613004b1abf2ca52e97c1df65e91727a",
    "dual": "081152a01aadb90545bbb3da59398ae028332eefbd5e1cde61a4db6e2ba24196",
}


@pytest.mark.parametrize("kind", ["counts", "dual"])
def test_frozen_prepared_artifact(kind, tmp_path, monkeypatch):
    manifest = json.loads((FIXTURE / "manifest.json").read_text())
    source = FIXTURE / f"{kind}.h5"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert digest == HASHES[kind] == manifest["files"][source.name]
    assert manifest["producer_commit"] == COMMIT
    # Copy only the artifact; no original workspace or generator is available.
    path = tmp_path / "moved.h5"
    shutil.copyfile(source, path)
    monkeypatch.chdir(tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("compatibility loading must not regenerate or reprocess evidence")

    monkeypatch.setattr(PreparedEvidence, "write", forbidden)
    monkeypatch.setattr(api, "preprocess", forbidden)
    monkeypatch.setattr(api, "fit_reference", forbidden)
    restored = api.load_prepared(path, require_versioned=True)
    assert restored.kind == kind and restored.genome == "hg38"
    b = restored.bundle
    assert b.cell_ids == ("001", "cell-B", "cell-C")
    assert b.barcode_labels == ("clone-A", "clone-A", "clone-B")
    assert b.gene_ids == ("gene-A", "gene-B", "gene-C")
    assert b.grid.chrom == ("chr1",) * 3
    np.testing.assert_array_equal(b.grid.start, [100, 200, 300])
    np.testing.assert_array_equal(b.grid.end, [100, 200, 300])
    np.testing.assert_array_equal(b.gene_markers, [0, 1, 2])
    np.testing.assert_array_equal(b.libraries, [100, 200, 300])
    np.testing.assert_array_equal(
        b.expression.toarray(), [[1, 0, 5], [0, 4, 0], [3, 2, 1]]
    )
    np.testing.assert_array_equal(b.reference_fractions, [0.2, 0.3, 0.5])
    assert restored.provenance["fixture_revision"] == COMMIT
    software = restored.provenance["software"]
    assert software["source"]["sha256"] == manifest["producer_source_sha256"]
    assert software["package_version"] == "0.2.0"
    assert software["source"]["files"]["preprocessing.py"]
    fit = restored.reference_fit
    assert fit.profile == {"gene-A": 0.2, "gene-B": 0.3, "gene-C": 0.5}
    assert fit.weights == {"normal": 1.0}
    assert fit.audit == {"method": "fixture", "converged": True}
    assert fit.panel.id == "synthetic" and fit.panel.genome == "hg38"
    assert fit.panel.genes == b.gene_ids and fit.panel.profiles == ("normal",)
    assert fit.panel.metadata.to_dict("list") == {
        "id": ["normal"],
        "label": ["Synthetic normal"],
    }
    assert fit.panel.provenance == {"synthetic": True}
    np.testing.assert_array_equal(fit.panel.expression, [[0.2], [0.3], [0.5]])
    with h5py.File(path) as handle:
        assert handle.attrs["prepared_schema_version"] == 1
        assert handle.attrs["pbpc_schema"] == "cell-counts-v3"
        assert json.loads(handle.attrs["producer_software_identity"]) == software
    if kind == "counts":
        assert len(b.loci) == 0 and b.h1.shape == b.h2.shape == (0, 3)
        return
    np.testing.assert_array_equal(b.loci.position, [100, 300])
    np.testing.assert_array_equal(b.loci.marker, [0, 2])
    np.testing.assert_array_equal(b.loci.genetic_cm, [0.0, 0.02])
    np.testing.assert_array_equal(b.h1.toarray(), [[3, 0, 2], [2, 6, 1]])
    np.testing.assert_array_equal(b.h2.toarray(), [[1, 0, 3], [4, 2, 0]])
    np.testing.assert_array_equal(b.het, [1.0, 0.8])
    m, d = restored.measured_alleles, restored.allele_derivation
    assert m.cell_ids == b.cell_ids
    assert m.records == (
        ("1", "100", "rs1", "A", "G", ".", "PASS", "AD=4;DP=9;OTH=1"),
        ("1", "200", "rs2", "C", "T", ".", "PASS", "AD=1;DP=3;OTH=2"),
        ("1", "300", "rs3", "G", "A", ".", "PASS", "AD=9;DP=15;OTH=1"),
    )
    np.testing.assert_array_equal(m.ref.toarray(), [[3, 0, 2], [1, 1, 0], [4, 2, 0]])
    np.testing.assert_array_equal(m.alt.toarray(), [[1, 0, 3], [0, 1, 0], [2, 6, 1]])
    np.testing.assert_array_equal(m.other.toarray(), [[0, 0, 1], [0, 2, 0], [1, 0, 0]])
    np.testing.assert_array_equal(d.source_rows, [0, 2])
    np.testing.assert_array_equal(d.h1_is_alt, [False, True])
    np.testing.assert_array_equal(d.het, [1.0, 0.8])
    assert d.het_source == ("assumed_heterozygous", "GP")
    ploidy = restored.ploidy
    assert ploidy.metadata == {"bin_width": 300, "synthetic": True}
    assert ploidy.observations.to_dict("list") == {
        "chromosome": ["chr1"],
        "position": [100],
        "hf": [0.5],
    }
    assert ploidy.votes == {"2N": 0.75, "3N": 0.125, "4N": 0.125, "abstain": 0.0}
    assert ploidy.suggested_ploidy == 2
