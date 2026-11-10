"""One-time synthetic fixture construction at dbbff36; never run by pytest.

Do not regenerate these files to fix a failing compatibility test. Keep this
fixture and add a new version, or implement an explicit migration. All values
are synthetic; no patient data or external tools are used.
"""

import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix

from barcodecnv.bundle import CellBundle
from barcodecnv.data import Grid, Loci
from barcodecnv.evidence import counts_component, prepared_from_bundle
from barcodecnv.measured_alleles import DerivedAlleles, MeasuredAlleles
from barcodecnv.ploidy import PloidyEstimate
from barcodecnv.reference import FittedReference, ReferencePanel
from barcodecnv.software_identity import software_identity

OUT = Path(__file__).resolve().parent
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
if not revision.startswith("dbbff36"):
    raise RuntimeError("Generate only from the original dbbff36 source revision")
if subprocess.check_output(["git", "diff", "HEAD", "--", "src/barcodecnv"], text=True):
    raise RuntimeError("Fixture producer source must be unmodified")

cells = ("001", "cell-B", "cell-C")
measured = MeasuredAlleles(
    cells,
    (
        ("1", "100", "rs1", "A", "G", ".", "PASS", "AD=4;DP=9;OTH=1"),
        ("1", "200", "rs2", "C", "T", ".", "PASS", "AD=1;DP=3;OTH=2"),
        ("1", "300", "rs3", "G", "A", ".", "PASS", "AD=9;DP=15;OTH=1"),
    ),
    csc_matrix([[3, 0, 2], [1, 1, 0], [4, 2, 0]]),
    csc_matrix([[1, 0, 3], [0, 1, 0], [2, 6, 1]]),
    csc_matrix([[0, 0, 1], [0, 2, 0], [1, 0, 0]]),
)
derived = DerivedAlleles(
    np.array([0, 2]),
    np.array([False, True]),
    np.array([1.0, 0.8]),
    ("assumed_heterozygous", "GP"),
)
h1, h2 = derived.haplotype_counts(measured)
bundle = CellBundle(
    Grid(("chr1",) * 3, [100, 200, 300], [100, 200, 300]),
    Loci([0, 2], [100, 300], [0.0, 0.02]),
    ("gene-A", "gene-B", "gene-C"),
    np.array([0, 1, 2]),
    np.array([0.2, 0.3, 0.5]),
    cells,
    ("clone-A", "clone-A", "clone-B"),
    np.array([100, 200, 300]),
    csc_matrix([[1, 0, 5], [0, 4, 0], [3, 2, 1]]),
    h1,
    h2,
    derived.het,
)
panel = ReferencePanel(
    "synthetic",
    "hg38",
    "fixture",
    bundle.gene_ids,
    ("normal",),
    np.array([[0.2], [0.3], [0.5]]),
    pd.DataFrame({"id": ["normal"], "label": ["Synthetic normal"]}),
    {"synthetic": True},
)
fit = FittedReference(
    panel,
    dict(zip(bundle.gene_ids, [0.2, 0.3, 0.5])),
    {"normal": 1.0},
    {"method": "fixture", "converged": True},
)
provenance = dict(
    status="complete",
    synthetic=True,
    fixture_revision=revision,
    software=software_identity(),
    note="Hand-specified serialization fixture; not a scientific inference result",
)
counts = prepared_from_bundle(
    counts_component(bundle), kind="counts", reference_fit=fit, provenance=provenance
)
counts.write(OUT / "counts.h5")
dual = prepared_from_bundle(
    bundle, kind="dual", reference_fit=fit, provenance=provenance
)
dual = replace(
    dual,
    measured_alleles=measured,
    allele_derivation=derived,
    ploidy=PloidyEstimate(
        pd.DataFrame({"chromosome": ["chr1"], "position": [100], "hf": [0.5]}),
        pd.DataFrame(
            {
                "chromosome": ["chr1"],
                "start": [1],
                "end": [301],
                "covered_bp": [300],
                "2N": [0.75],
                "3N": [0.125],
                "4N": [0.125],
                "abstain": [0.0],
            }
        ),
        {"bin_width": 300, "synthetic": True},
    ),
)
dual.write(OUT / "dual.h5")
manifest = dict(
    producer_commit=revision,
    producer_version=provenance["software"]["package_version"],
    producer_source_sha256=provenance["software"]["source"]["sha256"],
    policy="Immutable baseline. Never regenerate during tests; add a new fixture for new formats.",
    files={
        name: hashlib.sha256((OUT / name).read_bytes()).hexdigest()
        for name in ["counts.h5", "dual.h5"]
    },
)
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest, indent=2))
