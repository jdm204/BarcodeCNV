"""Rebuild RBL1 dual caller inputs using the retained cellSNP and donor VCF."""

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

from barcodecnv import api


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--physical-phasing", action="store_true")
    args = parser.parse_args()
    historical = args.results / "rbl1-dual-e2e-20261106"
    inputs = json.loads((historical / "protocol.json").read_text())["inputs"]
    retained = historical / "pipeline/preprocessing"
    logging.basicConfig(level=logging.INFO)
    start = perf_counter()
    counts = api.from_10x(inputs["matrix"], lineage_barcodes=inputs["lineage_barcodes"])
    evidence = api.DualEvidence(
        api.CountsEvidence(counts), api.BamSource(inputs["bam"])
    )
    prepared = api.preprocess(
        evidence,
        resources=api.load_resources(inputs["config"]),
        reference_panel=inputs["reference_panel"],
        options=api.PreprocessingOptions(physical_phasing=args.physical_phasing),
        cellsnp_dir=retained / "cellsnp",
        phased_vcf=retained / "phased.vcf.gz",
        out=args.output,
    )
    print(
        f"{len(prepared.bundle.cell_ids)} cells, {perf_counter() - start:.2f} seconds",
        flush=True,
    )


if __name__ == "__main__":
    main()
