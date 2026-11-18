"""Freeze discovery domains from the complete eligible grid and audit catalogue coverage."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from barcodecnv import api
from barcodecnv.depth_controls import DepthOptions
from barcodecnv.shared_boundaries import _blocks


def prepare(run, destination):
    source = Path(json.loads((run / "prepared.json").read_text())["source"])
    prepared_path = source / "discovery/prepared.h5"
    prepared = api.load_prepared(prepared_path)
    bundle = prepared.bundle
    data = bundle.prepared()
    grid = data.grid
    chrom = np.asarray(grid.chrom)
    blocks = list(
        _blocks(
            data,
            None,
            api.SharedBoundaryOptions(),
            depth_options=DepthOptions.cohort_robust(),
            dual=prepared.kind == "dual",
            shared_reference=True,
        )
    )
    with (run / "domains.tsv").open() as stream:
        catalogue = list(csv.DictReader(stream, delimiter="\t"))
    covered = np.zeros(len(grid), bool)
    for d in catalogue:
        covered |= (
            (chrom == d["chrom"])
            & (grid.start - 1 >= int(d["start"]))
            & (grid.end <= int(d["end"]))
        )
    eligible = np.zeros_like(covered)
    with (destination / "domains.tsv").open("w") as stream:
        writer = csv.DictWriter(
            stream, ["name", "chrom", "start", "end", "markers"], delimiter="\t"
        )
        writer.writeheader()
        for i, ix in enumerate(blocks, 1):
            eligible[ix] = True
            writer.writerow(
                dict(
                    name=f"N{i:03}",
                    chrom=chrom[ix[0]],
                    start=grid.start[ix[0]] - 1,
                    end=grid.end[ix[-1]],
                    markers=len(ix),
                )
            )
    missed = eligible & ~covered
    missing_genes = missed[bundle.gene_markers]
    with prepared_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    audit = dict(
        prepared=str(prepared_path.resolve()),
        prepared_sha256=digest,
        catalogue_domains=len(catalogue),
        native_domains=len(blocks),
        eligible_markers=int(eligible.sum()),
        outside_catalogue_markers=int(missed.sum()),
        outside_catalogue_genes=int(missing_genes.sum()),
        outside_catalogue_genes_by_chromosome={
            str(c): int(n)
            for c, n in zip(
                *np.unique(
                    chrom[bundle.gene_markers[missing_genes]], return_counts=True
                )
            )
        },
    )
    (destination / "domain-coverage.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.run, args.destination)
