"""Compare cohort-root grouping on saved regional likelihoods from the two full genomes."""

import argparse
import hashlib
import json
import pickle
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from barcodecnv import api
from barcodecnv.cohort_root import root_message, root_region_evidence
from barcodecnv.grouping_profile import fit
from barcodecnv.region_states import _state_configuration_groups
from barcodecnv.software_identity import software_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--eta", type=float, default=0.03)
    parser.add_argument("--region-filter", choices=("all", "supported"), default="all")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    source = args.input / "region-evidence.npz"
    with np.load(source) as saved:
        x = saved["likelihoods"]
    with (args.input / "worker-meta.pkl").open("rb") as f:
        model = pickle.load(f)["model"]
    prepared = api.load_prepared(args.input / "result/prepared.h5")
    labels, indices = _state_configuration_groups(model, prepared.kind == "dual")
    prior = np.array([model.initial[k].sum() for k in indices])
    barcodes = prepared.bundle.barcodes
    assert x.shape[0] == len(barcodes) and x.shape[-1] == len(prior)
    opts = api.CloneProfileOptions(root_divergence=args.eta)
    regions = pd.read_csv(args.input / "segment-evidence.tsv", sep="\t")
    keep = (
        (regions.status == "difference_supported").to_numpy()
        if args.region_filter == "supported"
        else np.ones(len(regions), bool)
    )
    regions["used_for_fit"] = keep
    selected = x[:, keep]
    active = np.any(np.ptp(selected, axis=-1) > 1e-12, axis=1)
    start = perf_counter()
    fit_result = fit(selected[active], prior, opts)
    groups = np.zeros(len(x), int)
    groups[active] = fit_result["z"] + 1
    assigned = pd.DataFrame(dict(barcode=barcodes, group=groups))
    assigned.to_csv(args.out / "groups.tsv", sep="\t", index=False)
    seconds = perf_counter() - start
    # Labels are consulted only after partition search.
    comparison = (
        pd.read_csv(
            args.input / "event_filters-clone_profile/groups-labelled.tsv", sep="\t"
        )
        .set_index("barcode")
        .loc[list(barcodes)]
    )
    key = "clone" if "clone" in comparison else "previous_group"
    table = pd.crosstab(groups, comparison[key].to_numpy())
    table.to_csv(args.out / "overlap.tsv", sep="\t")

    def regional(z):
        root = np.broadcast_to(np.log(prior), x.shape[1:]).copy()
        for g in np.unique(z[active]):
            root += root_message(x[(z == g) & active].sum(0), prior, args.eta)
        return root_region_evidence(root)

    regions["fitted_log_evidence"] = regional(groups)
    regions["review_partition_log_evidence"] = regional(comparison[key].to_numpy())
    regions.to_csv(args.out / "decomposition.tsv", sep="\t", index=False)
    info = dict(
        input=str(args.input.resolve()),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        software=software_identity(),
        options=asdict(opts),
        state_labels=labels,
        region_filter=args.region_filter,
        selected_regions=int(keep.sum()),
        regions=len(regions),
        barcodes=len(groups),
        groups=len(set(groups) - {0}),
        objective=fit_result["score"],
        search_budget_exhausted=fit_result["budget_exhausted"],
        seconds=seconds,
    )
    (args.out / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    print(table, flush=True)


if __name__ == "__main__":
    main()
