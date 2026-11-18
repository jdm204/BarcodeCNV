"""Refit a normal panel on supported baseline genes and report held-out prediction loss."""

import argparse
import json
from pathlib import Path

from validate_joint_grouping import digest

from barcodecnv import api


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("annotation", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--holdout",
        nargs=3,
        metavar=("CHR", "START", "END"),
        action="append",
        required=True,
    )
    parser.add_argument("--panel", type=Path)
    args = parser.parse_args()
    result = api.load_result(args.native)
    holdout = [(c, int(a), int(z)) for c, a, z in args.holdout]
    fit = api.refit_cohort_reference(
        result, args.annotation, reference_panel=args.panel, holdout_regions=holdout
    )
    fit.save(args.out)
    audit = fit.audit["baseline_refit"]
    summary = dict(
        stage_sha256=digest(args.native / "stage.json"),
        annotation_sha256=digest(args.annotation),
        holdout_regions=holdout,
        training=len(fit.audit["fitting_gene_ids"]),
        heldout=len(audit["holdout"]["gene_ids"]),
        training_before=audit["training_before"],
        training_after=audit["training_after"],
        heldout_loss={
            k: audit["holdout"][k]
            for k in ["original", "all_assessed_refit", "baseline_refit"]
        },
    )
    (args.out / "validation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
