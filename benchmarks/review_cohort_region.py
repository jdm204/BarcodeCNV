"""Render a completed native domain using the public regional review API."""

import argparse
import json
import pickle
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from validate_joint_grouping import digest, restore_domain

from barcodecnv import api


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int)
    parser.add_argument("--window", type=int, default=11)
    parser.add_argument(
        "--genes", type=Path, help="full gene annotation for the complete fitted domain"
    )
    parser.add_argument(
        "--order",
        type=Path,
        help="display-only TSV with barcode, optional clone and barcode_alias",
    )
    parser.add_argument("--limit", type=int, help="number of display rows")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.out.exists():
        raise FileExistsError(args.out)
    meta = json.loads((args.domain / "summary.json").read_text())
    for name, expected in meta["input_sha256"].items():
        if digest(name) != expected:
            raise ValueError(f"frozen input changed: {name}")
    prepared = api.load_prepared(
        next(k for k in meta["input_sha256"] if k.endswith("/prepared.h5"))
    )
    with (Path(meta["input_run"]) / "worker-meta.pkl").open("rb") as stream:
        model = pickle.load(stream)["model"]
    work, post, _ = restore_domain(args.domain, meta, prepared, model, {})
    order, labels = list(prepared.bundle.barcodes), {}
    if args.order:
        tab = pd.read_csv(args.order, sep="\t", dtype=str)
        if set(tab.barcode) != set(order) or tab.barcode.duplicated().any():
            raise ValueError(
                "display order must cover all fitted barcodes exactly once"
            )
        tab = tab.sort_values(
            [c for c in ("clone", "barcode_alias", "barcode") if c in tab]
        )
        order = list(tab.barcode)
        for r in tab.itertuples():
            labels[r.barcode] = "  ".join(
                filter(
                    None,
                    (getattr(r, "clone", None), getattr(r, "barcode_alias", r.barcode)),
                )
            )
    view = api.review_cohort_region(
        prepared,
        work,
        post,
        start=args.start,
        end=args.end,
        window_length=args.window,
        barcodes=order[: args.limit],
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        out = Path(temp) / "review"
        out.mkdir()
        fig = view.plot(labels=labels)
        fig.savefig(out / "review.png", dpi=135)
        plt.close(fig)
        for name in ("genes", "alleles", "segments", "evidence"):
            getattr(view, name).to_csv(
                out / f"{name}.tsv", sep="\t", index=False, na_rep="NA"
            )
        info = dict(
            source=str(args.domain.resolve()),
            posterior_sha256=digest(args.domain / "posterior.npz"),
            chromosome=view.chromosome,
            display_bounds=view.bounds,
            window=args.window,
            display_labels={b: labels.get(b, b) for b in view.barcodes},
            cohort_barcodes=len(order),
            order_file=str(args.order) if args.order else None,
        )
        if args.genes is not None:
            annotation = api.cohort_gene_calls(prepared, work, post, args.genes)
            annotation.overlaps.to_csv(
                out / "annotated-overlaps.tsv", sep="\t", index=False, na_rep="NA"
            )
            annotation.segment_states.to_csv(
                out / "barcode-segment-states.tsv", sep="\t", index=False
            )
            info.update(
                annotation_sha256=digest(args.genes),
                annotation_file=str(args.genes.resolve()),
                annotation_bounds=annotation.assessment,
                fully_resolved_genes=int(annotation.overlaps.whole_gene_resolved.sum()),
            )
        (out / "review.json").write_text(json.dumps(info, indent=2) + "\n")
        out.rename(args.out)


if __name__ == "__main__":
    main()
