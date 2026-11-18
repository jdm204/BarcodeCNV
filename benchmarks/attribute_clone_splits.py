"""Compare a fitted and reviewed partition, chromosome domain by chromosome domain.

Condition on the archived label-free discovery fit. Sum each proposed clone's
barcode emissions, integrate its full CN chain, then integrate the shared phase
sector. Only the partition changes. The barcode partition prior enters once
across the genome. A positive difference favors the fitted partition.
"""

import argparse
import json
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln, logsumexp
from validate_joint_grouping import digest, restore_domain

from barcodecnv import api
from barcodecnv.cohort_partition import ConditionalPartitionDomain


def read_labels(path, column, barcodes):
    table = pd.read_csv(path, dtype=str, sep="\t").set_index("barcode")
    if not table.index.is_unique or set(table.index) != set(barcodes):
        raise ValueError(f"barcode sets differ in {path}")
    values = table.loc[list(barcodes), column]
    if values.isna().any() or "0" in set(values):
        raise ValueError(
            "this comparison requires complete assignments in both partitions"
        )
    return values.to_numpy()


def partition(labels):
    return tuple(tuple(np.flatnonzero(labels == g)) for g in sorted(set(labels)))


def conditional_domains(meta):
    published = {}
    for original in map(Path, meta["domains"]):
        folder = original
        if not original.exists() and original.parent.name == ".prefetch":
            folder = original.parent.parent / original.name
        published[original] = folder
    folders = list(published.values())
    summaries = [json.loads((p / "summary.json").read_text()) for p in folders]
    prepared_file = next(
        p for p in meta["input_sha256"] if p.endswith("/discovery/prepared.h5")
    )
    worker = Path(summaries[0]["input_run"]) / "worker-meta.pkl"
    for path, expected in meta["input_sha256"].items():
        source = Path(path)
        if (
            digest(published.get(source.parent, source.parent) / source.name)
            != expected
        ):
            raise ValueError(f"input changed: {path}")
    prepared = api.load_prepared(prepared_file)
    data = prepared.bundle.prepared()
    with worker.open("rb") as stream:
        model = pickle.load(stream)["model"]
    annotations = {}
    for folder, summary in zip(folders, summaries):
        w, post, resets = restore_domain(
            folder, summary, prepared, model, annotations, data=data
        )
        yield (
            folder.name,
            summary["region"][0],
            ConditionalPartitionDomain.from_posterior(w, post, resets),
        )


def score_differences(domain, best, comparisons):
    @lru_cache
    def scores(members):
        return domain.clone_scores(list(members))

    def value(groups):
        return logsumexp(domain.constants + sum(scores(m) for m in groups))

    current = value(best)
    return {label: current - value(groups) for label, groups in comparisons.items()}


def attribute(grouping, review, column, heldout=()):
    meta = json.loads((grouping / "summary.json").read_text())
    if meta["status"] != "complete" or not meta["converged"]:
        raise ValueError("supply a completed converged grouping")
    if heldout:
        training = [Path(p) for p in meta["domains"]]
        training = [
            p.parent.parent / p.name
            if not p.exists() and p.parent.name == ".prefetch"
            else p
            for p in training
        ]
        spans = [
            json.loads((p / "summary.json").read_text())["region"] for p in training
        ]
        sources = {}
        for p in heldout:
            info = json.loads((p / "summary.json").read_text())
            if any(
                meta["input_sha256"].get(k) != v
                for k, v in info["input_sha256"].items()
            ):
                raise ValueError("held-out domain uses different inputs")
            chrom, lo, hi = info["region"]
            if any(c == chrom and a < hi and lo < b for c, a, b in spans):
                raise ValueError(
                    "held-out domains must be disjoint from training and each other"
                )
            spans.append((chrom, lo, hi))
            sources.update(info["input_sha256"])
            for file in (p / "posterior.npz", p / "summary.json"):
                sources[str(file)] = digest(file)
        domains = list(conditional_domains(dict(domains=heldout, input_sha256=sources)))
    else:
        domains = list(conditional_domains(meta))
    barcodes = domains[0][2].barcodes
    fitted = read_labels(grouping / "groups.tsv", "group", barcodes)
    reviewed = read_labels(review, column, barcodes)
    best = partition(fitted)
    comparisons = {"all": partition(reviewed)}
    # Closing a split is unambiguous when the fitted groups nest in reviewed ones.
    if all(len(set(reviewed[list(members)])) == 1 for members in best):
        for label in sorted(set(reviewed)):
            inside = reviewed == label
            if len(set(fitted[inside])) > 1:
                comparisons[label] = tuple(m for m in best if not inside[m[0]]) + (
                    tuple(np.flatnonzero(inside)),
                )
    tables = []
    for name, chrom, domain in domains:
        tables.extend(
            dict(
                domain=name,
                chromosome=chrom,
                closed_split=g,
                fitted_minus_alternative=v,
            )
            for g, v in score_differences(domain, best, comparisons).items()
        )
    if heldout:
        # These are additional domain scores for already nominated hypotheses.
        # Their partition prior was counted once on the training data.
        return pd.DataFrame(tables)
    opts = meta["options"]

    def log_prior(groups):
        return len(groups) * np.log(opts["alpha"]) + opts["size_prior_weight"] * sum(
            gammaln(len(m)) for m in groups
        )

    tables.extend(
        dict(
            domain="partition_prior",
            chromosome="",
            closed_split=g,
            fitted_minus_alternative=log_prior(best) - log_prior(p),
        )
        for g, p in comparisons.items()
    )
    return pd.DataFrame(tables)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grouping", type=Path)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--column", default="clone")
    parser.add_argument(
        "--heldout-domain",
        type=Path,
        action="append",
        default=[],
        help="evaluate frozen memberships on disjoint additional domains",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    attribute(args.grouping, args.review, args.column, args.heldout_domain).to_csv(
        args.out, sep="\t", index=False, mode="x"
    )
