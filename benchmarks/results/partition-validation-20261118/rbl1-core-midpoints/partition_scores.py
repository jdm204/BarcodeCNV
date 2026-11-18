# Load the archived inference package after selecting its source directory.
# ruff: noqa: E402
"""Refit each domain under reviewed, discovered, and single-group-split partitions."""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

archive = Path(__file__).resolve().parent
here = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else archive
sys.path[:0] = [str(here / "code/src"), str(here / "code/benchmarks")]
from validate_joint_grouping import digest, restore_domain

from barcodecnv import api
from barcodecnv.segment_frequencies import _relax_frequencies

grouped = json.loads((here / "grouping/summary.json").read_text())
assert grouped["converged"]
ref_path = (
    archive.parents[1]
    / "rbl1-preferred-region-union-20261116/preferred_barcode_partition.tsv"
)
ref = pd.read_csv(ref_path, sep="\t").set_index("lineage_barcode")
inferred = pd.read_csv(here / "grouping/groups.tsv", sep="\t").set_index("barcode")
assert (
    ref.index.is_unique
    and inferred.index.is_unique
    and set(ref.index) == set(inferred.index)
)
domains = [Path(d) for d in grouped["domains"]]
first = json.loads((domains[0] / "summary.json").read_text())
prepared = api.load_prepared(
    next(k for k in first["input_sha256"] if k.endswith("/discovery/prepared.h5"))
)
data = prepared.bundle.prepared()
reviewed = ref.loc[list(data.group_ids), "clone"].to_numpy()
found = inferred.loc[list(data.group_ids), "group"].to_numpy()
assert (found > 0).all()
design = {"reviewed": reviewed, "discovered": found}
for group in ("G2", "G4"):
    design[group + "_split"] = [
        f"{c}.{k}" if c == group else c for c, k in zip(reviewed, found)
    ]
with (Path(first["input_run"]) / "worker-meta.pkl").open("rb") as f:
    model = pickle.load(f)["model"]
annotations, rows, prior = {}, [], {}
options = api.CloneProfileOptions(**grouped["options"])
for d in domains:
    m = json.loads((d / "summary.json").read_text())
    w, p, r = restore_domain(d, m, prepared, model, annotations, data=data)
    for name, labels in design.items():
        _, z, n = np.unique(labels, return_inverse=True, return_counts=True)
        prior[name] = float(
            len(n) * np.log(options.alpha)
            + options.size_prior_weight * gammaln(n).sum()
        )
        work = w.with_partition(z + 1)._restore(p)
        post, profile, trace, ok = _relax_frequencies(
            work,
            p.phase_chains,
            p.cuts,
            p.profiled_frequencies,
            r,
            p.redraw_strength,
            p.reset_prior,
            200,
            1e-7,
        )
        rows.append(
            dict(
                domain=d.name,
                chromosome=m["region"][0],
                partition=name,
                groups=len(n),
                genes=len(m["domain_gene_ids"]),
                sites=m["observed_heterozygous_sites"],
                allele_reads=m["allele_observations"],
                fit_score=profile.score,
                data_score=post.log_evidence_lower_bound,
                frequency_penalty=profile.frequency_penalty,
                reset_penalty=profile.reset_penalty,
                converged=ok,
            )
        )
    pd.DataFrame(rows).to_csv(here / "partition-scores.tsv", sep="\t", index=False)
table = pd.DataFrame(rows)
score = table.pivot(index="domain", columns="partition", values="fit_score")
diff = score.subtract(score.reviewed, axis=0)
diff.loc["membership_prior"] = {k: v - prior["reviewed"] for k, v in prior.items()}
diff.loc["total"] = diff.sum()
diff.to_csv(here / "partition-differences.tsv", sep="\t")
summary = dict(
    all_converged=bool(table.converged.all()),
    grouping_artifact_sha256=digest(here / "grouping/summary.json"),
    review_sha256=digest(ref_path),
    membership_prior=prior,
    refit_discovered=float(score.discovered.sum() + prior["discovered"]),
    search_discovered=grouped["score"],
)
(here / "partition-score-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(diff.round(3), summary, flush=True)
