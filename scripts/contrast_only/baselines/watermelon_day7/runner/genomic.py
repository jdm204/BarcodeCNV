# ruff: noqa: E402 -- configure the isolated worker imports before loading the model.
"""Run the frozen genomic grouper with all segments. Cache and verify equivalent axis scores."""

import json
import logging
import multiprocessing as mp
import os
import sqlite3
import sys
import time
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __name__ == "__mp_main__":
    # The BAM preparation launcher limited its own Numba pool to one thread.
    # Each of the two independent local workers can use the four fit threads.
    os.environ["NUMBA_NUM_THREADS"] = "4"
import numpy as np
import pandas as pd
from numba import njit

base = Path(__file__).resolve().parent
mode = sys.argv[1]
archive = (
    base.parent
    / {
        "dual": "watermelon-genome-unified-dual-20261117",
        "counts": "watermelon-genome-counts-20261122",
        "molecule": "watermelon-molecule-dual-20261122",
    }[mode]
)
out = base / mode / "genomic"
out.mkdir(exist_ok=True)
sys.path.insert(0, str(archive))
import group as adapter

if mode == "molecule":
    import apply_physical

    apply_physical.install()
from barcodecnv.grouping_axis import AxisScore
from barcodecnv.local_clone_evidence import SharedGeneEvidence

from barcodecnv import api
from barcodecnv import grouping_genomic as gg

sys.path.insert(0, str(base.parent / "rbl1-local-eligibility-20261116"))
from factorized_integration import assemble

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
cfg = json.loads(
    (base.parent / "rbl1-molecule-cold-20261121/settings.json").read_text()
)
options = api.GenomicProfileOptions(**cfg["grouping_options"])


@njit(cache=True)
def forward(e, stay, reset, phase, prior, initial):
    k = len(prior)
    f = np.empty((k, 2))
    for j in range(k):
        f[j] = prior[j] * initial
    total = 0.0
    for i in range(len(e)):
        a = b = 0.0
        for j in range(k):
            f[j, 0] *= e[i, j, 0]
            f[j, 1] *= e[i, j, 1]
            a += f[j, 0]
            b += f[j, 1]
        mass = a + b
        if mass < 1e-200:
            return np.nan
        total += np.log(mass)
        if i + 1 < len(e):
            sa = stay[i] / mass
            ra = reset[i] / mass
            for j in range(k):
                u = f[j, 0] * sa + prior[j] * ra * a
                v = f[j, 1] * sa + prior[j] * ra * b
                f[j, 0] = u * phase[i, 0, 0] + v * phase[i, 1, 0]
                f[j, 1] = u * phase[i, 0, 1] + v * phase[i, 1, 1]
    return total


class CachedAxis(AxisScore):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.kernels = tuple(
            np.exp(v)
            for v in (
                self.stay,
                self.reset,
                self.phase,
                self.log_prior,
                self.phase_initial,
            )
        )
        self.recent = OrderedDict()
        self.db = sqlite3.connect(out / "axis-cache.db")
        self.db.execute(
            "create table if not exists scores (members blob primary key,value real not null)"
        )
        self.existing = dict(self.db.execute("select members,value from scores"))
        self.pending = []
        rng = np.random.default_rng(152)
        for size in (1, 2, 9, 26, len(self.emissions)):
            ids = tuple(
                sorted(rng.choice(len(self.emissions), size=size, replace=False))
            )
            x = self.compute(ids)
            y = super().score_members(ids)
            np.testing.assert_allclose(x, y, atol=2e-7, rtol=1e-12)
        logging.info(
            "Validated axis against original log-space forward for five groups of sizes 1 to %d. Active markers %d. Cached scores %d",
            len(self.emissions),
            len(self.active),
            len(self.existing),
        )

    def compute(self, ids):
        group = frozenset(ids)
        best = (
            min(self.recent, key=lambda s: len(s ^ group))
            if self.recent
            else frozenset()
        )
        if best and len(best ^ group) < len(group):
            x = self.recent[best].copy()
            for i in sorted(best - group):
                x -= self.emissions[i]
            for i in sorted(group - best):
                x += self.emissions[i]
        else:
            x = self.emissions[ids[0]].copy()
            for i in ids[1:]:
                x += self.emissions[i]
        self.recent[group] = x
        if len(self.recent) > 10:
            self.recent.popitem(last=False)
        value = forward(np.exp(x), *self.kernels)
        if not np.isfinite(value):
            value = super().score_members(ids)
        return value

    def score_members(self, ids):
        key = bytes(ids)
        if key in self.existing:
            return self.existing[key]
        value = self.compute(ids)
        self.evaluations += 1
        self.existing[key] = value
        self.pending.append((key, value))
        if len(self.pending) == 128:
            self.db.executemany(
                "insert or ignore into scores values (?,?)", self.pending
            )
            self.db.commit()
            self.pending = []
            if len(self.existing) % 2048 == 0:
                logging.info("%d distinct genomic-axis scores", len(self.existing))
        return value


def init_local():
    global worker_local
    result = api.load_result(archive / "result")
    view = adapter.BoundaryGroupingView(result, adapter.build_evidence(result))
    from local_forward import score

    SharedGeneEvidence.assemble = assemble
    SharedGeneEvidence.score = score
    worker_local = SharedGeneEvidence(view, options)


def screen_job(args):
    rid, interval, comparisons, iteration = args
    p = out / f"local-{iteration}-{rid:03}.pkl"
    if p.exists():
        return pd.read_pickle(p)
    frame = SharedGeneEvidence.screen(worker_local, [interval], comparisons)
    if not frame.empty:
        frame["candidate"] = rid
    tmp = p.with_suffix(".partial")
    frame.to_pickle(tmp)
    tmp.replace(p)
    logging.info("Completed local round %d interval %d", iteration, rid + 1)
    return frame


class ParallelLocal(SharedGeneEvidence):
    def screen(self, intervals, comparisons):
        global worker_local
        worker_local = self
        self.iteration = getattr(self, "iteration", 0) + 1
        jobs = [(i, it, comparisons, self.iteration) for i, it in enumerate(intervals)]
        jobs.sort(key=lambda a: a[1][1] - a[1][0], reverse=True)
        # At most two simultaneous quadrature tensors per cohort.
        with ProcessPoolExecutor(
            2, mp_context=mp.get_context("spawn"), initializer=init_local
        ) as p:
            frames = dict(zip([j[0] for j in jobs], p.map(screen_job, jobs)))
        return pd.concat([frames[i] for i in range(len(intervals))], ignore_index=True)


def main():
    start = time.monotonic()
    result = api.load_result(archive / "result")
    view = adapter.BoundaryGroupingView(result, adapter.build_evidence(result))
    selected = view.region_mask("all")
    assert (
        cfg["event_selection"] is None
        and options.local_region_filter == "all"
        and cfg["global_region_filter"] == "all"
    )
    gg.AxisScore = CachedAxis
    gg.SharedGeneEvidence = ParallelLocal
    SharedGeneEvidence.assemble = assemble
    groups, meta = gg.group_genomic(view, selected, options)
    pd.DataFrame({"barcode": result.barcodes, "group": groups}).to_csv(
        out / "groups.tsv", sep="\t", index=False
    )
    adapter.write_json(
        out / "raw-fit.json", dict(groups=groups, metadata=meta, options=vars(options))
    )
    adapter.write_json(
        out / "summary.json",
        dict(
            groups=len(set(groups)),
            segments=len(result.segments),
            markers=int(selected.sum()),
            local_status=meta["local_status"],
            search_budget_exhausted=meta["search_budget_exhausted"],
            seconds=time.monotonic() - start,
        ),
    )


if __name__ == "__main__":
    main()
