"""Time a complete native run on local Watermelon data. Validate outside the timer."""

import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
from check_counts import FINAL, check_outputs, inputs, run_native

from barcodecnv.prep.measured_alleles import MeasuredAlleles
from barcodecnv.prep.molecule_counting import collapse_molecule_counts

# Reference results computed with the original release01 checkpoints.
RELEASE01 = {
    "day0": "410727f55235d82c3b3ac826e4b6b8d2458126e77371de816b4f56dce1d2c41f",
    "day3": "4e575db9c41d7815556d637db2fdddba7a88fba17e75b182b14a4e0166804894",
}


def molecule_digest(h1, h2, links, audit):
    """Canonical sparse counts, physical links and audit for the release01 samples."""
    digest = hashlib.sha256()
    for matrix in (h1, h2):
        for arr in (matrix.shape, matrix.indptr, matrix.indices, matrix.data):
            digest.update(np.asarray(arr, dtype="<i8").tobytes())
    digest.update(json.dumps([sorted(links.items()), audit], sort_keys=True).encode())
    return digest.hexdigest()


def trial(day, jobs, repeat):
    bam, cells, panel, reference = inputs(day)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "output"
        usage = Path(tmp) / "usage"
        load = os.getloadavg()[0]
        start = time.monotonic()
        run_native(bam, cells, panel, out, jobs, time_file=usage)
        elapsed = time.monotonic() - start
        rss, user, system = usage.read_text().split()
        size = sum((out / name).stat().st_size for name in FINAL)
        order = cells.read_text().splitlines()
        start = time.monotonic()
        data = MeasuredAlleles.from_native(out, cell_ids=order)
        read = time.monotonic() - start
        phase = data.derive(cells.parent / "checkpoints/combined-phasing/phased.vcf.gz")
        start = time.monotonic()
        actual = collapse_molecule_counts(data, phase)
        collapse = time.monotonic() - start
        del data
        check_outputs(out, reference)
        if molecule_digest(*actual) != RELEASE01[day]:
            raise ValueError("molecule counts, links or audit differ")
    return dict(
        day=day,
        round=repeat,
        jobs=jobs,
        load=load,
        mode="binary",
        total=elapsed,
        read=read,
        count_and_read=elapsed + read,
        collapse=collapse,
        checkpoint_bytes=size,
        cpu=float(user) + float(system),
        pool_kib=int(rss),
        checked_final_files=len(FINAL),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--days", nargs="+", choices=["day0", "day3"], default=["day0", "day3"]
    )
    parser.add_argument("--jobs", type=int, default=7)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.jobs < 1 or args.rounds < 1:
        parser.error("jobs and rounds must be positive")
    for day in args.days:
        for path in inputs(day)[:3]:
            with path.open("rb") as f:
                while f.read(8 << 20):
                    pass
    for repeat in range(1, args.rounds + 1):
        for day in args.days:
            print(json.dumps(trial(day, args.jobs, repeat)), flush=True)


if __name__ == "__main__":
    main()
