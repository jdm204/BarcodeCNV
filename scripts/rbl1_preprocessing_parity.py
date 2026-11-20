"""Compare the full RBL1 HDF5 payload before and after physical phasing."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from barcodecnv.ploidy import PloidyEstimate


def datasets(file):
    names = set()

    def visit(path, obj):
        if isinstance(obj, h5py.Dataset):
            names.add(path)

    file.visititems(visit)
    return names


def compare(left, right, *, history):
    paths = datasets(left)
    new = datasets(right)
    sidecar = "allele_evidence/read_patterns"
    if not history:
        assert new - paths == {sidecar} and right[sidecar].size > 0
        new.remove(sidecar)
    assert paths == new
    for path in paths:
        a, b = left[path], right[path]
        if path == "preparation_provenance" or (history and path.startswith("ploidy/")):
            continue
        assert a.dtype == b.dtype and a.shape == b.shape, path
        np.testing.assert_array_equal(a[()], b[()], err_msg=path)

    # Sparse matrix shapes and cell IDs can also be stored as attributes.
    def attrs(path, obj):
        other = right[path]
        for k in set(obj.attrs) | set(other.attrs):
            if history and path == "allele_evidence" and k == "schema":
                continue
            np.testing.assert_array_equal(
                obj.attrs[k], other.attrs[k], err_msg=f"{path}/{k}"
            )

    left.visititems(attrs)
    return len(paths)


def ploidy(file):
    def table(name):
        return pd.DataFrame(json.loads(file["ploidy/" + name][()])["data"])

    return PloidyEstimate(
        table("observations"), table("bins"), json.loads(file["ploidy/metadata"][()])
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    with (
        h5py.File(
            a.results / "rbl1-genome-include-dual-20261117/result/prepared.h5"
        ) as historical,
        h5py.File(a.output / "default/prepared.h5") as default,
        h5py.File(a.output / "physical/prepared.h5") as physical,
    ):
        compare(historical, default, history=True)
        n = compare(default, physical, history=False)
        p_old, p_new = ploidy(historical), ploidy(default)
        assert p_old.suggested_ploidy == p_new.suggested_ploidy == 2
        report = dict(
            common_datasets=n,
            read_pattern_bytes=physical["allele_evidence/read_patterns"].size,
            baseline_ploidy=p_new.suggested_ploidy,
            historical_votes=p_old.votes,
            rebuilt_votes=p_new.votes,
        )
    (a.output / "preprocessing-parity.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(report)


if __name__ == "__main__":
    main()
