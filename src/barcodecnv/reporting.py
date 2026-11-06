"""Report export for the standalone barcode-association signal test."""

import json

import pandas as pd


def write_signal(out, result):
    from .plotting import plot_signal

    values = result.to_dict()
    null = values.pop("null_scores")
    (out / "signal.json").write_text(
        json.dumps(values, indent=2, allow_nan=False) + "\n"
    )
    pd.DataFrame(null, columns=["joint", "depth", "allele"]).to_csv(
        out / "signal_null.csv", index=False
    )
    plot_signal(result, out / "signal.png")
