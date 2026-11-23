"""Rebuild the molecule-aware baseline from a prepared dual input with read patterns."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from watermelon_day7.replay import export_source, file_digest

HERE = Path(__file__).resolve().parent
PREP = HERE / "molecule_dual"
SOURCE = "6adcd825f1db155a697d55d13236edfc4097ded7"
INPUTS = {
    "rbl1": (
        "rbl1-five-baseline-20261120/physical/prepared.h5",
        HERE / "rbl1_molecule/molecule-settings.json",
    ),
    "watermelon": (
        "watermelon-molecule-dual-20261122/matched-sites.h5",
        HERE / "watermelon_day7/molecule-settings.json",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=INPUTS)
    parser.add_argument("output", type=Path, help="new directory for this run")
    parser.add_argument("--archives", type=Path, default=Path("benchmarks/results"))
    parser.add_argument(
        "--prepared",
        type=Path,
        help="prepared input with the matched SNP axis and physical catalogue",
    )
    parser.add_argument(
        "--through", choices=("preprocessing", "grouping"), default="grouping"
    )
    args = parser.parse_args()
    input_name, settings = INPUTS[args.cohort]
    prepared = (args.prepared or args.archives / input_name).resolve(strict=True)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    export_source(out / "source", SOURCE)
    cfg = json.loads(settings.read_text())
    cfg["prepared"] = str(prepared)
    (out / "input-settings.json").write_text(json.dumps(cfg, indent=2))
    for src, dest in [
        (PREP / name, name)
        for name in ("make_input.py", "physical_phase.py", "run_cold.py", "domains.py")
    ] + [
        (PREP / "dual_adapter.py", "adapter.py"),
        (PREP / "apply_physical.py", "apply_physical.py"),
    ]:
        shutil.copy2(src, out / dest)
    env = dict(
        os.environ,
        PYTHONPATH=str(out / "source"),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    for script in ("make_input.py", "physical_phase.py"):
        subprocess.run([sys.executable, str(out / script)], env=env, check=True)
    provenance = {
        "package_commit": SOURCE,
        "input": str(prepared),
        "input_sha256": file_digest(prepared),
        "settings_sha256": file_digest(settings),
        "phase_sha256": file_digest(out / "physical-transitions.npy"),
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    if args.through == "grouping":
        subprocess.run([sys.executable, str(out / "run_cold.py")], env=env, check=True)

        if args.cohort == "rbl1":
            # Review labels are opened only after the genomic fit has been saved.
            shutil.copy2(
                HERE / "rbl1_molecule/barcode-aliases.tsv",
                out / "membership-comparison.tsv",
            )
            working = dict(
                os.environ,
                PYTHONPATH=str(HERE.parents[2] / "src"),
                OPENBLAS_NUM_THREADS="1",
            )
            subprocess.run(
                [
                    sys.executable,
                    str(HERE.parent / "check_dual_baseline.py"),
                    str(out),
                    str(out / "strict-constraints"),
                    "--fresh",
                    "--annotation",
                    str(HERE.parents[2] / ".preprocessing/resources/genes"),
                ],
                env=working,
                check=True,
            )


if __name__ == "__main__":
    main()
