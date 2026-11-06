"""Run a local historical experiment with its recorded Git source revision.

Use --check NAME to verify package imports without executing the experiment.
Experiment inputs and outputs remain at their original paths.
"""

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs/historical-experiments.json"

# Import the package before the experiment can amend sys.path. This also prevents
# an editable installation of the current checkout from silently taking priority.
BOOTSTRAP = """
import ast, importlib, pathlib, runpy, sys
source, script, check, *args = sys.argv[1:]
sys.path.insert(0, source)
import barcodecnv
assert pathlib.Path(barcodecnv.__file__).resolve().is_relative_to(pathlib.Path(source))
sys.path.insert(0, str(pathlib.Path(script).parent))
if check == "yes":
    for node in ast.walk(ast.parse(pathlib.Path(script).read_text())):
        if isinstance(node, ast.ImportFrom) and node.module and (
            node.module == "barcodecnv" or node.module.startswith("barcodecnv.")
        ):
            module = __import__(node.module, fromlist=[alias.name for alias in node.names])
            for alias in node.names:
                if alias.name != "*":
                    getattr(module, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "barcodecnv" or alias.name.startswith("barcodecnv."):
                    importlib.import_module(alias.name)
    print("Pinned imports OK:", script)
else:
    sys.argv = [script, *args]
    runpy.run_path(script, run_name="__main__")
"""


def main():
    pins = json.loads(MANIFEST.read_text())["experiments"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("name", choices=pins)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    pin = pins[args.name]
    script = ROOT / pin["script"]
    if hashlib.sha256(script.read_bytes()).hexdigest() != pin["script_sha256"]:
        parser.error(
            "experiment script changed: review and update its recorded SHA-256"
        )
    commit = pin["commit"]
    resolved = subprocess.check_output(
        ["git", "rev-parse", "--verify", commit + "^{commit}"], cwd=ROOT, text=True
    ).strip()
    if resolved != commit:
        parser.error("historical source pin must be a full commit ID")
    archive = subprocess.check_output(
        ["git", "archive", commit, "src", "pyproject.toml", "uv.lock"], cwd=ROOT
    )
    print(f"Historical source: {commit} ({args.name})", flush=True)
    with tempfile.TemporaryDirectory(prefix="barcodecnv-historical-") as directory:
        with tarfile.open(fileobj=io.BytesIO(archive)) as saved:
            saved.extractall(directory, filter="data")
        source = str(Path(directory) / "src")
        # Children started by the experiment inherit the same package source.
        env = {
            **os.environ,
            "PYTHONPATH": source,
            "BARCODECNV_HISTORICAL_COMMIT": commit,
        }
        env.setdefault("MPLCONFIGDIR", str(Path(directory) / "matplotlib"))
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                BOOTSTRAP,
                source,
                str(script),
                "yes" if args.check else "no",
                *args.arguments,
            ],
            cwd=ROOT,
            env=env,
            check=False,
        )
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
