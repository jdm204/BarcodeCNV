"""Historical execution must use its source pin and reject changed scripts."""

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def pinned_runner(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "historical_runner", Path(__file__).parents[1] / "scripts/run_historical.py"
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    package = tmp_path / "src/barcodecnv"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('VERSION = "pinned"\n')
    for file in ("pyproject.toml", "uv.lock"):
        (tmp_path / file).write_text("")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    git("add", "src", "pyproject.toml", "uv.lock")
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.org",
        "-c",
        "core.hooksPath=/dev/null",
        "commit",
        "-qm",
        "fixture",
    )
    commit = git("rev-parse", "HEAD")
    # A dirty checkout and inherited PYTHONPATH must not override the pinned source.
    (package / "__init__.py").write_text('VERSION = "wrong checkout"\n')
    script = tmp_path / "experiment.py"
    script.write_text("""from barcodecnv import VERSION
import os
import subprocess
import sys
assert VERSION == "pinned"
assert os.environ["BARCODECNV_HISTORICAL_COMMIT"] == sys.argv[1]
subprocess.run([sys.executable, "-c", "from barcodecnv import VERSION; assert VERSION == 'pinned'"], check=True)
""")
    manifest = tmp_path / "pins.json"
    manifest.write_text(
        json.dumps(
            {
                "experiments": {
                    "test": {
                        "script": "experiment.py",
                        "commit": commit,
                        "script_sha256": hashlib.sha256(
                            script.read_bytes()
                        ).hexdigest(),
                    }
                }
            }
        )
    )
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "MANIFEST", manifest)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "src"))
    monkeypatch.setattr(sys, "argv", ["run_historical.py", "test", commit])
    return runner, script


def test_historical_source_overrides_checkout_and_reaches_children(pinned_runner):
    runner, _ = pinned_runner
    assert runner.main() == 0


def test_changed_historical_script_is_rejected(pinned_runner):
    runner, script = pinned_runner
    script.write_text('raise RuntimeError("must never execute")\n')
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code == 2
