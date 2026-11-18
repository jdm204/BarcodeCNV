"""Integration checks for the resumable whole-cohort benchmark runner."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

RUNNER = Path(__file__).resolve().parents[1] / "benchmarks/validate_genome_cohort.py"
spec = importlib.util.spec_from_file_location("genome_validation", RUNNER)
validation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)


def test_memberships_ignore_label_names_and_handle_unassigned(tmp_path):
    old, new = tmp_path / "old.tsv", tmp_path / "new.tsv"
    old.write_text("barcode\tclone\na\tX\nb\tX\nc\tY\nd\t0\n")
    new.write_text("barcode\tgroup\nc\t1\na\t2\nd\t0\nb\t2\n")
    assert validation.compare_groups(new, old, "clone")["identical_memberships"]
    new.write_text("barcode\tgroup\nc\t1\na\t1\nd\t2\nb\t2\n")
    result = validation.compare_groups(new, old, "clone")
    assert result["split_pairs"] == result["merged_pairs"] == 1
    assert result["changed_assignment_status"] == ["d"]
    assert not result["identical_memberships"]
    new.write_text("barcode\tgroup\na\t1\nb\t2\n")
    with pytest.raises(ValueError, match="barcode sets"):
        validation.compare_groups(new, old, "clone")


def test_catalogue_comparison_respects_gaps_and_phase_symmetry(monkeypatch):
    monkeypatch.syspath_prepend(str(RUNNER.parent))
    import pandas as pd
    from compare_native_calls import (
        core_labels,
        cut_rows,
        full_span_comparison,
        partition,
    )

    from barcodecnv import Grid, api

    model = api.HaplotypeCNModel1()
    grid = Grid(("chr1",) * 5, [10, 20, 30, 40, 50], [10, 20, 30, 40, 50])
    annotation = pd.DataFrame(
        {
            "gene": ["part", "right", "flank"],
            "chromosome": ["chr1"] * 3,
            "start": [25, 30, 8],
            "end": [32, 39, 10],
        }
    )
    spans = full_span_comparison(
        annotation,
        grid,
        "chr1",
        9,
        50,
        [(0, 1, "left"), (2, 4, "right")],
        [(0, 1, "left"), (3, 4, "right")],
        [(9, 50)],
    ).set_index("gene")
    assert spans.loc["part", "native_segment"] == ""
    assert (
        spans.loc["right", "native_segment"] == "right"
        and spans.loc["right", "catalogue_segment"] == ""
    )
    assert not spans.loc["flank", "within_both_assessments"]
    states = [(s.h1, s.h2) for s in model.states]
    p = np.zeros((1, 3, len(states)))
    p[:, :, states.index((2, 1))] = 0.35
    p[:, :, states.index((1, 2))] = 0.25
    p[:, :, states.index((1, 1))] = 0.40
    segments, calls, gaps = partition(
        "new", [0, 2, 4], [0, 2, 3], p, grid, model, ["A"]
    )
    assert [c["state"] for c in calls] == ["2+1", "2+1"]
    assert calls[0]["support"] == pytest.approx(0.60)
    assert gaps == [(30, 49)]
    assert list(core_labels(np.arange(5), segments)) == [
        "new.S001",
        "new.S001",
        "new.S001",
        "",
        "new.S002",
    ]
    other = [(35, 45), (66, 70)]
    support = [(9, 49), (60, 80)]
    rows = list(cut_rows("new", [(30, 49), (49, 60), (61, 62)], other, support))
    assert [row["separation_bp"] for row in rows] == [0, None, 4]


def test_independent_domains_checkpoint_and_resume_after_failure(tmp_path):
    bench = tmp_path / "benchmarks"
    run = bench / "results" / validation.RUNS["rbl1-counts"]
    run.mkdir(parents=True)
    (tmp_path / "src/barcodecnv").mkdir(parents=True)
    (bench / RUNNER.name).write_bytes(RUNNER.read_bytes())
    (run / "domains.tsv").write_text(
        "name\tchrom\tstart\tend\tmarkers\nD2\t2\t1\t9\t2\nD1\t1\t1\t9\t1\n"
    )
    reference, column = validation.comparison_reference(run, "rbl1-counts")
    assert column == "group"
    reference.parent.mkdir()
    reference.write_text("barcode\tgroup\na\t5\nb\t8\n")
    trigger = tmp_path / "fail_once"
    trigger.touch()
    (bench / validation.SCRIPTS[0]).write_text(
        "import json, sys\nfrom pathlib import Path\n"
        "out = Path(sys.argv[sys.argv.index('--out') + 1])\nout.mkdir()\n"
        f"with Path({str(tmp_path / 'attempt-order')!r}).open('a') as f: print(sys.argv[2], file=f)\n"
        f"failed = sys.argv[2] == '1' and Path({str(trigger)!r}).exists()\n"
        "summary = dict(status='failed' if failed else 'complete', converged=True, error='test failure' if failed else None)\n"
        "(out / 'summary.json').write_text(json.dumps(summary))\nsys.exit(int(failed))\n"
    )
    (bench / validation.SCRIPTS[1]).write_text(
        "import json, sys\nfrom pathlib import Path\n"
        "out = Path(sys.argv[1])\nout.mkdir()\n"
        "assert [Path(s).name for s in sys.argv[2:4]] == ['D2', 'D1']\n"
        "assert '--common-clone-start' in sys.argv\n"
        "(out / 'summary.json').write_text(json.dumps(dict(status='complete', converged=True, groups=2)))\n"
        "(out / 'groups.tsv').write_text('barcode\\tgroup\\nb\\t1\\na\\t2\\n')\n"
    )
    out = tmp_path / "output"
    command = [
        sys.executable,
        str(bench / RUNNER.name),
        "rbl1-counts",
        str(out),
        "--first-domain",
        "D2",
        "--common-clone-start",
    ]
    subprocess.run([*command, "--prepare-only"], check=True)
    assert json.loads((out / "progress.json").read_text())["status"] == "prepared"
    assert not (tmp_path / "attempt-order").exists()
    assert subprocess.run(command, capture_output=True).returncode != 0
    assert (tmp_path / "attempt-order").read_text().splitlines() == ["2", "1"]
    state = json.loads((out / "progress.json").read_text())
    assert state["complete_domains"] == ["D2"]
    assert state["active_attempts"] == {}
    assert state["failed_domains"]["D1"]["worker_error"] == "test failure"
    assert not (out / "grouping").exists()
    assert (Path(state["failed_domains"]["D1"]["attempt"]) / "run.log").exists()
    prior = (out / "D2/summary.json").stat().st_mtime_ns
    trigger.unlink()
    helper = [*command, "--precompute-domain", "D1"]
    with subprocess.Popen(helper) as first, subprocess.Popen(helper) as second:
        assert first.wait(timeout=30) == second.wait(timeout=30) == 0
    assert json.loads((out / "progress.json").read_text()) == state
    prepared = (out / ".prefetch/D1/summary.json").stat().st_mtime_ns
    assert not (out / "D1").exists()
    subprocess.run(command, check=True)
    assert (out / "D1/summary.json").stat().st_mtime_ns == prepared
    assert (tmp_path / "attempt-order").read_text().splitlines() == ["2", "1", "1"]
    assert (out / "D2/summary.json").stat().st_mtime_ns == prior
    state = json.loads((out / "progress.json").read_text())
    assert state["status"] == "complete" and state["converged"]
    result = out / "membership-comparison.json"
    assert json.loads(result.read_text())["identical_memberships"]
    original = result.read_bytes()
    subprocess.run([*command, "--compare-only"], check=True)
    assert result.read_bytes() == original


@pytest.mark.parametrize("reference", [[0.2, 0.0, 0.1], [0.0, 0.0, 0.0]])
def test_rescued_gene_bridges_catalogue_gap(tmp_path, reference):
    import numpy as np
    import pandas as pd
    from test_reference_depth import _make_counts_bundle

    from barcodecnv.bundle import write_bundle

    # End markers are 8 Mb apart. A measured zero-reference gene midway
    # changes the eligible grid from two historical domains to one.
    prepared = _make_counts_bundle(
        np.array([[2, 3, 2], [2, 7, 1]]), reference, [100, 100], spacing=4_000_000
    )
    discovery = tmp_path / "discovery"
    discovery.mkdir()
    write_bundle(discovery / "prepared.h5", prepared.bundle)
    (tmp_path / "prepared.json").write_text(json.dumps(dict(source=str(tmp_path))))
    (tmp_path / "domains.tsv").write_text(
        "name\tchrom\tstart\tend\tmarkers\nD1\tchr1\t3999999\t4001000\t1\n"
        "D2\tchr1\t11999999\t12001000\t1\n"
    )
    out = tmp_path / "full"
    out.mkdir()
    subprocess.run(
        [
            sys.executable,
            str(RUNNER.with_name("prepare_genome_domains.py")),
            str(tmp_path),
            str(out),
        ],
        check=True,
    )
    audit = json.loads((out / "domain-coverage.json").read_text())
    assert audit["native_domains"] == 1 and audit["catalogue_domains"] == 2
    assert audit["outside_catalogue_genes_by_chromosome"] == {"chr1": 1}
    assert audit["eligible_markers"] == 3
    assert pd.read_csv(out / "domains.tsv", sep="\t").to_dict("records") == [
        dict(name="N001", chrom="chr1", start=3999999, end=12001000, markers=3)
    ]
