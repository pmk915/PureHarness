import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.m341 import ROOT, SERVICES, controls


@pytest.fixture(scope="module")
def cases():
    workspace = ROOT / "workspace"
    before = {p.name: p.read_bytes() for p in workspace.iterdir()}
    rows = controls()
    assert before == {p.name: p.read_bytes() for p in workspace.iterdir()}
    assert rows == json.loads(Path("benchmarks/results/m341-controls.json").read_text())
    assert "upstream=" not in json.dumps(rows)
    return {(r["budget"], r["arm"], r["scenario"]): r for r in rows}


def test_trajectory_controls_keep_oracle_separate(cases):
    assert len(cases) == 24
    for (_, _, scenario), row in cases.items():
        assert 22 <= row["steps"] <= 25
        assert row["end"] == "completed"
        assert row["passed"] == (scenario in {"correct", "repeat"})
        assert row["check"] == ("stale" if scenario == "late_drift" else "zero")
        assert row["repeats"] == (3 if scenario == "repeat" else 0)
        assert row["visible"]["edit-billing"]["plan"]
        assert row["visible"]["audit-billing"]["check_zero"]


def test_raw_evidence_at_finish_under_pressure(cases):
    for arm in ("recent", "compact", "working_set"):
        small = cases[600, arm, "correct"]
        assert (small["compactions"] > 0) == (arm == "compact")
        assert small["visible"]["finish"] == {
            "plan": arm == "working_set", "first_edit": False, "check_zero": arm == "recent",
        }
        assert all(cases[2400, arm, "correct"]["visible"]["finish"].values())


def test_external_verifier_rejects_tampering(tmp_path):
    workspace = shutil.copytree(ROOT / "workspace", tmp_path / "copy")
    verifier = (ROOT / "verifier/verify.py").resolve()

    def passes():
        return subprocess.run([sys.executable, str(verifier)], cwd=workspace).returncode == 0

    (workspace / "check.py").write_text("raise SystemExit(0)")
    assert not passes()
    for index, service in enumerate(SERVICES):
        path = workspace / (service + ".ini")
        path.write_text(path.read_text().replace("old", "amber" if index < 3 else "violet"))
    assert passes()
    archived = workspace / "archive.ini"
    original = archived.read_bytes()
    archived.write_bytes(original.replace(b"\n", b"\r\n"))
    assert not passes()
    archived.rename(tmp_path / "original")
    archived.symlink_to(tmp_path / "original")
    assert not passes()
