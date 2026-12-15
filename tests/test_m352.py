import json
import os
from pathlib import Path

import pytest

from scripts.m352 import ROOT, controls


@pytest.mark.skipif(os.open not in os.supports_dir_fd or os.scandir not in os.supports_fd,
                    reason="requires descriptor-relative traversal")
def test_phase_at_advisory_delivery_matches_m351_controls():
    workspace = ROOT / "workspace"
    before = {p.name: p.read_bytes() for p in workspace.iterdir()}
    rows = controls()
    assert before == {p.name: p.read_bytes() for p in workspace.iterdir()}
    assert rows == json.loads(Path("benchmarks/results/m352-phases.json").read_text())
    cases = {r["scenario"]: r for r in rows}
    assert len(cases) == 9
    assert cases["four_bursts"]["advisories"] == [dict(step=3, phase="exploration")]
    assert cases["delayed_edit"]["advisories"] == [dict(step=3, phase="exploration")]
    assert cases["post_check"]["advisories"] == [dict(step=23, phase="post_check")]
    command = cases["command_first"]
    assert command["advisories"] == [dict(step=4, phase="workspace_changed")]
    assert command["edits"] == 0 and command["changed_intervals"] == 1
    assert command["final_phase"] == "post_check"
    assert not cases["last_chance"]["advisories"]
    assert "CURRENT.md" not in json.dumps(rows)
