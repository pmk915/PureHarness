import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from scripts.m351 import ROOT, archive, controls, profile

RESULTS = Path("benchmarks/results")


def test_archive_observation_is_offline_and_reproducible(monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("executed"))
    data = archive()
    assert data == json.loads((RESULTS / "m351-archive.json").read_text())
    assert data["summary"]["failed"] == {
        "runs": 14, "any_span": 14, "prefix": {"2": 8, "3": 8, "4": 8},
        "before_edit": {"2": 14, "3": 13, "4": 13},
    }
    assert data["summary"]["passed"]["runs"] == 24
    assert data["summary"]["passed"]["any_span"] == 3
    assert not any(data["summary"]["passed"]["before_edit"].values())
    failed = [r for r in data["cases"] if not r["passed"]]
    assert Counter(r["before_edit"]["2"] for r in failed) == {3: 2, 4: 10, 5: 1, 6: 1}
    assert all(r["first_boundary_kind"] == "run_command" for r in failed if r["prefix"]["2"] is None)


@pytest.mark.skipif(os.open not in os.supports_dir_fd or os.scandir not in os.supports_fd,
                    reason="requires descriptor-relative traversal")
def test_fixed_controls_compare_advice_without_changing_actions():
    workspace = ROOT / "workspace"
    before = {p.name: p.read_bytes() for p in workspace.iterdir()}
    rows = controls()
    assert before == {p.name: p.read_bytes() for p in workspace.iterdir()}
    assert rows == json.loads((RESULTS / "m351-controls.json").read_text())
    assert "CURRENT.md" not in json.dumps(rows)
    cases = {}
    for baseline, enabled in zip(rows[::2], rows[1::2], strict=True):
        assert baseline == dict(enabled, arm="baseline", advisory_steps=[])
        cases[enabled["scenario"]] = enabled
    assert len(cases) == 9
    loop = cases["four_bursts"]
    assert (loop["repeats"], loop["spans"], loop["tool_errors"]) == (13, 4, 1)
    assert loop["advisory_steps"] == [3]
    assert not loop["passed"]
    assert cases["delayed_edit"]["passed"]
    assert cases["delayed_edit"]["prefix"] == {"2": 3, "3": None, "4": None}
    assert cases["post_check"]["advisory_steps"] == [23]
    assert cases["post_check"]["before_edit"]["2"] is None
    assert cases["last_chance"]["prefix"]["2"] == 3
    for name in ("one_batch", "alternate", "migration", "last_chance"):
        assert not cases[name]["advisory_steps"]
    for name in ("command_first", "error_first"):
        assert cases[name]["before_edit"]["2"] == 4
        assert cases[name]["prefix"]["2"] is None
    command = cases["command_first"]
    assert command["passed"] and command["first_edit"] is None
    assert command["changed_commands"] == 1


def test_candidates_do_not_depend_on_future_actions_or_oracle():
    timeline = [dict(step=0, tool="read_file", error=False)]
    for step in (1, 2):
        timeline.append(dict(step=step, tool="read_file", error=False,
                             repeat_of=step - 1, unchanged=True))
    facts = dict(unpaired_calls=0, timeline=timeline)
    assert profile(facts)["before_edit"]["2"] == 3
    timeline.append(dict(step=3, tool="apply_patch", error=False))
    assert profile(facts)["before_edit"]["2"] == 3
    timeline[2]["unchanged"] = False
    assert profile(facts)["before_edit"]["2"] is None
    with pytest.raises(ValueError, match="Incomplete"):
        profile(dict(facts, unpaired_calls=1))


def test_read_repeats_cannot_cross_command_or_step_gap():
    events = [dict(step=0, tool="read_file", error=False),
              dict(step=1, tool="run_command", verification=True, exit_code=0, error=False),
              dict(step=2, tool="read_file", error=False, repeat_of=0, unchanged=True),
              dict(step=3, tool="read_file", error=False, repeat_of=2, unchanged=True)]
    facts = dict(timeline=events, unpaired_calls=0)
    assert profile(facts)["before_edit"]["2"] is None
    events.pop(1)
    events[-1]["repeat_of"] = 1
    assert profile(facts)["before_edit"]["2"] is None
