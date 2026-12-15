import json
from pathlib import Path

import pytest

from pureharness.messages import Message, ToolResult
from scripts.m342 import COMPACT, STATE, evidence, report, windows


@pytest.fixture(scope="module")
def cases():
    rows = report()
    assert rows == json.loads(Path("benchmarks/results/m342-evidence.json").read_text())
    assert sum(r["steps"] for r in rows) == 558
    assert "upstream=" not in json.dumps(rows)
    return {(r["budget"], r["arm"], r["scenario"]): r for r in rows}


def test_request_windows_distinguish_path_action_and_content(cases):
    assert len(cases) == 24
    for (budget, arm, scenario), row in cases.items():
        w = row["windows"]
        end = row["steps"]
        assert w["plan.state_path"] == [[2, end]]
        assert w["edit.state_path"] == [[5, end]]
        assert w["edit.state_action"] == [[5, min(24, end)]]
        assert w["edit.patch"] == w["edit.raw"]
        assert w["check.raw_zero"] == w["check.raw_command"]
        assert w["check.state_zero"] == [[16, end]]
        if budget == 2400:
            assert w["plan.raw"] == [[2, end]]
            assert w["check.raw_zero"] == [[16, end]]
        elif arm == "compact":
            assert w["plan.raw"] == [[2, 6]]
            assert w["plan.compact_path"] == [[7, 15]]
            assert w["edit.compact"] == [[8, 18]]
            assert w["check.compact_zero"] == [[19, end]]
        elif arm == "working_set":
            assert w["plan.raw"] == [[2, end]]
            assert w["check.raw_zero"] == [[16, 21]]
        else:
            assert w["plan.raw"] == [[2, 9]]
            assert w["check.raw_zero"] == [[16, end]]


def test_audit_evidence_is_independent_of_historical_zero(cases):
    for (_, _, scenario), row in cases.items():
        w = row["windows"]
        if scenario == "wrong_route":
            assert w["media.audit_wrong"] == [[22, 22]]
            assert not w["media.audit_expected"]
            assert row["check"] == "zero" and not row["passed"]
        else:
            assert w["media.audit_expected"] == [[22, row["steps"]]]
            assert not w["media.audit_wrong"]
        if scenario == "late_drift":
            assert w["drift.state_action"] == [[24, 24]]
            assert row["check"] == "stale" and not row["passed"]
        else:
            assert not w["drift.state_action"]


def test_only_fixture_evidence_counts():
    state = Message("system", STATE + "\n\nFiles read:\n- CURRENT.md\n\nFiles modified:\n- (none)"
                    "\n\nRecent completed actions:\n- run_command (call_id=check) exit_code=10")
    messages = [
        state,
        Message("user", COMPACT + "- run_command python3 check.py -> verification exit_code=0"),
        ToolResult("read_file", "partial", "plan"),
        ToolResult("run_command", "ok", "check", is_error=True, exit_code=0),
    ]
    assert [k for k, v in evidence(messages, "full").items() if v] == ["plan.state_path"]
    with pytest.raises(ValueError, match="one derived"):
        evidence(messages[1:], "full")


def test_disjoint_ranges_are_preserved():
    assert windows([{"fact": v} for v in (False, True, True, False, True)]) == {
        "fact": [[2, 3], [5, 5]],
    }
