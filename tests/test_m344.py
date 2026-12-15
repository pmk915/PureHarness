import json
from pathlib import Path

import pytest

from pureharness.messages import Message, ToolResult
from scripts.m344 import ViewMeter, report


def saved():
    return json.loads(Path("benchmarks/results/m344-live.json").read_text())


def test_paired_pilot_recomputes_offline_and_preserves_missing_usage():
    data = saved()
    assert report(data["cases"]) == data
    for arm, metrics in data["totals"].items():
        assert metrics["total_tokens"] == metrics["input_tokens"] + metrics["output_tokens"]
        assert metrics["completed_but_failed"] <= metrics["completed"]
        if arm == "baseline":
            assert metrics["requests_with_view"] == 0
    data["cases"][0]["usage"]["output_tokens"] = None
    assert report(data["cases"])["totals"]["baseline"]["total_tokens"] is None


def test_invalid_comparisons_are_rejected():
    rows = saved()["cases"]
    with pytest.raises(ValueError):
        report(rows[:-1])
    with pytest.raises(ValueError, match="settings"):
        report(rows[::-1])
    rows[0]["statuses"] = {"fresh": 1}
    with pytest.raises(ValueError, match="Baseline"):
        report(rows)
    rows[0]["usage"]["attempts"] = 999
    with pytest.raises(ValueError, match="attempt"):
        report(rows)


def test_view_measurement_excludes_tool_results_and_user_text():
    class Script:
        def generate(self, messages, tools):
            return Message("assistant", "done")

    meter = ViewMeter(Script())
    text = "[PureHarness Latest Verification] run_command #1 call_id=private status=stale"
    meter.generate([Message("user", text), ToolResult("read_file", text)], [])
    assert meter.view_tokens == 0
    meter.generate([Message("system", text)], [])
    assert meter.statuses == {"stale": 1}
    assert meter.view_tokens > 0
    assert "private" not in json.dumps(meter.statuses)
