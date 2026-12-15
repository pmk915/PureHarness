import json
from pathlib import Path

import pytest

from pureharness.messages import Message, ToolCall
from pureharness.model import ModelUsage
from scripts.m31_controls import Script
from scripts.m354 import ARMS, REPAIR, PilotModel, report, run_case


def saved():
    return json.loads(Path("benchmarks/results/m354-live.json").read_text())


@pytest.mark.parametrize("arm", ARMS)
def test_matched_reads_are_real_but_not_billed_or_counted_as_model_repeats(arm):
    path = REPAIR / "workspace/pipeline.py"
    original = path.read_bytes()
    model = Script([
        [ToolCall("read_file", {"path": "SPEC.md"}, "again")],
        Message("assistant", "done"),
    ])
    model.last_usage = ModelUsage(input_tokens=120, cached_input_tokens=90, output_tokens=15)
    row = run_case(REPAIR, arm, 10, 3, model, docker=False)
    assert row["responses"][0]["hint"] == (None if arm == "off" else arm)
    assert row["responses"][0]["actions"] == ["read"]
    assert row["responses"][1]["actions"] == ["answer"]
    assert row["read_repeats"] == 1 and row["repeats"] == 3
    assert row["usage"] == dict(attempts=2, input_tokens=240, cached_input_tokens=180, output_tokens=30)
    assert not row["passed"] and row["end"] == "completed"
    assert path.read_bytes() == original


def test_meter_excludes_arguments_and_untrusted_text():
    message = Message("user", "[PureHarness Recovery Advisory] private")
    model = PilotModel(Script([[
        ToolCall("run_command", {"purpose": "verification", "argv": ["private"]}, "private"),
        ToolCall("secret-tool", {}, "private"),
    ]]), 0)
    model.generate([message], [])
    assert model.responses == [dict(hint=None, estimate=0, actions=["check", "other"])]


def test_saved_pilot_recomputes_without_provider_or_double_counting():
    data = saved()
    assert report(data["cases"]) == data
    for totals in data["totals"].values():
        assert totals["total_tokens"] == totals["input_tokens"] + totals["output_tokens"]
    data["cases"][0]["usage"]["output_tokens"] = None
    assert report(data["cases"])["totals"]["off"]["total_tokens"] is None


def test_incompatible_comparisons_are_rejected():
    rows = saved()["cases"]
    with pytest.raises(ValueError):
        report(rows[:-1])
    with pytest.raises(ValueError, match="order"):
        report(rows[::-1])
    rows[3]["responses"][0]["hint"] = None
    with pytest.raises(ValueError, match="seeded"):
        report(rows)
    rows[0]["responses"][0]["hint"] = "budget"
    with pytest.raises(ValueError, match="Unexpected advisory"):
        report(rows)


def test_first_provider_request_matches_across_arms_except_for_advisory():
    requests = {}

    class Capture:
        def generate(self, messages, tools):
            requests[arm] = (
                [item for item in messages if not (
                    isinstance(item, Message) and item.role == "system"
                    and item.content.startswith(("[PureHarness Budget Advisory]",
                                                 "[PureHarness Recovery Advisory]"))
                )],
                [(tool.name, tool.description, tool.parameters) for tool in tools],
            )
            return Message("assistant", "done")

    for arm in ARMS:
        run_case(REPAIR, arm, 10, 3, Capture(), docker=False)
    assert requests["off"] == requests["budget"] == requests["recovery"]
