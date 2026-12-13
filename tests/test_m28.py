import json

import pytest

from pureharness.agent import Agent
from pureharness.messages import Message, ToolCall
from pureharness.model import ModelUsage
from pureharness.tools import Tool, ToolRegistry
from scripts.m28 import ARMS, DockerVerifier, Meter, run_case
from scripts.m28_report import report, usage


class Fake:
    last_usage = ModelUsage(100, 10, 50)

    def __init__(self, model, *, max_output_tokens):
        self.summary = max_output_tokens == 128
        self.requests = []

    def generate(self, messages, tools):
        self.requests.append(messages)
        visible = any(isinstance(m, Message) and "RID-test" in m.content for m in messages)
        return Message("assistant", "RID-test" if visible else "UNKNOWN")


def test_retention_and_report(tmp_path):
    models = []

    def factory(*args, **kwargs):
        models.append(Fake(*args, **kwargs))
        return models[-1]

    rows = []
    for arm in ARMS:
        row = run_case(None, arm, "RID-test", factory)
        rows.append(row)
        assert row["marker_visible"] == row["task_success"] == (arm in "CD")
        assert row["summary"]["attempts"] == int(arm in "CD")
        main = models[-2].requests[0]
        assert main[-1 if arm == "D" else 0].role == "system"
    path = tmp_path / "experiment.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    assert "RID-test" not in path.read_text()
    result = report([path])
    assert result["cases"][2]["summary"]["estimated_usd"] == pytest.approx(0.00001365)
    path.write_text(json.dumps(rows[0]))
    with pytest.raises(ValueError, match="rotation"):
        report([path])


def test_missing_usage_stays_unknown():
    model = Fake("fake", max_output_tokens=1024)
    meter = Meter(model)
    meter.generate([], [])
    model.last_usage = ModelUsage(100, 10)
    meter.generate([], [])
    totals = usage([{"main": meter.totals()}], "main")
    assert totals["input_tokens"] == 200
    assert totals["cached_input_tokens"] is totals["estimated_usd"] is None


def test_rebuild_and_incremental_requests_match():
    class Script(Fake):
        def generate(self, messages, tools):
            self.requests.append(messages)
            if len(self.requests) < 4:
                return [ToolCall("act", {}, str(len(self.requests)))]
            return Message("assistant", "done")

    tools = ToolRegistry()
    tools.register(Tool("act", "observe", {}, lambda: "value"))
    requests = []
    for incremental in (False, True):
        model = Script("fake", max_output_tokens=1024)
        Agent(model, tools=tools, incremental_context=incremental).run("start")
        requests.append(model.requests)
    assert len(requests[0]) == 4
    assert requests[0] == requests[1]


def test_verifier_rejects_workspace_script(tmp_path):
    with pytest.raises(ValueError, match="separate verifier"):
        DockerVerifier().execute(["python3", str(tmp_path / "verify.py")], cwd=tmp_path, timeout=1)
