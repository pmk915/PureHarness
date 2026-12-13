import json

import pytest

from pureharness.agent import Agent
from pureharness.cli import main
from pureharness.context import ContextLimits
from pureharness.messages import Message, ToolCall
from pureharness.model import RecoverableModelError
from pureharness.observability import event_to_wire
from pureharness.runtime import ExecutionBudget, ExecutionBudgetExceeded
from pureharness.tools import RiskLevel, Tool, ToolRegistry


class Script:
    def __init__(self, actions):
        self.actions = iter(actions)
        self.requests = []

    def generate(self, messages, tools):
        self.requests.append(messages)
        action = next(self.actions)
        if isinstance(action, Exception):
            raise action
        if action == "done":
            return Message("assistant", "done")
        return [ToolCall(action, {}, str(len(self.requests)))]


def agent_for(actions, *, observe=lambda: "fixed", **options):
    tools = ToolRegistry()
    tools.register(Tool("read", "observe", {}, observe))
    tools.register(Tool("execute", "command", {}, lambda: "fixed",
                        risk_level=RiskLevel.EXECUTE))
    tools.register(Tool("effect", "effect", {}, lambda: "fixed", side_effects=True))
    return Agent(Script(actions), tools=tools, budget_advisory=True, **options)


def hints(agent):
    return [e for e in agent.events if e.type == "runtime_advisory_emitted"]


def test_last_turn_budget_snapshot_is_ephemeral_and_counts_retries():
    agent = agent_for([RecoverableModelError("retry"), "read", "read", "read", "done"],
                      max_steps=4, execution_budget=ExecutionBudget(5, 3))
    assert agent.run("task") == "done"
    event, = hints(agent)
    payload = event_to_wire(event)["payload"]
    assert payload["kind"] == "budget"
    assert payload["window_size"] == 2
    assert payload["detected_at_step"] == 2
    assert payload["delivered_at_step"] == 3
    assert payload["remaining_steps"] == payload["remaining_model_attempts"] == 1
    assert payload["remaining_tool_calls"] == 0
    assert "Do not assume another turn" in str(agent.model.requests[-1])
    assert "Budget Advisory" not in str(agent.session.items)
    assert "Budget Advisory" not in agent.last_run_record.to_json()
    assert agent.execution_usage.model_attempts == 5


@pytest.mark.parametrize("action", ["execute", "effect", "unexposed"])
def test_non_read_or_failed_result_breaks_repeat_history(action):
    agent = agent_for(["read", "read", action, "read", "read", "done"])
    assert agent.run("task") == "done"
    assert not hints(agent)


def test_changed_read_resets_window_and_retry_does_not_emit_twice():
    values = iter(["a", "a", "b", "b", "b"])
    agent = agent_for(["read"] * 5 + [RecoverableModelError("retry"), "done"],
                      observe=lambda: next(values))
    assert agent.run("task") == "done"
    event, = hints(agent)
    assert event.data["delivered_at_step"] == 5
    assert event.data["remaining_tool_calls"] is None
    assert event.data["remaining_model_attempts"] is None
    assert agent.model.requests[-1] == agent.model.requests[-2]


def test_hint_cannot_displace_selected_history():
    baseline = agent_for(["read"] * 3 + ["done"])
    baseline.run("task")
    invocation = baseline.last_run_record.model_invocations[-1]
    available = (invocation.estimated_history_tokens + invocation.estimated_task_state_tokens
                 + invocation.estimated_tool_schema_tokens)
    agent = agent_for(["read"] * 3 + ["done"], context_limits=ContextLimits(available + 1, 1))
    assert agent.run("task") == "done"
    assert not hints(agent)
    assert len(agent.model.requests[-1]) == len(baseline.model.requests[-1]) - 1


def test_hint_cannot_override_tool_budget_or_make_extra_attempt():
    agent = agent_for(["read"] * 4, execution_budget=ExecutionBudget(4, 3))
    with pytest.raises(ExecutionBudgetExceeded):
        agent.run("task")
    assert len(hints(agent)) == 1
    assert agent.execution_usage.tool_calls == 3
    assert agent.execution_usage.model_attempts == 4
    assert agent.last_run_record.end_reason == "execution_budget_exceeded"


def test_cli_one_shot_budget_advisory(tmp_path):
    (tmp_path / "sample").write_text("example")

    class Model:
        calls = 0

        def generate(self, messages, tools):
            self.calls += 1
            if self.calls <= 3:
                return [ToolCall("read_file", {"path": "sample"}, str(self.calls))]
            assert "Budget Advisory" in str(messages)
            return Message("assistant", "done")

    lines = []
    args = ["run", "review", "--workspace", str(tmp_path), "--budget-advisory",
            "--max-steps", "4", "--output", "jsonl"]
    assert main(args, model_factory=lambda name: Model(), output_fn=lines.append) == 0
    events = [json.loads(line) for line in lines]
    hint, = [e for e in events if e["event"] == "runtime_advisory_emitted"]
    assert hint["payload"]["remaining_steps"] == 1
    with pytest.raises(SystemExit):
        main(args + ["--stagnation-advisory"])


@pytest.mark.parametrize("after_effect", [True, False])
def test_only_read_suffix_of_mixed_batch_seeds_next_window(after_effect):
    class Mixed:
        count = 0

        def generate(self, messages, tools):
            self.count += 1
            if self.count == 1:
                batch = [ToolCall("execute", {}, "x"), ToolCall("read", {}, "r")]
                return batch if after_effect else batch[::-1]
            if self.count <= 3:
                return [ToolCall("read", {}, str(self.count))]
            return Message("assistant", "done")

    agent = agent_for([])
    agent.model = Mixed()
    assert agent.run("task") == "done"
    assert [e.data["step"] for e in hints(agent)] == ([3] if after_effect else [])
