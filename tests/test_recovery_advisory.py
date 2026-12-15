import json
import os
from pathlib import Path

import pytest

from pureharness.agent import Agent
from pureharness.cli import main
from pureharness.coding_tools import create_coding_tools
from pureharness.command_workspace import CommandWorkspaceTracker
from pureharness.completion import FreshVerificationPolicy
from pureharness.context import ContextLimits
from pureharness.execution import CommandResult
from pureharness.messages import Message, ToolCall
from pureharness.model import ContextWindowExceededError, RecoverableModelError
from pureharness.observability import event_to_wire
from pureharness.runtime import ExecutionBudget
from pureharness.stagnation import StagnationEvaluator
from pureharness.tool_executor import ToolExecutor
from pureharness.tools import ToolRegistry
from pureharness.workspace_discipline import WorkspaceDiscipline
from scripts.m31_controls import Script
from scripts.m351 import controls


DONE = Message("assistant", "done")
EDIT = [ToolCall("write_file", {"path": "new", "content": "value"}, "edit")]


def reads(n, start=0):
    return [[ToolCall("read_file", {"path": "sample"}, str(i))] for i in range(start, start + n)]


def command(action, purpose="verification", *, call_id=None):
    return [ToolCall("run_command", {"argv": [action], "purpose": purpose}, call_id or action)]


class Backend:
    def execute(self, argv, *, cwd, timeout):
        if argv == ["write"]:
            (cwd / "new").write_text("changed")
        return CommandResult(1 if argv == ["fail"] else 0, "private output", "")


class Capture(Script):
    def __init__(self, outputs):
        super().__init__(outputs)
        self.requests = []

    def generate(self, messages, tools):
        self.requests.append(messages)
        return super().generate(messages, tools)


def run(root, actions, *, tracked=False, mode="recovery", **options):
    root.mkdir(exist_ok=True)
    (root / "sample").write_text("private content")
    tools = ToolRegistry()
    tracker = CommandWorkspaceTracker() if tracked else None
    for tool in create_coding_tools(root, execution_backend=Backend(), workspace_tracker=tracker):
        tools.register(tool)
    options[f"{mode}_advisory"] = True
    if mode == "stagnation":
        options["stagnation_evaluator"] = StagnationEvaluator(window_size=2)
    agent = Agent(Capture(actions), tools=tools,
                  tool_executor=ToolExecutor(tools, precondition=WorkspaceDiscipline(root)),
                  **options)
    assert agent.run("inspect") == "done"
    return agent


def hints(agent):
    return [event_to_wire(e)["payload"] for e in agent.events if e.type == "runtime_advisory_emitted"]


def prompts(agent):
    return [m.content for items in agent.model.requests for m in items
            if isinstance(m, Message) and m.content.startswith("[PureHarness Recovery Advisory]")]


@pytest.mark.parametrize("first,phase,phrase", [
    ([], "exploration", "missing fact"),
    ([EDIT], "structured_edit", "structured edit"),
    ([command("fail")], "post_check", "nonzero"),
    ([command("write", "general")], "unknown", "uncertain"),
])
def test_guidance_uses_only_phase_and_budget(tmp_path, first, phase, phrase):
    agent = run(tmp_path, [*first, *reads(3), DONE])
    hint, = hints(agent)
    message, = prompts(agent)
    assert hint["kind"] == "recovery" and hint["coding_phase"] == phase
    assert phrase in message
    assert "private" not in message and "sample" not in message
    assert "Recovery Advisory" not in str(agent.session.items)
    assert "Recovery Advisory" not in agent.last_run_record.to_json()


def test_follow_up_waits_for_new_window_caps_and_resets(tmp_path):
    agent = run(tmp_path, [*reads(14), DONE, *reads(3, 14), DONE], max_steps=16)
    assert [e["delivered_at_step"] for e in hints(agent)] == [3, 7]
    first, second = prompts(agent)
    assert "specific blocker" not in first and "specific blocker" in second
    assert agent.run("another turn") == "done"
    assert [e["advisory_index"] for e in hints(agent)] == [1]


def test_successful_check_suppresses_audit_until_an_edit(tmp_path):
    agent = run(tmp_path, [command("ok"), *reads(4), EDIT, *reads(3, 4), DONE], max_steps=11)
    hint, = hints(agent)
    assert hint["coding_phase"] == "structured_edit" and hint["delivered_at_step"] == 9


@pytest.mark.parametrize("limits", [
    {"max_steps": 4}, {"execution_budget": ExecutionBudget(max_tool_calls=3)},
    {"execution_budget": ExecutionBudget(max_model_attempts=4)},
])
def test_no_suggestion_without_room_to_act_and_answer(tmp_path, limits):
    agent = run(tmp_path, [*reads(3), DONE], **limits)
    assert not prompts(agent) and not hints(agent)


def test_retry_cannot_duplicate_delivery_or_displace_final_reservation(tmp_path):
    agent = run(tmp_path, [*reads(3), RecoverableModelError("retry"), DONE],
                completion_policy=FreshVerificationPolicy(),
                execution_budget=ExecutionBudget(max_model_attempts=5))
    assert len(prompts(agent)) == len(hints(agent)) == 1
    assert "reserved for your final response" in str(agent.model.requests[-1])


@pytest.mark.parametrize("mode", ["recovery", "budget", "stagnation"])
def test_capacity_favors_verification_and_history(tmp_path, mode):
    def measure(capacity):
        agent = run(tmp_path, [command("fail"), *reads(3), DONE],
                    mode=mode, verification_context=True, context_limits=ContextLimits(capacity + 1, 1))
        event = [e.data for e in agent.events if e.type == "context_built"][-1]
        return agent, event

    full, event = measure(16000)
    cost = event["estimated_stagnation_advisory_tokens"]
    assert cost > 0 and event["verification_context_tokens"] > 0
    capacity = event["estimated_request_tokens"]
    tight, smaller = measure(capacity - 1)
    assert not prompts(tight) and not hints(tight)
    assert smaller["estimated_request_tokens"] == capacity - cost
    assert smaller["estimated_history_tokens"] == event["estimated_history_tokens"]
    assert smaller["verification_context_tokens"] == event["verification_context_tokens"]
    exact, _ = measure(capacity)
    assert exact.model.requests[-1] == full.model.requests[-1]
    assert hints(exact)[0]["kind"] == mode
    assert not smaller["context_pressure_detected"]
    assert smaller["estimated_stagnation_advisory_tokens"] == 0
    assert "Latest Verification" in str(tight.model.requests[-1])


def test_cli_and_python_modes_are_exclusive(tmp_path):
    for option in ("budget_advisory", "stagnation_advisory"):
        with pytest.raises(ValueError, match="recovery_advisory"):
            Agent(Capture([]), recovery_advisory=True, **{option: True})
        with pytest.raises(SystemExit):
            main(["run", "task", "--recovery-advisory", "--" + option.replace("_", "-")])
    with pytest.raises(ValueError):
        Agent(Capture([]), recovery_advisory=True, stagnation_evaluator=StagnationEvaluator())
    (tmp_path / "sample").write_text("data")
    lines = []
    model = Capture([*reads(3), DONE])
    assert main(["run", "inspect", "--workspace", str(tmp_path), "--recovery-advisory",
                 "--output", "jsonl"], model_factory=lambda _: model, output_fn=lines.append) == 0
    event, = [e for e in map(json.loads, lines) if e["event"] == "runtime_advisory_emitted"]
    assert event["payload"]["kind"] == "recovery"


@pytest.mark.skipif(os.open not in os.supports_dir_fd or os.scandir not in os.supports_fd,
                    reason="requires descriptor-relative traversal")
def test_command_change_and_offline_matrix(tmp_path):
    agent = run(tmp_path, [command("write", "general"), *reads(3), DONE], tracked=True)
    assert "writer is unknown" in prompts(agent)[0]
    assert hints(agent)[0]["coding_phase"] == "workspace_changed"
    results = Path("benchmarks/results")
    rows = controls(recovery=True)
    assert rows == json.loads((results / "m353-recovery.json").read_text())
    original = json.loads((results / "m351-controls.json").read_text())
    for row, baseline in zip(rows, original[::2], strict=True):
        assert row == dict(baseline, arm="recovery", advisory_steps=row["advisory_steps"],
                           advisory_tokens=row["advisory_tokens"])
    cases = {r["scenario"]: r for r in rows}
    assert cases["four_bursts"]["advisory_steps"] == [3, 7]
    assert cases["post_check"]["advisory_steps"] == []
    assert cases["delayed_edit"]["advisory_steps"] == [3]


def test_error_resets_comparisons_before_a_follow_up(tmp_path):
    missing = [ToolCall("read_file", {"path": "absent"}, "missing")]
    agent = run(tmp_path, [*reads(4), missing, *reads(2, 4), DONE])
    assert [e["delivered_at_step"] for e in hints(agent)] == [3]


def test_ordinary_retry_keeps_prompt_without_consuming_second_delivery(tmp_path):
    agent = run(tmp_path, [*reads(3), RecoverableModelError("again"), DONE])
    first, retry = prompts(agent)
    assert first == retry
    assert agent.stagnation_advisories_emitted == len(hints(agent)) == 1


def test_completion_and_verification_fit_before_budget_hint(tmp_path):
    def measure(root, capacity):
        agent = run(root, [EDIT, command("ok"), *reads(3), DONE],
                    mode="budget", completion_policy=FreshVerificationPolicy(),
                    verification_context=True, context_limits=ContextLimits(capacity + 1, 1))
        return agent, [e.data for e in agent.events if e.type == "context_built"][-1]

    full, event = measure(tmp_path / "full", 16000)
    assert hints(full) and event["completion_guidance_tokens"] and event["verification_context_tokens"]
    exact = event["estimated_request_tokens"] - event["estimated_stagnation_advisory_tokens"]
    limited, built = measure(tmp_path / "limited", exact)
    assert built["estimated_request_tokens"] == exact
    assert not hints(limited)
    assert "Completion Evidence" in str(limited.model.requests[-1])
    assert "Latest Verification" in str(limited.model.requests[-1])


@pytest.mark.parametrize("mode", ["recovery", "budget", "stagnation"])
def test_recovery_preserves_admitted_items_and_counts_them_once(tmp_path, mode):
    agent = run(tmp_path, [command("fail"), *reads(3), ContextWindowExceededError("full"), DONE],
                mode=mode, verification_context=True, context_limits=ContextLimits(16000, 1))
    built = [e.data for e in agent.events if e.type == "context_built"][-1]
    recovery, = [e.data for e in agent.events if e.type == "context_recovering"]
    assert len(hints(agent)) == 1
    assert recovery["previous_estimated_request_tokens"] == built["estimated_request_tokens"]
    for request in agent.model.requests[-2:]:
        assert "Latest Verification" in str(request) and "Advisory" in str(request)
    assert (recovery["previous_estimated_request_tokens"] - recovery["recovered_estimated_request_tokens"]
            == recovery["previous_history_tokens"] - recovery["recovered_history_tokens"])


@pytest.mark.parametrize("mode", ["stagnation", "budget", "recovery"])
def test_advisory_delivery_cap_retry_and_run_reset(tmp_path, mode):
    # A failed marked check re-arms both progress-gated modes. Recovery
    # must still wait for a new window after its cooldown.
    actions = [
        *reads(3), RecoverableModelError("retry"), command("fail"),
        *reads(3, 3), command("fail", call_id="fail-again"), *reads(4, 6), DONE,
        *reads(3, 10), DONE,
    ]
    agent = run(tmp_path, actions, mode=mode, max_steps=14)
    assert agent.model.requests[3] == agent.model.requests[4]
    assert agent.stagnation_advisories_emitted == 2
    assert [(e["kind"], e["advisory_index"], e["delivered_at_step"]) for e in hints(agent)] == [
        (mode, 1, 3), (mode, 2, 6 if mode == "stagnation" else 7),
    ]
    assert agent.run("again") == "done"
    assert agent.stagnation_advisories_emitted == 1
    assert [(e["advisory_index"], e["delivered_at_step"]) for e in hints(agent)] == [(1, 3)]


@pytest.mark.parametrize("mode", ["budget", "recovery"])
@pytest.mark.parametrize("effect_last", [True, False])
def test_mixed_batch_seeds_only_reads_after_effect(tmp_path, mode, effect_last):
    read, = reads(1)
    mixed = read + EDIT if effect_last else EDIT + read
    agent = run(tmp_path, [mixed, *reads(3, 1), DONE], mode=mode)
    hint, = hints(agent)
    assert hint["delivered_at_step"] == (4 if effect_last else 3)
    assert hint["coding_phase"] == "structured_edit"
