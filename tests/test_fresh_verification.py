import json

import pytest

from pureharness.agent import Agent
from pureharness.cli import main
from pureharness.coding_tools import create_coding_tools
from pureharness.completion import CompletionAssessment, CompletionDecision, FreshVerificationPolicy
from pureharness.context import ContextLimits
from pureharness.execution import CommandResult, ExecutionTimeoutError
from pureharness.messages import Message, ToolCall
from pureharness.model import ContextWindowExceededError, RecoverableModelError
from pureharness.session import Session
from pureharness.observability import event_to_wire
from pureharness.runtime import ExecutionBudget
from pureharness.tool_executor import ToolExecutor
from pureharness.tools import Tool, ToolRegistry
from pureharness.workspace_discipline import WorkspaceDiscipline


class Script:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.requests = []

    def generate(self, messages, tools):
        self.requests.append((messages, tools))
        output = next(self.outputs)
        if isinstance(output, Exception):
            raise output
        return output


class Backend:
    def __init__(self, codes):
        self.codes = iter(codes)

    def execute(self, argv, *, cwd, timeout):
        code = next(self.codes)
        if code is None:
            raise ExecutionTimeoutError("timeout")
        return CommandResult(code, "ignored", "")


def agent_for(path, outputs, codes=(), **options):
    registry = ToolRegistry()
    for tool in create_coding_tools(path, execution_backend=Backend(codes)):
        registry.register(tool)
    return Agent(
        Script(outputs), tools=registry, completion_policy=FreshVerificationPolicy(),
        tool_executor=ToolExecutor(registry, precondition=WorkspaceDiscipline(path)),
        **options,
    )


def check(key, purpose="verification"):
    return ToolCall("run_command", {"argv": ["check"], "purpose": purpose}, key)


EDIT = ToolCall("write_file", {"path": "file", "content": "v1"}, "edit")
FIRST = Message("assistant", "first")
DONE = Message("assistant", "done")


def test_untracked_plugin_write_requires_new_check_even_in_same_batch(tmp_path):
    plugin = ToolCall("plugin", {}, "plugin")
    agent = agent_for(tmp_path, [
        [EDIT, check("before"), plugin], FIRST, [check("after")], DONE,
    ], [0, 0], verification_context=True)
    agent.tools.register(Tool(
        "plugin", "write", {}, lambda: (tmp_path / "file").write_text("v2"),
        side_effects=True,
    ))
    assert agent.run("test") == "done"
    assert (tmp_path / "file").read_text() == "v2"
    assert "status=unknown" in str(agent.model.requests[1][0])
    assert agent.coding_evidence_snapshot.fresh_verification_state.value == "exit_zero"
    assert agent.coding_evidence_snapshot.workspace_mutations == 1


def events(agent, kind):
    return [event_to_wire(e)["payload"] for e in agent.events if e.type == kind]


@pytest.mark.parametrize("code", [0, 1, None])
def test_check_before_edit_is_stale_even_in_same_batch(tmp_path, code):
    agent = agent_for(tmp_path, [
        [check("old"), EDIT], FIRST, [check("new")], DONE,
    ], [code, 0], max_steps=4)
    assert agent.run("task") == "done"
    request, = events(agent, "completion_recheck_requested")
    assert request["reason"] == "verification_stale"
    assert FIRST not in agent.session.items
    assert "Completion Recheck" in str(agent.model.requests[2][0])
    assert agent.model.requests[2][1]
    assert not agent.model.requests[3][1]
    assert agent.last_run_record.model_invocations[-1].selector_strategy == "FinalAnswer"
    assert agent.coding_evidence_snapshot.last_verification_exit_code == 0
    assert "Completion Evidence" not in agent.last_run_record.to_json()


def test_general_execution_does_not_verify_edit_but_read_only_run_can_finish(tmp_path):
    agent = agent_for(tmp_path, [
        [check("general", "general")], FIRST, [EDIT, check("other", "general")], FIRST, DONE,
    ], [0, 0])
    assert agent.run("inspect") == "first"
    assert agent.completion_rechecks_used == 0
    assert agent.run("edit") == "done"
    requested, = events(agent, "completion_recheck_requested")
    assert requested["reason"] == "verification_missing"
    assert events(agent, "completion_recheck_skipped")[0]["skip_reason"] == "recheck_limit"


@pytest.mark.parametrize("code", [1, None])
def test_failure_after_edit_keeps_one_recheck(tmp_path, code):
    agent = agent_for(tmp_path, [[EDIT, check("failed")], FIRST, DONE], [code])
    assert agent.run("task") == "done"
    requested, = events(agent, "completion_recheck_requested")
    assert requested["reason"] == "verification_failed_after_mutation"
    assert agent.completion_rechecks_used == 1


@pytest.mark.parametrize("options", [
    dict(max_steps=3),
    dict(execution_budget=ExecutionBudget(max_model_attempts=3)),
    dict(execution_budget=ExecutionBudget(max_tool_calls=1)),
])
def test_final_reserve_keeps_candidate_when_no_room_to_check_then_answer(tmp_path, options):
    agent = agent_for(tmp_path, [[EDIT], FIRST], **options)
    assert agent.run("task") == "first"
    skipped, = events(agent, "completion_recheck_skipped")
    assert skipped["skip_reason"] == "final_answer_reserve"
    assert agent.completion_rechecks_used == 0
    assert len(agent.model.requests) == 2


def test_fresh_zero_guidance_is_optional_and_keeps_tools_available(tmp_path):
    agent = agent_for(tmp_path, [[EDIT, check("ok")], DONE], [0],
                      context_limits=ContextLimits(16000, 1000))
    assert agent.run("task") == "done"
    assert agent.completion_rechecks_used == 0
    messages, tools = agent.model.requests[-1]
    assert tools
    assert "Completion Evidence] exit_zero" in str(messages)
    payload = events(agent, "context_built")[-1]
    assert payload["completion_guidance_tokens"] > 0
    assert payload["estimated_request_tokens"] == (
        payload["estimated_history_tokens"] + payload["estimated_task_state_tokens"]
        + payload["completion_guidance_tokens"]
        + agent.last_run_record.model_invocations[-1].estimated_tool_schema_tokens
    )


def test_final_turn_cannot_dispatch_unexposed_call(tmp_path):
    agent = agent_for(tmp_path, [[EDIT]], max_steps=1)
    with pytest.raises(RuntimeError, match="steps"):
        agent.run("task")
    assert not agent.model.requests[0][1]
    assert not (tmp_path / "file").exists()
    assert agent.execution_usage.tool_calls == 0


def test_cli_opt_in_reserves_answer_on_last_physical_attempt(tmp_path):
    model = Script([DONE])
    lines = []
    assert main(["run", "review", "--workspace", str(tmp_path), "--fresh-verification",
                 "--max-model-attempts", "1", "--output", "jsonl"],
                model_factory=lambda _: model, output_fn=lines.append) == 0
    started, = [row["payload"] for row in map(json.loads, lines) if row["event"] == "model_started"]
    assert started["exposed_tool_count"] == 0
    assert started["selector_strategy"] == "FinalAnswer"
    assert "reserved for your final response" in str(model.requests[0][0])


def test_tight_context_omits_final_hint_without_dropping_history(tmp_path):
    probe = agent_for(tmp_path, [DONE], max_steps=1)
    probe.run("review")
    invocation, = probe.last_run_record.model_invocations
    capacity = invocation.estimated_history_tokens + invocation.estimated_task_state_tokens
    agent = agent_for(tmp_path, [DONE], max_steps=1, context_limits=ContextLimits(capacity + 1, 1))
    assert agent.run("review") == "done"
    messages, tools = agent.model.requests[0]
    assert not tools
    assert Message("user", "review") in messages
    assert "Completion Evidence" not in str(messages)
    assert events(agent, "context_built")[0]["estimated_request_tokens"] == capacity


def test_legacy_policy_attributes_do_not_enable_request_controls(tmp_path):
    class Legacy:
        max_rechecks = 1
        reserve_final_answer = True
        guidance = "documentation"

        def assess(self, evidence):
            return CompletionAssessment(CompletionDecision.ACCEPT)

    agent = agent_for(tmp_path, [DONE], max_steps=1)
    agent.completion_policy = Legacy()
    assert agent.run("inspect") == "done"
    assert agent.model.requests[0][1]


@pytest.mark.parametrize("error", [RecoverableModelError, ContextWindowExceededError])
def test_retry_reselects_on_last_attempt_and_preserves_history(tmp_path, error):
    session = Session([Message("user", "old " * 500), Message("assistant", "old")])
    agent = agent_for(tmp_path, [error("once"), DONE], session=session,
                      execution_budget=ExecutionBudget(max_model_attempts=2),
                      context_limits=ContextLimits(16000, 1000))
    assert agent.run("review") == "done"
    first, (messages, tools) = agent.model.requests
    assert first[1] and not tools
    assert Message("user", "review") in messages
    assert "reserved for your final response" in str(messages)
    assert agent.execution_usage.model_attempts == 2
    invocation, = agent.last_run_record.model_invocations
    assert invocation.selector_strategy == "FinalAnswer"
    assert invocation.exposed_tool_count == 0
    assert len(session.items) == 4


def test_retry_uses_actual_exposure_at_dispatch(tmp_path):
    agent = agent_for(tmp_path, [RecoverableModelError("once"), [EDIT]],
                      execution_budget=ExecutionBudget(max_model_attempts=2))
    with pytest.raises(RuntimeError, match="model_attempts"):
        agent.run("edit")
    assert not agent.model.requests[1][1]
    assert not (tmp_path / "file").exists()
    assert agent.execution_usage.tool_calls == 0


def test_retry_with_room_still_allows_tools(tmp_path):
    agent = agent_for(tmp_path, [RecoverableModelError("once"), [EDIT], DONE],
                      execution_budget=ExecutionBudget(max_model_attempts=3))
    assert agent.run("edit") == "done"
    assert [bool(tools) for _, tools in agent.model.requests] == [True, True, False]


def test_retry_replaces_unfulfillable_recheck(tmp_path):
    agent = agent_for(tmp_path, [[EDIT], FIRST, RecoverableModelError("once"), DONE],
                      execution_budget=ExecutionBudget(max_model_attempts=4))
    assert agent.run("edit") == "done"
    assert "Completion Recheck" in str(agent.model.requests[2][0])
    messages, tools = agent.model.requests[3]
    assert not tools
    assert "Completion Recheck" not in str(messages)
    assert "reserved for your final response" in str(messages)


@pytest.mark.parametrize("same_batch", [True, False])
def test_later_execution_limits_assurance_without_rewriting_check(tmp_path, same_batch):
    prefix = [[EDIT, check("ok")]]
    general = check("unknown", "general")
    if same_batch:
        prefix[0].append(general)
    else:
        prefix.append([general])
    agent = agent_for(tmp_path, [*prefix, FIRST, [check("again")], DONE], [0, 0, 0])
    assert agent.run("edit") == "done"
    assert "Completion Evidence" not in str(agent.model.requests[len(prefix)][0])
    assert events(agent, "completion_recheck_requested")[0]["reason"] == "verification_unknown"
    assert any(e["execution_after_check"] and e["completion_evidence_state"] == "exit_zero"
               for e in events(agent, "coding_evidence_snapshot"))
    assert not agent.coding_evidence_snapshot.execution_after_check
    assert "Completion Evidence] exit_zero" in str(agent.model.requests[-1][0])


def verification_items(request):
    return [m.content for m in request[0] if isinstance(m, Message) and m.role == "system"
            and m.content.startswith("[PureHarness Latest Verification]")]


@pytest.mark.parametrize("calls,codes,status", [
    ([EDIT, check("ok")], [0], "exit_code=0 status=fresh"),
    ([check("old"), EDIT], [0], "exit_code=0 status=stale"),
    ([EDIT, check("ok"), check("later", "general")], [0, 0], "exit_code=0 status=unknown"),
    ([EDIT, check("failed")], [2], "exit_code=2 status=exit_nonzero"),
    ([EDIT, check("error")], [None], "tool_error status=tool_error"),
    ([check("only")], [0], "exit_code=0 status=no_observed_edit"),
])
def test_verification_context_is_run_local_and_policy_independent(tmp_path, calls, codes, status):
    agent = agent_for(tmp_path, [[*calls], DONE, DONE], codes, verification_context=True)
    agent.completion_policy = None
    assert agent.run("first") == "done"
    assert not verification_items(agent.model.requests[0])
    item, = verification_items(agent.model.requests[1])
    assert item.endswith(f"purpose=verification {status}")
    assert "ignored" not in item
    assert "Latest Verification" not in str(agent.session.items)
    assert "Latest Verification" not in agent.last_run_record.to_json()
    assert agent.run("second") == "done"
    assert not verification_items(agent.model.requests[-1])


def test_latest_only_and_retry_with_unsafe_identifier(tmp_path):
    outputs = [[EDIT, check("old"), check("unsafe id\ntext")], RecoverableModelError("once"), DONE]
    agent = agent_for(tmp_path, outputs, [1, 0], verification_context=True,
                      execution_budget=ExecutionBudget(max_model_attempts=3))
    assert agent.run("task") == "done"
    for request in agent.model.requests[1:]:
        item, = verification_items(request)
        assert "run_command #2 purpose=verification exit_code=0 status=fresh" in item
        assert "unsafe" not in item and "old" not in item
    assert not agent.model.requests[-1][1]


def test_optional_verification_uses_spare_capacity_only(tmp_path):
    def run(name, capacity, enabled):
        root = tmp_path / name
        root.mkdir()
        agent = agent_for(root, [[EDIT, check("ok")], DONE], [0], verification_context=enabled,
                          context_limits=ContextLimits(capacity + 1, 1))
        assert agent.run("task") == "done"
        return agent.model.requests[-1], events(agent, "context_built")[-1]

    baseline, original = run("baseline", 16000, False)
    assert not verification_items(baseline)
    capacity = original["estimated_request_tokens"]
    request, roomy = run("roomy", 16000, True)
    assert "call_id=ok" in verification_items(request)[0]
    cost = roomy["verification_context_tokens"]
    assert roomy["estimated_request_tokens"] == capacity + cost
    tight, event = run("tight", capacity + cost - 1, True)
    assert tight[0] == baseline[0]
    assert "verification_context_tokens" not in event
    assert event["estimated_request_tokens"] == capacity
    exact, event = run("exact", capacity + cost, True)
    assert exact[0] == request[0]
    assert event["estimated_request_tokens"] == capacity + cost


def test_cli_verification_context_without_answer_reservation(tmp_path):
    model = Script([[ToolCall("run_command", {"argv": ["python3", "-V"],
                                               "purpose": "verification"}, "version")], DONE])
    lines = []
    assert main(["run", "inspect", "--workspace", str(tmp_path), "--verification-context",
                 "--max-steps", "2", "--output", "jsonl"],
                model_factory=lambda _: model, output_fn=lines.append) == 0
    assert model.requests[-1][1]
    assert "call_id=version" in verification_items(model.requests[-1])[0]
    contexts = [e["payload"] for e in map(json.loads, lines) if e["event"] == "context_built"]
    assert contexts[-1]["verification_context_tokens"] > 0
