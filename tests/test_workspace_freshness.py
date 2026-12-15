"""M32.3 cross-checks for command observations, confirmation and completion."""

import os

import pytest

from pureharness.agent import Agent
from pureharness.coding_tools import create_coding_tools
from pureharness.coding_working_set import coding_working_set
from pureharness.command_workspace import CommandWorkspaceTracker
from pureharness.completion import FreshVerificationPolicy
from pureharness.context import ContextBudget, WorkingSetContextBuilder
from pureharness.execution import CommandResult, ExecutionTimeoutError
from pureharness.messages import Message, ToolCall, ToolResult
from pureharness.observability import event_to_wire
from pureharness.run_record import RunRecord
from pureharness.session_store import JsonlSessionStore
from pureharness.tool_executor import ToolExecutor
from pureharness.tools import ToolRegistry
from pureharness.workspace_discipline import WorkspaceDiscipline
from pureharness.workspace_files import ScanLimits

pytestmark = pytest.mark.skipif(
    os.open not in os.supports_dir_fd or os.scandir not in os.supports_fd,
    reason="requires descriptor-relative traversal",
)

EDIT = ToolCall("write_file", {"path": "target", "content": "fixed"}, "edit")
DONE = Message("assistant", "done")
EARLY = Message("assistant", "early")


def command(key, *, verify=False):
    purpose = "verification" if verify else "general"
    return ToolCall("run_command", {"argv": [key], "purpose": purpose}, key)


CHECK = command("check", verify=True)


class Model:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.requests = []

    def generate(self, messages, tools):
        self.requests.append(messages)
        output = next(self.outputs)
        return output() if callable(output) else output


class Backend:
    def execute(self, argv, *, cwd, timeout):
        action, = argv
        if action == "write":
            (cwd / "target").write_text("changed")
        elif action == "new":
            (cwd / "created").touch()
        elif action == "delete":
            (cwd / "target").unlink()
        elif action == "newline":
            (cwd / "line").write_bytes(b"x\r\n")
        elif action == "timeout":
            raise ExecutionTimeoutError("late")
        elif action == "interrupt":
            raise KeyboardInterrupt()
        return CommandResult(7 if action == "nonzero" else 0, "changed target", "")


def build(root, outputs, *, limits=ScanLimits(), working=False, verification_context=False):
    registry = ToolRegistry()
    tracker = CommandWorkspaceTracker(limits=limits)
    for tool in create_coding_tools(root, workspace_tracker=tracker, execution_backend=Backend()):
        registry.register(tool)
    return Agent(
        Model(outputs), tools=registry, completion_policy=FreshVerificationPolicy(),
        verification_context=verification_context,
        context_builder=WorkingSetContextBuilder(ContextBudget(1500), coding_working_set)
        if working else None,
        tool_executor=ToolExecutor(registry, precondition=WorkspaceDiscipline(
            root, confirm_after_command=working,
        )),
    )


def reasons(agent):
    return [e.data["reason"] for e in agent.events if e.type == "completion_recheck_requested"]


@pytest.mark.parametrize("same_batch", [False, True])
def test_clean_intervals_preserve_zero_even_on_general_nonzero(tmp_path, same_batch):
    later = [command("noop"), command("nonzero")]
    prefix = [[EDIT, CHECK, *later]] if same_batch else [[EDIT, CHECK], later]
    agent = build(tmp_path, [*prefix, EARLY])
    assert agent.run("test") == "early"
    assert not reasons(agent)
    assert "Completion Evidence] exit_zero" in str(agent.model.requests[-1])
    assert agent.coding_evidence_snapshot.execution_after_check
    assert agent.coding_evidence_snapshot.last_verification_exit_code == 0


@pytest.mark.parametrize("action", ["write", "new", "delete", "timeout"])
def test_change_or_timeout_sticks_until_another_marked_check(tmp_path, action):
    agent = build(tmp_path, [
        [EDIT, CHECK, command(action), command("noop")], EARLY,
        [command("again", verify=True)], DONE,
    ])
    assert agent.run("test") == "done"
    assert reasons(agent) == ["verification_unknown" if action == "timeout" else "verification_stale"]
    assert "Completion Evidence" not in str(agent.model.requests[1])
    assert "Completion Evidence] exit_zero" in str(agent.model.requests[-1])
    assert agent.coding_evidence_snapshot.workspace_mutations == 1
    payloads = [event_to_wire(e)["payload"] for e in agent.events
                if e.type == "coding_evidence_snapshot"]
    assert any(p["completion_evidence_state"] == "exit_zero" and
               p["fresh_verification_state"] == ("outcome_unknown" if action == "timeout" else "stale")
               for p in payloads)


def test_between_command_drift_invalidates_earlier_check(tmp_path):
    def external_change():
        (tmp_path / "target").write_text("outside")
        return [command("noop")]

    agent = build(tmp_path, [[EDIT, CHECK], external_change, EARLY, DONE])
    assert agent.run("test") == "done"
    assert reasons(agent) == ["verification_stale"]
    assert agent.coding_evidence_snapshot.last_verification_exit_code == 0


def test_command_only_change_requests_check_without_forging_structured_edit(tmp_path):
    agent = build(tmp_path, [[command("write")], EARLY, [CHECK], DONE, DONE])
    assert agent.run("first") == "done"
    assert reasons(agent) == ["verification_missing"]
    evidence = agent.coding_evidence_snapshot
    assert evidence.workspace_mutations == 0
    assert evidence.completion_evidence_state.value == "execution_only"
    assert evidence.fresh_verification_state.value == "exit_zero"
    assert not agent.workspace_snapshot.mutations
    assert agent.run("second") == "done"
    assert agent.coding_evidence_snapshot.fresh_verification_state.value == "no_mutation"


@pytest.mark.parametrize("action", ["write", "oversize"])
def test_incomplete_or_mutating_check_does_not_certify_the_new_content(tmp_path, action):
    limits = ScanLimits(max_file_bytes=2) if action == "oversize" else ScanLimits()
    agent = build(tmp_path, [[EDIT, command(action, verify=True)], EARLY, DONE], limits=limits)
    assert agent.run("test") == "done"
    assert reasons(agent) == ["verification_unknown"]
    assert agent.coding_evidence_snapshot.last_verification_exit_code == 0


def test_interrupted_command_cannot_reuse_zero(tmp_path):
    agent = build(tmp_path, [[EDIT, CHECK, command("interrupt")]])
    with pytest.raises(KeyboardInterrupt):
        agent.run("test")
    assert agent.coding_evidence_snapshot.fresh_verification_state.value == "outcome_unknown"
    assert agent.last_run_record.end_reason == "interrupted"


def test_working_set_requires_stable_bytes_and_read_confirmation(tmp_path):
    names = ("keep", "line", "large", ".env", "older")
    for name in names:
        (tmp_path / name).write_bytes(b"abcdefgh" if name == "large" else b"x\n")

    def change_before_command():
        (tmp_path / "older").write_text("y")
        return [command("newline")]

    reads = [ToolCall("read_file", {"path": name}, name) for name in names]
    agent = build(tmp_path, [reads, change_before_command, EARLY, DONE],
                  limits=ScanLimits(max_file_bytes=4), working=True)
    agent.run("review")
    visible = [x for x in agent.model.requests[2] if isinstance(x, ToolResult)]
    assert [r.call_id for r in visible] == ["keep", "newline"]
    assert visible[-1].confirmed_paths == ("keep",)
    assert reasons(agent) == ["verification_missing"]
    assert RunRecord.from_json(agent.last_run_record.to_json()) == agent.last_run_record
    store = JsonlSessionStore(tmp_path / "store")
    store.save("case", agent.session)
    (tmp_path / "keep").unlink()
    restored = store.load("case")
    assert restored.items == agent.session.items
    assert agent.context_builder.compile(restored.items).working_set_retained == 1
    assert "stable_paths" not in agent.last_run_record.to_json()


@pytest.mark.parametrize("action,status", [
    ("noop", "fresh"), ("write", "stale"), ("timeout", "unknown"),
])
def test_verification_context_uses_tracked_evidence(tmp_path, action, status):
    agent = build(tmp_path, [[EDIT, CHECK, command(action)], EARLY, DONE],
                  verification_context=True, working=True)
    agent.run("task")
    view, = [m.content for m in agent.model.requests[1] if isinstance(m, Message)
             and m.content.startswith("[PureHarness Latest Verification]")]
    assert view.endswith(f"call_id=check purpose=verification exit_code=0 status={status}")
    assert agent.completion_rechecks_used == int(status != "fresh")
