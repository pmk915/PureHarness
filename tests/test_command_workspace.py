import json
import os
import sys
from dataclasses import replace

import pytest

import pureharness.command_workspace as tracking
from pureharness.agent import Agent
from pureharness.cli import main
from pureharness.coding_evidence import CompletionEvidenceState
from pureharness.coding_tools import create_coding_tools
from pureharness.command_workspace import CommandWorkspaceTracker
from pureharness.execution import CommandResult, ExecutionError, ExecutionTimeoutError
from pureharness.messages import Message, ToolCall
from pureharness.observability import event_to_wire
from pureharness.tool_executor import ToolExecutor
from pureharness.tool_policy import PolicyDecision
from pureharness.tools import ToolRegistry
from pureharness.workspace_discipline import WorkspaceDiscipline
from pureharness.workspace_files import ScanLimits, WorkspaceChanges


requires_scan = pytest.mark.skipif(
    os.open not in os.supports_dir_fd or os.scandir not in os.supports_fd,
    reason="requires descriptor-relative traversal",
)


class Script:
    def __init__(self, *outputs):
        self.outputs = iter(outputs)
        self.requests = []

    def generate(self, messages, tools):
        self.requests.append(messages)
        return next(self.outputs)


DONE = Message("assistant", "done")


def command(key="one", **arguments):
    return ToolCall("run_command", {"argv": ["test"], **arguments}, key)


def agent_for(root, model, tracker=None, backend=None, policy=None):
    registry = ToolRegistry()
    for tool in create_coding_tools(root, execution_backend=backend, workspace_tracker=tracker):
        registry.register(tool)
    return Agent(model, tools=registry, tool_executor=ToolExecutor(
        registry, policy=policy, precondition=WorkspaceDiscipline(root),
    ))


def observations(agent):
    return [event_to_wire(e) for e in agent.events if e.type == "command_workspace_observed"]


class Backend:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    def execute(self, argv, *, cwd, timeout):
        self.calls += 1
        (cwd / "private-name").write_text("private value")
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


@requires_scan
@pytest.mark.parametrize("exit_code", [0, 7])
def test_counts_are_live_only_and_cover_workspace_outside_cwd(tmp_path, exit_code):
    (tmp_path / "sub").mkdir()
    (tmp_path / "old").write_text("a")
    (tmp_path / "remove").touch()
    source = (
        "from pathlib import Path; Path('../old').write_text('b'); "
        "Path('../remove').unlink(); Path('new').touch(); "
        f"raise SystemExit({exit_code})"
    )
    model = Script([command(cwd="sub", argv=[sys.executable, "-c", source],
                            purpose="verification")], DONE)
    seen = []
    agent = agent_for(tmp_path, model, CommandWorkspaceTracker(seen.append))
    assert agent.run("task") == "done"
    assert seen[0].changes == WorkspaceChanges(("sub/new",), ("old",), ("remove",), ())
    wire, = observations(agent)
    assert wire["step"] == 0 and wire["run_id"] == agent.last_run_record.run_id
    data = wire["payload"]
    assert data == dict(tool_name="run_command", call_id="one", outcome="returned",
                        exit_code=exit_code, created_count=1, modified_count=1,
                        deleted_count=1, unknown_count=0, scan_bytes=2,
                        scan_seconds=data["scan_seconds"])
    assert data["scan_seconds"] >= 0
    assert "sub/new" not in json.dumps(wire)
    assert agent.coding_evidence_snapshot.workspace_mutations == 0
    assert agent.coding_evidence_snapshot.last_verification_exit_code == exit_code
    assert not agent.workspace_snapshot.mutations
    assert "created_count" not in agent.last_run_record.to_json()
    assert "created_count" not in str(model.requests)
    assert "created_count" not in str(agent.session.items)


@requires_scan
@pytest.mark.parametrize("error,outcome", [
    (ExecutionTimeoutError("timed out"), "timeout"),
    (ExecutionError("backend failure"), "error"),
    (KeyboardInterrupt(), "interrupted"),
])
def test_partial_effects_survive_exception_without_retry(tmp_path, error, outcome):
    backend = Backend(error)
    seen = []
    agent = agent_for(tmp_path, Script([command()], DONE),
                      CommandWorkspaceTracker(seen.append), backend)
    if isinstance(error, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            agent.run("task")
        assert agent.last_run_record.end_reason == "interrupted"
        assert not agent.session.items
    else:
        assert agent.run("task") == "done"
        assert agent.session.items[-2].is_error
        assert str(error) in agent.session.items[-2].content
    assert backend.calls == 1
    assert seen[0].changes.created == ("private-name",)
    wire, = observations(agent)
    assert wire["payload"]["outcome"] == outcome
    assert wire["payload"]["exit_code"] is None
    assert "private" not in json.dumps(wire)


def test_default_rejection_and_invalid_calls_never_scan(tmp_path, monkeypatch):
    scans = []
    monkeypatch.setattr(tracking, "capture_workspace_files", lambda *args: scans.append(args))
    backend = Backend(CommandResult(0, "", ""))
    agent = agent_for(tmp_path, Script([command()], DONE), backend=backend)
    agent.run("default")
    assert not observations(agent)

    class Deny:
        def evaluate(self, tool, arguments):
            return PolicyDecision.DENY

    for policy, call in [(Deny(), command()), (None, command(cwd="../escape")),
                         (None, command(purpose="unknown")), (None, command(argv=[]))]:
        agent = agent_for(tmp_path, Script([call], DONE), CommandWorkspaceTracker(), backend, policy)
        agent.run("blocked")
        assert not observations(agent)
    assert backend.calls == 1 and not scans


def test_scan_failure_and_throwing_observer_leave_result_intact(tmp_path, monkeypatch):
    def fail(*args):
        raise OSError("sensitive message")

    monkeypatch.setattr(tracking, "capture_workspace_files", fail)
    tracker = CommandWorkspaceTracker(fail)
    backend = Backend(CommandResult(0, "output", ""))
    agent = agent_for(tmp_path, Script([command()], DONE), tracker, backend)
    assert agent.run("task") == "done"
    wire, = observations(agent)
    assert wire["payload"]["unknown_count"] == 1
    assert wire["payload"]["scan_bytes"] is None
    assert tracker.observer_errors == 1
    assert "sensitive" not in json.dumps(wire)
    assert "output" in agent.session.items[-2].content
    assert not agent.session.items[-2].is_error
    assert backend.calls == 1


@requires_scan
def test_batch_and_subsequent_run_cannot_reuse_evidence(tmp_path):
    tracker = CommandWorkspaceTracker(limits=ScanLimits(max_file_bytes=1))
    backend = Backend(CommandResult(0, "", ""))
    model = Script([command(), command("invalid", argv=[]), command("two")], DONE,
                   [command("three", argv=[])], DONE)
    agent = agent_for(tmp_path, model, tracker, backend)
    assert agent.run("batch") == "done"
    rows = observations(agent)
    assert [r["payload"]["call_id"] for r in rows] == ["one", "two"]
    assert all(r["payload"]["unknown_count"] == 1 for r in rows)
    assert not any(r["payload"]["created_count"] for r in rows)
    assert agent.run("again") == "done"
    assert not observations(agent)
    assert backend.calls == 2


@requires_scan
@pytest.mark.parametrize("mode", ["jsonl", "plain"])
def test_one_shot_tracking(tmp_path, mode):
    model = Script([command(argv=[sys.executable, "-c", "pass"])], DONE, DONE)
    lines = []
    args = ["run", "task", "--workspace", str(tmp_path), "--track-workspace-changes"]
    if mode == "jsonl":
        args.extend(["--output", "jsonl"])
    assert main(args, model_factory=lambda _: model, output_fn=lines.append) == 0
    if mode == "jsonl":
        events = [json.loads(line) for line in lines]
        row, = [e for e in events if e["event"] == "command_workspace_observed"]
        assert row["payload"]["unknown_count"] == 0
    else:
        assert "[workspace] returned created=0 modified=0 deleted=0 unknown=0" in lines


@requires_scan
def test_real_timeout_retains_written_file_and_original_tool_error(tmp_path):
    source = "from pathlib import Path; import time; Path('partial').touch(); time.sleep(30)"
    model = Script([command(argv=[sys.executable, "-c", source], timeout_seconds=1)], DONE)
    seen = []
    agent = agent_for(tmp_path, model, CommandWorkspaceTracker(seen.append))
    assert agent.run("task") == "done"
    assert seen[0].outcome == "timeout" and seen[0].changes.created == ("partial",)
    assert "ExecutionTimeoutError" in agent.session.items[-2].content
    assert agent.execution_usage.tool_calls == 1


def test_tracking_preserves_model_input_and_usage(tmp_path):
    def run(tracker):
        root = tmp_path / ("tracked" if tracker is not None else "plain")
        root.mkdir()
        model = Script([command(purpose="verification")], DONE)
        agent = agent_for(root, model, tracker, Backend(CommandResult(0, "ok", "")))
        agent.run("task")
        return agent

    tracked = run(CommandWorkspaceTracker())
    plain = run(None)
    assert tracked.model.requests == plain.model.requests
    assert tracked.session.items == plain.session.items
    assert tracked.execution_usage == plain.execution_usage
    assert tracked.workspace_snapshot == plain.workspace_snapshot
    # Backend creates a file during the marked check. Only tracking sees it.
    assert plain.coding_evidence_snapshot.fresh_verification_state is CompletionEvidenceState.EXECUTION_ONLY
    assert tracked.coding_evidence_snapshot == replace(
        plain.coding_evidence_snapshot,
        tracked_verification_state=CompletionEvidenceState.OUTCOME_UNKNOWN,
    )


def test_diagnostic_listener_failure_is_isolated(tmp_path):
    model = Script([command()], DONE)
    agent = agent_for(tmp_path, model, CommandWorkspaceTracker(), Backend(CommandResult(0, "", "")))
    delivered = []

    def broken(event):
        if event.type == "command_workspace_observed":
            raise RuntimeError("observer failed")

    agent.listeners.extend([broken, delivered.append])
    assert agent.run("task") == "done"
    assert len(agent.listener_errors) == 1
    assert sum(event.type == "command_workspace_observed" for event in delivered) == 1


@requires_scan
def test_failed_after_capture_suppresses_false_deletions(tmp_path, monkeypatch):
    capture = tracking.capture_workspace_files
    (tmp_path / "old").touch()
    calls = []

    def fail_after(root, limits):
        calls.append(root)
        if len(calls) == 2:
            raise OSError("lost access")
        return capture(root, limits)

    monkeypatch.setattr(tracking, "capture_workspace_files", fail_after)
    seen = []
    agent = agent_for(tmp_path, Script([command()], DONE), CommandWorkspaceTracker(seen.append),
                      Backend(ExecutionError("original")))
    assert agent.run("task") == "done"
    assert len(calls) == 2
    assert "original" in agent.session.items[-2].content
    assert seen[0].changes == WorkspaceChanges((), (), (), (".",))
