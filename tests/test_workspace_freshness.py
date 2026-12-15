"""M32.3 cross-checks for command observations, confirmation and completion."""

import os
from functools import partial

import pytest

from pureharness.agent import Agent
from pureharness.coding_tools import create_coding_tools
from pureharness.coding_working_set import coding_working_set
from pureharness.command_workspace import CommandWorkspaceTracker
from pureharness.completion import FreshVerificationPolicy
from pureharness.context import ContextBudget, WorkingSetContextBuilder
from pureharness.events import ToolEventBuffer
from pureharness.execution import CommandResult, ExecutionTimeoutError
from pureharness.messages import Message, ToolCall, ToolResult
from pureharness.observability import event_to_wire
from pureharness.run_record import RunRecord
from pureharness.session_store import JsonlSessionStore
from pureharness.tool_executor import ToolExecutor
from pureharness.tools import RiskLevel, Tool, ToolRegistry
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
    assert agent.coding_phase_snapshot.phase.value == "unknown"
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


@pytest.mark.parametrize("batch,phase,intervals", [
    ([command("noop")], "exploration", 0),
    ([CHECK, EDIT], "structured_edit", 0),
    ([EDIT, CHECK], "post_check", 0),
    ([command("nonzero", verify=True)], "post_check", 0),
    ([CHECK, command("write"), command("noop")], "workspace_changed", 1),
    ([command("write"), CHECK], "post_check", 1),
    ([command("write", verify=True)], "unknown", 1),
    ([command("timeout"), command("noop")], "unknown", 0),
])
def test_phase_respects_execution_order_and_resets(tmp_path, batch, phase, intervals):
    agent = build(tmp_path, [batch, DONE, DONE])
    agent.completion_policy = None
    agent.run("first")
    snapshot = agent.coding_phase_snapshot
    assert snapshot.phase.value == phase
    assert snapshot.changed_command_intervals == intervals
    assert snapshot.changed_command_gaps == 0
    assert "coding_phase" not in agent.last_run_record.to_json()
    assert "coding_phase" not in str(agent.session.items)
    assert "coding_phase" not in str(agent.model.requests)
    agent.run("second")
    snapshot = agent.coding_phase_snapshot
    assert snapshot.phase.value == "exploration"
    assert snapshot.changed_command_intervals == snapshot.changed_command_gaps == 0


def test_changed_gap_is_not_attributed_to_the_following_command(tmp_path):
    def external_change():
        (tmp_path / "external").write_text("other writer")
        return [command("noop")]

    agent = build(tmp_path, [[CHECK], external_change, DONE, DONE])
    agent.run("task")
    snapshot = agent.coding_phase_snapshot
    assert snapshot.phase.value == "workspace_changed"
    assert snapshot.changed_command_gaps == 1
    assert agent.coding_evidence_snapshot.workspace_mutations == snapshot.changed_command_intervals == 0
    assert agent.coding_evidence_snapshot.fresh_verification_state.value == "stale"


def test_partial_scan_counts_known_changes_without_claiming_progress(tmp_path):
    (tmp_path / "large").write_bytes(b"x" * 10)
    agent = build(tmp_path, [[command("new")], DONE, DONE], limits=ScanLimits(max_file_bytes=2))
    agent.run("task")
    assert agent.coding_phase_snapshot.phase.value == "unknown"
    assert agent.coding_phase_snapshot.changed_command_intervals == 1


def test_partial_gap_does_not_clear_prior_uncertainty(tmp_path):
    large = tmp_path / "large"
    large.write_bytes(b"too big")

    def change_between_commands():
        large.unlink()
        (tmp_path / "extra").touch()
        return [command("noop")]

    agent = build(tmp_path, [[command("first")], change_between_commands, DONE, DONE],
                  limits=ScanLimits(max_file_bytes=2))
    agent.run("task")
    snapshot = agent.coding_phase_snapshot
    assert snapshot.changed_command_gaps == 1
    assert snapshot.changed_command_intervals == 0
    assert snapshot.phase.value == "unknown"


@pytest.mark.parametrize("action", ["write", "oversize", "check"])
def test_first_check_cannot_hide_changes_or_partial_scans(tmp_path, action):
    if action == "oversize":
        (tmp_path / "large").write_bytes(b"too big")
    agent = build(tmp_path, [[command(action, verify=True)], EARLY, DONE],
                  limits=ScanLimits(max_file_bytes=2 if action == "oversize" else 100))
    clean = action == "check"
    assert agent.run("test") == ("early" if clean else "done")
    assert reasons(agent) == ([] if clean else ["verification_unknown"])
    evidence = agent.coding_evidence_snapshot
    assert evidence.workspace_mutations == 0
    assert evidence.last_verification_exit_code == 0
    assert evidence.fresh_verification_state.value == ("execution_only" if clean else "outcome_unknown")


@pytest.mark.parametrize("risk,effects", [(RiskLevel.WRITE, False), (RiskLevel.READ, True),
                                          (RiskLevel.READ, False)])
def test_plugin_effects_invalidate_zero_without_inventing_edits(tmp_path, risk, effects):
    effectful = effects or risk is RiskLevel.WRITE

    def plugin():
        if effectful:
            (tmp_path / "target").write_text("custom")
            raise RuntimeError("after write")
        return "read"

    call = ToolCall("plugin", {}, "extra")
    agent = build(tmp_path, [[EDIT, CHECK, call], EARLY, DONE], verification_context=True)
    agent.tools.register(Tool("plugin", "custom", {}, plugin, risk_level=risk, side_effects=effects))
    assert agent.run("test") == ("done" if effectful else "early")
    assert reasons(agent) == (["verification_unknown"] if effectful else [])
    assert agent.coding_phase_snapshot.phase.value == ("unknown" if effectful else "post_check")
    evidence = agent.coding_evidence_snapshot
    assert evidence.workspace_mutations == evidence.verification_exit_zero == 1
    assert evidence.fresh_verification_state.value == ("outcome_unknown" if effectful else "exit_zero")
    assert ("status=unknown" if effectful else "status=fresh") in str(agent.model.requests[1])


def test_check_can_establish_baseline_for_change_before_it_started(tmp_path):
    def change_between_commands():
        (tmp_path / "new").touch()
        return [CHECK]

    agent = build(tmp_path, [[command("noop")], change_between_commands, EARLY])
    assert agent.run("test") == "early"
    assert agent.coding_phase_snapshot.changed_command_gaps == 1
    assert agent.coding_evidence_snapshot.fresh_verification_state.value == "exit_zero"


def test_wrapped_command_retains_verification_contract(tmp_path):
    agent = build(tmp_path, [[EDIT, CHECK], EARLY])
    tool = agent.tools.get("run_command")
    tool.function = partial(tool.function)
    assert agent.run("test") == "early"
    assert agent.coding_evidence_snapshot.fresh_verification_state.value == "exit_zero"


def test_diagnostic_failure_preserves_tool_pair_and_later_events(tmp_path):
    class BrokenDiagnostics(ToolEventBuffer):
        def take_event(self, name, step, call_id):
            raise ValueError("diagnostic unavailable")

    calls = []
    call = ToolCall("plugin", {}, "extra")
    agent = build(tmp_path, [[call, CHECK], DONE])
    agent.tools.register(Tool("plugin", "custom", {}, lambda: calls.append(1) or "ok",
                              run_resource=BrokenDiagnostics()))
    completed = []
    agent.listeners.append(lambda event: completed.append(event.type))
    assert agent.run("test") == "done"
    assert calls == [1]
    assert agent.session.items[1:3] == [call, ToolResult("plugin", "ok", call_id="extra")]
    assert completed.count("tool_completed") == 2
    assert [str(error) for error in agent.listener_errors] == ["diagnostic unavailable"]
    assert agent.last_run_record.trace.steps[0].tool_result[0] == agent.session.items[2]


@pytest.mark.parametrize("batch,raw,fresh,phase", [
    ([EDIT, CHECK, command("noop")], "exit_zero", "exit_zero", "post_check"),
    ([EDIT, CHECK, command("write")], "exit_zero", "stale", "workspace_changed"),
    ([EDIT, CHECK, command("timeout")], "exit_zero", "outcome_unknown", "unknown"),
    ([EDIT, command("write", verify=True)], "exit_zero", "outcome_unknown", "unknown"),
    ([EDIT, command("nonzero", verify=True)], "exit_nonzero", "exit_nonzero", "post_check"),
    ([EDIT, command("timeout", verify=True)], "tool_error", "tool_error", "unknown"),
    ([CHECK, EDIT], "stale", "stale", "structured_edit"),
    ([command("write"), CHECK], "execution_only", "exit_zero", "post_check"),
    ([EDIT, CHECK, command("write"), command("again", verify=True)],
     "exit_zero", "exit_zero", "post_check"),
])
def test_same_batch_evidence_views_and_live_event(tmp_path, batch, raw, fresh, phase):
    agent = build(tmp_path, [batch, DONE, DONE])
    agent.run("test")
    evidence = agent.coding_evidence_snapshot
    assert evidence.completion_evidence_state.value == raw
    assert evidence.fresh_verification_state.value == fresh
    assert agent.coding_phase_snapshot.phase.value == phase
    snapshots = [event_to_wire(e)["payload"] for e in agent.events
                 if e.type == "coding_evidence_snapshot"]
    assert snapshots[-1]["terminal"]
    for item in snapshots:
        assert item["completion_evidence_state"] == raw
        assert item["fresh_verification_state"] == fresh
        assert item["coding_phase"] == phase
