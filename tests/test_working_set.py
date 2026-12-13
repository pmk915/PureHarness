import json
from copy import deepcopy
from itertools import permutations
from pathlib import Path

import pytest

from pureharness.agent import Agent
from pureharness.benchmark import BenchmarkConfig, load_benchmark_tasks
from pureharness.cli import main
from pureharness.coding_working_set import coding_working_set
from pureharness.context import (
    ContextBudget, ContextBudgetExceeded, RunContext, WorkingSetContextBuilder,
)
from pureharness.messages import Message, ToolCall, ToolResult
from pureharness.semantic_summary import SummaryPolicy


def builder(limit=600):
    return WorkingSetContextBuilder(ContextBudget(limit), coding_working_set)


def pair(path, text, key, name="read_file", error=False):
    return [ToolCall(name, {"path": path}, key), ToolResult(name, text, key, error)]


def results(compiled):
    return [item.content for item in compiled.items if isinstance(item, ToolResult)]


def test_three_file_window_across_orders():
    task = next(t for t in load_benchmark_tasks(Path("benchmarks/tasks"))
                if t.task_id == "long_horizon")
    context = BenchmarkConfig("W", "working_set", 600, "deterministic",
                              "identity", True, "static").create_context_builder()
    files = {name: (task.fixture_path / name).read_text()
             for name in ("SPEC.md", "pipeline.py", "check.py")}
    for order in permutations(files):
        history = [Message("user", task.prompt)]
        for i, name in enumerate(order):
            history += pair(name, files[name], str(i) * 25)
        compiled = context.compile(history)
        assert compiled.working_set_retained == 3
        assert compiled.estimated_tokens <= 600
        assert results(compiled) == [files[name] for name in order]


def test_deduplicate_and_invalidate_with_incremental_equivalence():
    history = pair("a", "old", "1") + pair("./a", "old", "2") + pair("b", "keep", "3")
    original = deepcopy(history)
    context = builder()
    run = RunContext(context)
    first = run.compile(history, 0)
    assert results(first) == ["old", "keep"]
    assert history == original
    assert first.working_set_obsolete == 1
    cursor = len(history)
    history += pair("a", "edited", "4", "apply_patch") + pair("a", "new", "5")
    second = run.compile(history, cursor)
    assert results(second) == ["keep", "edited", "new"]
    assert second == context.compile(history)
    assert run.bounded(history, 130) == context.compile_bounded(history, 130)
    assert len(history) == 10


@pytest.mark.parametrize("boundary", [
    pair("a", "failed", "2", error=True),
    pair("a", "written", "2", "write_file"),
    pair("b", "command", "2", "run_command", True),
    pair("b", "unknown", "2", "custom"),
    [Message("user", "next")],
])
def test_obsolete_read_is_never_restored(boundary):
    history = pair("a", "old", "1") + boundary
    compiled = builder().compile(history)
    assert compiled.items == boundary
    assert compiled.working_set_obsolete == 1


def test_dynamic_budget_projection_and_overlapping_batches():
    calls = [ToolCall("read_file", {"path": key}, key) for key in "ab"]
    batch = calls + [ToolResult("read_file", key, key) for key in "ba"]
    context = builder()
    cost = context.estimate_tokens(batch)
    assert context.compile_bounded(batch, cost).items == batch
    with pytest.raises(ContextBudgetExceeded):
        context.compile_bounded(batch, cost - 1)
    history = pair("large", "x" * 20000, "1")
    compiled = builder(3000).compile(history)
    assert compiled.compacted_tool_results == 1
    assert compiled.estimated_tokens == context.estimate_tokens(compiled.items)
    assert len(history[1].content) == 20000


def test_working_set_pressure_and_summary_sources():
    context = builder()
    history = pair("a", "a" * 700, "1") + pair("b", "b" * 700, "2")
    compiled = context.compile_bounded(history, 300)
    assert compiled.working_set_retained == compiled.working_set_evicted == 1
    assert compiled.items == history[-2:]
    assert compiled.estimated_tokens <= 300
    assert compiled.summary_indices == (0,)


def test_cli_opt_in_and_wire_metrics(tmp_path):
    class Model:
        def generate(self, messages, tools):
            return Message("assistant", "done")

    lines = []
    args = ["run", "test", "--workspace", str(tmp_path), "--working-set", "--output", "jsonl"]
    options = dict(model_factory=lambda name: Model(), output_fn=lines.append)
    assert main(args, **options) == 2
    args += ["--history-token-budget", "600"]
    assert main(args + ["--summary-model", "fake"], **options) == 0
    lines.clear()
    assert main(args, **options) == 0
    events = [json.loads(line) for line in lines]
    payload = next(e["payload"] for e in events if e["event"] == "context_built")
    assert payload["context_strategy"] == "WorkingSet"
    assert payload["working_set_retained"] == payload["working_set_evicted"] == 0
    assert payload["working_set_obsolete"] == 0


def test_adaptive_selection_keeps_freshest_then_more_complete_files():
    history = (pair("a", "a" * 100, "1") + pair("b", "b" * 100, "2")
               + pair("big", "x" * 500, "3") + pair("latest", "z" * 200, "4"))
    context = builder(300)
    compiled = context.compile(history)
    assert results(compiled) == ["a" * 100, "b" * 100, "z" * 200]
    assert compiled.summary_indices == (2,)
    assert compiled.estimated_tokens <= 300


def test_sparse_summary_uses_exact_omissions_and_expires_on_edit():
    from pureharness.semantic_summary import RunSummary

    class Summarize:
        calls = []

        def generate(self, messages, tools):
            self.calls.append(json.loads(messages[-1].content))
            return Message("assistant", "evidence")

    model = Summarize()
    summary = RunSummary(SummaryPolicy(model))
    context = RunContext(builder(300))
    history = (pair("a", "obsolete", "1") + pair("a", "new", "2")
               + pair("big", "x" * 900, "3") + pair("b", "recent", "4"))
    compiled = context.compile(history, 0)
    assert compiled.summary_indices == (2,)
    before = deepcopy(history)
    first = summary.augment(compiled, history, context, lambda: None, 8000)
    assert first == summary.augment(compiled, history, context, lambda: None, 8000)
    assert first.items[1:] == compiled.items
    assert first.estimated_tokens <= 300
    assert history == before
    assert len(model.calls) == 1
    assert [x["call_id"] for x in model.calls[0]["pairs"][0]] == ["3", "3"]
    history += pair("big", "changed", "5", "apply_patch")
    changed = context.compile(history, len(before))
    assert summary.augment(changed, history, context, lambda: None, 8000) == changed
    assert len(model.calls) == 1


def test_command_confirmation_is_bounded_and_replayable(tmp_path):
    from pureharness.coding_tools import create_coding_tools
    from pureharness.execution import CommandResult
    from pureharness.run_record import RunRecord
    from pureharness.session_store import JsonlSessionStore
    from pureharness.tool_executor import ToolExecutor
    from pureharness.tools import ToolRegistry
    from pureharness.workspace_discipline import WorkspaceDiscipline

    for name in ("keep", "changed", "removed", "link"):
        (tmp_path / name).write_text(name)

    class Backend:
        def execute(self, argv, *, cwd, timeout):
            (tmp_path / "changed").write_text("different")
            (tmp_path / "removed").unlink()
            (tmp_path / "link").unlink()
            (tmp_path / "link").symlink_to(tmp_path / "keep")
            return CommandResult(3, "untrusted", "")

    class Model:
        requests = []

        def generate(self, messages, tools):
            self.requests.append(messages)
            if len(self.requests) == 1:
                return [ToolCall("read_file", {"path": name}, name)
                        for name in ("keep", "changed", "removed", "link")] + [
                    ToolCall("run_command", {"argv": ["anything"]}, "cmd")]
            return Message("assistant", "done")

    registry = ToolRegistry()
    for tool in create_coding_tools(tmp_path, execution_backend=Backend()):
        registry.register(tool)
    model = Model()
    agent = Agent(model, tools=registry, context_builder=builder(),
                  tool_executor=ToolExecutor(registry, precondition=WorkspaceDiscipline(
                      tmp_path, confirm_after_command=True)))
    assert agent.run("task") == "done"
    observed = [x for x in model.requests[-1] if isinstance(x, ToolResult)]
    assert [x.call_id for x in observed] == ["keep", "cmd"]
    assert observed[-1].confirmed_paths == ("keep",)
    assert observed[-1].exit_code == 3
    store = JsonlSessionStore(tmp_path / "sessions")
    store.save("check", agent.session)
    restored = store.load("check")
    assert restored.items == agent.session.items
    assert builder().compile(restored.items).working_set_retained == 1
    assert RunRecord.from_json(agent.last_run_record.to_json()) == agent.last_run_record
