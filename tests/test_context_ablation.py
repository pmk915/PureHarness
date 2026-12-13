from types import SimpleNamespace

from pureharness.context import ContextBudget, RunContext, TokenBudgetContextBuilder
from pureharness.messages import Message, ToolCall, ToolResult
from pureharness.trace import StepTrace
from pureharness.trajectory_compaction import DeterministicToolTrajectoryCompactor
from scripts.context_ablation import compare


def test_cached_units_match_full_rebuild_and_expire_on_prefix_change(monkeypatch):
    compactor = DeterministicToolTrajectoryCompactor(
        compaction_trigger_tokens=120, recent_raw_tokens=60,
    )
    builder = TokenBudgetContextBuilder(ContextBudget(500), trajectory_compactor=compactor)
    runtime = RunContext(builder)
    calls = []
    original = compactor._compact_tool_unit

    def count(unit, estimator):
        calls.append(unit.items[0].name)
        return original(unit, estimator)

    monkeypatch.setattr(compactor, "_compact_tool_unit", count)
    history = [Message("user", "start")]
    for i in range(4):
        cursor = len(history) if i else 0
        history.extend([ToolCall(f"tool{i}", {}, str(i)),
                        ToolResult(f"tool{i}", "x" * 800, str(i))])
        result = runtime.compile(history, cursor)
        assert result.items[-2:] == history[-2:]
        assert result.estimated_tokens <= 500
    assert calls == ["tool0", "tool1", "tool2"]
    assert result == builder.compile(history)
    history[1] = ToolCall("other", {}, "0")
    history[2] = ToolResult("other", "y" * 800, "0")
    assert runtime.compile(history, 0) == builder.compile(history)
    assert runtime.bounded(history, 300) == builder.compile_bounded(history, 300)


def test_offline_comparison_keeps_raw_content_private_and_counts_overflow():
    secret = "private-output" * 2000
    steps = [
        StepTrace(0, [ToolCall("read_file", {"path": "file"}, "a")],
                  [ToolResult("read_file", secret, "a")]),
        StepTrace(1, Message("assistant", "done")),
    ]
    report = compare(SimpleNamespace(trace=SimpleNamespace(steps=steps)), budget=3500, repeats=1)
    assert secret[:40] not in str(report)
    assert report["steps"] == 2
    assert report["configs"]["budget_only"]["overflows"] == 1
    assert report["configs"]["projection"]["overflows"] == 0
    engineered = report["configs"]["context_engineered"]
    assert engineered["tail_prefix_items"] > engineered["front_prefix_items"]
