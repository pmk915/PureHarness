import json
from pathlib import Path

import pytest

from pureharness.benchmark import BenchmarkConfig, BenchmarkRunner, load_benchmark_tasks
from pureharness.execution import CommandResult
from pureharness.messages import ToolCall
from scripts.m28_report import report
from scripts.m29 import diagnose


class Backend:
    def __init__(self, code):
        self.code = code

    def execute(self, argv, *, cwd, timeout):
        return CommandResult(self.code, "private output", "")


def scripted_case(calls, oracle=1):
    class Script:
        def generate(self, messages, tools):
            return [ToolCall(name, args, str(i)) for i, (name, args) in enumerate(calls)]

    task = next(t for t in load_benchmark_tasks(Path("benchmarks/tasks"))
                if t.task_id == "long_horizon")
    config = BenchmarkConfig("test", "token_budget", 600, "deterministic",
                             "deterministic", True, "static", max_steps=1)
    return BenchmarkRunner(lambda task, config: Script(),
                           agent_backend_factory=lambda workspace: Backend(7),
                           verification_backend=Backend(oracle)).run_case(task, config)


READ = ("read_file", {"path": "pipeline.py"})
PATCH = ("apply_patch", {"path": "pipeline.py", "old_text": "len(values) + 1",
                         "new_text": "len(values)"})
CHECK = ("run_command", {"argv": ["private"], "purpose": "verification"})


def test_ordered_evidence_and_independent_oracle():
    result = scripted_case([READ, READ, CHECK, PATCH, READ], oracle=0)
    original = result.to_json()
    evidence = diagnose(result)
    assert result.to_json() == original
    assert evidence["end_reason"] == "max_steps_exceeded"
    assert evidence["task_success"] is True
    assert evidence["unchanged_repeated_reads"] == 1
    assert evidence["successful_edit_calls"] == 1
    assert evidence["last_marked_check"] == "nonzero"
    assert evidence["marked_checks_since_last_edit"] == 0
    assert evidence["tool_errors"] == evidence["unpaired_calls"] == 0
    assert evidence["timeline"][4]["unchanged"] is False
    assert evidence["timeline"][4]["repeat_of"] == 1
    assert "private" not in json.dumps(evidence)
    assert "pipeline.py" not in json.dumps(evidence)


def test_edit_error_and_general_command_are_distinct():
    result = scripted_case([PATCH, ("run_command", {"argv": ["python3", "check.py"]})])
    evidence = diagnose(result)
    assert evidence["failed_edit_calls"] == evidence["tool_errors"] == 1
    assert evidence["last_marked_check"] is None
    assert evidence["timeline"][1]["exit_code"] == 7
    assert evidence["task_success"] is False


def test_missing_legacy_exit_code_is_unknown():
    result = scripted_case([READ, PATCH, CHECK])
    result.run_record.trace.steps[0].tool_result[-1].exit_code = None
    evidence = diagnose(result)
    assert evidence["last_marked_check"] == "unknown"
    assert evidence["marked_checks_since_last_edit"] == 1


def test_report_rejects_mixed_history_budgets(tmp_path):
    path = tmp_path / "mixed.jsonl"
    path.write_text("\n".join(json.dumps(dict(
        arm=arm, task="long_horizon", model="deepseek-v4-flash",
        history_budget=600 if arm == "A" else 2400,
    )) for arm in "ABCD"))
    with pytest.raises(ValueError, match="Incompatible"):
        report([path])


def test_long_horizon_raw_read_window_across_orders():
    """Reproduce the pilot's budget pressure independently of model sampling."""
    from itertools import permutations

    from pureharness.messages import Message, ToolResult

    task = next(t for t in load_benchmark_tasks(Path("benchmarks/tasks"))
                if t.task_id == "long_horizon")
    files = {name: (task.fixture_path / name).read_text()
             for name in ("SPEC.md", "pipeline.py", "check.py")}
    for budget in (600, 2400):
        builder = BenchmarkConfig("B", "token_budget", budget, "deterministic",
                                  "deterministic", True, "static").create_context_builder()
        for order in permutations(files):
            history = [Message("user", task.prompt)]
            for i, name in enumerate(order):
                history.extend([ToolCall("read_file", {"path": name}, str(i)),
                                ToolResult("read_file", files[name], str(i))])
            compiled = builder.compile(history)
            raw = [item.content for item in compiled.items if isinstance(item, ToolResult)]
            assert raw == [files[name] for name in (order[-1:] if budget == 600 else order)]
