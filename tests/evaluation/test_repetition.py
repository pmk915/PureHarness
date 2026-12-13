import json

import pytest

from pureharness.cli import main
from pureharness.evaluation.repetition import inspect_repetition, repetition_evidence
from pureharness.messages import ToolCall, ToolResult
from pureharness.run_record import RunRecordBuilder, ModelInvocationRecord
from pureharness.trace import RunTrace, StepTrace


def record(actions):
    builder = RunRecordBuilder("test", None)
    steps = []
    for i, (tool, args, output, code) in enumerate(actions):
        builder.record_model_invocation(ModelInvocationRecord(
            step=i, context_strategy="fixture", estimated_history_tokens=1,
            estimated_task_state_tokens=0, registered_tool_count=1,
            exposed_tool_count=1, estimated_tool_schema_tokens=0,
            selector_strategy="fixture", trajectory_compacted=False,
            compacted_source_units=0, compacted_tool_results=0,
        ))
        builder.record_tool_calls(1)
        builder.record_tool_execution()
        builder.record_tool_result(is_error=False)
        steps.append(StepTrace(i, [ToolCall(tool, args, str(i))],
                               [ToolResult(tool, output, str(i), exit_code=code)]))
    return builder.finalize(RunTrace(steps=steps, end_reason="max_steps_exceeded"))


def check(code=0, output="private output"):
    return ("run_command", {"argv": ["private"], "purpose": "verification"}, output, code)


READ = ("read_file", {"path": "private"}, "private data", None)


def test_observation_changes_and_structured_exit_codes_split_spans():
    run = record([check()] * 3 + [check(1)] * 3 + [check(1, "changed")])
    evidence = inspect_repetition(run)
    assert evidence["repeated_actions"] == dict(
        exploration=0, verification_zero=2, verification_nonzero=2)
    assert evidence["stagnation_spans"] == [
        dict(start_step=1, end_step=2, kinds=["verification_zero"]),
        dict(start_step=4, end_step=5, kinds=["verification_nonzero"]),
    ]


@pytest.mark.parametrize("boundary", [
    ("apply_patch", {}, "ok", None),
    ("run_command", {"argv": ["check.py"]}, "exit_code: 0", 0),
    ("other", {}, "", None),
    check(None),
])
def test_uncertain_effects_reset_comparisons(boundary):
    evidence = inspect_repetition(record([check(), boundary, check(), check()]))
    assert evidence["repeated_actions"]["verification_zero"] == 1
    assert not evidence["stagnation_spans"]


def test_same_step_repeats_mixed_steps_and_gaps_cannot_form_spans():
    def read(step, prior=None):
        row = dict(step=step, tool="read_file", error=False)
        if prior is not None:
            row.update(repeat_of=prior, unchanged=True)
        return row

    timeline = [read(0), read(0, 0), read(1, 1), read(1), read(2, 3), read(4, 4),
                read(5, 5), dict(step=6, tool="read_file", error=True), read(7, 6)]
    evidence = repetition_evidence(timeline)
    assert evidence["repeated_actions"]["exploration"] == 3
    assert evidence["stagnation_spans"] == []


def test_verification_blocks_old_read_comparison():
    evidence = inspect_repetition(record([READ, check(), READ, READ]))
    assert evidence["repeated_actions"]["exploration"] == 1
    assert not evidence["stagnation_spans"]


def test_cli_offline_inspection_is_sanitized_and_preserves_record(tmp_path):
    run = record([READ] * 4)
    path = tmp_path / "run.json"
    path.write_text(run.to_json())
    lines = []
    assert main(["inspect", str(path), "--repetition"], output_fn=lines.append,
                model_factory=lambda _: pytest.fail("offline only")) == 0
    assert len(lines) == 1
    assert "private" not in lines[0]
    assert json.loads(lines[0]) == inspect_repetition(run)
    assert json.loads(lines[0])["stagnation_spans"] == [
        dict(start_step=1, end_step=3, kinds=["exploration"])]
    assert path.read_text() == run.to_json()
