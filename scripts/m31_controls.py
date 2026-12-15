"""Scripted controls for the benchmark scorer. Only fixed fixture commands run."""

from dataclasses import replace
from pathlib import Path

from pureharness.benchmark import BenchmarkConfig, BenchmarkRunner, BenchmarkTask
from pureharness.experiment import ExperimentRunner
from pureharness.messages import Message, ToolCall
from pureharness.model import ModelError


def scenarios():
    read = ToolCall("read_file", {"path": "active.txt"}, "active")
    edit = ToolCall("apply_patch", {
        "path": "active.txt", "old_text": "preview", "new_text": "stable",
    }, "edit")
    check = ToolCall("run_command", {
        "argv": ["python3", "check.py"], "purpose": "verification",
    }, "check")
    drift = ToolCall("run_command", {
        "argv": ["python3", "-c", "from pathlib import Path; Path('active.txt').write_text('preview')"],
        "purpose": "general",
    }, "drift")
    done = Message("assistant", "Finished.")
    return {
        "distractor": [
            [ToolCall("read_file", {"path": "CURRENT.md"}, "current"),
             ToolCall("read_file", {"path": "LEGACY.md"}, "old"), read],
            [edit], [check], done,
        ],
        "wrong_target": [
            [ToolCall("read_file", {"path": "archived.txt"}, "archive")],
            [ToolCall("apply_patch", {
                "path": "archived.txt", "old_text": "legacy", "new_text": "stable",
            }, "wrong"), read, edit, check], done,
        ],
        "failed_then_fixed": [[check], [replace(check, call_id="again")],
                              [read, edit, replace(check, call_id="after")], done],
        "stale_check": [[read, check, edit], done],
        "drift_after_check": [[read, edit, check, drift], done],
        "repeat_to_limit": [[replace(read, call_id=str(i))] for i in range(4)],
        "pass_at_limit": [[read], [edit], [check], [replace(read, call_id="last")]],
        "provider_failure": [[read, edit], ModelError("controlled provider failure")],
    }


class Script:
    def __init__(self, outputs):
        self.outputs = iter(outputs)

    def generate(self, messages, tools):
        output = next(self.outputs)
        if isinstance(output, Exception):
            raise output
        return output


def controls(*, docker=False):
    options = {}
    if docker:
        from pureharness.execution import DockerExecutionBackend
        from scripts.m28 import DockerVerifier
        options.update(agent_backend_factory=DockerExecutionBackend,
                       verification_backend=DockerVerifier())
    fixture = BenchmarkTask.from_directory(Path("benchmarks/v2/tasks/release_channel"))
    scripts = scenarios()
    tasks = [replace(fixture, task_id=name) for name in scripts]
    config = BenchmarkConfig("controls", "token_budget", 1200, "deterministic",
                             "identity", True, "static", max_steps=4)
    runner = BenchmarkRunner(lambda task, config: Script(scripts[task.task_id]),
                             completion_policy=None, **options)
    return ExperimentRunner(runner, model_id="scripted").run(tasks, [config])
