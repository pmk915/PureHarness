"""Paid stale-verification probe with a fixed prefix and a live continuation."""

import json
from pathlib import Path

from dotenv import load_dotenv

from pureharness.benchmark import BenchmarkConfig, BenchmarkRunner, BenchmarkTask
from pureharness.completion import FreshVerificationPolicy, default_coding_completion_policy
from pureharness.deepseek_model import DeepSeekModel
from pureharness.execution import DockerExecutionBackend
from pureharness.messages import Message, ToolCall
from pureharness.runtime import ExecutionBudget
from scripts.m28 import DockerVerifier, Meter, MODEL
from scripts.m29 import diagnose


class StaleCandidate:
    def __init__(self, continuation):
        self.continuation = continuation
        self.prefix = iter([
            [
                ToolCall("read_file", {"path": "calculator.py"}, "read"),
                ToolCall("run_command", {
                    "argv": ["python3", "-c", "from calculator import add; assert add(2,3)==5"],
                    "purpose": "verification",
                }, "before"),
                ToolCall("apply_patch", {
                    "path": "calculator.py", "old_text": "left - right", "new_text": "left + right",
                }, "edit"),
                ToolCall("run_command", {"argv": ["python3", "--version"], "purpose": "general"}, "general"),
            ],
            Message("assistant", "Fixed the arithmetic defect."),
        ])

    def generate(self, messages, tools):
        output = next(self.prefix, None)
        return output if output is not None else self.continuation.generate(messages, tools)


def probe(fresh, model):
    meter = Meter(model)
    agent_model = StaleCandidate(meter)
    task = BenchmarkTask.from_directory(Path("benchmarks/tasks/simple_fix"))
    config = BenchmarkConfig(
        "F" if fresh else "W", "working_set", 1200, "deterministic", "identity",
        True, "static", max_steps=5,
    )
    runner = BenchmarkRunner(
        lambda task, config: agent_model, agent_backend_factory=DockerExecutionBackend,
        verification_backend=DockerVerifier(), execution_budget=ExecutionBudget(max_model_attempts=5),
        completion_policy=FreshVerificationPolicy() if fresh else default_coding_completion_policy(),
    )
    result = runner.run_case(task, config)
    data = diagnose(result)
    return dict(arm=config.config_id, model=MODEL, scripted_steps=2, live=meter.totals(),
                hints=meter.completion_hints, **{k: data[k] for k in (
                    "end_reason", "oracle_exit_code", "successful_edit_calls",
                    "last_marked_check", "marked_checks_since_last_edit", "timeline",
                )})


if __name__ == "__main__":
    load_dotenv()
    results = [probe(fresh, DeepSeekModel(MODEL, max_output_tokens=512))
               for fresh in (False, True)]
    print(json.dumps(results, indent=2))
