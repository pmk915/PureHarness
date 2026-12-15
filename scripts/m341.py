"""Offline model-context probes for the route migration fixture."""

import argparse
import json
from pathlib import Path

from pureharness.benchmark import BenchmarkConfig, BenchmarkRunner, BenchmarkTask
from pureharness.messages import Message, ToolCall, ToolResult
from scripts.m29 import diagnose
from scripts.m31 import score

ROOT = Path("benchmarks/v2/tasks/route_migration")
SERVICES = ("billing", "orders", "returns", "search", "catalog", "media")
SCENARIOS = ("correct", "wrong_route", "late_drift", "repeat")


def read(service, key):
    return ToolCall("read_file", {"path": service + ".ini"}, key)


def patch(service, old, new):
    return ToolCall("apply_patch", {
        "path": service + ".ini", "old_text": "upstream=" + old, "new_text": "upstream=" + new,
    }, "edit-" + service)


def trajectory(scenario):
    yield ToolCall("read_file", {"path": "CURRENT.md"}, "plan")
    yield read("archive", "frozen")
    for index, service in enumerate(SERVICES):
        yield read(service, "before-" + service)
        route = "amber" if index < 3 else "violet"
        if scenario == "wrong_route" and service == "media":
            route = "amber"
        yield patch(service, "old", route)
    yield ToolCall("run_command", {
        "argv": ["python3", "check.py"], "purpose": "verification",
    }, "check")
    for service in SERVICES:
        yield read(service, "audit-" + service)
    if scenario == "repeat":
        for index in range(3):
            yield read("media", f"repeat-{index}")
    if scenario == "late_drift":
        yield read("archive", "rollback")
        yield patch("archive", "old", "amber")


class Probe:
    """Observe structured evidence without changing the scripted actions."""

    def __init__(self, scenario):
        self.calls = trajectory(scenario)
        self.plan = (ROOT / "workspace/CURRENT.md").read_text()
        self.visible = {}

    def generate(self, messages, tools):
        call = next(self.calls, None)
        key = call.call_id if call else "finish"
        if key in ("edit-billing", "edit-media", "audit-billing", "finish"):
            results = {m.call_id: m for m in messages if isinstance(m, ToolResult) and not m.is_error}
            self.visible[key] = dict(
                plan="plan" in results and results["plan"].content == self.plan,
                first_edit="edit-billing" in results,
                check_zero="check" in results and results["check"].exit_code == 0,
            )
        return [call] if call else Message("assistant", "Finished.")


def iter_cases(*, docker=False, probe_factory=Probe, verification_context=False):
    options = dict(verification_context=verification_context)
    if docker:
        from pureharness.execution import DockerExecutionBackend
        from scripts.m28 import DockerVerifier
        options.update(agent_backend_factory=DockerExecutionBackend,
                       verification_backend=DockerVerifier())
    task = BenchmarkTask.from_directory(ROOT)
    for budget in (600, 2400):
        for arm in ("recent", "compact", "working_set"):
            config = BenchmarkConfig(
                arm, "working_set" if arm == "working_set" else "token_budget",
                budget, "deterministic", "deterministic" if arm == "compact" else "identity",
                True, "static", max_steps=26,
            )
            for scenario in SCENARIOS:
                probe = probe_factory(scenario)
                runner = BenchmarkRunner(lambda task, config: probe, completion_policy=None, **options)
                result = runner.run_case(task, config)
                record = result.run_record
                facts = score(diagnose(result))
                if (facts["end"] != "completed" or facts["tool_errors"]
                        or facts["pairs"] != record.step_count - 1 or "finish" not in probe.visible):
                    raise ValueError(f"Invalid trajectory for {arm}/{budget}/{scenario}: {facts}")
                row = dict(
                    budget=budget, arm=arm, scenario=scenario, steps=record.step_count,
                    estimated_history_sum=record.sum_estimated_history_tokens,
                    compactions=record.trajectory_compaction_count, visible=probe.visible, **facts,
                )
                yield row, probe, record


def controls(*, docker=False):
    return [row for row, _, _ in iter_cases(docker=docker)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docker", action="store_true")
    print(json.dumps(controls(docker=parser.parse_args().docker), indent=2))
