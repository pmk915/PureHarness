"""M35.4 three-arm Docker pilot. Only --live calls a paid provider."""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from pureharness.benchmark import BenchmarkConfig, BenchmarkRunner, BenchmarkTask
from pureharness.command_workspace import CommandWorkspaceTracker
from pureharness.completion import FreshVerificationPolicy
from pureharness.context import ContextBuilder
from pureharness.deepseek_model import DeepSeekModel
from pureharness.evaluation.repetition import EDITS, READS
from pureharness.execution import DockerExecutionBackend
from pureharness.messages import Message, ToolCall
from pureharness.runtime import ExecutionBudget
from scripts.benchmark_metrics import CaseMetrics, pilot_totals
from scripts.m28 import DockerVerifier, HISTORY, MODEL, Meter
from scripts.m29 import diagnose
from scripts.m31 import score
from scripts.m341 import ROOT

ARMS = ("off", "budget", "recovery")
REPAIR = Path("benchmarks/tasks/long_horizon")
ROTATION = (
    *((ROOT, arm, 26, 0) for arm in ARMS),
    *((REPAIR, arm, 10, 3) for arm in ("budget", "recovery", "off")),
)


def action(call):
    if call.name in READS:
        return "read"
    if call.name in EDITS:
        return "edit"
    if call.name == "run_command":
        return "check" if call.arguments.get("purpose") == "verification" else "command"
    return "other"


class PilotModel:
    """Run identical warm-up calls through Agent. Meter only subsequent requests."""

    def __init__(self, model, prefix):
        self.meter = Meter(model)
        self.remaining = prefix
        self.estimator = ContextBuilder()
        self.responses = []
        self.last_usage = None

    def generate(self, messages, tools):
        if self.remaining:
            self.remaining -= 1
            return [ToolCall("read_file", {"path": "SPEC.md"}, f"warmup-{self.remaining}")]
        hint = None
        cost = 0
        for item in messages:
            if isinstance(item, Message) and item.role == "system":
                for mode in ("budget", "recovery"):
                    if item.content.startswith(f"[PureHarness {mode.title()} Advisory]"):
                        if hint is not None:
                            raise ValueError("Duplicate advisory")
                        hint = mode
                        cost = self.estimator.estimate_tokens([item])
        response = dict(hint=hint, estimate=cost, actions=[])
        self.responses.append(response)
        try:
            output = self.meter.generate(messages, tools)
            response["actions"] = (["answer"] if isinstance(output, Message)
                                   else [action(call) for call in output])
            return output
        finally:
            self.last_usage = self.meter.last_usage


def run_case(root, arm, limit, prefix, model, *, docker=True):
    task = BenchmarkTask.from_directory(root)
    pilot = PilotModel(model, prefix)
    metrics = CaseMetrics()
    runner = BenchmarkRunner(
        lambda task, config: pilot,
        agent_backend_factory=DockerExecutionBackend if docker else None,
        verification_backend=DockerVerifier() if docker else None,
        workspace_tracker_factory=CommandWorkspaceTracker,
        completion_policy=FreshVerificationPolicy(), verification_context=True,
        budget_advisory=arm == "budget", recovery_advisory=arm == "recovery",
        execution_budget=ExecutionBudget(max_model_attempts=limit + prefix),
    )
    config = BenchmarkConfig(arm, "working_set", HISTORY, "deterministic", "identity",
                             True, "static", max_steps=limit + prefix)
    result = runner.run_case(task, config, listener=metrics.observe)
    facts = diagnose(result)
    timeline = facts["timeline"]
    if prefix and (len(timeline) < prefix or any(
        e["step"] != i or e["tool"] != "read_file" or e["error"]
        or (i and not e.get("unchanged")) for i, e in enumerate(timeline[:prefix])
    )):
        raise ValueError("Invalid warm-up")
    # Each seeded read after the first contributes one strict repeat.
    return dict(
        task=task.task_id, arm=arm, limit=limit, prefix=prefix, model=MODEL, history_budget=HISTORY,
        usage=pilot.meter.totals(), responses=pilot.responses,
        checks=sum(bool(e.get("verification")) for e in timeline),
        edits=facts["successful_edit_calls"],
        changed_intervals=metrics.changed_intervals,
        incomplete_intervals=metrics.incomplete_intervals,
        read_repeats=facts["repetition_evidence"]["repeated_actions"]["exploration"]
                     - max(0, prefix - 1),
        **score(facts),
    )


def live(path):
    load_dotenv()
    with path.open("x", encoding="utf-8") as stream:
        for args in ROTATION:
            row = run_case(*args, DeepSeekModel(MODEL, max_output_tokens=1024))
            print(json.dumps(row), file=stream, flush=True)
            print(row["task"], row["arm"], row["end"], row["usage"]["attempts"], flush=True)
            if row["end"] == "model_error":
                raise SystemExit("Stopped after provider failure")


def report(rows):
    for row, (root, arm, limit, prefix) in zip(rows, ROTATION, strict=True):
        if (row["task"], row["arm"], row["limit"], row["prefix"], row["model"],
                row["history_budget"]) != (root.name, arm, limit, prefix, MODEL, HISTORY):
            raise ValueError("Unexpected settings or order")
        responses = row["responses"]
        if not 0 < len(responses) == row["usage"]["attempts"] <= limit:
            raise ValueError("Invalid attempt count")
        for response in responses:
            if response["hint"] is not None and (arm == "off" or response["hint"] != arm):
                raise ValueError("Unexpected advisory")
        if prefix and responses[0]["hint"] != (None if arm == "off" else arm):
            raise ValueError("Missing seeded advisory")
    totals = {}
    for arm in ARMS:
        cases = [row for row in rows if row["arm"] == arm]
        hints = [r for c in cases for r in c["responses"] if r["hint"]]
        metrics = dict(hint_requests=len(hints), hint_estimate=sum(r["estimate"] for r in hints))
        for field in ("passed", "read_repeats", "checks", "edits", "changed_intervals"):
            metrics[field] = sum(c[field] for c in cases)
        metrics.update(pilot_totals(cases))
        totals[arm] = metrics
    return dict(totals=totals, cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", type=Path, help="New JSONL path for six paid Docker cases")
    mode.add_argument("--report", type=Path, help="Aggregate saved cases offline")
    args = parser.parse_args()
    if args.live:
        live(args.live)
    else:
        print(json.dumps(report([json.loads(line) for line in args.report.read_text().splitlines()]),
                         indent=2, allow_nan=False))
