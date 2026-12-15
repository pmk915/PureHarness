"""Paired verification-context pilot. Only --live calls a paid model."""

import argparse
import json
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

from pureharness.benchmark import BenchmarkConfig, BenchmarkRunner, BenchmarkTask
from pureharness.command_workspace import CommandWorkspaceTracker
from pureharness.completion import FreshVerificationPolicy
from pureharness.context import ContextBuilder
from pureharness.deepseek_model import DeepSeekModel
from pureharness.execution import DockerExecutionBackend
from pureharness.messages import Message
from pureharness.runtime import ExecutionBudget
from scripts.m28 import DockerVerifier, HISTORY, MODEL, Meter
from scripts.m29 import diagnose
from scripts.m31 import score
from scripts.m341 import ROOT

ROTATION = (
    (ROOT, 26, False), (ROOT, 26, True),
    (Path("benchmarks/tasks/long_horizon"), 10, True),
    (Path("benchmarks/tasks/long_horizon"), 10, False),
)


class ViewMeter(Meter):
    def __init__(self, model):
        super().__init__(model)
        self.statuses = Counter()
        self.view_tokens = 0
        self.estimator = ContextBuilder()

    def generate(self, messages, tools):
        for item in messages:
            if (isinstance(item, Message) and item.role == "system"
                    and item.content.startswith("[PureHarness Latest Verification] ")):
                status = item.content.rsplit(" status=", 1)[-1]
                if status not in {"fresh", "stale", "unknown", "no_observed_edit",
                                  "tool_error", "exit_nonzero", "unverified"}:
                    raise ValueError("Unexpected verification status")
                self.statuses[status] += 1
                self.view_tokens += self.estimator.estimate_tokens([item])
        return super().generate(messages, tools)


def run_case(root, limit, enabled):
    task = BenchmarkTask.from_directory(root)
    meter = ViewMeter(DeepSeekModel(MODEL, max_output_tokens=1024))
    runner = BenchmarkRunner(
        lambda task, config: meter, agent_backend_factory=DockerExecutionBackend,
        verification_backend=DockerVerifier(), workspace_tracker_factory=CommandWorkspaceTracker,
        completion_policy=FreshVerificationPolicy(), verification_context=enabled,
        execution_budget=ExecutionBudget(max_model_attempts=limit),
    )
    config = BenchmarkConfig("view" if enabled else "baseline", "working_set", HISTORY,
                             "deterministic", "identity", True, "static", max_steps=limit)
    facts = diagnose(runner.run_case(task, config))
    metrics = score(facts)
    repeats = facts["repetition_evidence"]["repeated_actions"]
    return dict(
        task=task.task_id, arm=config.config_id, limit=limit, model=MODEL, history_budget=HISTORY,
        usage=meter.totals(), statuses=dict(meter.statuses), view_estimate=meter.view_tokens,
        checks=sum(bool(e.get("verification")) for e in facts["timeline"]),
        repeated_checks=repeats["verification_zero"] + repeats["verification_nonzero"],
        rechecks=sum(h["kind"] == "recheck" for h in meter.completion_hints),
        **metrics,
    )


def live(path):
    load_dotenv()
    with path.open("x", encoding="utf-8") as stream:
        for args in ROTATION:
            row = run_case(*args)
            print(json.dumps(row), file=stream, flush=True)
            print(row["task"], row["arm"], row["end"], row["usage"]["attempts"], flush=True)
            if row["end"] == "model_error":
                raise SystemExit("Stopped after provider failure")


def report(rows):
    for row, (root, limit, enabled) in zip(rows, ROTATION, strict=True):
        if (row["task"], row["limit"], row["arm"], row["history_budget"], row["model"]) != (
            root.name, limit, "view" if enabled else "baseline", HISTORY, MODEL,
        ):
            raise ValueError("Unexpected experiment settings or order")
        attempts = row["usage"]["attempts"]
        if not 0 < attempts <= limit or sum(row["statuses"].values()) > attempts:
            raise ValueError("Inconsistent attempt counts")
        if not enabled and (row["statuses"] or row["view_estimate"]):
            raise ValueError("Baseline received verification context")
    totals = {}
    for arm in ("baseline", "view"):
        cases = [r for r in rows if r["arm"] == arm]
        metrics = {key: sum(r[key] for r in cases) for key in
                   ("passed", "checks", "repeated_checks", "rechecks", "view_estimate")}
        for key in ("attempts", "input_tokens", "cached_input_tokens", "output_tokens"):
            values = [r["usage"][key] for r in cases]
            metrics[key] = None if None in values else sum(values)
        tokens = (metrics["input_tokens"], metrics["output_tokens"])
        metrics["total_tokens"] = None if None in tokens else sum(tokens)
        metrics["completed"] = sum(r["end"] == "completed" for r in cases)
        metrics["completed_but_failed"] = sum(r["end"] == "completed" and not r["passed"] for r in cases)
        metrics["runs_with_checks"] = sum(r["checks"] > 0 for r in cases)
        metrics["requests_with_view"] = sum(sum(r["statuses"].values()) for r in cases)
        totals[arm] = metrics
    return dict(totals=totals, cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", type=Path, help="New JSONL path for four paid Docker cases")
    mode.add_argument("--report", type=Path, help="Aggregate saved cases offline")
    args = parser.parse_args()
    if args.live:
        live(args.live)
    else:
        print(json.dumps(report([json.loads(line) for line in args.report.read_text().splitlines()]),
                         indent=2, allow_nan=False))
