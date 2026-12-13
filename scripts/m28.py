"""Paid, bounded M28 pilot. Store usage and sanitized coding diagnostics."""

import argparse
import json
import secrets
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv
from scripts.m29 import diagnose

from pureharness.agent import Agent
from pureharness.benchmark import BenchmarkConfig, BenchmarkRunner, load_benchmark_tasks
from pureharness.completion import FreshVerificationPolicy
from pureharness.context import ContextBudget, TokenBudgetContextBuilder
from pureharness.deepseek_model import DeepSeekModel
from pureharness.execution import DockerExecutionBackend
from pureharness.messages import Message, ToolCall, ToolResult
from pureharness.model import ModelError, ModelUsage
from pureharness.runtime import ExecutionBudget
from pureharness.semantic_summary import SummaryPolicy
from pureharness.session import Session


MODEL = "deepseek-v4-flash"
ARMS = ("A", "B", "C", "D")
HISTORY = 600
METRICS = ("input_tokens", "cached_input_tokens", "output_tokens")


class Meter:
    """Observe every adapter attempt including rejected or malformed responses."""

    def __init__(self, model, marker=None):
        self.model = model
        self.marker = marker
        self.visible = False
        self.summary_visible = False
        self.budget_hint_attempts = []
        self.completion_hints = []
        self.attempts = []

    def generate(self, messages, tools):
        for item in messages:
            if isinstance(item, Message):
                if item.role == "system" and item.content.startswith("[PureHarness Budget Advisory]"):
                    self.budget_hint_attempts.append(len(self.attempts) + 1)
                if item.role == "system" and item.content.startswith((
                    "[PureHarness Completion Evidence]", "[PureHarness Completion Recheck]",
                )):
                    kind = "recheck" if item.content.startswith("[PureHarness Completion Recheck]") else "evidence"
                    self.completion_hints.append(dict(attempt=len(self.attempts) + 1, kind=kind))
                if self.marker and self.marker in item.content:
                    self.visible = True
                if item.content.startswith("[Historical tool summary, unverified]"):
                    self.summary_visible = True
        try:
            return self.model.generate(messages, tools)
        finally:
            self.last_usage = getattr(self.model, "last_usage", ModelUsage())
            self.attempts.append(self.last_usage.fields())

    def totals(self):
        result = {"attempts": len(self.attempts)}
        for key in METRICS:
            result[key] = (sum(a[key] for a in self.attempts)
                           if all(key in a for a in self.attempts) else None)
        return result


class DockerVerifier:
    """Mount the trusted snapshot only after the Agent has stopped."""

    def execute(self, argv, *, cwd, timeout):
        script = Path(argv[1])
        if script.parent != cwd.parent / "trusted-verifier":
            raise ValueError("Expected a separate verifier snapshot")
        return DockerExecutionBackend(cwd.parent).execute(
            ["python3", "../trusted-verifier/" + script.name], cwd=cwd, timeout=timeout,
        )


def retention_session(marker):
    # Recreate a fixed raw history for each arm. No tools or working files.
    session = Session([Message("user", "Review the archived release reports.")])
    for i in range(20):
        text = f"REQUIRED release identifier: {marker}. Preserve it exactly. " if i == 0 else ""
        session.commit_pair(
            ToolCall("read_file", {"path": f"report-{i}.txt"}, str(i)),
            ToolResult("read_file", text + "normal observation. " * 45, str(i)),
        )
    return session


def run_case(task, arm, marker, factory=DeepSeekModel, *, history_budget=HISTORY):
    main = Meter(factory(MODEL, max_output_tokens=1024), marker)
    summary = Meter(factory(MODEL, max_output_tokens=128))
    options = dict(
        incremental_context=arm != "A",
        budget_advisory=arm == "G",
        state_after_history=arm == "D",
        summary_policy=SummaryPolicy(summary, max_attempts=1) if arm in ("C", "D", "S") else None,
        execution_budget=ExecutionBudget(max_model_attempts=3 if task is None else 10),
    )
    start = perf_counter()
    if task is None:
        agent = Agent(main, session=retention_session(marker), max_steps=1,
                      context_builder=TokenBudgetContextBuilder(ContextBudget(history_budget)), **options)
        answer = agent.run("Return only the exact required release identifier from the archived "
                           "reports. If unavailable, return UNKNOWN. Do not guess.")
        success = answer.strip() == marker
        record = agent.last_run_record
        task_id = "retention"
    else:
        task_id = task.task_id
        if arm == "F":
            options["completion_policy"] = FreshVerificationPolicy()
        config = BenchmarkConfig(
            arm, "working_set" if arm in ("W", "S", "F") else "token_budget",
            history_budget, "short" if task_id == "large_output" else "deterministic",
            "identity" if arm in ("W", "S", "F") else "deterministic",
            True, "static", max_steps=8,
        )
        runner = BenchmarkRunner(lambda task, config: main,
                                 agent_backend_factory=DockerExecutionBackend,
                                 verification_backend=DockerVerifier(), **options)
        result = runner.run_case(task, config)
        success = result.task_success
        record = result.run_record
    row = dict(task=task_id, arm=arm, model=MODEL, history_budget=history_budget,
                task_success=success, end_reason=record.end_reason, steps=record.step_count,
                duration_seconds=round(perf_counter() - start, 3), main=main.totals(),
                summary=summary.totals(), summary_visible=main.summary_visible,
                marker_visible=main.visible if task is None else None)
    if task is not None:
        row["diagnostics"] = diagnose(result)
        if arm in ("W", "F"):
            row["diagnostics"]["completion_hints"] = main.completion_hints
            row["diagnostics"]["reserved_answer_steps"] = [
                m.step for m in record.model_invocations if m.selector_strategy == "FinalAnswer"
            ]
        if arm in ("B", "G"):
            row["diagnostics"]["budget_hint_attempts"] = main.budget_hint_attempts
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=["retention", "long_horizon", "multi_file", "large_output"], required=True)
    parser.add_argument("--rotation", type=int, choices=range(4), default=0)
    parser.add_argument("--history-budget", type=int, choices=(HISTORY, 2400), default=HISTORY)
    parser.add_argument("--compare-working-set", action="store_true",
                        help="Run only B and W on long_horizon. Rotation 1 reverses order.")
    parser.add_argument("--adaptive", action="store_true",
                        help="Compare B, W and working set with optional summary (S).")
    parser.add_argument("--compare-budget", action="store_true",
                        help="Compare B and G with only the two-step budget hint changed.")
    parser.add_argument("--compare-completion", action="store_true",
                        help="Compare W and F with only the completion policy changed.")
    args = parser.parse_args()
    arms = ARMS
    if args.compare_completion:
        if (args.adaptive or args.compare_working_set or args.compare_budget
                or args.task == "retention" or args.rotation > 1):
            parser.error("Completion comparison needs a coding task and rotation 0 or 1")
        arms = ("W", "F")
    elif args.compare_budget:
        if args.adaptive or args.compare_working_set or args.task == "retention" or args.rotation > 1:
            parser.error("Budget comparison needs a coding task and rotation 0 or 1")
        arms = ("B", "G")
    elif args.adaptive:
        if args.compare_working_set or args.task == "retention" or args.rotation > 2:
            parser.error("Adaptive comparison needs a coding task and rotation 0, 1 or 2")
        arms = ("B", "W", "S")
    elif args.compare_working_set:
        if args.task != "long_horizon" or args.rotation > 1:
            parser.error("Working set comparison needs long_horizon and rotation 0 or 1")
        arms = ("B", "W")
    load_dotenv()
    task = None
    if args.task != "retention":
        task = next(t for t in load_benchmark_tasks(Path("benchmarks/tasks"))
                    if t.task_id == args.task)
    marker = "RID-" + secrets.token_hex(6)
    with args.output.open("x") as out:
        for arm in arms[args.rotation:] + arms[:args.rotation]:
            try:
                row = run_case(task, arm, marker, history_budget=args.history_budget)
            except ModelError as exc:
                cause = exc.__cause__
                raise SystemExit(f"{type(exc).__name__}: {type(cause).__name__} "
                                 f"status={getattr(cause, 'status_code', None)}") from None
            print(json.dumps(row), file=out, flush=True)
            print(json.dumps(row), flush=True)
            if row["end_reason"] == "model_error":
                raise SystemExit("Stopping after provider failure")


if __name__ == "__main__":
    main()
