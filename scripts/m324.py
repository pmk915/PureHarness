"""M32.4 paired workspace-tracking experiments. Only --live calls a paid model."""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from pureharness.benchmark import BenchmarkConfig, BenchmarkRunner, BenchmarkTask
from pureharness.command_workspace import CommandWorkspaceTracker
from pureharness.completion import FreshVerificationPolicy
from pureharness.deepseek_model import DeepSeekModel
from pureharness.execution import DockerExecutionBackend
from pureharness.runtime import ExecutionBudget
from scripts.m28 import DockerVerifier, HISTORY, MODEL, Meter
from scripts.m29 import diagnose

TASKS = ("long_horizon", "multi_file", "large_output")


def run_case(task, tracked, model, *, docker, cache_bytes=0):
    observations = []
    meter = Meter(model)
    runner = BenchmarkRunner(
        lambda task, config: meter,
        agent_backend_factory=DockerExecutionBackend if docker else None,
        verification_backend=DockerVerifier() if docker else None,
        workspace_tracker_factory=(lambda: CommandWorkspaceTracker(observations.append, cache_bytes=cache_bytes))
        if tracked else None,
        completion_policy=FreshVerificationPolicy(),
        execution_budget=ExecutionBudget(max_model_attempts=8),
    )
    config = BenchmarkConfig(
        "tracked" if tracked else "baseline", "working_set", HISTORY,
        "short" if task.task_id == "large_output" else "deterministic",
        "identity", True, "static", max_steps=8,
    )
    facts = diagnose(runner.run_case(task, config))
    return dict(
        task=task.task_id, arm=config.config_id, passed=facts["task_success"],
        end=facts["end_reason"], usage=meter.totals(),
        recheck_requests=sum(h["kind"] == "recheck" for h in meter.completion_hints),
        marked_checks=sum(bool(e.get("verification")) for e in facts["timeline"]),
        repeated_actions=facts["repetition_evidence"]["repeated_actions"],
        commands=sum(e["tool"] == "run_command" for e in facts["timeline"]),
        scans=len(observations),
        changed=sum(bool(o.changes.created or o.changes.deleted or o.changes.modified)
                    for o in observations),
        incomplete=sum(bool(o.changes.unknown) for o in observations),
        scan_ms=round(sum(o.scan_seconds for o in observations) * 1000, 3),
    )


def live(output):
    load_dotenv()
    with output.open("x", encoding="utf-8") as stream:
        for index, task_id in enumerate(TASKS):
            task = BenchmarkTask.from_directory(Path("benchmarks/tasks") / task_id)
            for tracked in ((False, True) if index % 2 == 0 else (True, False)):
                model = DeepSeekModel(MODEL, max_output_tokens=1024)
                row = run_case(task, tracked, model, docker=True)
                row.update(model=MODEL, history_budget=HISTORY)
                print(json.dumps(row), file=stream, flush=True)
                print(task_id, row["arm"], row["end"], flush=True)
                if row["end"] == "model_error":
                    raise SystemExit("Stopping after provider failure")


def report(rows):
    expected = [(task, arm) for i, task in enumerate(TASKS)
                for arm in (("baseline", "tracked") if i % 2 == 0 else ("tracked", "baseline"))]
    if [(r["task"], r["arm"]) for r in rows] != expected:
        raise ValueError("Expected one complete paired rotation")
    totals = {}
    for arm in ("baseline", "tracked"):
        cases = [r for r in rows if r["arm"] == arm]
        for row in cases:
            if (row["model"], row["history_budget"]) != (MODEL, HISTORY):
                raise ValueError("Incompatible experiment settings")
        passes = sum(r["passed"] for r in cases)
        usage = {}
        for key in ("attempts", "input_tokens", "cached_input_tokens", "output_tokens"):
            values = [r["usage"][key] for r in cases]
            usage[key] = None if None in values else sum(values)
        tokens = (usage["input_tokens"], usage["output_tokens"])
        totals[arm] = dict(
            passes=passes, completed=sum(r["end"] == "completed" for r in cases),
            tokens_per_pass=sum(tokens) / passes if passes and None not in tokens else None,
            **usage, **{key: sum(r[key] for r in cases) for key in (
                "recheck_requests", "marked_checks", "commands", "scans", "changed", "incomplete"
            )},
        )
    return dict(totals=totals, cases=rows)


def main():
    from scripts.m324_controls import controls, timings

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", type=Path, help="Paid paired pilot. New JSONL path.")
    mode.add_argument("--report", type=Path, help="Aggregate a complete pilot offline.")
    mode.add_argument("--controls", action="store_true")
    mode.add_argument("--timings", action="store_true")
    parser.add_argument("--docker", action="store_true")
    parser.add_argument("--cache-mib", type=int, choices=range(33), default=0,
                        help="Per-command content cache for --timings or --controls.")
    args = parser.parse_args()
    if args.cache_mib and not (args.timings or args.controls):
        parser.error("--cache-mib applies to timings and controls only.")
    if args.docker and not args.controls:
        parser.error("--docker applies to controls only. Live always uses Docker.")
    if args.live:
        live(args.live)
        return
    if args.report:
        result = report([json.loads(line) for line in args.report.read_text().splitlines()])
    elif args.controls:
        result = controls(run_case, docker=args.docker, cache_bytes=args.cache_mib * 1024 * 1024)
    else:
        result = timings(cache_bytes=args.cache_mib * 1024 * 1024)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
