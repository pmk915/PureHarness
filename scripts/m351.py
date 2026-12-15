"""M35.1 offline exploration analysis and scripted advisory controls."""

import argparse
import json
from pathlib import Path

from pureharness.benchmark import BenchmarkConfig, BenchmarkRunner, BenchmarkTask
from pureharness.command_workspace import CommandWorkspaceTracker
from pureharness.completion import FreshVerificationPolicy
from pureharness.evaluation.repetition import EDITS, READS, repetition_evidence
from pureharness.messages import Message, ToolCall
from pureharness.runtime import ExecutionBudget
from scripts.benchmark_metrics import CaseMetrics
from scripts.m29 import diagnose
from scripts.m31 import PILOTS, pilot_report, score
from scripts.m31_controls import Script
from scripts.m341 import ROOT, trajectory


def profile(facts):
    """Compare strict repetition with a conservative initial read-only prefix."""
    if facts["unpaired_calls"]:
        raise ValueError("Incomplete tool evidence")
    timeline = facts["timeline"]
    spans = repetition_evidence(timeline)["stagnation_spans"]
    edit = next((e["step"] for e in timeline if e["tool"] in EDITS and not e["error"]), None)
    boundary = next((e for e in timeline if e["tool"] not in READS or e["error"]), None)
    # End a read interval at every command, including marked checks. Otherwise
    # a later repeated check could turn an earlier read span into a mixed span.
    before_edit = [
        dict(e, verification=False) if e["tool"] == "run_command" else e
        for e in timeline if edit is None or e["step"] < edit
    ]
    reads = repetition_evidence(before_edit)["stagnation_spans"]

    def candidates(stop):
        # Zero-based logical steps. The next request may never be issued.
        return {
            str(length): next((
                span["start_step"] + length for span in reads
                if span["end_step"] - span["start_step"] + 1 >= length
                and (stop is None or span["start_step"] + length <= stop)
            ), None)
            for length in (2, 3, 4)
        }

    return dict(
        first_edit=edit, first_boundary=boundary["step"] if boundary else None,
        first_boundary_kind=("error" if boundary["error"] else boundary["tool"]) if boundary else None,
        spans=len(spans), prefix=candidates(boundary["step"] if boundary else None),
        before_edit=candidates(edit),
    )


def archive():
    rows = []
    for name in PILOTS:
        data = json.loads(Path(f"benchmarks/results/{name}.json").read_text())
        pilot_report(data)  # Validate archived oracle results and cohort totals.
        for case in data if isinstance(data, list) else data["cases"]:
            diagnostics = case["diagnostics"]
            if isinstance(diagnostics, dict):
                diagnostics = [diagnostics]
            for index, facts in enumerate(diagnostics, 1):
                rows.append(dict(source=name, task=case["task"], arm=case["arm"],
                                 repetition=index, passed=facts["task_success"], **profile(facts)))
    summary = {}
    for passed in (False, True):
        group = [r for r in rows if r["passed"] == passed]
        summary["passed" if passed else "failed"] = dict(
            runs=len(group), any_span=sum(bool(r["spans"]) for r in group),
            **{rule: {n: sum(r[rule][n] is not None for r in group) for n in ("2", "3", "4")}
               for rule in ("prefix", "before_edit")},
        )
    return dict(summary=summary, cases=rows)


def scenarios():
    def reads(*names):
        return [[ToolCall("read_file", {"path": name}, f"probe-{i}")]
                for i, name in enumerate(names)]

    plan = "CURRENT.md"
    baseline = [[call] for call in trajectory("correct")]
    done = Message("assistant", "Finished.")
    command = """from pathlib import Path
for name in ('billing', 'orders', 'returns', 'search', 'catalog', 'media'):
    path = Path(name + '.ini')
    route = 'amber' if name in ('billing', 'orders', 'returns') else 'violet'
    path.write_text(path.read_text().replace('upstream=old', 'upstream=' + route))
"""
    check = next(batch for batch in baseline if batch[0].call_id == "check")
    # One action batch per step. No model choices depend on the advisory.
    return {
        "migration": baseline + [done],
        "four_bursts": reads(*([plan] * 4 + ["archive.ini"] * 4 + ["billing.ini"] * 4
                              + ["orders.ini"] * 5 + ["missing.ini"])) + [done],
        "one_batch": [[call for batch in reads(plan, plan, plan) for call in batch]] + [done],
        "alternate": reads(plan, "archive.ini", plan, "billing.ini", plan, "orders.ini", plan) + [done],
        "delayed_edit": reads(plan, plan, plan) + baseline[1:] + [done],
        "post_check": [[call] for call in trajectory("repeat")] + [done],
        "error_first": reads("missing.ini", plan, plan, plan) + [done],
        "last_chance": reads(plan, plan, plan) + [done],
        "command_first": [[ToolCall("run_command", {
            "argv": ["python3", "-c", command],
            "purpose": "general",
        }, "command")]] + reads(plan, plan, plan) + [check, done],
    }


def controls(*, docker=False, recovery=False):
    options = {}
    if docker:
        from pureharness.execution import DockerExecutionBackend
        from scripts.m28 import DockerVerifier
        options.update(agent_backend_factory=DockerExecutionBackend,
                       verification_backend=DockerVerifier())
    task = BenchmarkTask.from_directory(ROOT)
    rows = []
    for scenario, actions in scenarios().items():
        limit = 4 if scenario == "last_chance" else 26
        for arm in (("recovery",) if recovery else ("baseline", "budget")):
            metrics = CaseMetrics()
            runner = BenchmarkRunner(
                lambda task, config: Script(actions), completion_policy=FreshVerificationPolicy(),
                workspace_tracker_factory=CommandWorkspaceTracker,
                budget_advisory=arm == "budget", recovery_advisory=recovery,
                execution_budget=ExecutionBudget(max_model_attempts=limit),
                **options,
            )
            config = BenchmarkConfig(arm, "working_set", 600,
                                     "deterministic", "identity", True, "static", max_steps=limit)
            result = runner.run_case(task, config, listener=metrics.observe)
            facts = diagnose(result)
            if facts["end_reason"] != "completed" or result.run_record.model_call_count != len(actions):
                raise ValueError(f"Unexpected trajectory in {scenario}")
            rows.append(dict(
                scenario=scenario, arm=config.config_id, steps=len(actions), limit=limit,
                changed_commands=metrics.changed_intervals,
                incomplete_commands=metrics.incomplete_intervals,
                advisory_steps=metrics.advisory_steps,
                **(dict(advisory_tokens=metrics.advisory_tokens) if recovery else {}),
                **profile(facts), **{k: v for k, v in score(facts).items()
                                    if k in {"passed", "repeats", "tool_errors", "check"}},
            ))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--archive", action="store_true")
    mode.add_argument("--controls", action="store_true")
    mode.add_argument("--recovery", action="store_true", help="M35.3 phase-specific reminders")
    parser.add_argument("--docker", action="store_true")
    args = parser.parse_args()
    if args.docker and args.archive:
        parser.error("--docker applies only to scripted controls")
    result = archive() if args.archive else controls(docker=args.docker, recovery=args.recovery)
    print(json.dumps(result, indent=2))
