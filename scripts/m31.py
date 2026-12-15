"""Benchmark v2. Analyze saved experiments without calling models or tools."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from pureharness.evaluation.repetition import EDITS, coding_timeline, repetition_evidence
from pureharness.run_record import RunRecord
from pureharness.experiment import load_experiment_results
from scripts.m29 import diagnose
from scripts.validate_external_evidence import validate_pack

BUDGET_ENDS = {"execution_budget_exceeded", "max_steps_exceeded"}
PILOTS = (
    "m29-600", "m29-2400", "m29-working-set", "m29-adaptive",
    "m293-summary-followup", "m30-budget", "m302-followup", "m30-completion",
)


def score(facts):
    """Use pair order, including checks and edits within a single batch."""
    code = facts["oracle_exit_code"]
    passed = code == 0
    if type(code) is not int or facts["task_success"] is not passed:
        raise ValueError("Inconsistent oracle evidence")
    timeline = facts["timeline"]
    edited = checked = failed = later_zero = False
    state = "no_observed_edit"
    for event in timeline:
        if event["tool"] in EDITS and not event["error"]:
            edited = True
            state = "stale" if checked else "missing"
        elif event["tool"] == "run_command" and event.get("verification") is True:
            checked = True
            exit_code = event.get("exit_code")
            if event["error"] or type(exit_code) is not int:
                outcome = "unknown"
            elif exit_code:
                outcome = "nonzero"
                failed = True
            else:
                outcome = "zero"
                later_zero |= failed
            if edited:
                state = outcome
        elif state == "zero" and event["tool"] in {"run_command", "other"}:
            state = "later_execution"

    repeated = repetition_evidence(timeline)
    incomplete = facts["unpaired_calls"] != 0
    return dict(
        passed=passed, end=facts["end_reason"],
        check="incomplete" if incomplete else state,
        pairs=len(timeline), repeats=sum(repeated["repeated_actions"].values()),
        spans=len(repeated["stagnation_spans"]), tool_errors=facts["tool_errors"],
        failed_check=failed, later_zero=later_zero,
    )


def ratio(value, count):
    return value / count if count else None


def summarize(rows, *, steps=None, tokens=None, usd=None):
    n = len(rows)
    if not n:
        raise ValueError("Empty cohort")
    passes = sum(r["passed"] for r in rows)
    checks = Counter(r["check"] for r in rows)
    eligible = n - checks["no_observed_edit"] - checks["incomplete"]
    failures = sum(r["failed_check"] for r in rows)
    pairs = sum(r["pairs"] for r in rows)
    return dict(
        runs=n, passes=passes, success_rate=ratio(passes, n),
        ends=dict(Counter(r["end"] for r in rows)),
        budget_exhaustion_rate=ratio(sum(r["end"] in BUDGET_ENDS for r in rows), n),
        completed_but_failed=sum(r["end"] == "completed" and not r["passed"] for r in rows),
        passed_without_completion=sum(r["end"] != "completed" and r["passed"] for r in rows),
        checks=dict(checks), edited_runs=eligible,
        post_edit_check_rate=ratio(eligible - checks["missing"] - checks["stale"], eligible),
        failed_check_runs=failures,
        later_zero_rate=ratio(sum(r["later_zero"] for r in rows), failures),
        repeated_pair_rate=ratio(sum(r["repeats"] for r in rows), pairs),
        steps_per_pass=ratio(steps, passes) if steps is not None else None,
        tokens_per_pass=ratio(tokens, passes) if tokens is not None else None,
        estimated_usd_per_pass=ratio(usd, passes) if usd is not None else None,
    )


def experiment_report(results):
    groups = defaultdict(list)
    seen = set()
    for item in results:
        key = (item.model_id, item.config_id)
        identity = (*key, item.task_id, item.repetition)
        if identity in seen:
            raise ValueError("Duplicate model/config/task/repetition")
        seen.add(identity)
        result = item.benchmark_result
        groups[key].append(dict(task=item.task_id, repetition=item.repetition,
                                steps=result.run_record.step_count, **score(diagnose(result))))
    if not groups:
        raise ValueError("No experiment results")
    return [
        dict(model=model, config=config, cases=rows,
             metrics=summarize(rows, steps=sum(r["steps"] for r in rows)))
        for (model, config), rows in sorted(groups.items())
    ]


def pilot_report(data):
    # Usage in old reports belongs to the entire task/arm, never each repetition.
    groups = defaultdict(list)
    usage = defaultdict(list)
    seen = set()
    for case in data if isinstance(data, list) else data["cases"]:
        arm = case["arm"]
        key = case["task"], arm
        if key in seen:
            raise ValueError("Duplicate pilot task/arm")
        seen.add(key)
        facts = case["diagnostics"]
        if isinstance(facts, dict):
            facts = [facts]
        if not facts or len(facts) != case.get("runs", 1):
            raise ValueError("Incomplete pilot diagnostics")
        if isinstance(data, list):
            if (case["task_success"], case["end_reason"]) != (
                facts[0]["task_success"], facts[0]["end_reason"]
            ):
                raise ValueError("Inconsistent follow-up diagnostics")
        elif (sum(f["task_success"] for f in facts) != case["successes"]
              or [f["end_reason"] for f in facts] != case["end_reasons"]):
            raise ValueError("Inconsistent pilot totals")
        for i, record in enumerate(facts, 1):
            groups[arm].append(dict(task=case["task"], repetition=i, **score(record)))
        usage[arm].extend([case["main"], case["summary"]])

    report = {}
    for arm, rows in groups.items():
        tokens = [u[k] for u in usage[arm] for k in ("input_tokens", "output_tokens")]
        costs = [u.get("estimated_usd") for u in usage[arm]]
        report[arm] = dict(
            metrics=summarize(rows, tokens=None if None in tokens else sum(tokens),
                              usd=None if None in costs else sum(costs)),
            cases=rows,
        )
    return report


def history(root):
    pilots = {name: pilot_report(json.loads((root / "results" / f"{name}.json").read_text()))
              for name in PILOTS}
    # Count intersections for failure analysis. Do not pool policy estimates.
    cases = [r for pilot in pilots.values() for arm in pilot.values() for r in arm["cases"]]
    patterns = Counter((r["passed"], r["end"], r["check"], bool(r["spans"])) for r in cases)
    retention = json.loads((root / "results/m28-pilot.json").read_text())
    markers = {c["arm"]: dict(runs=c["runs"], visible=c["marker_visible"],
                              exact=c["successes"])
               for c in retention["cases"] if c["task"] == "retention"}
    pack = validate_pack(root / "external")
    if pack.errors:
        raise ValueError(pack.errors)
    external = []
    for path in sorted((root / "external" / "receipts").rglob("*.json")):
        receipt = json.loads(path.read_text())
        runtime = receipt["runtime"]
        gap = receipt["offline_evaluation"]["progress_gap"]["final"]
        external.append(dict(
            receipt=path.name, reward=receipt["external"]["reward"],
            end=runtime["end_reason"], steps=runtime["step_count"],
            edits=receipt["coding"]["workspace_mutations"],
            checks=receipt["coding"]["verification_attempts"],
            final_gap=gap["active_steps"], gap_actions=gap["tool_actions_since_anchor"],
            gap_unchanged=gap["unchanged_repeat_count_since_anchor"],
        ))
    return dict(
        patterns=[dict(passed=p, end=e, check=c, repetitive_span=s, count=count)
                  for (p, e, c, s), count in sorted(patterns.items())],
        retention=markers, pilots=pilots, external=external,
    )


def external_profile(record_path, receipt_path):
    """Match a local artifact to a receipt before emitting aggregate facts."""
    receipt = json.loads(receipt_path.read_text())
    raw = record_path.read_bytes()
    expected = [s["sha256"] for s in receipt["sources"]
                if s["artifact"] == "agent/run-record.json"]
    if expected != [hashlib.sha256(raw).hexdigest()]:
        raise ValueError("RunRecord digest does not match receipt")
    record = RunRecord.from_json(raw.decode("utf-8"))
    if record.run_id != receipt["runtime"]["run_id"]:
        raise ValueError("RunRecord identity does not match receipt")
    timeline = coding_timeline(record)
    return dict(
        steps=record.step_count, end=record.end_reason,
        tools=dict(Counter(e["tool"] for e in timeline)),
        commands_without_exit_code=sum(e["tool"] == "run_command" and e["exit_code"] is None
                                       for e in timeline),
        successful_edit_steps=[e["step"] for e in timeline
                               if e["tool"] in EDITS and not e["error"]],
        repeated_actions=repetition_evidence(timeline)["repeated_actions"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--history", action="store_true")
    mode.add_argument("--experiment", type=Path)
    mode.add_argument("--external", nargs=2, type=Path, metavar=("RECORD", "RECEIPT"))
    mode.add_argument("--controls", action="store_true")
    parser.add_argument("--docker", action="store_true")
    args = parser.parse_args()
    if args.docker and not args.controls:
        parser.error("--docker requires --controls")
    if args.history:
        result = history(Path("benchmarks"))
    elif args.external:
        result = external_profile(*args.external)
    elif args.experiment:
        result = experiment_report(load_experiment_results(args.experiment))
    else:
        from scripts.m31_controls import controls
        result = experiment_report(controls(docker=args.docker))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
