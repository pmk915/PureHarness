"""Offline coding diagnostics for PureHarness experiment JSONL files."""

import argparse
import json
from pathlib import Path

from pureharness.benchmark import BenchmarkResult
from pureharness.experiment import load_experiment_results
from pureharness.evaluation.repetition import EDITS, READS, coding_timeline, repetition_evidence


def diagnose(result: BenchmarkResult) -> dict:
    """Project closed tool pairs in execution order, without interpreting content."""
    record = result.run_record
    timeline = coding_timeline(record)
    edits = edit_errors = repeated_reads = 0
    checks_after_edit = 0
    last_check = None
    for event in timeline:
        if event["tool"] in READS and event.get("unchanged") and not event["error"]:
            repeated_reads += 1
        if event["tool"] in EDITS:
            if event["error"]:
                edit_errors += 1
            else:
                edits += 1
                checks_after_edit = 0
        if event.get("verification"):
            if edits:
                checks_after_edit += 1
            if event["error"]:
                last_check = "tool_error"
            elif event["exit_code"] is None:
                last_check = "unknown"
            else:
                last_check = "nonzero" if event["exit_code"] else "zero"

    return dict(
        end_reason=record.end_reason, task_success=result.task_success,
        oracle_exit_code=result.verification_exit_code,
        tool_errors=record.tool_result_error_count,
        unpaired_calls=record.tool_call_count - len(timeline),
        unchanged_repeated_reads=repeated_reads,
        successful_edit_calls=edits, failed_edit_calls=edit_errors,
        last_marked_check=last_check,
        marked_checks_since_last_edit=checks_after_edit if edits else None,
        timeline=timeline, repetition_evidence=repetition_evidence(timeline),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    for path in parser.parse_args().files:
        for experiment in load_experiment_results(path):
            result = experiment.benchmark_result
            print(json.dumps(dict(task=result.task_id, config=result.config_id,
                                  repetition=experiment.repetition, **diagnose(result))))


if __name__ == "__main__":
    main()
