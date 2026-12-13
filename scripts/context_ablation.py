"""Offline differential measurements on recorded tool observations only."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from pureharness.benchmark import context_ablation_configs
from pureharness.context import ContextBudgetExceeded, RunContext
from pureharness.messages import Message
from pureharness.run_record import RunRecord
from pureharness.session import Session
from pureharness.task_state import TaskStateReducer, render_task_state


def common_items(left, right):
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right))


def measure(record, config, incremental, reuse_compaction=True):
    """Exclude record loading, input comparisons and simulated history appends."""
    builder = config.create_context_builder()
    context = RunContext(builder, reuse_compaction=reuse_compaction)
    reducer = TaskStateReducer()
    session = Session([Message("user", "Recorded task")])
    history = []
    state = None
    elapsed = 0
    outputs = []
    for step in record.trace.steps:
        start = perf_counter_ns()
        if incremental:
            cursor = session.refresh(history)
            state = reducer.update(state, history[cursor:]) if cursor else reducer.reduce(history)
        else:
            history = session.snapshot()
            state = reducer.reduce(history)
        try:
            compiled = context.compile(history, cursor) if incremental else builder.compile(history)
        except ContextBudgetExceeded:
            compiled = None
        view = render_task_state(state) if config.include_task_state else None
        elapsed += perf_counter_ns() - start
        outputs.append((state, view, compiled))
        # A reconsidered Message is not committed before the next step.
        if isinstance(step.output, list):
            for call, result in zip(step.output, step.tool_result, strict=True):
                session.commit_pair(call, result)
    return elapsed / 1_000_000, outputs


def metrics(outputs):
    previous_front = previous_tail = []
    front = tail = history_tokens = failures = dropped = 0
    for _, view, compiled in outputs:
        if compiled is None:
            failures += 1
            previous_front = previous_tail = []
            continue
        history_tokens += compiled.estimated_tokens
        dropped += compiled.dropped_units
        state = [view] if view else []
        current_front = state + compiled.items
        current_tail = compiled.items + state
        front += common_items(previous_front, current_front)
        tail += common_items(previous_tail, current_tail)
        previous_front, previous_tail = current_front, current_tail
    return dict(overflows=failures, history_tokens=history_tokens, dropped_units=dropped,
                front_prefix_items=front, tail_prefix_items=tail)


def compare(record, budget=8000, repeats=3):
    configs = context_ablation_configs(history_token_budget=budget)
    results = {}
    for config in configs:
        _, outputs = measure(record, config, True)
        results[config.config_id] = metrics(outputs)
    modes = [("full", False, False), ("incremental", True, False), ("cached", True, True)]
    times = {name: [] for name, _, _ in modes}
    for run in range(repeats):
        offset = run % len(modes)
        for name, incremental, reuse in modes[offset:] + modes[:offset]:
            duration, observed = measure(record, configs[-1], incremental, reuse)
            if observed != outputs:
                raise ValueError(f"History reconstruction mismatch in {name}")
            times[name].append(duration)
    return dict(steps=len(outputs), budget=budget, repeats=repeats,
                median_ms={k: round(median(v), 3) for k, v in times.items()},
                configs=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path, nargs="+")
    parser.add_argument("--jobs", type=Path, default=Path("jobs"))
    parser.add_argument("--budget", type=int, default=8000)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    for path in args.receipts:
        receipt = json.loads(path.read_text())
        source = receipt["external"]
        root = args.jobs.resolve()
        artifact = (root / source["job_name"] / source["trial_name"] /
                    "agent/pureharness-run-record.json").resolve()
        if not artifact.is_relative_to(root):
            raise ValueError("RunRecord outside jobs directory")
        raw = artifact.read_bytes()
        digest = next(s["sha256"] for s in receipt["sources"]
                      if s["artifact"] == "agent/run-record.json")
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("RunRecord digest mismatch")
        record = RunRecord.from_json(raw.decode())
        if record.run_id != receipt["runtime"]["run_id"]:
            raise ValueError("Run identity mismatch")
        print(json.dumps({"receipt": path.name, **compare(record, args.budget, args.repeats)}),
              flush=True)


if __name__ == "__main__":
    main()
