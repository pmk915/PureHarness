"""Offline M28 report. Prices are a frozen Flash off-peak scenario in USD."""

import argparse
import json
from pathlib import Path

from scripts.m28 import ARMS, METRICS, MODEL


def usage(rows, channel):
    calls = [row[channel] for row in rows]
    totals = {
        key: sum(call[key] for call in calls) if all(call[key] is not None for call in calls) else None
        for key in ("attempts", *METRICS)
    }
    inputs, hits, outputs = (totals[key] for key in METRICS)
    if None in (inputs, hits, outputs):
        cost = None
    else:
        # Integer nano-USD per token avoids rounding small cache charges.
        cost = (hits * 3 + (inputs - hits) * 150 + outputs * 600) / 1e9
    return dict(**totals, estimated_usd=cost)


def report(paths):
    budget = None
    arms = None
    groups = {}
    orders = {}
    for path in paths:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rotation = sorted(row["arm"] for row in rows)
        if arms is None:
            arms = rotation
        if rotation != arms or rotation not in (list(ARMS), ["B", "W"], ["B", "S", "W"], ["B", "G"], ["F", "W"]):
            raise ValueError(f"Expected one complete rotation in {path}")
        task = rows[0]["task"]
        if budget is None:
            budget = rows[0]["history_budget"]
        orders.setdefault(task, []).append("".join(row["arm"] for row in rows))
        for row in rows:
            if (row["model"], row["history_budget"], row["task"]) != (MODEL, budget, task):
                raise ValueError(f"Incompatible M28 case in {path}")
            groups.setdefault((task, row["arm"]), []).append(row)
    cases = []
    for (task, arm), rows in sorted(groups.items()):
        cases.append(dict(
            task=task, arm=arm, runs=len(rows),
            successes=sum(row["task_success"] for row in rows),
            marker_visible=sum(row["marker_visible"] for row in rows) if task == "retention" else None,
            summary_visible=sum(row["summary_visible"] for row in rows),
            end_reasons=[row["end_reason"] for row in rows],
            main=usage(rows, "main"), summary=usage(rows, "summary"),
        ))
        if any("diagnostics" in row for row in rows):
            cases[-1]["diagnostics"] = [row.get("diagnostics") for row in rows]
    all_rows = [row for group in groups.values() for row in group]
    combined = [{"usage": row[channel]} for row in all_rows for channel in ("main", "summary")]
    return dict(model=MODEL, history_budget=budget, orders=orders,
                total=usage(combined, "usage"), cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    print(json.dumps(report(parser.parse_args().files), indent=2))
