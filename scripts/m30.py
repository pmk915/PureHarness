"""Rescore saved M29 diagnostic timelines offline, keeping experiments separate."""

import argparse
import json
from pathlib import Path

from pureharness.evaluation.repetition import repetition_evidence


def summarize(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data if isinstance(data, list) else data["cases"]
    rows = []
    for case in cases:
        diagnostics = case["diagnostics"]
        if isinstance(diagnostics, dict):
            diagnostics = [diagnostics]
        for index, facts in enumerate(diagnostics, 1):
            evidence = repetition_evidence(facts["timeline"])
            rows.append(dict(task=case["task"], arm=case["arm"], repetition=index,
                             end_reason=facts["end_reason"], task_success=facts["task_success"],
                             **evidence))
    flagged = [row for row in rows if row["stagnation_spans"]]
    return dict(source=path.name, runs=len(rows), flagged_runs=len(flagged),
                flagged_oracle_passes=sum(row["task_success"] for row in flagged), cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    print(json.dumps([summarize(path) for path in parser.parse_args().files], indent=2))
