import json
from pathlib import Path

from scripts.m343 import report


def test_verification_view_preserves_baseline_and_marks_drift():
    rows = report()
    assert rows == json.loads(Path("benchmarks/results/m343-verification.json").read_text())
    assert len(rows) == 24
    for row in rows:
        drift = row["scenario"] == "late_drift"
        assert row["verification_windows"] == {
            "fresh": [[16, row["steps"] - int(drift)]],
            "stale": [[24, 24]] if drift else [],
        }
        assert row["max_added_per_request"] == 40
        assert row["added_tokens"] == (row["steps"] - 15) * 40
        assert row["passed"] == (row["scenario"] in {"correct", "repeat"})
