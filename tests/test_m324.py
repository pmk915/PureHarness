import json
import os
from pathlib import Path

import pytest

from scripts.m324 import report, run_case
from scripts.m324_controls import controls, timing_case

RESULTS = Path("benchmarks/results")
requires_scan = pytest.mark.skipif(
    os.open not in os.supports_dir_fd or os.scandir not in os.supports_fd,
    reason="requires descriptor-relative traversal",
)


@requires_scan
def test_local_controls_match_docker_and_leave_fixture_unchanged():
    workspace = Path("benchmarks/v2/tasks/release_channel/workspace")
    original = {p.name: p.read_bytes() for p in workspace.iterdir()}
    rows = controls(run_case, docker=False)
    assert rows == json.loads((RESULTS / "m324-controls.json").read_text())
    assert original == {p.name: p.read_bytes() for p in workspace.iterdir()}
    by_key = {(row["effect"], row["arm"]): row for row in rows}
    for effect in ("read", "nonzero"):
        assert by_key[effect, "baseline"]["marked_checks"] == 2
        assert by_key[effect, "tracked"]["marked_checks"] == 1
    for effect in ("overwrite", "newline", "delete"):
        tracked = by_key[effect, "tracked"]
        assert tracked["visible"] == ["archive"]
        assert tracked["changed"] == tracked["recheck_requests"] == 1
        assert not tracked["passed"]
    assert "active" in by_key["newline", "baseline"]["visible"]
    assert by_key["oversize", "tracked"]["incomplete"] == 2
    assert by_key["excluded", "tracked"]["changed"] == 0


@requires_scan
def test_timing_uses_two_captures_per_command():
    row = timing_case(4, 32, 2)
    assert row["bytes_read"] == 2 * 4 * 32
    assert row["incomplete"] == 0
    assert 0 <= row["scan_p50_ms"] <= row["scan_p95_ms"]


def test_offline_report_requires_matched_cases_and_preserves_unknown_usage():
    saved = json.loads((RESULTS / "m324-live.json").read_text())
    rows = saved["cases"]
    assert report(rows) == saved
    with pytest.raises(ValueError, match="rotation"):
        report(rows[:-1])
    with pytest.raises(ValueError, match="rotation"):
        report(rows[:-1] + [rows[-2]])
    rows[0]["usage"]["input_tokens"] = None
    assert report(rows)["totals"]["baseline"]["tokens_per_pass"] is None
    for row in rows:
        row["passed"] = False
    assert report(rows)["totals"]["tracked"]["tokens_per_pass"] is None
    rows[0]["history_budget"] = 1200
    with pytest.raises(ValueError, match="settings"):
        report(rows)


@requires_scan
def test_cached_timing_reports_only_whole_file_reuse():
    row = timing_case(4, 32, 2, cache_bytes=65)
    assert row["bytes_read"] == 256
    assert row["reused_bytes"] == 64
    assert row["cache_bytes"] == 65
