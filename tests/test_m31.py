import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from pureharness.experiment import load_experiment_results, write_experiment_results
from scripts.m31 import experiment_report, history, pilot_report, score, summarize
from scripts.m31_controls import controls


@pytest.fixture(scope="module")
def results():
    fixture = Path("benchmarks/v2/tasks/release_channel/workspace")
    before = {p.name: p.read_bytes() for p in fixture.iterdir()}
    runs = controls()
    assert before == {p.name: p.read_bytes() for p in fixture.iterdir()}
    return runs


def test_scripted_regression_matrix(results):
    report = experiment_report(results)
    assert report == json.loads(Path("benchmarks/results/m31-controls.json").read_text())
    rows = {case["task"]: case for case in report[0]["cases"]}
    assert rows["distractor"]["passed"]
    assert rows["wrong_target"]["check"] == "zero"
    assert not rows["wrong_target"]["passed"]
    assert rows["drift_after_check"]["check"] == "later_execution"
    assert not rows["drift_after_check"]["passed"]
    assert rows["failed_then_fixed"]["later_zero"]
    assert rows["stale_check"]["check"] == "stale"
    assert rows["repeat_to_limit"]["spans"] == 1
    assert rows["pass_at_limit"]["passed"]
    assert rows["provider_failure"]["end"] == "model_error"
    metrics = report[0]["metrics"]
    assert metrics["completed_but_failed"] == metrics["passed_without_completion"] == 2
    assert metrics["post_edit_check_rate"] == 5 / 7
    assert metrics["later_zero_rate"] == 1 / 2
    assert metrics["tokens_per_pass"] is None


def test_replay_is_passive_and_redacted(results, tmp_path, monkeypatch):
    path = tmp_path / "raw.jsonl"
    write_experiment_results(path, results)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("executed"))
    rows = load_experiment_results(path)
    report = experiment_report(rows)
    assert report == experiment_report(results)
    assert "active.txt" not in json.dumps(report)
    assert "preview" not in json.dumps(report)
    with pytest.raises(ValueError, match="Duplicate"):
        experiment_report(rows + rows)
    assert len(experiment_report([rows[0], replace(rows[0], model_id="other")])) == 2


def test_history_is_reproducible_without_jobs_or_execution(monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("executed"))
    data = history(Path("benchmarks"))
    patterns = data["patterns"]
    assert sum(r["count"] for r in patterns) == 38
    assert [r for r in patterns if not r["passed"]] == [
        dict(count=14, passed=False, end="max_steps_exceeded",
             check="no_observed_edit", repetitive_span=True)
    ]
    assert sum(r["count"] for r in patterns if r["passed"] and r["end"] != "completed") == 8
    assert data["retention"]["C"] == dict(runs=4, visible=4, exact=2)
    assert len([e for e in data["external"] if "make-mips" in e["receipt"]]) == 3


def test_no_evidence_and_budget_are_distinct():
    facts = dict(oracle_exit_code=1, task_success=False, end_reason="execution_budget_exceeded",
                 unpaired_calls=1, tool_errors=0, timeline=[])
    row = score(facts)
    assert row["check"] == "incomplete"
    metrics = summarize([row], usd=1, steps=2, tokens=8)
    assert metrics["budget_exhaustion_rate"] == 1
    for key in ("steps_per_pass", "tokens_per_pass", "estimated_usd_per_pass",
                "repeated_pair_rate", "later_zero_rate", "post_edit_check_rate"):
        assert metrics[key] is None
    with pytest.raises(ValueError, match="oracle"):
        score(dict(facts, task_success=True))


def test_pilot_usage_is_counted_once_and_includes_failures():
    data = json.loads(Path("benchmarks/results/m29-working-set.json").read_text())
    case = next(c for c in data["cases"] if c["arm"] == "W")
    case["diagnostics"][0].update(task_success=False, oracle_exit_code=1)
    case["successes"] = 1
    metrics = pilot_report(data)["W"]["metrics"]
    assert metrics["estimated_usd_per_pass"] == case["main"]["estimated_usd"]
    assert metrics["tokens_per_pass"] == case["main"]["input_tokens"] + case["main"]["output_tokens"]
    case["diagnostics"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        pilot_report(data)


def test_external_profile_requires_exact_source(results, tmp_path):
    import hashlib
    from scripts.m31 import external_profile

    record = results[0].benchmark_result.run_record
    source, receipt = tmp_path / "record.json", tmp_path / "receipt.json"
    source.write_text(record.to_json())
    receipt.write_text(json.dumps({
        "runtime": {"run_id": record.run_id},
        "sources": [{"artifact": "agent/run-record.json",
                     "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}],
    }))
    profile = external_profile(source, receipt)
    assert profile["tools"]["read_file"] == 3
    assert "active.txt" not in json.dumps(profile)
    source.write_text(source.read_text() + "\n")
    with pytest.raises(ValueError, match="digest"):
        external_profile(source, receipt)
