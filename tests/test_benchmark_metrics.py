import pytest

from pureharness.events import AgentEvent
from scripts.benchmark_metrics import CaseMetrics, pilot_totals


def test_measure_only_delivered_hints_and_count_changed_intervals_once():
    metrics = CaseMetrics()
    for step in (1, 2):
        metrics.observe(AgentEvent("context_built", {
            "step": step, "estimated_stagnation_advisory_tokens": step * 10,
        }))
    metrics.observe(AgentEvent("runtime_advisory_emitted", {"delivered_at_step": 2}))
    metrics.observe(AgentEvent("model_retrying", {"step": 2}))
    metrics.observe(AgentEvent("command_workspace_observed", {
        "scan_seconds": 0.125,
        "created_count": 2, "deleted_count": 1, "modified_count": 3, "unknown_count": 2,
    }))
    assert metrics.scans == 1
    assert metrics.scan_seconds == 0.125
    assert metrics.advisory_steps == [2]
    assert metrics.advisory_tokens == 20
    assert metrics.changed_intervals == metrics.incomplete_intervals == 1


@pytest.mark.parametrize("value", [-1, True, "100"])
def test_usage_rejects_invalid_token_counts(value):
    case = dict(usage=dict(attempts=1, input_tokens=value, cached_input_tokens=0, output_tokens=10))
    with pytest.raises(ValueError, match="input_tokens"):
        pilot_totals([case])
