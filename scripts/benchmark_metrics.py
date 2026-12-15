"""Shared observations for Benchmark v2. The external verifier owns the verdict."""

from dataclasses import dataclass, field

from pureharness.events import AgentEvent


@dataclass
class CaseMetrics:
    """Keep only counts and step indices from one case, never event contents."""

    scans: int = 0
    scan_seconds: float = 0.0
    changed_intervals: int = 0
    incomplete_intervals: int = 0
    advisory_steps: list[int] = field(default_factory=list)
    advisory_tokens: int = 0
    _context_step: int | None = None
    _context_cost: int = 0

    def observe(self, event: AgentEvent) -> None:
        data = event.data
        if event.type == "command_workspace_observed":
            self.scans += 1
            self.scan_seconds += data["scan_seconds"]
            self.changed_intervals += int(
                data["created_count"] + data["modified_count"] + data["deleted_count"] > 0
            )
            self.incomplete_intervals += int(data["unknown_count"] > 0)
        elif event.type == "context_built":
            self._context_step = data["step"]
            self._context_cost = data.get("estimated_stagnation_advisory_tokens", 0)
        elif event.type == "runtime_advisory_emitted":
            step = data["delivered_at_step"]
            self.advisory_steps.append(step)
            if self._context_step == step:
                self.advisory_tokens += self._context_cost


def usage_totals(cases):
    """Aggregate one arm. Cached tokens are part of input, missing usage stays unknown."""
    totals = {}
    for key in ("attempts", "input_tokens", "cached_input_tokens", "output_tokens"):
        values = [case["usage"][key] for case in cases]
        if any(v is not None and (type(v) is not int or v < 0) for v in values):
            raise ValueError(f"Invalid usage for {key}")
        totals[key] = None if None in values else sum(values)
    return totals


def pilot_totals(cases):
    totals = usage_totals(cases)
    tokens = totals["input_tokens"], totals["output_tokens"]
    totals["total_tokens"] = None if None in tokens else sum(tokens)
    totals["completed_but_failed"] = sum(
        case["end"] == "completed" and not case["passed"] for case in cases
    )
    return totals
