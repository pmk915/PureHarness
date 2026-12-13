"""Adapt persisted traces to the same observations used by the runtime."""

from collections.abc import Mapping
from typing import TYPE_CHECKING

from pureharness.coding_evidence import CodingEvidenceSnapshot
from pureharness.messages import Message
from pureharness.stagnation import (
    StagnationEvaluator, StagnationEvidence, StagnationObservation,
    StagnationSignal, StagnationStep, StagnationTracker,
)
from pureharness.tool_history import match_tool_interactions

if TYPE_CHECKING:
    from pureharness.run_record import RunRecord

__all__ = [
    "StagnationEvaluator", "StagnationEvidence", "StagnationObservation",
    "StagnationSignal", "StagnationStep", "StagnationTracker",
    "stagnation_steps_from_run_record",
]


def stagnation_steps_from_run_record(
    record: "RunRecord",
    *,
    coding_evidence: Mapping[int, CodingEvidenceSnapshot] | None = None,
) -> tuple[StagnationStep, ...]:
    """Adapt completed trace pairs without replaying tools or changing schemas.

    RunRecord does not persist coding counters. Optionally supply post-step
    snapshots for EVERY trace step, taken from the same run's JSONL/runtime
    evidence. Counters must be monotonic and run-local (initially zero).
    Without snapshots progress deltas remain unknown, disabling detection.
    Observed pairs are not a claim that every tool was physically executed.
    """
    steps: list[StagnationStep] = []
    previous = CodingEvidenceSnapshot()
    for trace_step in record.trace.steps:
        mutation_delta = verification_delta = None
        if coding_evidence is not None:
            snapshot = coding_evidence.get(trace_step.index)
            if not isinstance(snapshot, CodingEvidenceSnapshot):
                raise ValueError("coding evidence must cover every trace step")
            mutation_delta = (
                snapshot.workspace_mutations - previous.workspace_mutations
            )
            verification_delta = (
                snapshot.verification_attempts - previous.verification_attempts
            )
            previous = snapshot
        if isinstance(trace_step.output, Message):
            interactions = ()
        else:
            interactions = match_tool_interactions([
                *trace_step.output, *(trace_step.tool_result or ()),
            ])
            if len(interactions) != len(trace_step.output):
                raise ValueError("trace step must contain completed tool pairs")
        steps.append(StagnationStep(
            step=trace_step.index,
            observations=tuple(
                StagnationObservation.from_interaction(item)
                for item in interactions
            ),
            workspace_mutation_delta=mutation_delta,
            verification_delta=verification_delta,
        ))
    return tuple(steps)
