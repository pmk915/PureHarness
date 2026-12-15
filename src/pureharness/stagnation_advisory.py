"""Opt-in runtime policy over stagnation facts; no tools or task judgments."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum
from typing import ClassVar, Literal

from pureharness.coding_evidence import CodingEvidenceSnapshot, CodingPhase
from pureharness.events import AgentEvent
from pureharness.messages import Message, ToolCall, ToolResult
from pureharness.runtime import ExecutionBudget, ExecutionUsage, RequestBudget
from pureharness.stagnation import (
    StagnationEvaluator, StagnationObservation, StagnationSignal, StagnationStep, StagnationTracker,
)
from pureharness.tool_history import ToolInteraction
from pureharness.tools import RiskLevel, Tool


class StagnationAdvisoryPhase(str, Enum):
    ARMED = "armed"
    LATCHED = "latched"


@dataclass(frozen=True)
class StagnationAdvisoryState:
    """Bounded, per-run intervention state, never durable conversation state."""

    phase: StagnationAdvisoryPhase = StagnationAdvisoryPhase.ARMED
    advisory_count: int = 0
    mutation_count_at_delivery: int = 0
    verification_count_at_delivery: int = 0
    pending_signal: StagnationSignal | None = None
    delivered_at_step: int | None = None
    last_delivery_step: int | None = None


@dataclass(frozen=True)
class StagnationAdvisoryPolicy:
    """Pure state transitions; emission and model dispatch belong to Agent."""

    max_advisories_per_run: ClassVar[int] = 2

    def after_tool_step(
        self,
        state: StagnationAdvisoryState,
        signal: StagnationSignal,
        evidence: CodingEvidenceSnapshot,
        *,
        recovery_phase: CodingPhase | None = None,
    ) -> StagnationAdvisoryState:
        if state.pending_signal is not None:
            return state
        if recovery_phase is not None:
            if recovery_phase is CodingPhase.POST_CHECK and evidence.last_verification_exit_code == 0:
                return state
            # Give the model two steps before counting a new two-step window.
            start = signal.evidence.start_step
            if state.last_delivery_step is not None and (
                start is None or start < state.last_delivery_step + 2
            ):
                return state
        elif state.phase is StagnationAdvisoryPhase.LATCHED:
            progressed = (
                evidence.workspace_mutations > state.mutation_count_at_delivery
                or (
                    evidence.verification_attempts
                    > state.verification_count_at_delivery
                )
            )
            if not progressed:
                return state
            state = replace(state, phase=StagnationAdvisoryPhase.ARMED)
        if signal.detected and state.advisory_count < self.max_advisories_per_run:
            return replace(state, pending_signal=signal)
        return state

    def delivered(
        self,
        state: StagnationAdvisoryState,
        evidence: CodingEvidenceSnapshot,
        step: int,
    ) -> StagnationAdvisoryState:
        pending = state.pending_signal
        if pending is None or state.delivered_at_step is not None:
            return state
        if state.advisory_count >= self.max_advisories_per_run:
            raise ValueError("stagnation advisory cap exhausted")
        if (
            pending.evidence.end_step is None
            or step != pending.evidence.end_step + 1
        ):
            raise ValueError("advisory must be delivered on the next logical step")
        return replace(
            state,
            phase=StagnationAdvisoryPhase.LATCHED,
            advisory_count=state.advisory_count + 1,
            mutation_count_at_delivery=evidence.workspace_mutations,
            verification_count_at_delivery=evidence.verification_attempts,
            delivered_at_step=step,
            last_delivery_step=step,
        )

    def clear_pending(
        self, state: StagnationAdvisoryState,
    ) -> StagnationAdvisoryState:
        """Consume after logical completion, or discard undeliverable guidance.

        Clearing guidance does not re-arm a latched policy.
        """
        return replace(state, pending_signal=None, delivered_at_step=None)


def render_stagnation_advisory() -> Message:
    return Message(
        role="system",
        content=(
            "[PureHarness Stagnation Advisory]\n\n"
            "Recent execution contains repeated tool actions with unchanged "
            "observations and no recorded structured workspace mutation or "
            "verification-attempt progress in the observed window.\n\n"
            "Reassess the current plan and summarize what is already known. "
            "Consider a materially different next action toward the task goal. "
            "Continue intentional repetition only if a changed observation "
            "is expected. This observation does not determine task correctness."
        ),
    )


@dataclass(frozen=True)
class AdvisoryBudget:
    """Snapshot at logical step start, shared by the prompt and delivery event."""

    remaining_steps: int
    remaining_model_attempts: int | None
    remaining_tool_calls: int | None

    @classmethod
    def at_step(cls, steps: int, budget: ExecutionBudget, usage: ExecutionUsage) -> "AdvisoryBudget":
        return cls(
            steps,
            None if budget.max_model_attempts is None else budget.max_model_attempts - usage.model_attempts,
            None if budget.max_tool_calls is None else budget.max_tool_calls - usage.tool_calls,
        )

    def render(self) -> Message:
        parts = [
            "[PureHarness Budget Advisory]",
            "Two consecutive steps repeated read-only actions with unchanged results.",
            f"At step start, including this step, {self.remaining_steps} logical steps remained.",
        ]
        if self.remaining_model_attempts is not None:
            parts.append(f"Model attempts remaining at step start: {self.remaining_model_attempts}"
                         " (shared with summaries and retries).")
        if self.remaining_tool_calls is not None:
            parts.append(f"Tool calls remaining at step start: {self.remaining_tool_calls}.")
        if self.remaining_tool_calls == 0 or self.remaining_steps == 1 or self.remaining_model_attempts == 1:
            parts.append("Report the evidence and any unresolved work. Do not assume another turn.")
        else:
            parts.append("Use existing evidence to choose a different next action or report the outcome."
                         " Reserve time for verification and a final answer.")
        return Message("system", "\n".join(parts))


_RECOVERY_GUIDANCE = {
    CodingPhase.EXPLORATION: (
        "Use what you already know. Identify one missing fact or take a justified next action. "
        "If the request is answered, report the evidence."
    ),
    CodingPhase.STRUCTURED_EDIT: (
        "A structured edit was recorded. Review its effect and consider a focused check "
        "before further changes."
    ),
    CodingPhase.WORKSPACE_CHANGED: (
        "A workspace change was observed. Check the current state before repeating any change. "
        "The writer is unknown."
    ),
    CodingPhase.POST_CHECK: (
        "The latest marked check exited nonzero. Use the failure evidence to narrow the cause "
        "or explain what remains unresolved."
    ),
    CodingPhase.UNKNOWN: (
        "Execution effects are uncertain. Confirm the relevant state safely or explain the "
        "uncertainty. Avoid repeating an operation with uncertain effects."
    ),
}


def render_recovery_advisory(
    budget: AdvisoryBudget, phase: CodingPhase, *, follow_up: bool,
) -> Message | None:
    """Optional guidance only when a tool opportunity and a later answer remain."""
    if (budget.remaining_steps <= 1 or budget.remaining_tool_calls == 0
            or (budget.remaining_model_attempts is not None and budget.remaining_model_attempts <= 1)):
        return None
    parts = [
        "[PureHarness Recovery Advisory]",
        "Two consecutive steps repeated reads with unchanged results.",
        _RECOVERY_GUIDANCE[phase],
    ]
    if follow_up:
        parts.append("If no new evidence is available, report the specific blocker.")
    parts.append(f"Remaining steps including this one: {budget.remaining_steps}.")
    if budget.remaining_model_attempts is not None:
        parts.append(f"Remaining model attempts: {budget.remaining_model_attempts}.")
    if budget.remaining_tool_calls is not None:
        parts.append(f"Remaining tool calls: {budget.remaining_tool_calls}.")
    return Message("system", "\n".join(parts))


AdvisoryKind = Literal["stagnation", "budget", "recovery"]


def advisory_kind(
    *, stagnation: bool, budget: bool, recovery: bool, evaluator: StagnationEvaluator | None,
) -> AdvisoryKind | None:
    for name, enabled in (("stagnation", stagnation), ("budget", budget), ("recovery", recovery)):
        if not isinstance(enabled, bool):
            raise ValueError(f"{name}_advisory must be bool")
    if recovery and (budget or stagnation or evaluator is not None):
        raise ValueError("recovery_advisory uses its own two-step stagnation window")
    if budget and (stagnation or evaluator is not None):
        raise ValueError("budget_advisory uses its own two-step stagnation window")
    if recovery:
        return "recovery"
    if budget:
        return "budget"
    return "stagnation" if stagnation else None


class RunAdvisory:
    """Observe completed steps and offer at most one message per logical request."""

    def __init__(self, kind: AdvisoryKind, evaluator: StagnationEvaluator | None = None) -> None:
        self.kind = kind
        self.evaluator = evaluator if kind == "stagnation" else StagnationEvaluator(window_size=2)
        self.policy = StagnationAdvisoryPolicy()
        self.state = StagnationAdvisoryState()
        self._tracker: StagnationTracker | None = None
        self._previous = CodingEvidenceSnapshot()
        self._budget: AdvisoryBudget | None = None

    def start_run(self) -> None:
        self._tracker = StagnationTracker(self.evaluator)
        self.state = StagnationAdvisoryState()
        self._previous = CodingEvidenceSnapshot()
        self._budget = None

    def finish_run(self) -> None:
        self._tracker = None
        self.clear_pending()

    def clear_pending(self) -> None:
        if self.state.pending_signal is not None:
            self.state = self.policy.clear_pending(self.state)
        self._budget = None

    def observe(
        self, step: int, calls: list[ToolCall], results: list[ToolResult],
        lookup: Callable[[str], Tool], evidence: CodingEvidenceSnapshot, phase: CodingPhase,
    ) -> None:
        tracker = self._tracker
        assert tracker is not None
        previous, self._previous = self._previous, evidence
        next_step = 0 if tracker.last_step is None else tracker.last_step + 1
        observations = tuple(
            StagnationObservation.from_interaction(ToolInteraction(call, result))
            for call, result in zip(calls, results, strict=True)
        )
        if self.kind == "stagnation":
            # A completion recheck can leave a gap between tool steps.
            for inactive in range(next_step, step):
                tracker.record_step(StagnationStep(inactive, (), 0, 0))
        else:
            if next_step != step:
                tracker.restart_after(step - 1, ())
            # Only successful reads after the last possible effect seed the next window.
            for i in reversed(range(len(calls))):
                tool = None if results[i].is_error else lookup(calls[i].name)
                if tool is None or tool.side_effects or tool.risk_level is not RiskLevel.READ:
                    tracker.restart_after(step, observations[i + 1:])
                    return

        signal = tracker.record_step(StagnationStep(
            step=step, observations=observations,
            workspace_mutation_delta=evidence.workspace_mutations - previous.workspace_mutations,
            verification_delta=evidence.verification_attempts - previous.verification_attempts,
        ))
        self.state = self.policy.after_tool_step(
            self.state, signal, evidence,
            recovery_phase=phase if self.kind == "recovery" else None,
        )

    def begin_step(self, steps_left: int, request: RequestBudget) -> None:
        # Budget hints describe the allowance before a possible summary call.
        if self.kind == "budget" and self.state.pending_signal is not None:
            self._budget = AdvisoryBudget.at_step(steps_left, request.limits, request.usage)

    def render(self, steps_left: int, request: RequestBudget, phase: CodingPhase) -> Message | None:
        if self.state.pending_signal is None or request.answer_only(steps_left):
            return None
        if self.kind == "stagnation":
            return render_stagnation_advisory()
        if self.kind == "budget":
            assert self._budget is not None
            return self._budget.render()
        # Recovery needs an action and an answer after any summary attempt.
        self._budget = AdvisoryBudget.at_step(steps_left, request.limits, request.usage)
        return render_recovery_advisory(self._budget, phase, follow_up=self.state.advisory_count > 0)

    def deliver(self, step: int, phase: CodingPhase) -> AgentEvent | None:
        """Count the first admitted dispatch. Physical retries reuse the prepared text."""
        pending = self.state.pending_signal
        if pending is None or self.state.delivered_at_step is not None:
            return None
        self.state = self.policy.delivered(self.state, self._previous, step)
        facts = pending.evidence
        return AgentEvent(type="runtime_advisory_emitted", data={
            "step": step,
            "kind": self.kind,
            **(dict(vars(self._budget), coding_phase=phase.value) if self._budget else {}),
            "advisory_index": self.state.advisory_count,
            "detected_at_step": facts.end_step,
            "delivered_at_step": step,
            "window_size": facts.window_size,
            "repeated_action_count": facts.repeated_action_count,
            "unchanged_result_repeat_count": facts.unchanged_result_repeat_count,
            "new_action_count": facts.new_action_count,
            "workspace_mutation_delta": facts.workspace_mutation_delta,
            "verification_delta": facts.verification_delta,
        })
