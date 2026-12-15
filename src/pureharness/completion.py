from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import ClassVar, Protocol

from pureharness.coding_evidence import CodingEvidenceSnapshot, CompletionEvidenceState
from pureharness.messages import Message
from pureharness.verification import VerificationOutcome


def render_verification_context(evidence: CodingEvidenceSnapshot) -> Message | None:
    """A run-local observation, independent of any completion decision."""
    if not evidence.verification_attempts:
        return None
    state = evidence.fresh_verification_state
    label = {
        CompletionEvidenceState.EXIT_ZERO: "fresh",
        CompletionEvidenceState.OUTCOME_UNKNOWN: "unknown",
        CompletionEvidenceState.EXECUTION_ONLY: "no_observed_edit",
    }.get(state, state.value)
    call_id = evidence.last_verification_call_id
    identity = f"call_id={call_id} " if call_id else ""
    code = evidence.last_verification_exit_code
    result = f"exit_code={code}" if code is not None else (
        "tool_error" if evidence.last_verification_outcome is VerificationOutcome.TOOL_ERROR
        else "no_result"
    )
    return Message(
        "system",
        f"[PureHarness Latest Verification] run_command #{evidence.verification_attempts} "
        f"{identity}purpose=verification {result} status={label}",
    )


class CompletionDecision(str, Enum):
    ACCEPT = "accept"
    RECONSIDER = "reconsider"


class CompletionReason(str, Enum):
    VERIFICATION_STALE = "verification_stale"
    VERIFICATION_MISSING = "verification_missing"
    VERIFICATION_UNKNOWN = "verification_unknown"
    VERIFICATION_FAILED_AFTER_MUTATION = (
        "verification_failed_after_mutation"
    )
    EXECUTION_WITHOUT_STRUCTURED_MUTATION = (
        "execution_without_structured_mutation"
    )
    MUTATION_WITHOUT_POST_MUTATION_EXECUTION = (
        "mutation_without_post_mutation_execution"
    )


class CompletionRecheckSkipReason(str, Enum):
    FINAL_ANSWER_RESERVE = "final_answer_reserve"
    CONTEXT_CAPACITY = "context_capacity"
    STEP_BUDGET = "step_budget"
    MODEL_ATTEMPT_BUDGET = "model_attempt_budget"
    RECHECK_LIMIT = "recheck_limit"


@dataclass(frozen=True)
class CompletionAssessment:
    decision: CompletionDecision
    reason: CompletionReason | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.decision, CompletionDecision):
            raise ValueError("decision must be CompletionDecision")
        if self.decision is CompletionDecision.ACCEPT:
            if self.reason is not None:
                raise ValueError("accepted completion cannot have a reason")
        elif not isinstance(self.reason, CompletionReason):
            raise ValueError("reconsidered completion requires a reason")


class CompletionPolicy(Protocol):
    max_rechecks: int

    def assess(
        self,
        evidence: CodingEvidenceSnapshot,
    ) -> CompletionAssessment:
        ...


@dataclass(frozen=True)
class EvidenceAwareCodingCompletionPolicy:
    """Request one reconsideration from narrow factual coding evidence."""

    max_rechecks: int = 1

    def __post_init__(self) -> None:
        if self.max_rechecks != 1:
            raise ValueError("coding completion policy allows one recheck")

    def assess(
        self,
        evidence: CodingEvidenceSnapshot,
    ) -> CompletionAssessment:
        if not isinstance(evidence, CodingEvidenceSnapshot):
            raise TypeError("evidence must be CodingEvidenceSnapshot")
        state = evidence.completion_evidence_state
        if state in {CompletionEvidenceState.EXIT_NONZERO, CompletionEvidenceState.TOOL_ERROR}:
            return CompletionAssessment(
                CompletionDecision.RECONSIDER,
                CompletionReason.VERIFICATION_FAILED_AFTER_MUTATION,
            )
        # Preserve the existing one-recheck policy for a repair made
        # in response to a failed check. The old check remains stale.
        mutation_after_failed_verification = (
            state is CompletionEvidenceState.STALE
            and evidence.last_verification_outcome in {
                VerificationOutcome.EXIT_NONZERO, VerificationOutcome.TOOL_ERROR,
            }
            and evidence.verifications_since_last_mutation == 0
        )
        if (
            evidence.workspace_mutations > 0
            and evidence.executions_since_last_mutation == 0
            and not mutation_after_failed_verification
        ):
            return CompletionAssessment(
                CompletionDecision.RECONSIDER,
                CompletionReason.MUTATION_WITHOUT_POST_MUTATION_EXECUTION,
            )
        if state is CompletionEvidenceState.EXECUTION_ONLY:
            return CompletionAssessment(
                CompletionDecision.RECONSIDER,
                CompletionReason.EXECUTION_WITHOUT_STRUCTURED_MUTATION,
            )
        return CompletionAssessment(CompletionDecision.ACCEPT)


class AnswerReservationPolicy(ABC):
    """Explicit opt-in to a tool-free last attempt and optional request guidance."""

    @abstractmethod
    def guidance(
        self, evidence: CodingEvidenceSnapshot, *, final_answer: bool,
    ) -> Message | None:
        ...


@dataclass(frozen=True)
class FreshVerificationPolicy(AnswerReservationPolicy):
    """Prefer a marked check after an edit, with room to answer afterwards."""

    max_rechecks: ClassVar[int] = 1

    def assess(self, evidence: CodingEvidenceSnapshot) -> CompletionAssessment:
        state = evidence.fresh_verification_state
        if state in {
            CompletionEvidenceState.NO_MUTATION,
            CompletionEvidenceState.EXECUTION_ONLY,
            CompletionEvidenceState.EXIT_ZERO,
        }:
            return CompletionAssessment(CompletionDecision.ACCEPT)
        reason = {
            CompletionEvidenceState.UNVERIFIED: CompletionReason.VERIFICATION_MISSING,
            CompletionEvidenceState.STALE: CompletionReason.VERIFICATION_STALE,
            CompletionEvidenceState.OUTCOME_UNKNOWN: CompletionReason.VERIFICATION_UNKNOWN,
            CompletionEvidenceState.EXIT_NONZERO: CompletionReason.VERIFICATION_FAILED_AFTER_MUTATION,
            CompletionEvidenceState.TOOL_ERROR: CompletionReason.VERIFICATION_FAILED_AFTER_MUTATION,
        }[state]
        return CompletionAssessment(CompletionDecision.RECONSIDER, reason)

    def guidance(self, evidence: CodingEvidenceSnapshot, *, final_answer: bool) -> Message | None:
        state = evidence.fresh_verification_state
        if final_answer:
            text = (
                "This request is reserved for your final response. Report what was done, "
                "which checks ran, and anything unresolved. Do not claim unverified success."
            )
        elif state is CompletionEvidenceState.EXIT_ZERO:
            edit = ("observed workspace change" if evidence.tracked_verification_state is not None
                    else "structured edit")
            text = (
                f"A marked check exited zero after the latest {edit}. "
                "If it covers the request, report the result now. Repeat a check "
                "only if new evidence is needed."
            )
        else:
            return None
        return Message("system", f"[PureHarness Completion Evidence] {state.value}\n{text}")


_DEFAULT_CODING_COMPLETION_POLICY = EvidenceAwareCodingCompletionPolicy()


def default_coding_completion_policy() -> CompletionPolicy:
    return _DEFAULT_CODING_COMPLETION_POLICY


def render_completion_recheck(reason: CompletionReason) -> Message:
    verification_gaps = {
        CompletionReason.VERIFICATION_STALE: "The latest edit came after the last marked check.",
        CompletionReason.VERIFICATION_MISSING: "No marked check has run after the latest edit.",
        CompletionReason.VERIFICATION_UNKNOWN: "The latest check does not confirm the current workspace state.",
    }
    if reason in verification_gaps:
        return Message(
            "system",
            "[PureHarness Completion Recheck]\n\n" + verification_gaps[reason]
            + ' If feasible, run a relevant check with purpose="verification" before '
              "reporting completion. Otherwise explain what remains unverified.",
        )
    if reason is CompletionReason.VERIFICATION_FAILED_AFTER_MUTATION:
        return Message(
            role="system",
            content=(
                "[PureHarness Completion Recheck]\n\n"
                "A verification-marked command executed after your latest "
                "workspace mutation did not complete successfully.\n\n"
                "Review the current workspace state and verification "
                "evidence before deciding whether the task is complete."
            ),
        )
    if reason is CompletionReason.MUTATION_WITHOUT_POST_MUTATION_EXECUTION:
        evidence = (
            "A successful structured workspace mutation was observed, but "
            "no execution was observed after the latest structured mutation."
        )
    elif reason is CompletionReason.EXECUTION_WITHOUT_STRUCTURED_MUTATION:
        evidence = (
            "Execution activity was observed, but no successful structured "
            "workspace mutation was observed."
        )
    else:
        raise ValueError("unsupported completion recheck reason")

    return Message(
        role="system",
        content=(
            "[PureHarness Completion Recheck]\n\n"
            "PureHarness observed that you attempted to finish, but the "
            "current run does not yet contain strong completion evidence "
            "for the latest coding work.\n\n"
            f"Reason: {reason.value}\n\n"
            f"{evidence}\n\n"
            "Re-evaluate whether the requested task is actually complete. "
            "If this task was intentionally read-only, no workspace change "
            "was appropriate, or verification cannot be performed, you may "
            "finish and state that clearly. Otherwise continue the "
            "implementation and obtain relevant evidence before reporting "
            "completion."
        ),
    )
