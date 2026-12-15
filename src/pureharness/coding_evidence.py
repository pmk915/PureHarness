import re
from dataclasses import dataclass
from enum import Enum

from pureharness.tools import Tool
from pureharness.verification import (
    CommandEvidenceBuffer,
    CommandImpact,
    CommandPurpose,
    CommandToolObservation,
    VerificationOutcome,
)
from pureharness.workspace_discipline import WorkspaceMutation


class CompletionEvidenceState(str, Enum):
    """Relation of the latest marked check to the latest structured edit."""

    NO_MUTATION = "no_mutation"
    EXECUTION_ONLY = "execution_only"
    UNVERIFIED = "unverified"
    STALE = "stale"
    OUTCOME_UNKNOWN = "outcome_unknown"
    EXIT_ZERO = "exit_zero"
    EXIT_NONZERO = "exit_nonzero"
    TOOL_ERROR = "tool_error"


@dataclass(frozen=True)
class CodingEvidenceSnapshot:
    """Immutable coding activity facts observed during one Agent run."""

    workspace_mutations: int = 0
    command_executions: int = 0
    command_tool_errors: int = 0
    process_starts: int = 0
    process_polls: int = 0
    process_stops: int = 0
    process_tool_errors: int = 0
    executions_since_last_mutation: int = 0
    verification_attempts: int = 0
    verification_exit_zero: int = 0
    verification_exit_nonzero: int = 0
    verification_tool_errors: int = 0
    verifications_since_last_mutation: int = 0
    last_mutation_step: int | None = None
    last_execution_step: int | None = None
    last_verification_outcome: VerificationOutcome | None = None
    last_verification_exit_code: int | None = None
    last_verification_step: int | None = None
    execution_after_check: bool = False
    tracked_verification_state: CompletionEvidenceState | None = None
    last_verification_call_id: str | None = None

    @property
    def fresh_verification_state(self) -> CompletionEvidenceState:
        """Fresh-policy view. Keep the original structured evidence intact."""
        if self.tracked_verification_state is not None:
            return self.tracked_verification_state
        state = self.completion_evidence_state
        if state is CompletionEvidenceState.EXIT_ZERO and self.execution_after_check:
            return CompletionEvidenceState.OUTCOME_UNKNOWN
        return state

    @property
    def completion_evidence_state(self) -> CompletionEvidenceState:
        """Derive freshness without maintaining a second transition history."""
        if not self.workspace_mutations:
            if self.command_executions or self.process_starts:
                return CompletionEvidenceState.EXECUTION_ONLY
            return CompletionEvidenceState.NO_MUTATION

        check = self.last_verification_step
        edit = self.last_mutation_step
        if check is None:
            if self.verification_attempts:
                return CompletionEvidenceState.OUTCOME_UNKNOWN
            return CompletionEvidenceState.UNVERIFIED
        if edit is None:
            return CompletionEvidenceState.OUTCOME_UNKNOWN
        # Step indices alone cannot order calls in the same model batch.
        if check < edit or (check == edit and not self.verifications_since_last_mutation):
            return CompletionEvidenceState.STALE
        if self.last_verification_outcome is None:
            return CompletionEvidenceState.OUTCOME_UNKNOWN
        return CompletionEvidenceState(self.last_verification_outcome.value)

    def __post_init__(self) -> None:
        if self.tracked_verification_state is not None and not isinstance(
            self.tracked_verification_state, CompletionEvidenceState
        ):
            raise ValueError("tracked_verification_state must be a CompletionEvidenceState")
        if not isinstance(self.execution_after_check, bool):
            raise ValueError("execution_after_check must be bool")
        for name in (
            "workspace_mutations",
            "command_executions",
            "command_tool_errors",
            "process_starts",
            "process_polls",
            "process_stops",
            "process_tool_errors",
            "executions_since_last_mutation",
            "verification_attempts",
            "verification_exit_zero",
            "verification_exit_nonzero",
            "verification_tool_errors",
            "verifications_since_last_mutation",
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError(
                    f"CodingEvidenceSnapshot {name} must be a "
                    "non-negative integer"
                )
        for name in (
            "last_mutation_step",
            "last_execution_step",
            "last_verification_step",
        ):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError(
                    f"CodingEvidenceSnapshot {name} must be None or a "
                    "non-negative integer"
                )
        if (
            self.last_verification_outcome is not None
            and not isinstance(
                self.last_verification_outcome,
                VerificationOutcome,
            )
        ):
            raise ValueError(
                "CodingEvidenceSnapshot last_verification_outcome must "
                "be None or VerificationOutcome"
            )
        if self.last_verification_exit_code is not None and (
            not isinstance(self.last_verification_exit_code, int)
            or isinstance(self.last_verification_exit_code, bool)
        ):
            raise ValueError(
                "CodingEvidenceSnapshot last_verification_exit_code "
                "must be None or an integer"
            )


class CodingEvidenceTracker:
    """Collect coding-specific facts without making completion decisions."""

    def __init__(self) -> None:
        self._workspace_mutations = 0
        self._command_executions = 0
        self._command_tool_errors = 0
        self._process_starts = 0
        self._process_polls = 0
        self._process_stops = 0
        self._process_tool_errors = 0
        self._executions_since_last_mutation = 0
        self._verification_attempts = 0
        self._verification_exit_zero = 0
        self._verification_exit_nonzero = 0
        self._verification_tool_errors = 0
        self._verifications_since_last_mutation = 0
        self._last_mutation_step: int | None = None
        self._last_execution_step: int | None = None
        self._last_verification_outcome: VerificationOutcome | None = None
        self._last_verification_exit_code: int | None = None
        self._last_verification_step: int | None = None
        self._last_verification_call_id: str | None = None
        self._execution_after_check = False
        self._tracked_state: CompletionEvidenceState | None = None
        self._command_pending = False

    @property
    def snapshot(self) -> CodingEvidenceSnapshot:
        return CodingEvidenceSnapshot(
            workspace_mutations=self._workspace_mutations,
            command_executions=self._command_executions,
            command_tool_errors=self._command_tool_errors,
            process_starts=self._process_starts,
            process_polls=self._process_polls,
            process_stops=self._process_stops,
            process_tool_errors=self._process_tool_errors,
            executions_since_last_mutation=(
                self._executions_since_last_mutation
            ),
            verification_attempts=self._verification_attempts,
            verification_exit_zero=self._verification_exit_zero,
            verification_exit_nonzero=self._verification_exit_nonzero,
            verification_tool_errors=self._verification_tool_errors,
            verifications_since_last_mutation=(
                self._verifications_since_last_mutation
            ),
            last_mutation_step=self._last_mutation_step,
            last_execution_step=self._last_execution_step,
            last_verification_outcome=(
                self._last_verification_outcome
            ),
            last_verification_exit_code=(
                self._last_verification_exit_code
            ),
            last_verification_step=self._last_verification_step,
            last_verification_call_id=self._last_verification_call_id,
            execution_after_check=self._execution_after_check,
            tracked_verification_state=(
                CompletionEvidenceState.OUTCOME_UNKNOWN if self._command_pending
                else self._tracked_state
            ),
        )

    def record_tool_started(
        self,
        tool: Tool,
        arguments: dict[str, object] | None = None,
        *,
        step: int,
        call_id: str | None = None,
    ) -> None:
        _validate_step(step)
        arguments = {} if arguments is None else arguments
        operation = _coding_operation(tool)
        if operation == "command":
            self._command_pending = isinstance(tool.run_resource, CommandEvidenceBuffer)
            self._command_executions += 1
            self._record_execution(step)
            if (
                _native_command_purpose(tool, arguments)
                is CommandPurpose.VERIFICATION
            ):
                self._execution_after_check = False
                self._verification_attempts += 1
                self._last_verification_step = step
                self._last_verification_call_id = (
                    call_id if isinstance(call_id, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,48}", call_id)
                    else None
                )
                self._last_verification_outcome = None
                self._last_verification_exit_code = None
                if self._workspace_mutations > 0:
                    self._verifications_since_last_mutation += 1
        elif operation == "process_start":
            if self._tracked_state is CompletionEvidenceState.EXIT_ZERO:
                self._tracked_state = CompletionEvidenceState.OUTCOME_UNKNOWN
            self._process_starts += 1
            self._record_execution(step)
        elif operation == "process_poll":
            self._process_polls += 1
        elif operation == "process_stop":
            self._process_stops += 1

    def record_tool_result(
        self,
        tool: Tool,
        arguments: dict[str, object] | None = None,
        *,
        result: object | None = None,
        is_error: bool,
        step: int | None = None,
    ) -> None:
        if not isinstance(is_error, bool):
            raise ValueError("is_error must be bool")
        if step is not None:
            _validate_step(step)
        arguments = {} if arguments is None else arguments
        operation = _coding_operation(tool)
        if is_error and operation == "command":
            self._command_tool_errors += 1
        elif is_error and operation in {
            "process_start",
            "process_poll",
            "process_stop",
        }:
            self._process_tool_errors += 1

        if operation != "command":
            return
        self._command_pending = False
        purpose = _native_command_purpose(tool, arguments)
        tracker = tool.run_resource
        if isinstance(tracker, CommandEvidenceBuffer):
            self._record_command_impact(tracker.take_impact(), purpose, result, is_error)
        if purpose is not CommandPurpose.VERIFICATION:
            return
        if is_error:
            self._verification_tool_errors += 1
            self._last_verification_outcome = (
                VerificationOutcome.TOOL_ERROR
            )
            self._last_verification_exit_code = None
            return
        if not isinstance(result, CommandToolObservation):
            return
        if result.purpose is not CommandPurpose.VERIFICATION:
            return
        self._last_verification_exit_code = result.exit_code
        if result.exit_code == 0:
            self._verification_exit_zero += 1
            self._last_verification_outcome = VerificationOutcome.EXIT_ZERO
        else:
            self._verification_exit_nonzero += 1
            self._last_verification_outcome = (
                VerificationOutcome.EXIT_NONZERO
            )

    def _record_command_impact(
        self, impact: CommandImpact, purpose: CommandPurpose | None,
        result: object, is_error: bool,
    ) -> None:
        state = CompletionEvidenceState
        if purpose is CommandPurpose.VERIFICATION:
            # A check can establish a new baseline after either kind of edit.
            if not self._workspace_mutations and self._tracked_state is None:
                return
            if is_error:
                self._tracked_state = state.TOOL_ERROR
            elif not isinstance(result, CommandToolObservation):
                self._tracked_state = state.OUTCOME_UNKNOWN
            elif result.exit_code:
                self._tracked_state = state.EXIT_NONZERO
            elif impact.changed or impact.incomplete:
                self._tracked_state = state.OUTCOME_UNKNOWN
            else:
                self._tracked_state = state.EXIT_ZERO
            return

        if impact.changed or impact.gap_changed:
            self._tracked_state = (
                state.STALE if self._last_verification_step is not None else state.UNVERIFIED
            )
        elif self._tracked_state in (state.STALE, state.UNVERIFIED, state.EXIT_NONZERO, state.TOOL_ERROR):
            return
        elif impact.incomplete or is_error or (
            self._last_verification_step is not None and impact.gap_unknown
        ):
            self._tracked_state = state.OUTCOME_UNKNOWN
        # A clean interval preserves prior evidence. It never restores it.

    def record_workspace_mutation(
        self,
        mutation: WorkspaceMutation,
        *,
        step: int,
    ) -> None:
        if not isinstance(mutation, WorkspaceMutation):
            raise TypeError("mutation must be WorkspaceMutation")
        _validate_step(step)
        self._tracked_state = None
        self._workspace_mutations += 1
        self._executions_since_last_mutation = 0
        self._verifications_since_last_mutation = 0
        self._last_mutation_step = step

    def _record_execution(self, step: int) -> None:
        self._execution_after_check = self._last_verification_step is not None
        self._last_execution_step = step
        if self._workspace_mutations > 0:
            self._executions_since_last_mutation += 1


def _coding_operation(tool: Tool) -> str | None:
    if tool.category == "execution" and tool.name == "run_command":
        return "command"
    if tool.category != "process":
        return None
    return {
        "start_process": "process_start",
        "poll_process": "process_poll",
        "stop_process": "process_stop",
    }.get(tool.name)


def _native_command_purpose(
    tool: Tool,
    arguments: dict[str, object],
) -> CommandPurpose | None:
    if _coding_operation(tool) != "command":
        return None
    if (
        tool.function.__annotations__.get("return")
        is not CommandToolObservation
    ):
        return None
    properties = tool.parameters.get("properties")
    if not isinstance(properties, dict):
        return None
    purpose_schema = properties.get("purpose")
    expected_values = [
        CommandPurpose.GENERAL.value,
        CommandPurpose.VERIFICATION.value,
    ]
    if (
        not isinstance(purpose_schema, dict)
        or purpose_schema.get("enum") != expected_values
    ):
        return None
    try:
        return CommandPurpose(
            arguments.get("purpose", CommandPurpose.GENERAL.value)
        )
    except (TypeError, ValueError):
        return None


def _validate_step(step: int) -> None:
    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        raise ValueError("step must be a non-negative integer")
