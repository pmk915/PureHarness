import re
from dataclasses import dataclass
from enum import Enum
from types import FunctionType

from pureharness.tools import RiskLevel, Tool
from pureharness.verification import (
    CommandEvidenceBuffer,
    CommandImpact,
    CommandPurpose,
    CommandToolObservation,
    VerificationOutcome,
)
from pureharness.workspace_discipline import WorkspaceMutation


class CodingPhase(str, Enum):
    """Most recent run-local coding evidence, independent of task success."""

    EXPLORATION = "exploration"
    STRUCTURED_EDIT = "structured_edit"
    WORKSPACE_CHANGED = "workspace_changed"
    POST_CHECK = "post_check"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class CodingPhaseSnapshot:
    """Live observations kept separate from completion-policy inputs."""

    phase: CodingPhase = CodingPhase.EXPLORATION
    changed_command_intervals: int = 0
    changed_command_gaps: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.phase, CodingPhase):
            raise ValueError("phase must be a CodingPhase")
        for count in (self.changed_command_intervals, self.changed_command_gaps):
            if type(count) is not int or count < 0:
                raise ValueError("change counts must be non-negative integers")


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
        self._phase = CodingPhase.EXPLORATION
        self._changed_command_intervals = 0
        self._changed_command_gaps = 0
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
        self._pending_impact = False
        self._pending_check = False

    @property
    def phase_snapshot(self) -> CodingPhaseSnapshot:
        return CodingPhaseSnapshot(
            phase=CodingPhase.UNKNOWN if self._pending_impact else self._phase,
            changed_command_intervals=self._changed_command_intervals,
            changed_command_gaps=self._changed_command_gaps,
        )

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
                CompletionEvidenceState.OUTCOME_UNKNOWN if self._pending_impact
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
            self._pending_impact = isinstance(tool.run_resource, CommandEvidenceBuffer)
            if not self._pending_impact:
                self._phase = CodingPhase.UNKNOWN
            self._command_executions += 1
            self._record_execution(step)
            # The synchronous executor has one in-flight command. Classify it
            # once, before the callable can change its arguments or metadata.
            purpose = _native_command_purpose(tool, arguments)
            self._pending_check = purpose is CommandPurpose.VERIFICATION
            if self._pending_check:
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
            self._record_opaque_effect()
            self._process_starts += 1
            self._record_execution(step)
        elif operation == "process_poll":
            self._process_polls += 1
        elif operation == "process_stop":
            self._process_stops += 1
        elif tool.side_effects or tool.risk_level is not RiskLevel.READ:
            # A started plugin may change files even if it later raises.
            # A structured mutation, when reported, supersedes this uncertainty.
            if self.snapshot.fresh_verification_state is CompletionEvidenceState.EXIT_ZERO:
                self._record_opaque_effect()

    def _record_opaque_effect(self) -> None:
        """An opaque effect cannot preserve a previously verified workspace."""
        self._phase = CodingPhase.UNKNOWN
        if self._tracked_state is CompletionEvidenceState.EXIT_ZERO:
            self._tracked_state = CompletionEvidenceState.OUTCOME_UNKNOWN
        elif self._tracked_state is None and self._last_verification_step is not None:
            self._execution_after_check = True

    def record_tool_result(
        self,
        tool: Tool,
        arguments: dict[str, object] | None = None,
        *,
        result: object | None = None,
        is_error: bool,
        step: int | None = None,
    ) -> None:
        """Close the started call. Result-time arguments cannot reclassify it."""
        if not isinstance(is_error, bool):
            raise ValueError("is_error must be bool")
        if step is not None:
            _validate_step(step)
        operation = _coding_operation(tool)
        if operation != "command":
            if is_error and operation in {"process_start", "process_poll", "process_stop"}:
                self._process_tool_errors += 1
            return

        if is_error:
            self._command_tool_errors += 1
        tracker = tool.run_resource
        impact = tracker.take_impact() if isinstance(tracker, CommandEvidenceBuffer) else None
        if impact is not None:
            self._changed_command_intervals += int(impact.changed)
            self._changed_command_gaps += int(impact.gap_changed)

        if self._pending_check:
            self._finish_check(impact, result, is_error)
        else:
            self._finish_general_command(impact, is_error)
        self._pending_impact = self._pending_check = False

    def _finish_check(
        self, impact: CommandImpact | None, result: object, is_error: bool,
    ) -> None:
        # Preserve the raw outcome even when the command changed the files.
        outcome = None
        if is_error:
            self._verification_tool_errors += 1
            outcome = VerificationOutcome.TOOL_ERROR
        elif (
            isinstance(result, CommandToolObservation)
            and result.purpose is CommandPurpose.VERIFICATION
        ):
            self._last_verification_exit_code = result.exit_code
            if result.exit_code == 0:
                self._verification_exit_zero += 1
                outcome = VerificationOutcome.EXIT_ZERO
            else:
                self._verification_exit_nonzero += 1
                outcome = VerificationOutcome.EXIT_NONZERO
        self._last_verification_outcome = outcome

        # A check covers changes before it started, never changes during it.
        stable = impact is None or not (impact.changed or impact.incomplete)
        checked = outcome in (VerificationOutcome.EXIT_ZERO, VerificationOutcome.EXIT_NONZERO)
        self._phase = CodingPhase.POST_CHECK if checked and stable else CodingPhase.UNKNOWN
        if impact is None:
            return
        prior_evidence = self._workspace_mutations > 0 or self._tracked_state is not None
        if stable and not impact.gap_changed and not prior_evidence:
            return  # Standalone check without an observed edit or uncertainty.

        state = CompletionEvidenceState
        if outcome is None or (outcome is VerificationOutcome.EXIT_ZERO and not stable):
            self._tracked_state = state.OUTCOME_UNKNOWN
        else:
            self._tracked_state = state(outcome.value)

    def _finish_general_command(self, impact: CommandImpact | None, is_error: bool) -> None:
        if impact is None:
            self._phase = CodingPhase.UNKNOWN
            return

        changed = impact.changed or impact.gap_changed
        uncertain = is_error or impact.incomplete
        gap_unknown = self._command_executions > 1 and impact.gap_unknown
        if uncertain or (gap_unknown and not impact.changed):
            self._phase = CodingPhase.UNKNOWN
        elif changed:
            self._phase = CodingPhase.WORKSPACE_CHANGED

        # A known change invalidates a check even with partial coverage.
        # Uncertainty alone cannot erase a known change or a failed check.
        state = CompletionEvidenceState
        had_check = self._last_verification_step is not None
        if changed:
            self._tracked_state = state.STALE if had_check else state.UNVERIFIED
        elif uncertain or (had_check and gap_unknown):
            if self._tracked_state in (None, state.EXIT_ZERO):
                self._tracked_state = state.OUTCOME_UNKNOWN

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
        self._phase = CodingPhase.STRUCTURED_EDIT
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
    result_type = tool.result_type
    if result_type is None and isinstance(tool.function, FunctionType):
        # Compatibility with older command definitions carrying a concrete annotation.
        result_type = tool.function.__annotations__.get("return")
    if result_type is not CommandToolObservation:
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
