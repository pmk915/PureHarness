import json
import re

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal, TypedDict


AgentEventType = Literal[
    "agent_started",
    "context_build_started",
    "context_build_failed",
    "context_built",
    "context_window_exceeded",
    "context_recovering",
    "completion_recheck_requested",
    "completion_recheck_skipped",
    "runtime_advisory_emitted",
    "execution_budget_exhausted",
    "progress_snapshot",
    "coding_evidence_snapshot",
    "model_started",
    "model_retrying",
    "model_completed",
    "model_failed",
    "tool_policy_evaluated",
    "workspace_precondition_failed",
    "workspace_mutated",
    "command_workspace_observed",
    "approval_requested",
    "approval_granted",
    "approval_denied",
    "tool_started",
    "tool_completed",
    "agent_completed",
    "agent_interrupted",
    "agent_failed",
]


class AgentEventData(TypedDict, total=False):
    outcome: str
    exit_code: int | None
    created_count: int
    modified_count: int
    deleted_count: int
    unknown_count: int
    scan_bytes: int | None
    scan_seconds: float
    kind: str
    summary_attempts: int
    working_set_retained: int
    working_set_evicted: int
    working_set_obsolete: int
    summary_tokens: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    remaining_steps: int
    remaining_model_attempts: int | None
    remaining_tool_calls: int | None
    advisory_index: int
    detected_at_step: int | None
    delivered_at_step: int
    window_size: int
    repeated_action_count: int
    unchanged_result_repeat_count: int
    new_action_count: int
    workspace_mutation_delta: int | None
    verification_delta: int | None
    stagnation_advisory_present: bool
    estimated_stagnation_advisory_tokens: int
    step: int
    attempt: int
    max_attempts: int
    failure_category: str
    run_id: str
    step_count: int
    reason: str
    error_type: str
    history_item_count: int
    context_item_count: int
    trajectory_item_count: int
    context_strategy: str
    estimated_history_tokens: int
    active_skill_count: int
    active_skill_ids: list[str]
    estimated_skill_tokens: int
    estimated_task_state_tokens: int
    completion_guidance_tokens: int
    verification_context_tokens: int
    completion_recheck_present: bool
    estimated_completion_recheck_tokens: int
    context_window_tokens: int
    reserved_output_tokens: int
    usable_input_tokens: int
    estimated_request_tokens: int
    context_pressure_detected: bool
    available_history_tokens: int
    bounded_history_applied: bool
    recovery_attempt: int
    max_recoveries: int
    previous_history_tokens: int
    recovery_history_budget: int
    recovered_history_tokens: int
    previous_estimated_request_tokens: int
    recovered_estimated_request_tokens: int
    context_recovery_available: bool
    max_context_recoveries: int
    recheck_number: int
    max_rechecks: int
    rechecks_used: int
    skip_reason: str
    resource: str
    used: int
    limit: int
    requested: int
    remaining: int
    logical_steps_completed: int
    model_attempts: int
    tool_calls: int
    successful_tool_results: int
    failed_tool_results: int
    unique_tool_actions: int
    repeated_tool_actions: int
    max_identical_tool_action_count: int
    model_retries: int
    context_recoveries: int
    context_pressure_count: int
    context_window_exceeded_count: int
    workspace_mutations: int
    command_executions: int
    command_tool_errors: int
    process_starts: int
    process_polls: int
    process_stops: int
    process_tool_errors: int
    executions_since_last_mutation: int
    verification_attempts: int
    verification_exit_zero: int
    verification_exit_nonzero: int
    verification_tool_errors: int
    verifications_since_last_mutation: int
    verification_outcome: str | None
    verification_exit_code: int | None
    last_mutation_step: int | None
    last_execution_step: int | None
    last_verification_outcome: str | None
    completion_evidence_state: str
    coding_phase: str
    changed_command_intervals: int
    changed_command_gaps: int
    fresh_verification_state: str
    execution_after_check: bool
    last_verification_exit_code: int | None
    last_verification_step: int | None
    terminal: bool
    current_request_present: bool
    completed_actions_count: int
    failed_actions_count: int
    files_read_count: int
    files_modified_count: int
    recent_errors_count: int
    total_units: int
    included_units: int
    dropped_units: int
    history_token_budget: int
    projected_tool_results: int
    compacted_tool_results: int
    raw_tool_result_chars: int
    projected_tool_result_chars: int
    trajectory_compacted: bool
    compacted_source_units: int
    compacted_tool_actions: int
    original_trajectory_estimated_tokens: int
    compacted_trajectory_estimated_tokens: int
    recent_raw_units: int
    recent_raw_estimated_tokens: int
    trajectory_compaction_strategy: str
    registered_tool_count: int
    exposed_tool_count: int
    estimated_tool_schema_tokens: int
    estimated_all_tool_schema_tokens: int
    estimated_tool_schema_tokens_saved: int
    selector_strategy: str
    output_kind: Literal["message", "tool_calls"]
    tool_call_count: int
    name: str
    call_id: str | None
    risk_level: str
    decision: Literal["allow", "deny", "require_approval"]
    approval_decision: Literal["approve", "deny"]
    arguments_preview: dict[str, str]
    is_error: bool
    duration_seconds: float
    result_character_count: int
    path: str
    change: str
    operation: str


@dataclass
class AgentEvent:
    type: AgentEventType
    data: AgentEventData
    timestamp: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    run_id: str | None = None
    session_id: str | None = None


class ToolEventBuffer:
    """Optional run resource for one diagnostic event per synchronous tool call."""

    _pending_event: AgentEvent | None = None

    def reset_run_state(self) -> None:
        self._pending_event = None

    def cleanup_run_state(self) -> None:
        self._pending_event = None

    def take_event(self, name: str, step: int, call_id: str | None) -> AgentEvent | None:
        event, self._pending_event = self._pending_event, None
        if event is not None:
            event.data.update(name=name, step=step, call_id=call_id)
        return event


_REDACTED = "[REDACTED]"
_SENSITIVE_KEY_PARTS = (
    "password",
    "secret",
    "token",
    "api_key",
    "authorization",
)
_SENSITIVE_ASSIGNMENT = re.compile(
    r"(?i)\b(password|secret|token|api[_-]?key|authorization)\b"
    r"\s*[:=]\s*[^,;\n]+"
)


def safe_arguments_preview(
    arguments: dict[str, object],
    *,
    max_items: int = 8,
    max_value_length: int = 120,
) -> dict[str, str]:
    """Return deterministic, bounded, redacted tool argument previews."""
    preview: dict[str, str] = {}

    items = sorted(
        arguments.items(),
        key=lambda item: str(item[0]),
    )

    for key, value in items[:max_items]:
        key_text = str(key)

        if _is_sensitive_key(key_text):
            value_text = _REDACTED
        else:
            value_text = _format_preview_value(value)

        preview[_truncate(key_text, 40)] = _truncate(
            value_text,
            max_value_length,
        )

    omitted_count = len(items) - max_items

    if omitted_count > 0:
        preview["..."] = f"{omitted_count} more argument(s)"

    return preview


def _is_sensitive_key(key: str) -> bool:
    normalized = key.lower().replace("-", "_")

    return any(
        part in normalized
        for part in _SENSITIVE_KEY_PARTS
    )


def _redact_nested(value: object) -> object:
    if isinstance(value, dict):
        return {
            str(key): (
                _REDACTED
                if _is_sensitive_key(str(key))
                else _redact_nested(item)
            )
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            _redact_nested(item)
            for item in value
        ]

    return value


def _format_preview_value(value: object) -> str:
    redacted = _redact_nested(value)

    if isinstance(redacted, str):
        text = redacted
    else:
        try:
            text = json.dumps(
                redacted,
                ensure_ascii=False,
                sort_keys=True,
            )
        except TypeError:
            text = str(redacted)

    return _SENSITIVE_ASSIGNMENT.sub(
        lambda match: (
            f"{match.group(1)}={_REDACTED}"
        ),
        text,
    )


def _truncate(value: str, max_length: int) -> str:
    if len(value) <= max_length:
        return value

    return value[: max_length - 1] + "…"
