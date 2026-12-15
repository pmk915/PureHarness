from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from time import perf_counter
from uuid import uuid4

from pureharness.approval import ApprovalDecision, ApprovalRequest
from pureharness.coding_evidence import (
    CodingEvidenceSnapshot,
    CodingEvidenceTracker,
)
from pureharness.completion import (
    AnswerReservationPolicy,
    CompletionDecision,
    CompletionPolicy,
    CompletionReason,
    CompletionRecheckSkipReason,
    render_completion_recheck,
    render_verification_context,
)
from pureharness.context import (
    CompiledContext,
    ContextBudgetExceeded,
    ContextBuilder,
    RunContext,
    ContextCompileError,
    ContextLimits,
)
from pureharness.events import AgentEvent, ToolEventBuffer, safe_arguments_preview
from pureharness.stagnation import (
    StagnationEvaluator,
    StagnationObservation,
    StagnationStep,
    StagnationTracker,
)
from pureharness.messages import AgentItem, Message, ToolCall, ToolResult
from pureharness.model import (
    ContextWindowExceededError,
    Model,
    ModelOutput,
    ModelUsage,
    validate_model_output,
)
from pureharness.progress import ProgressSnapshot, ProgressTracker
from pureharness.run_record import (
    ModelInvocationRecord,
    RunRecord,
    RunRecordBuilder,
)
from pureharness.runtime import (
    ExecutionBudget,
    ExecutionBudgetExceeded,
    ExecutionUsage,
    FailureCategory,
    RequestBudget,
    RecoveryAction,
    RuntimeController,
    RuntimeFailure,
    RuntimeStage,
)
from pureharness.semantic_summary import RunSummary, SummaryPolicy
from pureharness.session import Session
from pureharness.stagnation_advisory import (
    AdvisoryBudget,
    StagnationAdvisoryPolicy,
    StagnationAdvisoryState,
    render_stagnation_advisory,
)
from pureharness.skills import Skill, normalize_skills, render_skill
from pureharness.task_state import (
    TaskState,
    TaskStateReducer,
    render_task_state,
)
from pureharness.tool_executor import ToolExecutor, ToolPreconditionError
from pureharness.tool_history import ToolInteraction
from pureharness.tool_policy import PolicyDecision
from pureharness.tool_selection import (
    AllToolsSelector,
    FinalAnswerSelector,
    ToolNotExposedError,
    ToolSelection,
    ToolSelectionContext,
    ToolSelector,
    prepare_tool_selection,
)
from pureharness.tools import RiskLevel, Tool, ToolRegistry
from pureharness.trace import ApprovalTrace, RunTrace, StepTrace
from pureharness.verification import CommandToolObservation
from pureharness.workspace_discipline import (
    WorkspaceMutation,
    ConfirmedReads,
    WorkspaceSnapshot,
)


@dataclass(frozen=True)
class _PreparedContext:
    task_state: TaskState
    compiled: CompiledContext
    skill_items: tuple[Message, ...]
    estimated_skill_tokens: int
    state_view_tokens: int
    request_tokens: int
    task_state_item: Message | None
    completion_recheck_item: Message | None
    estimated_completion_recheck_tokens: int
    stagnation_advisory_item: Message | None = None
    estimated_stagnation_advisory_tokens: int = 0
    state_after_history: bool = False
    required_request: Message | None = None
    advisory_budget: AdvisoryBudget | None = None
    completion_guidance: Message | None = None
    completion_guidance_tokens: int = 0
    verification_item: Message | None = None
    verification_context_tokens: int = 0

    @property
    def needs_request(self) -> bool:
        return self.required_request is not None and self.required_request not in self.compiled.items

    @property
    def estimated_task_state_tokens(self) -> int:
        return self.state_view_tokens + (self.request_tokens if self.needs_request else 0)

    @property
    def model_items(self) -> list[AgentItem]:
        guidance = [item for item in (
            self.task_state_item, self.completion_recheck_item,
            self.stagnation_advisory_item, self.completion_guidance, self.verification_item,
        ) if item is not None]
        history = self.compiled.items
        if self.required_request and self.needs_request:
            history = [self.required_request, *history]
        if self.state_after_history:
            return [*self.skill_items, *history, *guidance]
        return [*self.skill_items, *guidance, *history]


class Agent:
    def __init__(
        self,
        model: Model,
        tools: ToolRegistry | None = None,
        max_steps: int = 10,
        listeners: list[Callable[[AgentEvent], None]] | None = None,
        context_builder: ContextBuilder | None = None,
        session: Session | None = None,
        tool_executor: ToolExecutor | None = None,
        task_state_reducer: TaskStateReducer | None = None,
        tool_selector: ToolSelector | None = None,
        session_id: str | None = None,
        run_id_factory: Callable[[], str] | None = None,
        include_task_state: bool = True,
        max_model_retries: int = 1,
        max_context_recoveries: int = 1,
        context_limits: ContextLimits | None = None,
        execution_budget: ExecutionBudget | None = None,
        skills: Sequence[Skill] = (),
        completion_policy: CompletionPolicy | None = None,
        stagnation_advisory: bool = False,
        stagnation_evaluator: StagnationEvaluator | None = None,
        summary_policy: SummaryPolicy | None = None,
        state_after_history: bool = False,
        incremental_context: bool = True,
        budget_advisory: bool = False,
        verification_context: bool = False,
    ):
        if not isinstance(verification_context, bool):
            raise ValueError("verification_context must be bool")
        self.verification_context = verification_context
        if not isinstance(state_after_history, bool):
            raise ValueError("state_after_history must be bool")
        if summary_policy is not None and not isinstance(summary_policy, SummaryPolicy):
            raise ValueError("summary_policy must be SummaryPolicy or None")
        if not isinstance(budget_advisory, bool):
            raise ValueError("budget_advisory must be bool")
        if budget_advisory and (stagnation_advisory or stagnation_evaluator is not None):
            raise ValueError("budget_advisory uses its own two-step stagnation window")
        if not isinstance(stagnation_advisory, bool):
            raise ValueError("stagnation_advisory must be bool")
        if not isinstance(include_task_state, bool):
            raise ValueError("include_task_state must be bool")
        if (
            not isinstance(max_model_retries, int)
            or isinstance(max_model_retries, bool)
            or max_model_retries < 0
        ):
            raise ValueError("max_model_retries must be non-negative")
        if (
            not isinstance(max_context_recoveries, int)
            or isinstance(max_context_recoveries, bool)
            or max_context_recoveries not in {0, 1}
        ):
            raise ValueError(
                "max_context_recoveries must be 0 or 1"
            )
        if context_limits is not None and not isinstance(
            context_limits,
            ContextLimits,
        ):
            raise ValueError("context_limits must be ContextLimits or None")
        if execution_budget is not None and not isinstance(
            execution_budget,
            ExecutionBudget,
        ):
            raise ValueError(
                "execution_budget must be ExecutionBudget or None"
            )
        if completion_policy is not None:
            max_rechecks = getattr(
                completion_policy,
                "max_rechecks",
                None,
            )
            if (
                not isinstance(max_rechecks, int)
                or isinstance(max_rechecks, bool)
                or max_rechecks < 0
            ):
                raise ValueError(
                    "completion_policy.max_rechecks must be a "
                    "non-negative integer"
                )

        self.model = model
        self.summary_policy = summary_policy
        self._summary: RunSummary | None = None
        self.state_after_history = state_after_history
        if not isinstance(incremental_context, bool):
            raise ValueError("incremental_context must be bool")
        self.incremental_context = incremental_context
        if tool_executor is None:
            self.tools = tools if tools is not None else ToolRegistry()
            self.tool_executor = ToolExecutor(self.tools)
        else:
            if tools is not None and tools is not tool_executor.registry:
                raise ValueError(
                    "Agent tools and ToolExecutor registry must match."
                )

            self.tools = tool_executor.registry
            self.tool_executor = tool_executor
        self.session = session if session is not None else Session()
        self.max_steps = max_steps
        self.trace = RunTrace()
        self.events: list[AgentEvent] = []
        self.listeners = listeners or []
        self.listener_errors: list[Exception] = []
        self.context_builder = context_builder or ContextBuilder()
        self._run_context = RunContext(self.context_builder)
        self.task_state_reducer = (
            task_state_reducer
            if task_state_reducer is not None
            else TaskStateReducer()
        )
        self.tool_selector = (
            tool_selector
            if tool_selector is not None
            else AllToolsSelector()
        )
        self.session_id = session_id
        self.include_task_state = include_task_state
        self.max_model_retries = max_model_retries
        self.max_context_recoveries = max_context_recoveries
        self.context_limits = context_limits
        self.execution_budget = execution_budget or ExecutionBudget()
        self._skills = normalize_skills(skills)
        self.completion_policy = completion_policy
        self._execution_usage = ExecutionUsage()
        self._progress_tracker = ProgressTracker()
        self._coding_evidence_tracker = CodingEvidenceTracker()
        self._run_id_factory = (
            run_id_factory
            if run_id_factory is not None
            else lambda: str(uuid4())
        )
        self.runtime_controller = RuntimeController()
        self.last_runtime_failure: RuntimeFailure | None = None
        self.last_run_record: RunRecord | None = None
        self._active_record_builder: RunRecordBuilder | None = None
        self._active_session_size: int | None = None
        self._completion_rechecks_used = 0
        self._pending_completion_recheck: Message | None = None
        self.budget_advisory = budget_advisory
        self.stagnation_advisory = stagnation_advisory or budget_advisory
        self._stagnation_evaluator = (
            StagnationEvaluator(window_size=2) if budget_advisory else stagnation_evaluator
        )
        self._stagnation_policy = (
            StagnationAdvisoryPolicy() if self.stagnation_advisory else None
        )
        self._stagnation_state = StagnationAdvisoryState()
        self._stagnation_tracker: StagnationTracker | None = None
        self._stagnation_previous_evidence = CodingEvidenceSnapshot()

    @property
    def messages(self):
        return self.session.items

    @property
    def execution_usage(self) -> ExecutionUsage:
        return self._execution_usage

    @property
    def progress_snapshot(self) -> ProgressSnapshot:
        return self._progress_tracker.snapshot(
            self._execution_usage,
            logical_steps_completed=len(self.trace.steps),
        )

    @property
    def coding_evidence_snapshot(self) -> CodingEvidenceSnapshot:
        return self._coding_evidence_tracker.snapshot

    @property
    def active_skill_ids(self) -> tuple[str, ...]:
        return tuple(skill.identifier for skill in self._skills)

    @property
    def completion_rechecks_used(self) -> int:
        return self._completion_rechecks_used

    @property
    def stagnation_advisories_emitted(self) -> int:
        return self._stagnation_state.advisory_count

    @property
    def workspace_snapshot(self) -> WorkspaceSnapshot | None:
        snapshot = getattr(self.tool_executor.precondition, "snapshot", None)
        return snapshot if isinstance(snapshot, WorkspaceSnapshot) else None

    def _emit(self, event: AgentEvent) -> None:
        if event.run_id is None and self._active_record_builder is not None:
            event.run_id = self._active_record_builder.run_id
        if event.session_id is None:
            event.session_id = self.session_id
        self.events.append(event)

        for listener in self.listeners:
            try:
                listener(deepcopy(event))
            except Exception as exc:
                self.listener_errors.append(exc)

    def _finalize_run_record(
        self,
        builder: RunRecordBuilder,
    ) -> None:
        self.last_run_record = builder.finalize(self.trace)

    def run(self, user_input: str) -> str:
        try:
            return self._run(user_input)
        except KeyboardInterrupt:
            if self.trace.end_reason is None:
                if self._active_session_size is not None:
                    del self.session.items[self._active_session_size :]
                self.trace.end_reason = "interrupted"
                if self._active_record_builder is not None:
                    self._finalize_run_record(
                        self._active_record_builder
                    )
                self._emit_coding_evidence_snapshot(
                    step=(
                        self.trace.steps[-1].index
                        if self.trace.steps
                        else None
                    ),
                    terminal=True,
                )
                self._emit(
                    AgentEvent(
                        type="agent_interrupted",
                        data={
                            "reason": "interrupted",
                            "step_count": len(self.trace.steps),
                        },
                    )
                )
            raise
        except Exception as exc:
            if self._active_record_builder is not None and self.trace.end_reason is None:
                self._record_runtime_failure(
                    step=len(self.trace.steps),
                    stage=RuntimeStage.RUNTIME,
                    error=exc,
                    builder=self._active_record_builder,
                )
            raise
        finally:
            try:
                self.tool_executor.cleanup_run_state()
            finally:
                self._summary = None
                self._run_context = RunContext(self.context_builder)
                self._active_record_builder = None
                self._active_session_size = None
                self._pending_completion_recheck = None
                self._stagnation_tracker = None
                if self._stagnation_policy is not None:
                    self._stagnation_state = self._stagnation_policy.clear_pending(
                        self._stagnation_state,
                    )

    def _run(self, user_input: str) -> str:
        record_builder = self._start_run(user_input)
        self._summary = RunSummary(self.summary_policy) if self.summary_policy else None
        previous: TaskState | None = None
        history: list[AgentItem] = []

        for step in range(self.max_steps):
            completion_recheck_for_step = (
                self._pending_completion_recheck is not None
            )
            if self.incremental_context:
                cursor = self.session.refresh(history)
            else:
                history = self.session.snapshot()
                cursor = 0
            if not cursor and self._summary:
                self._summary.checkpoint = None
            self._start_step(step, history)

            try:
                reducer = self.task_state_reducer
                if cursor and previous is not None and type(reducer) is TaskStateReducer:
                    task_state = reducer.update(previous, history[cursor:])
                else:
                    task_state = reducer.reduce(history)
                previous = task_state
            except Exception as exc:
                self._record_runtime_failure(
                    step=step,
                    stage=RuntimeStage.STATE_REDUCTION,
                    error=exc,
                    builder=record_builder,
                )
                raise

            try:
                prepared = self._prepare_context(
                    step,
                    history,
                    task_state,
                    cursor,
                )
            except Exception as exc:
                self._record_runtime_failure(
                    step=step,
                    stage=RuntimeStage.CONTEXT_PREPARATION,
                    error=exc,
                    builder=record_builder,
                )
                raise

            try:
                tool_selection = self._select_tools(step, task_state)
            except Exception as exc:
                self._record_runtime_failure(
                    step=step,
                    stage=RuntimeStage.TOOL_SELECTION,
                    error=exc,
                    builder=record_builder,
                )
                raise

            if self.context_limits is not None:
                try:
                    prepared = self._fit_stagnation_advisory(
                        history, prepared, tool_selection,
                    )
                    prepared = self._apply_context_limits(
                        step,
                        history,
                        prepared,
                        tool_selection,
                    )
                except Exception as exc:
                    self._record_runtime_failure(
                        step=step,
                        stage=RuntimeStage.CONTEXT_PREPARATION,
                        error=exc,
                        builder=record_builder,
                    )
                    raise

            self._start_model_request(
                step,
                prepared,
                tool_selection,
                record_builder,
            )

            output, tool_selection = self._request_model(
                step,
                history,
                prepared,
                tool_selection,
                record_builder,
            )
            self._complete_model_request(step, output, record_builder)
            if self._stagnation_state.delivered_at_step == step:
                assert self._stagnation_policy is not None
                self._stagnation_state = self._stagnation_policy.clear_pending(
                    self._stagnation_state,
                )
            if completion_recheck_for_step:
                self._pending_completion_recheck = None

            if isinstance(output, Message):
                if self._request_completion_recheck(
                    step=step,
                    output=output,
                    history=history,
                    prepared=prepared,
                    selection=tool_selection,
                ):
                    continue
                return self._complete_run(
                    step,
                    output,
                    record_builder,
                )

            if isinstance(output, list):
                self._execute_tool_calls(
                    step,
                    output,
                    frozenset(
                        tool.name for tool in tool_selection.tools
                    ),
                    record_builder,
                )
                self._consider_stagnation_advisory(step, output)

        self.trace.end_reason = "max_steps_exceeded"
        self._finalize_run_record(record_builder)
        self._emit_progress_snapshot(
            step=(self.trace.steps[-1].index if self.trace.steps else None),
            terminal=True,
        )
        self._emit_coding_evidence_snapshot(
            step=(self.trace.steps[-1].index if self.trace.steps else None),
            terminal=True,
        )
        self._emit(
            AgentEvent(
                type="agent_failed",
                data={
                    "reason": "max_steps_exceeded",
                    "step_count": len(self.trace.steps),
                },
            )
        )
        raise RuntimeError("Agent exceeded max steps")

    def _start_run(self, user_input: str) -> RunRecordBuilder:
        self.trace = RunTrace()
        self.events = []
        self.listener_errors = []
        self.last_runtime_failure = None
        self.last_run_record = None
        self._execution_usage = ExecutionUsage()
        self._progress_tracker = ProgressTracker()
        self._coding_evidence_tracker = CodingEvidenceTracker()
        self._completion_rechecks_used = 0
        self._pending_completion_recheck = None
        self._stagnation_state = StagnationAdvisoryState()
        self._stagnation_tracker = (
            StagnationTracker(self._stagnation_evaluator) if self.stagnation_advisory else None
        )
        self._stagnation_previous_evidence = CodingEvidenceSnapshot()
        self._active_session_size = len(self.session.items)
        builder = RunRecordBuilder(
            run_id=self._run_id_factory(),
            session_id=self.session_id,
        )
        self._active_record_builder = builder
        self.tool_executor.reset_run_state()

        self._emit(
            AgentEvent(
                type="agent_started",
                data={"history_item_count": len(self.session.items)},
            )
        )
        self.session.append(Message(role="user", content=user_input))
        return builder

    def _start_step(self, step: int, history: list[AgentItem]) -> None:
        self._emit(
            AgentEvent(
                type="context_build_started",
                data={
                    "step": step,
                    "history_item_count": len(history),
                },
            )
        )

    def _prepare_context(
        self,
        step: int,
        history: list[AgentItem],
        task_state: TaskState,
        cursor: int = 0,
    ) -> _PreparedContext:
        skill_items = tuple(render_skill(skill) for skill in self._skills)
        estimated_skill_tokens = (
            self.context_builder.estimate_tokens(skill_items)
            if skill_items
            else 0
        )
        required_request = None
        if self.include_task_state:
            view = task_state
            request = next((m for m in reversed(history)
                            if isinstance(m, Message) and m.role == "user"), None)
            if request and task_state.current_request != request.content:
                # Reserve the unabridged request in its original role, even if
                # pressure or a provider recovery later drops the history copy.
                required_request = request
                view = replace(task_state, current_request="See the full user message.")
            task_state_item = render_task_state(view)
            estimated_task_state_tokens = self.context_builder.estimate_tokens([task_state_item])
        else:
            task_state_item = None
            estimated_task_state_tokens = 0

        completion_recheck_item = self._pending_completion_recheck
        estimated_completion_recheck_tokens = (
            self.context_builder.estimate_tokens(
                [completion_recheck_item]
            )
            if completion_recheck_item is not None
            else 0
        )

        advisory_budget = None
        stagnation_advisory_item = None
        if self._stagnation_state.pending_signal is not None and not self._final_answer_reserved(step):
            if self.budget_advisory:
                advisory_budget = AdvisoryBudget.at_step(
                    self.max_steps - step, self.execution_budget, self.execution_usage,
                )
                stagnation_advisory_item = advisory_budget.render()
            else:
                stagnation_advisory_item = render_stagnation_advisory()
        estimated_stagnation_advisory_tokens = (
            self.context_builder.estimate_tokens([stagnation_advisory_item])
            if stagnation_advisory_item is not None
            else 0
        )

        compiled = self._run_context.compile(history, cursor)
        prepared = _PreparedContext(
            task_state=task_state,
            compiled=compiled,
            skill_items=skill_items,
            state_after_history=self.state_after_history,
            required_request=required_request,
            request_tokens=(
                self.context_builder.estimate_tokens([required_request]) if required_request else 0
            ),
            estimated_skill_tokens=estimated_skill_tokens,
            state_view_tokens=estimated_task_state_tokens,
            task_state_item=task_state_item,
            completion_recheck_item=completion_recheck_item,
            estimated_completion_recheck_tokens=(
                estimated_completion_recheck_tokens
            ),
            advisory_budget=advisory_budget,
            stagnation_advisory_item=stagnation_advisory_item,
            estimated_stagnation_advisory_tokens=(
                estimated_stagnation_advisory_tokens
            ),
        )
        if self.context_limits is None:
            prepared = self._augment_history(prepared, history)
            prepared = self._add_optional_context(step, prepared)
            self._emit_context_built(step, history, prepared)
        return prepared

    @property
    def _request_budget(self) -> RequestBudget:
        return RequestBudget(
            self.execution_budget, self.execution_usage,
            isinstance(self.completion_policy, AnswerReservationPolicy),
        )

    def _final_answer_reserved(self, step: int) -> bool:
        return self._request_budget.answer_only(self.max_steps - step)

    def _add_optional_context(
        self, step: int, prepared: _PreparedContext, spare_tokens: int | None = None,
    ) -> _PreparedContext:
        prepared = self._add_completion_guidance(step, prepared, spare_tokens)
        if not self.verification_context:
            return prepared
        item = render_verification_context(self.coding_evidence_snapshot)
        if item is None:
            return prepared
        cost = self.context_builder.estimate_tokens([item])
        if spare_tokens is not None and cost + prepared.completion_guidance_tokens > spare_tokens:
            return prepared
        return replace(prepared, verification_item=item, verification_context_tokens=cost)

    def _add_completion_guidance(
        self, step: int, prepared: _PreparedContext, spare_tokens: int | None = None,
    ) -> _PreparedContext:
        policy = self.completion_policy
        if (
            not isinstance(policy, AnswerReservationPolicy)
            or prepared.completion_recheck_item is not None
        ):
            return prepared
        item = policy.guidance(self.coding_evidence_snapshot, final_answer=self._final_answer_reserved(step))
        if item is None:
            return prepared
        cost = self.context_builder.estimate_tokens([item])
        if spare_tokens is not None and cost > spare_tokens:
            return prepared
        return replace(prepared, completion_guidance=item, completion_guidance_tokens=cost)

    def _apply_context_limits(
        self,
        step: int,
        history: list[AgentItem],
        prepared: _PreparedContext,
        selection: ToolSelection,
    ) -> _PreparedContext:
        limits = self.context_limits
        assert limits is not None
        usable_input_tokens = limits.usable_input_tokens
        non_history_tokens = (
            prepared.estimated_skill_tokens
            + prepared.estimated_task_state_tokens
            + prepared.estimated_completion_recheck_tokens
            + prepared.estimated_stagnation_advisory_tokens
            + selection.estimated_tool_schema_tokens
        )
        available_history_tokens = (
            usable_input_tokens - non_history_tokens
        )

        if available_history_tokens <= 0:
            raise ContextBudgetExceeded(
                "Pinned non-history context (active Skills, TaskState, "
                "completion recheck guidance, and exposed tool schemas) "
                "requires "
                f"{non_history_tokens} estimated input tokens, leaving "
                "no positive history budget within the usable input "
                f"capacity of {usable_input_tokens}."
            )

        candidate_request_tokens = (
            prepared.compiled.estimated_tokens + non_history_tokens
        )
        pressure_detected = candidate_request_tokens > usable_input_tokens
        final_prepared = prepared

        if pressure_detected:
            self._progress_tracker.record_context_pressure()
            final_prepared = self._bound_request(history, prepared, available_history_tokens)
            added = final_prepared.estimated_task_state_tokens - prepared.estimated_task_state_tokens
            available_history_tokens -= added
            non_history_tokens += added

        final_prepared = self._augment_history(final_prepared, history)
        estimated_request_tokens = (
            final_prepared.compiled.estimated_tokens
            + non_history_tokens
        )
        final_prepared = self._add_optional_context(
            step, final_prepared, usable_input_tokens - estimated_request_tokens,
        )
        optional_tokens = final_prepared.completion_guidance_tokens + final_prepared.verification_context_tokens
        estimated_request_tokens += optional_tokens
        available_history_tokens -= optional_tokens
        self._emit_context_built(
            step,
            history,
            final_prepared,
            pressure_data={
                "context_window_tokens": limits.context_window_tokens,
                "reserved_output_tokens": limits.reserved_output_tokens,
                "usable_input_tokens": usable_input_tokens,
                "estimated_request_tokens": estimated_request_tokens,
                "context_pressure_detected": pressure_detected,
                "available_history_tokens": available_history_tokens,
                "bounded_history_applied": pressure_detected,
            },
        )
        return final_prepared

    def _bound_request(
        self, history: list[AgentItem], prepared: _PreparedContext, available: int,
    ) -> _PreparedContext:
        compiled = self._run_context.bounded(history, available)
        bounded = replace(prepared, compiled=compiled)
        if bounded.needs_request and not prepared.needs_request:
            available -= prepared.request_tokens
            if available <= 0:
                raise ContextBudgetExceeded("Cannot retain the complete current request.")
            bounded = replace(prepared, compiled=self._run_context.bounded(history, available))
        return bounded

    def _augment_history(
        self, prepared: _PreparedContext, history: list[AgentItem],
    ) -> _PreparedContext:
        if not self._summary or (prepared.required_request and not prepared.needs_request):
            return prepared
        compiled = self._summary.augment(
            prepared.compiled, history, self._run_context,
            self._consume_model_attempt if self._request_budget.allows_summary else None,
            self.context_limits.usable_input_tokens if self.context_limits
            else self._summary.policy.max_input_tokens,
        )
        return replace(prepared, compiled=compiled)

    def _emit_context_built(
        self,
        step: int,
        history: list[AgentItem],
        prepared: _PreparedContext,
        *,
        pressure_data: dict[str, object] | None = None,
    ) -> None:
        data = self._context_event_data(
            step,
            history,
            prepared.task_state,
            prepared.compiled,
            len(prepared.model_items),
            prepared.estimated_skill_tokens,
            prepared.estimated_task_state_tokens,
            prepared.estimated_completion_recheck_tokens,
        )
        if prepared.verification_item is not None:
            data["verification_context_tokens"] = prepared.verification_context_tokens
        if prepared.completion_guidance is not None:
            data["completion_guidance_tokens"] = prepared.completion_guidance_tokens
        if self._summary:
            data["summary_attempts"] = self._summary.attempts
            checkpoint = self._summary.checkpoint
            data["summary_tokens"] = (
                checkpoint.tokens if checkpoint and prepared.compiled.items
                and prepared.compiled.items[0] is checkpoint.message else 0
            )
        if pressure_data is not None:
            data.update(pressure_data)
        if self.stagnation_advisory:
            data.update({
                "stagnation_advisory_present": (
                    prepared.stagnation_advisory_item is not None
                ),
                "estimated_stagnation_advisory_tokens": (
                    prepared.estimated_stagnation_advisory_tokens
                ),
            })
        self._emit(AgentEvent(type="context_built", data=data))

    def _context_event_data(
        self,
        step: int,
        history: list[AgentItem],
        task_state: TaskState,
        compiled: CompiledContext,
        context_item_count: int,
        estimated_skill_tokens: int,
        estimated_task_state_tokens: int,
        estimated_completion_recheck_tokens: int,
    ) -> dict[str, object]:
        data = {
            "step": step,
            "history_item_count": len(history),
            "context_item_count": context_item_count,
            "trajectory_item_count": len(compiled.items),
            "context_strategy": compiled.strategy,
            "estimated_history_tokens": compiled.estimated_tokens,
            "active_skill_count": len(self._skills),
            "active_skill_ids": list(self.active_skill_ids),
            "estimated_skill_tokens": estimated_skill_tokens,
            "estimated_task_state_tokens": estimated_task_state_tokens,
            "completion_recheck_present": (
                estimated_completion_recheck_tokens > 0
            ),
            "estimated_completion_recheck_tokens": (
                estimated_completion_recheck_tokens
            ),
            "current_request_present": (
                task_state.current_request is not None
            ),
            "completed_actions_count": len(task_state.completed_actions),
            "failed_actions_count": len(task_state.failed_actions),
            "files_read_count": len(task_state.files_read),
            "files_modified_count": len(task_state.files_modified),
            "recent_errors_count": len(task_state.recent_errors),
            "total_units": compiled.total_units,
            "included_units": compiled.included_units,
            "dropped_units": compiled.dropped_units,
            "projected_tool_results": compiled.projected_tool_results,
            "compacted_tool_results": compiled.compacted_tool_results,
            "raw_tool_result_chars": compiled.raw_tool_result_chars,
            "projected_tool_result_chars": (
                compiled.projected_tool_result_chars
            ),
            "trajectory_compacted": compiled.trajectory_compacted,
            "compacted_source_units": compiled.compacted_source_units,
            "compacted_tool_actions": compiled.compacted_tool_actions,
            "original_trajectory_estimated_tokens": (
                compiled.original_trajectory_estimated_tokens
            ),
            "compacted_trajectory_estimated_tokens": (
                compiled.compacted_trajectory_estimated_tokens
            ),
            "recent_raw_units": compiled.recent_raw_units,
            "recent_raw_estimated_tokens": (
                compiled.recent_raw_estimated_tokens
            ),
            "trajectory_compaction_strategy": (
                compiled.trajectory_compaction_strategy
            ),
        }
        if compiled.working_set_retained is not None:
            data["working_set_retained"] = compiled.working_set_retained
            data["working_set_evicted"] = compiled.working_set_evicted
            data["working_set_obsolete"] = compiled.working_set_obsolete
        if compiled.history_token_budget is not None:
            data["history_token_budget"] = compiled.history_token_budget
        return data

    def _select_tools(
        self,
        step: int,
        task_state: TaskState,
    ) -> ToolSelection:
        return prepare_tool_selection(
            self.tools.list_tools(),
            FinalAnswerSelector() if self._final_answer_reserved(step) else self.tool_selector,
            ToolSelectionContext(step=step, task_state=task_state),
        )

    def _start_model_request(
        self,
        step: int,
        prepared: _PreparedContext,
        selection: ToolSelection,
        builder: RunRecordBuilder,
    ) -> None:
        builder.record_model_invocation(
            self._model_invocation_record(step, prepared, selection)
        )
        self._emit(
            AgentEvent(
                type="model_started",
                data={
                    "step": step,
                    "registered_tool_count": (
                        selection.registered_tool_count
                    ),
                    "exposed_tool_count": selection.exposed_tool_count,
                    "estimated_tool_schema_tokens": (
                        selection.estimated_tool_schema_tokens
                    ),
                    "estimated_all_tool_schema_tokens": (
                        selection.estimated_all_tool_schema_tokens
                    ),
                    "estimated_tool_schema_tokens_saved": (
                        selection.estimated_tool_schema_tokens_saved
                    ),
                    "selector_strategy": selection.selector_strategy,
                },
            )
        )

    def _model_invocation_record(
        self,
        step: int,
        prepared: _PreparedContext,
        selection: ToolSelection,
    ) -> ModelInvocationRecord:
        compiled = prepared.compiled
        return ModelInvocationRecord(
            step=step,
            context_strategy=compiled.strategy,
            estimated_history_tokens=compiled.estimated_tokens,
            estimated_task_state_tokens=(
                prepared.estimated_task_state_tokens
            ),
            registered_tool_count=selection.registered_tool_count,
            exposed_tool_count=selection.exposed_tool_count,
            estimated_tool_schema_tokens=(
                selection.estimated_tool_schema_tokens
            ),
            selector_strategy=selection.selector_strategy,
            trajectory_compacted=compiled.trajectory_compacted,
            compacted_source_units=compiled.compacted_source_units,
            compacted_tool_results=compiled.compacted_tool_results,
        )

    def _request_model(
        self,
        step: int,
        history: list[AgentItem],
        prepared: _PreparedContext,
        selection: ToolSelection,
        builder: RunRecordBuilder,
    ) -> tuple[ModelOutput, ToolSelection]:
        max_attempts = self.max_model_retries + 1
        attempt = 1
        context_recovery_attempt = 0
        current_prepared = prepared
        retry_pending = False
        reserved = self._final_answer_reserved(step)

        while True:
            if (
                not reserved and (retry_pending or context_recovery_attempt)
                and self._final_answer_reserved(step)
            ):
                reserved = True
                selection = self._select_tools(step, current_prepared.task_state)
                current_prepared = self._prepare_reserved_retry(step, current_prepared)
                builder.replace_model_invocation(
                    self._model_invocation_record(step, current_prepared, selection)
                )
            try:
                self._consume_model_attempt()
            except ExecutionBudgetExceeded as exc:
                self._record_runtime_failure(
                    step=step,
                    stage=RuntimeStage.EXECUTION,
                    error=exc,
                    builder=builder,
                )
                raise
            if retry_pending:
                self._progress_tracker.record_model_retry()
                retry_pending = False
            try:
                self._deliver_stagnation_advisory(step, current_prepared)
                output = self.model.generate(
                    deepcopy(current_prepared.model_items),
                    list(selection.tools),
                )
                validate_model_output(output, history)
                break
            except Exception as exc:
                failure = self.runtime_controller.classify_failure(
                    step=step,
                    stage=RuntimeStage.MODEL_REQUEST,
                    error=exc,
                )
                self.last_runtime_failure = failure
                action = self.runtime_controller.recovery_action(
                    failure,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    context_recovery_attempt=(
                        context_recovery_attempt
                    ),
                    max_context_recoveries=(
                        self.max_context_recoveries
                    ),
                )

                if isinstance(exc, ContextWindowExceededError):
                    self._progress_tracker.record_context_window_exceeded()
                    recovery_available = (
                        action is RecoveryAction.REBUILD_CONTEXT
                    )
                    event_data: dict[str, object] = {
                        "step": step,
                        "error_type": failure.error_type,
                        "context_recovery_available": (
                            recovery_available
                        ),
                        "max_context_recoveries": (
                            self.max_context_recoveries
                        ),
                    }
                    if recovery_available:
                        event_data["recovery_attempt"] = (
                            context_recovery_attempt + 1
                        )
                    self._emit(
                        AgentEvent(
                            type="context_window_exceeded",
                            data=event_data,
                        )
                    )

                if action is RecoveryAction.RETRY:
                    attempt += 1
                    retry_pending = True
                    self._emit(
                        AgentEvent(
                            type="model_retrying",
                            data={
                                "step": step,
                                "attempt": attempt,
                                "max_attempts": max_attempts,
                                "error_type": failure.error_type,
                                "failure_category": (
                                    failure.category.value
                                ),
                            },
                        )
                    )
                    continue

                if action is RecoveryAction.REBUILD_CONTEXT:
                    next_recovery_attempt = context_recovery_attempt + 1
                    previous_history_tokens = (
                        current_prepared.compiled.estimated_tokens
                    )
                    recovery_history_budget = (
                        previous_history_tokens // 2
                    )
                    try:
                        recovered = self._recover_context(
                            history,
                            current_prepared,
                            recovery_history_budget,
                        )
                    except ContextCompileError as recovery_exc:
                        self._emit_context_recovering(
                            step=step,
                            recovery_attempt=next_recovery_attempt,
                            error_type=failure.error_type,
                            previous=current_prepared,
                            selection=selection,
                            recovery_history_budget=(
                                recovery_history_budget
                            ),
                        )
                        recovery_failure = (
                            self.runtime_controller.classify_failure(
                                step=step,
                                stage=(
                                    RuntimeStage.CONTEXT_PREPARATION
                                ),
                                error=recovery_exc,
                            )
                        )
                        self.last_runtime_failure = recovery_failure
                        self._finalize_runtime_failure(
                            recovery_failure,
                            builder,
                        )
                        raise recovery_exc from exc

                    context_recovery_attempt = next_recovery_attempt
                    self._progress_tracker.record_context_recovery()
                    builder.replace_model_invocation(
                        self._model_invocation_record(
                            step,
                            recovered,
                            selection,
                        )
                    )
                    self._emit_context_recovering(
                        step=step,
                        recovery_attempt=context_recovery_attempt,
                        error_type=failure.error_type,
                        previous=current_prepared,
                        selection=selection,
                        recovery_history_budget=(
                            recovery_history_budget
                        ),
                        recovered=recovered,
                    )
                    current_prepared = recovered
                    continue

                self._finalize_runtime_failure(
                    failure,
                    builder,
                    emit_context_build_failed=(
                        not isinstance(
                            exc,
                            ContextWindowExceededError,
                        )
                    ),
                )
                raise

        observe = getattr(self.tool_executor.precondition, "observe_model_input", None)
        if observe is not None:
            observe(current_prepared.compiled.items)
        return deepcopy(output), selection

    def _prepare_reserved_retry(
        self, step: int, previous: _PreparedContext,
    ) -> _PreparedContext:
        # Preserve the exact history, including any context recovery. A retry
        # must never start a summary or ask for a now unavailable tool call.
        prepared = replace(
            previous, completion_recheck_item=None, estimated_completion_recheck_tokens=0,
            completion_guidance=None, completion_guidance_tokens=0,
            verification_item=None, verification_context_tokens=0,
            stagnation_advisory_item=None, estimated_stagnation_advisory_tokens=0,
            advisory_budget=None,
        )
        spare = None
        if self.context_limits is not None:
            spare = (self.context_limits.usable_input_tokens
                     - prepared.compiled.estimated_tokens
                     - prepared.estimated_skill_tokens - prepared.estimated_task_state_tokens)
        return self._add_optional_context(step, prepared, spare)

    def _recover_context(
        self,
        history: list[AgentItem],
        previous: _PreparedContext,
        recovery_history_budget: int,
    ) -> _PreparedContext:
        if recovery_history_budget <= 0:
            raise ContextBudgetExceeded(
                "Provider context recovery cannot derive a positive "
                "history budget from the previous estimated history "
                f"size of {previous.compiled.estimated_tokens}."
            )

        compiled = self._run_context.bounded(
            history,
            recovery_history_budget,
        )
        if compiled.estimated_tokens >= previous.compiled.estimated_tokens:
            raise ContextBudgetExceeded(
                "Provider context recovery did not produce strictly "
                "smaller estimated history."
            )

        recovered = replace(previous, compiled=compiled)
        if recovered.needs_request and not previous.needs_request:
            if compiled.estimated_tokens + previous.request_tokens >= previous.compiled.estimated_tokens:
                raise ContextBudgetExceeded("Recovery cannot retain the complete current request.")
        return recovered

    def _emit_context_recovering(
        self,
        *,
        step: int,
        recovery_attempt: int,
        error_type: str,
        previous: _PreparedContext,
        selection: ToolSelection,
        recovery_history_budget: int,
        recovered: _PreparedContext | None = None,
    ) -> None:
        non_history_tokens = (
            previous.estimated_skill_tokens
            + previous.estimated_task_state_tokens
            + previous.estimated_completion_recheck_tokens
            + previous.completion_guidance_tokens
            + previous.verification_context_tokens
            + previous.estimated_stagnation_advisory_tokens
            + selection.estimated_tool_schema_tokens
        )
        data: dict[str, object] = {
            "step": step,
            "recovery_attempt": recovery_attempt,
            "max_recoveries": self.max_context_recoveries,
            "error_type": error_type,
            "previous_history_tokens": (
                previous.compiled.estimated_tokens
            ),
            "recovery_history_budget": recovery_history_budget,
            "previous_estimated_request_tokens": (
                previous.compiled.estimated_tokens
                + non_history_tokens
            ),
        }
        if recovered is not None:
            data.update(
                {
                    "recovered_history_tokens": (
                        recovered.compiled.estimated_tokens
                    ),
                    "recovered_estimated_request_tokens": (
                        recovered.compiled.estimated_tokens
                        + non_history_tokens
                    ),
                }
            )
        self._emit(AgentEvent(type="context_recovering", data=data))

    def _complete_model_request(
        self,
        step: int,
        output: ModelOutput,
        builder: RunRecordBuilder,
    ) -> None:
        output_kind = (
            "message" if isinstance(output, Message) else "tool_calls"
        )
        tool_call_count = len(output) if isinstance(output, list) else 0
        builder.record_tool_calls(tool_call_count)
        try:
            usage = getattr(self.model, "last_usage", None)
        except Exception:
            usage = None
        self._emit(
            AgentEvent(
                type="model_completed",
                data={
                    "step": step,
                    "output_kind": output_kind,
                    **(usage.fields() if isinstance(usage, ModelUsage) else {}),
                    "tool_call_count": tool_call_count,
                },
            )
        )

    def _request_completion_recheck(
        self,
        *,
        step: int,
        output: Message,
        history: list[AgentItem],
        prepared: _PreparedContext,
        selection: ToolSelection,
    ) -> bool:
        policy = self.completion_policy
        if policy is None:
            return False

        assessment = policy.assess(self.coding_evidence_snapshot)
        if assessment.decision is CompletionDecision.ACCEPT:
            return False
        if (
            assessment.decision is not CompletionDecision.RECONSIDER
            or not isinstance(assessment.reason, CompletionReason)
        ):
            raise ValueError(
                "CompletionPolicy returned an invalid reconsideration"
            )

        reason = assessment.reason
        skip_reason: CompletionRecheckSkipReason | None = None
        completion_item: Message | None = None
        if self._completion_rechecks_used >= policy.max_rechecks:
            skip_reason = CompletionRecheckSkipReason.RECHECK_LIMIT
        elif step + 1 >= self.max_steps:
            skip_reason = CompletionRecheckSkipReason.STEP_BUDGET
        elif self._model_attempt_budget_exhausted():
            skip_reason = (
                CompletionRecheckSkipReason.MODEL_ATTEMPT_BUDGET
            )
        elif self._final_answer_reserved(step + 1):
            skip_reason = CompletionRecheckSkipReason.FINAL_ANSWER_RESERVE
        else:
            completion_item = render_completion_recheck(reason)
            if not self._completion_recheck_fits(
                history,
                prepared,
                selection,
                completion_item,
            ):
                skip_reason = (
                    CompletionRecheckSkipReason.CONTEXT_CAPACITY
                )

        if skip_reason is not None:
            self._emit_completion_recheck_skipped(
                step,
                reason,
                skip_reason,
            )
            return False

        assert completion_item is not None
        self.trace.steps.append(
            StepTrace(index=step, output=output, tool_result=None)
        )
        self._completion_rechecks_used += 1
        self._pending_completion_recheck = completion_item
        self._emit(
            AgentEvent(
                type="completion_recheck_requested",
                data={
                    "step": step,
                    "reason": reason.value,
                    "recheck_number": self._completion_rechecks_used,
                    "max_rechecks": policy.max_rechecks,
                    **self._completion_evidence_event_data(reason),
                },
            )
        )
        self._emit_progress_snapshot(step=step, terminal=False)
        self._emit_coding_evidence_snapshot(step=step, terminal=False)
        return True

    def _model_attempt_budget_exhausted(self) -> bool:
        return self._request_budget.attempts_left == 0

    def _completion_recheck_fits(
        self,
        history: list[AgentItem],
        prepared: _PreparedContext,
        selection: ToolSelection,
        completion_item: Message,
    ) -> bool:
        limits = self.context_limits
        if limits is None:
            return True
        try:
            completion_tokens = self.context_builder.estimate_tokens(
                [completion_item]
            )
            non_history_tokens = (
                prepared.estimated_skill_tokens
                + prepared.estimated_task_state_tokens
                + completion_tokens
                + selection.estimated_tool_schema_tokens
            )
            available_history_tokens = (
                limits.usable_input_tokens - non_history_tokens
            )
            if available_history_tokens <= 0:
                return False
            if (
                prepared.compiled.estimated_tokens
                + non_history_tokens
                <= limits.usable_input_tokens
            ):
                return True
            self._bound_request(history, prepared, available_history_tokens)
            return True
        except ContextCompileError:
            return False

    def _consider_stagnation_advisory(
        self, step: int, tool_calls: list[ToolCall],
    ) -> None:
        tracker = self._stagnation_tracker
        policy = self._stagnation_policy
        if tracker is None or policy is None:
            return
        # Completion-recheck message steps are inactive factual steps. They
        # must not be mistaken for consecutive tool-using steps.
        next_step = 0 if tracker.last_step is None else tracker.last_step + 1
        evidence = self.coding_evidence_snapshot
        previous = self._stagnation_previous_evidence
        results = self.trace.steps[-1].tool_result or []
        observations = tuple(
            StagnationObservation.from_interaction(ToolInteraction(call, result))
            for call, result in zip(tool_calls, results, strict=True)
        )
        if self.budget_advisory:
            if next_step != step:
                tracker.restart_after(step - 1, ())
            # A mixed step cannot trigger guidance. Only reads after the last
            # effect in execution order may seed the next comparison.
            for i in reversed(range(len(tool_calls))):
                tool = None if results[i].is_error else self.tools.get(tool_calls[i].name)
                if tool is None or tool.side_effects or tool.risk_level is not RiskLevel.READ:
                    tracker.restart_after(step, observations[i + 1:])
                    self._stagnation_previous_evidence = evidence
                    return
        else:
            for inactive_step in range(next_step, step):
                tracker.record_step(StagnationStep(inactive_step, (), 0, 0))
        signal = tracker.record_step(StagnationStep(
            step=step,
            observations=observations,
            workspace_mutation_delta=(
                evidence.workspace_mutations - previous.workspace_mutations
            ),
            verification_delta=(
                evidence.verification_attempts - previous.verification_attempts
            ),
        ))
        self._stagnation_previous_evidence = evidence
        self._stagnation_state = policy.after_tool_step(
            self._stagnation_state, signal, evidence,
        )
        if step + 1 >= self.max_steps or self._model_attempt_budget_exhausted():
            self._stagnation_state = policy.clear_pending(self._stagnation_state)

    def _fit_stagnation_advisory(
        self,
        history: list[AgentItem],
        prepared: _PreparedContext,
        selection: ToolSelection,
    ) -> _PreparedContext:
        """Optional guidance must not cause an otherwise avoidable failure."""
        item = prepared.stagnation_advisory_item
        limits = self.context_limits
        if item is None or limits is None:
            return prepared
        non_history_tokens = (
            prepared.estimated_skill_tokens
            + prepared.estimated_task_state_tokens
            + prepared.estimated_completion_recheck_tokens
            + prepared.estimated_stagnation_advisory_tokens
            + selection.estimated_tool_schema_tokens
        )
        available = limits.usable_input_tokens - non_history_tokens
        fits = available > 0
        if self.budget_advisory:
            # Use spare capacity only. Never evict an observation for this hint.
            fits = fits and prepared.compiled.estimated_tokens <= available
        elif fits and prepared.compiled.estimated_tokens > available:
            try:
                self._bound_request(history, prepared, available)
            except ContextCompileError:
                fits = False
        if fits:
            return prepared
        assert self._stagnation_policy is not None
        self._stagnation_state = self._stagnation_policy.clear_pending(
            self._stagnation_state,
        )
        return replace(
            prepared,
            advisory_budget=None,
            stagnation_advisory_item=None,
            estimated_stagnation_advisory_tokens=0,
        )

    def _deliver_stagnation_advisory(
        self, step: int, prepared: _PreparedContext,
    ) -> None:
        policy = self._stagnation_policy
        state = self._stagnation_state
        pending = state.pending_signal
        if (
            policy is None or pending is None
            or prepared.stagnation_advisory_item is None
            or state.delivered_at_step is not None
        ):
            return
        self._stagnation_state = policy.delivered(
            state, self.coding_evidence_snapshot, step,
        )
        facts = pending.evidence
        self._emit(AgentEvent(
            type="runtime_advisory_emitted",
            data={
                "step": step,
                "kind": "budget" if prepared.advisory_budget else "stagnation",
                **(vars(prepared.advisory_budget) if prepared.advisory_budget else {}),
                "advisory_index": self._stagnation_state.advisory_count,
                "detected_at_step": facts.end_step,
                "delivered_at_step": step,
                "window_size": facts.window_size,
                "repeated_action_count": facts.repeated_action_count,
                "unchanged_result_repeat_count": (
                    facts.unchanged_result_repeat_count
                ),
                "new_action_count": facts.new_action_count,
                "workspace_mutation_delta": facts.workspace_mutation_delta,
                "verification_delta": facts.verification_delta,
            },
        ))

    def _emit_completion_recheck_skipped(
        self,
        step: int,
        reason: CompletionReason,
        skip_reason: CompletionRecheckSkipReason,
    ) -> None:
        policy = self.completion_policy
        assert policy is not None
        self._emit(
            AgentEvent(
                type="completion_recheck_skipped",
                data={
                    "step": step,
                    "reason": reason.value,
                    "skip_reason": skip_reason.value,
                    "rechecks_used": self._completion_rechecks_used,
                    "max_rechecks": policy.max_rechecks,
                    **self._completion_evidence_event_data(reason),
                },
            )
        )

    def _completion_evidence_event_data(
        self,
        reason: CompletionReason,
    ) -> dict[str, object]:
        evidence = self.coding_evidence_snapshot
        data: dict[str, object] = {
            "workspace_mutations": evidence.workspace_mutations,
            "command_executions": evidence.command_executions,
            "process_starts": evidence.process_starts,
            "executions_since_last_mutation": (
                evidence.executions_since_last_mutation
            ),
        }
        if (
            reason
            is CompletionReason.VERIFICATION_FAILED_AFTER_MUTATION
        ):
            outcome = evidence.last_verification_outcome
            data["verification_outcome"] = (
                None if outcome is None else outcome.value
            )
            data["verification_exit_code"] = (
                evidence.last_verification_exit_code
            )
        return data

    def _complete_run(
        self,
        step: int,
        output: Message,
        builder: RunRecordBuilder,
    ) -> str:
        self.session.append(output)
        self.trace.steps.append(
            StepTrace(index=step, output=output, tool_result=None)
        )
        self.trace.end_reason = "completed"
        self._finalize_run_record(builder)
        self._emit_progress_snapshot(step=step, terminal=True)
        self._emit_coding_evidence_snapshot(step=step, terminal=True)
        self._emit(
            AgentEvent(
                type="agent_completed",
                data={
                    "reason": "completed",
                    "step_count": len(self.trace.steps),
                },
            )
        )
        return output.content

    def _record_runtime_failure(
        self,
        *,
        step: int,
        stage: RuntimeStage,
        error: Exception,
        builder: RunRecordBuilder,
    ) -> None:
        failure = self.runtime_controller.classify_failure(
            step=step,
            stage=stage,
            error=error,
        )
        self.last_runtime_failure = failure
        if isinstance(error, ExecutionBudgetExceeded):
            event_data: dict[str, object] = {
                "step": step,
                "resource": error.resource,
                "used": error.used,
                "limit": error.limit,
            }
            if error.requested is not None:
                event_data.update(
                    {
                        "requested": error.requested,
                        "remaining": error.remaining,
                    }
                )
            self._emit(
                AgentEvent(
                    type="execution_budget_exhausted",
                    data=event_data,
                )
            )
        self._finalize_runtime_failure(failure, builder)

    def _consume_model_attempt(self) -> None:
        used = self._execution_usage.model_attempts
        limit = self.execution_budget.max_model_attempts
        if limit is not None and used >= limit:
            raise ExecutionBudgetExceeded(
                resource="model_attempts",
                used=used,
                limit=limit,
            )
        self._execution_usage = ExecutionUsage(
            model_attempts=used + 1,
            tool_calls=self._execution_usage.tool_calls,
        )

    def _consume_tool_calls(self, requested: int) -> None:
        if requested == 0:
            return
        used = self._execution_usage.tool_calls
        limit = self.execution_budget.max_tool_calls
        if limit is not None and requested > limit - used:
            raise ExecutionBudgetExceeded(
                resource="tool_calls",
                used=used,
                limit=limit,
                requested=requested,
            )
        self._execution_usage = ExecutionUsage(
            model_attempts=self._execution_usage.model_attempts,
            tool_calls=used + requested,
        )

    def _finalize_runtime_failure(
        self,
        failure: RuntimeFailure,
        builder: RunRecordBuilder,
        *,
        emit_context_build_failed: bool = True,
    ) -> None:
        reason = self.runtime_controller.end_reason(failure)
        self.trace.end_reason = reason

        if (
            failure.category is FailureCategory.CONTEXT
            and emit_context_build_failed
        ):
            self._emit(
                AgentEvent(
                    type="context_build_failed",
                    data={
                        "step": failure.step,
                        "reason": reason,
                        "error_type": failure.error_type,
                    },
                )
            )
        elif failure.category is FailureCategory.MODEL:
            self._emit(
                AgentEvent(
                    type="model_failed",
                    data={
                        "step": failure.step,
                        "reason": reason,
                        "error_type": failure.error_type,
                    },
                )
            )

        self._finalize_run_record(builder)
        self._emit_progress_snapshot(
            step=failure.step,
            terminal=True,
        )
        self._emit_coding_evidence_snapshot(
            step=failure.step,
            terminal=True,
        )
        event_data = {
            "reason": reason,
            "step_count": len(self.trace.steps),
        }
        if failure.category is not FailureCategory.CONTEXT:
            event_data["error_type"] = failure.error_type
        self._emit(AgentEvent(type="agent_failed", data=event_data))

    def _emit_progress_snapshot(
        self,
        *,
        step: int | None,
        terminal: bool,
    ) -> None:
        snapshot = self.progress_snapshot
        data: dict[str, object] = {
            "logical_steps_completed": (
                snapshot.logical_steps_completed
            ),
            "model_attempts": snapshot.model_attempts,
            "tool_calls": snapshot.tool_calls,
            "successful_tool_results": (
                snapshot.successful_tool_results
            ),
            "failed_tool_results": snapshot.failed_tool_results,
            "unique_tool_actions": snapshot.unique_tool_actions,
            "repeated_tool_actions": snapshot.repeated_tool_actions,
            "max_identical_tool_action_count": (
                snapshot.max_identical_tool_action_count
            ),
            "model_retries": snapshot.model_retries,
            "context_recoveries": snapshot.context_recoveries,
            "context_pressure_count": snapshot.context_pressure_count,
            "context_window_exceeded_count": (
                snapshot.context_window_exceeded_count
            ),
            "terminal": terminal,
        }
        if step is not None:
            data["step"] = step
        self._emit(AgentEvent(type="progress_snapshot", data=data))

    def _emit_coding_evidence_snapshot(
        self,
        *,
        step: int | None,
        terminal: bool,
    ) -> None:
        snapshot = self.coding_evidence_snapshot
        data: dict[str, object] = {
            "workspace_mutations": snapshot.workspace_mutations,
            "completion_evidence_state": snapshot.completion_evidence_state.value,
            "execution_after_check": snapshot.execution_after_check,
            "fresh_verification_state": snapshot.fresh_verification_state.value,
            "command_executions": snapshot.command_executions,
            "command_tool_errors": snapshot.command_tool_errors,
            "process_starts": snapshot.process_starts,
            "process_polls": snapshot.process_polls,
            "process_stops": snapshot.process_stops,
            "process_tool_errors": snapshot.process_tool_errors,
            "executions_since_last_mutation": (
                snapshot.executions_since_last_mutation
            ),
            "verification_attempts": snapshot.verification_attempts,
            "verification_exit_zero": snapshot.verification_exit_zero,
            "verification_exit_nonzero": (
                snapshot.verification_exit_nonzero
            ),
            "verification_tool_errors": (
                snapshot.verification_tool_errors
            ),
            "verifications_since_last_mutation": (
                snapshot.verifications_since_last_mutation
            ),
            "last_mutation_step": snapshot.last_mutation_step,
            "last_execution_step": snapshot.last_execution_step,
            "last_verification_outcome": (
                None
                if snapshot.last_verification_outcome is None
                else snapshot.last_verification_outcome.value
            ),
            "last_verification_exit_code": (
                snapshot.last_verification_exit_code
            ),
            "last_verification_step": snapshot.last_verification_step,
            "terminal": terminal,
        }
        if step is not None:
            data["step"] = step
        self._emit(
            AgentEvent(type="coding_evidence_snapshot", data=data)
        )

    def _execute_tool_calls(
        self,
        step: int,
        tool_calls: list[ToolCall],
        exposed_tool_names: frozenset[str],
        builder: RunRecordBuilder,
    ) -> None:
        accepted_call_count = sum(
            tool_call.name in exposed_tool_names
            for tool_call in tool_calls
        )
        try:
            self._consume_tool_calls(accepted_call_count)
        except ExecutionBudgetExceeded as exc:
            self._record_runtime_failure(
                step=step,
                stage=RuntimeStage.EXECUTION,
                error=exc,
                builder=builder,
            )
            raise

        tool_results: list[ToolResult] = []

        for tool_call in tool_calls:
            tool_started_at: float | None = None
            started_tool: Tool | None = None
            workspace_mutation: WorkspaceMutation | None = None
            confirmed_paths: tuple[str, ...] = ()
            raw_result: object | None = None

            def on_policy_evaluated(
                tool: Tool,
                decision: PolicyDecision,
            ) -> None:
                self._emit(
                    AgentEvent(
                        type="tool_policy_evaluated",
                        data={
                            "step": step,
                            "name": tool.name,
                            "call_id": tool_call.call_id,
                            "risk_level": tool.risk_level.value,
                            "decision": decision.value,
                        },
                    )
                )

            def on_tool_started(tool: Tool) -> None:
                nonlocal tool_started_at, started_tool
                tool_started_at = perf_counter()
                started_tool = tool
                self._coding_evidence_tracker.record_tool_started(
                    tool,
                    tool_call.arguments,
                    step=step,
                    call_id=tool_call.call_id if self.verification_context else None,
                )
                self._emit(
                    AgentEvent(
                        type="tool_started",
                        data={
                            "step": step,
                            "name": tool.name,
                            "call_id": tool_call.call_id,
                            "arguments_preview": safe_arguments_preview(
                                tool_call.arguments
                            ),
                        },
                    )
                )

            def on_precondition_failed(
                tool: Tool,
                error: ToolPreconditionError,
            ) -> None:
                data: dict[str, object] = {
                    "step": step,
                    "name": tool.name,
                    "call_id": tool_call.call_id,
                    "reason": error.reason,
                }
                if error.path is not None:
                    data["path"] = error.path
                if error.change is not None:
                    data["change"] = error.change
                self._emit(
                    AgentEvent(
                        type="workspace_precondition_failed",
                        data=data,
                    )
                )

            def on_precondition_recorded(evidence: object) -> None:
                nonlocal workspace_mutation, confirmed_paths
                if isinstance(evidence, ConfirmedReads):
                    confirmed_paths = evidence.paths
                if isinstance(evidence, WorkspaceMutation):
                    workspace_mutation = evidence

            def on_approval_requested(
                tool: Tool,
                request: ApprovalRequest,
            ) -> None:
                self._emit(
                    AgentEvent(
                        type="approval_requested",
                        data={
                            "run_id": builder.run_id,
                            "step": step,
                            "name": tool.name,
                            "call_id": tool_call.call_id,
                            "arguments_preview": safe_arguments_preview(
                                request.arguments
                            ),
                        },
                    )
                )

            def on_approval_resolved(
                tool: Tool,
                _request: ApprovalRequest,
                decision: ApprovalDecision,
            ) -> None:
                self.trace.approvals.append(
                    ApprovalTrace(
                        step=step,
                        tool_name=tool.name,
                        call_id=tool_call.call_id,
                        decision=decision,
                    )
                )
                event_type = (
                    "approval_granted"
                    if decision is ApprovalDecision.APPROVE
                    else "approval_denied"
                )
                self._emit(
                    AgentEvent(
                        type=event_type,
                        data={
                            "run_id": builder.run_id,
                            "step": step,
                            "name": tool.name,
                            "call_id": tool_call.call_id,
                            "approval_decision": decision.value,
                        },
                    )
                )

            try:
                if tool_call.name not in exposed_tool_names:
                    raise ToolNotExposedError(
                        tool_call.name,
                        exposed_tool_names,
                    )

                self._progress_tracker.record_tool_action(
                    tool_call.name,
                    tool_call.arguments,
                )
                raw_result = self.tool_executor.execute(
                    tool_call.name,
                    tool_call.arguments,
                    on_policy_evaluated=on_policy_evaluated,
                    on_approval_requested=on_approval_requested,
                    on_approval_resolved=on_approval_resolved,
                    on_tool_started=on_tool_started,
                    on_precondition_failed=(
                        on_precondition_failed
                    ),
                    on_precondition_recorded=(
                        on_precondition_recorded
                    ),
                )
                content = str(raw_result)
                is_error = False
            except Exception as exc:
                content = f"Tool error: {type(exc).__name__}: {exc}"
                is_error = True
            finally:
                if started_tool is not None and isinstance(started_tool.run_resource, ToolEventBuffer):
                    event = started_tool.run_resource.take_event(
                        started_tool.name, step, tool_call.call_id,
                    )
                    if event is not None:
                        self._emit(event)

            tool_result = ToolResult(
                name=tool_call.name,
                content=content,
                call_id=tool_call.call_id,
                is_error=is_error,
                confirmed_paths=confirmed_paths,
                exit_code=(
                    raw_result.exit_code
                    if isinstance(raw_result, CommandToolObservation) else None
                ),
            )
            # Publish only closed pairs. Interruptions retain confirmed effects.
            self._active_session_size = self.session.commit_pair(tool_call, tool_result)
            tool_results.append(tool_result)
            self._progress_tracker.record_tool_result(
                is_error=is_error
            )
            if started_tool is not None:
                self._coding_evidence_tracker.record_tool_result(
                    started_tool,
                    tool_call.arguments,
                    result=raw_result,
                    is_error=is_error,
                    step=step,
                )

            if tool_started_at is not None:
                builder.record_tool_execution()
            builder.record_tool_result(is_error=is_error)

            if tool_started_at is not None:
                duration_seconds = perf_counter() - tool_started_at
                self._emit(
                    AgentEvent(
                        type="tool_completed",
                        data={
                            "step": step,
                            "name": tool_call.name,
                            "call_id": tool_call.call_id,
                            "is_error": is_error,
                            "duration_seconds": round(
                                duration_seconds,
                                6,
                            ),
                            "result_character_count": len(content),
                        },
                    )
                )
                if workspace_mutation is not None:
                    self._coding_evidence_tracker.record_workspace_mutation(
                        workspace_mutation,
                        step=step,
                    )
                    self._emit(
                        AgentEvent(
                            type="workspace_mutated",
                            data={
                                "step": step,
                                "name": workspace_mutation.tool_name,
                                "call_id": tool_call.call_id,
                                "path": workspace_mutation.path,
                                "operation": workspace_mutation.operation,
                            },
                        )
                    )

        self.trace.steps.append(
            StepTrace(
                index=step,
                output=tool_calls,
                tool_result=tool_results,
            )
        )
        self._emit_progress_snapshot(step=step, terminal=False)
        self._emit_coding_evidence_snapshot(step=step, terminal=False)
