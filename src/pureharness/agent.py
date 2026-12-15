from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import replace
from time import perf_counter
from uuid import uuid4

from pureharness.approval import ApprovalDecision, ApprovalRequest
from pureharness.coding_evidence import (
    CodingEvidenceSnapshot,
    CodingEvidenceTracker,
    CodingPhaseSnapshot,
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
    ContextBudgetExceeded,
    ContextBuilder,
    RunContext,
    ContextCompileError,
    ContextLimits,
)
from pureharness.events import AgentEvent, ToolEventBuffer, safe_arguments_preview
from pureharness.stagnation import StagnationEvaluator
from pureharness.messages import AgentItem, Message, ToolCall, ToolResult
from pureharness.model import (
    ContextWindowExceededError,
    Model,
    ModelOutput,
    ModelUsage,
    validate_model_output,
)
from pureharness.progress import ProgressSnapshot, ProgressTracker
from pureharness.request_context import PreparedContext, prepare_context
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
from pureharness.stagnation_advisory import RunAdvisory, advisory_kind
from pureharness.skills import Skill, normalize_skills
from pureharness.task_state import (
    TaskState,
    TaskStateReducer,
)
from pureharness.tool_executor import ToolExecutor, ToolPreconditionError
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
from pureharness.tools import Tool, ToolRegistry
from pureharness.trace import ApprovalTrace, RunTrace, StepTrace
from pureharness.verification import CommandToolObservation
from pureharness.workspace_discipline import (
    WorkspaceMutation,
    ConfirmedReads,
    WorkspaceSnapshot,
)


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
        recovery_advisory: bool = False,
    ):
        kind = advisory_kind(
            stagnation=stagnation_advisory, budget=budget_advisory,
            recovery=recovery_advisory, evaluator=stagnation_evaluator,
        )
        for name, flag in (
            ("verification_context", verification_context),
            ("state_after_history", state_after_history),
            ("include_task_state", include_task_state),
            ("incremental_context", incremental_context),
        ):
            if not isinstance(flag, bool):
                raise ValueError(f"{name} must be bool")
        if summary_policy is not None and not isinstance(summary_policy, SummaryPolicy):
            raise ValueError("summary_policy must be SummaryPolicy or None")
        if context_limits is not None and not isinstance(context_limits, ContextLimits):
            raise ValueError("context_limits must be ContextLimits or None")
        if execution_budget is not None and not isinstance(execution_budget, ExecutionBudget):
            raise ValueError("execution_budget must be ExecutionBudget or None")
        if (not isinstance(max_model_retries, int) or isinstance(max_model_retries, bool)
                or max_model_retries < 0):
            raise ValueError("max_model_retries must be non-negative")
        if (not isinstance(max_context_recoveries, int) or isinstance(max_context_recoveries, bool)
                or max_context_recoveries not in {0, 1}):
            raise ValueError("max_context_recoveries must be 0 or 1")
        if completion_policy is not None:
            max_rechecks = getattr(completion_policy, "max_rechecks", None)
            if not isinstance(max_rechecks, int) or isinstance(max_rechecks, bool) or max_rechecks < 0:
                raise ValueError("completion_policy.max_rechecks must be a non-negative integer")

        if tool_executor is None:
            tool_executor = ToolExecutor(tools if tools is not None else ToolRegistry())
        elif tools is not None and tools is not tool_executor.registry:
            raise ValueError("Agent tools and ToolExecutor registry must match.")
        self.tools = tool_executor.registry
        self.tool_executor = tool_executor
        self.model = model
        self.summary_policy = summary_policy
        self._summary: RunSummary | None = None
        self.state_after_history = state_after_history
        self.incremental_context = incremental_context
        self.verification_context = verification_context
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
        self.recovery_advisory = recovery_advisory
        self.stagnation_advisory = kind is not None
        self._advisory = RunAdvisory(kind, stagnation_evaluator) if kind else None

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
    def coding_phase_snapshot(self) -> CodingPhaseSnapshot:
        return self._coding_evidence_tracker.phase_snapshot

    @property
    def active_skill_ids(self) -> tuple[str, ...]:
        return tuple(skill.identifier for skill in self._skills)

    @property
    def completion_rechecks_used(self) -> int:
        return self._completion_rechecks_used

    @property
    def stagnation_advisories_emitted(self) -> int:
        return self._advisory.state.advisory_count if self._advisory else 0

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
                if self._advisory:
                    self._advisory.finish_run()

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

            stage = RuntimeStage.STATE_REDUCTION
            try:
                reducer = self.task_state_reducer
                if cursor and previous is not None and type(reducer) is TaskStateReducer:
                    task_state = reducer.update(previous, history[cursor:])
                else:
                    task_state = reducer.reduce(history)
                previous = task_state

                stage = RuntimeStage.CONTEXT_PREPARATION
                prepared = self._prepare_context(step, history, task_state, cursor)
                stage = RuntimeStage.TOOL_SELECTION
                tool_selection = self._select_tools(step, task_state)
                if self.context_limits is not None:
                    stage = RuntimeStage.CONTEXT_PREPARATION
                    prepared = self._apply_context_limits(step, history, prepared, tool_selection)
            except Exception as exc:
                self._record_runtime_failure(step=step, stage=stage, error=exc, builder=record_builder)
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
            if self._advisory:
                self._advisory.clear_pending()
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
                results = self._execute_tool_calls(
                    step,
                    output,
                    frozenset(
                        tool.name for tool in tool_selection.tools
                    ),
                    record_builder,
                )
                if self._advisory and step + 1 < self.max_steps and not self._model_attempt_budget_exhausted():
                    self._advisory.observe(
                        step, output, results, self.tools.get,
                        self.coding_evidence_snapshot, self.coding_phase_snapshot.phase,
                    )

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
        if self._advisory:
            self._advisory.start_run()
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
    ) -> PreparedContext:
        if self._advisory:
            self._advisory.begin_step(self.max_steps - step, self._request_budget)
        prepared = prepare_context(
            self._run_context, history, task_state, cursor=cursor, skills=self._skills,
            include_task_state=self.include_task_state, state_after_history=self.state_after_history,
            recheck=self._pending_completion_recheck,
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
        self, step: int, prepared: PreparedContext, spare_tokens: int | None = None,
    ) -> PreparedContext:
        policy = self.completion_policy
        guidance = None
        if isinstance(policy, AnswerReservationPolicy) and prepared.completion_recheck_item is None:
            guidance = policy.guidance(
                self.coding_evidence_snapshot, final_answer=self._final_answer_reserved(step),
            )
        verification = (
            render_verification_context(self.coding_evidence_snapshot) if self.verification_context else None
        )
        advisory = None
        if self._advisory:
            advisory = self._advisory.render(
                self.max_steps - step, self._request_budget, self.coding_phase_snapshot.phase,
            )
        prepared = prepared.with_optional(
            self.context_builder, spare_tokens,
            guidance=guidance, verification=verification, advisory=advisory,
        )
        if self._advisory and prepared.stagnation_advisory_item is None:
            self._advisory.clear_pending()
        return prepared

    def _apply_context_limits(
        self,
        step: int,
        history: list[AgentItem],
        prepared: PreparedContext,
        selection: ToolSelection,
    ) -> PreparedContext:
        limits = self.context_limits
        assert limits is not None
        usable_input_tokens = limits.usable_input_tokens
        schema_tokens = selection.estimated_tool_schema_tokens
        available_history_tokens = prepared.history_capacity(limits, schema_tokens)
        pressure_detected = prepared.compiled.estimated_tokens > available_history_tokens
        final_prepared = prepared

        if pressure_detected:
            self._progress_tracker.record_context_pressure()
            final_prepared = prepared.bounded(self._run_context, history, available_history_tokens)

        # A summary can fit its history budget but exceed the whole request limit.
        augmented = self._augment_history(final_prepared, history)
        if augmented.estimated_request_tokens(schema_tokens) <= usable_input_tokens:
            final_prepared = augmented
        spare = usable_input_tokens - final_prepared.estimated_request_tokens(schema_tokens)
        if spare < 0:
            raise ContextBudgetExceeded("Bounded history exceeds the usable input capacity.")
        final_prepared = self._add_optional_context(step, final_prepared, spare)
        estimated_request_tokens = final_prepared.estimated_request_tokens(schema_tokens)
        available_history_tokens = (
            usable_input_tokens - schema_tokens - final_prepared.pinned_tokens - final_prepared.optional_tokens
        )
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

    def _augment_history(
        self, prepared: PreparedContext, history: list[AgentItem],
    ) -> PreparedContext:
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
        prepared: PreparedContext,
        *,
        pressure_data: dict[str, object] | None = None,
    ) -> None:
        data = prepared.measurements(step, len(history), self.active_skill_ids)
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
        prepared: PreparedContext,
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
        prepared: PreparedContext,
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
        prepared: PreparedContext,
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
                if self._advisory and current_prepared.stagnation_advisory_item is not None:
                    event = self._advisory.deliver(step, self.coding_phase_snapshot.phase)
                    if event is not None:
                        self._emit(event)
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
                    context_recovery_attempt += 1
                    current_prepared = self._recover_model_request(
                        step, history, current_prepared, selection, builder,
                        context_recovery_attempt, exc,
                    )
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

    def _recover_model_request(
        self, step: int, history: list[AgentItem], previous: PreparedContext,
        selection: ToolSelection, builder: RunRecordBuilder, attempt: int, overflow: Exception,
    ) -> PreparedContext:
        error_type = type(overflow).__name__
        history_budget = previous.compiled.estimated_tokens // 2
        try:
            recovered = previous.recover(self._run_context, history, history_budget)
        except ContextCompileError as exc:
            self._emit_context_recovering(
                step=step, recovery_attempt=attempt, error_type=error_type,
                previous=previous, selection=selection, recovery_history_budget=history_budget,
            )
            self._record_runtime_failure(
                step=step, stage=RuntimeStage.CONTEXT_PREPARATION, error=exc, builder=builder,
            )
            raise exc from overflow

        self._progress_tracker.record_context_recovery()
        builder.replace_model_invocation(self._model_invocation_record(step, recovered, selection))
        self._emit_context_recovering(
            step=step, recovery_attempt=attempt, error_type=error_type,
            previous=previous, selection=selection, recovery_history_budget=history_budget,
            recovered=recovered,
        )
        return recovered

    def _prepare_reserved_retry(
        self, step: int, previous: PreparedContext,
    ) -> PreparedContext:
        # Preserve the exact history, including any context recovery. A retry
        # must never start a summary or ask for a now unavailable tool call.
        prepared = previous.without_guidance()
        spare = None
        if self.context_limits is not None:
            spare = self.context_limits.usable_input_tokens - prepared.estimated_request_tokens(0)
        return self._add_optional_context(step, prepared, spare)

    def _emit_context_recovering(
        self,
        *,
        step: int,
        recovery_attempt: int,
        error_type: str,
        previous: PreparedContext,
        selection: ToolSelection,
        recovery_history_budget: int,
        recovered: PreparedContext | None = None,
    ) -> None:
        schema_tokens = selection.estimated_tool_schema_tokens
        data: dict[str, object] = {
            "step": step,
            "recovery_attempt": recovery_attempt,
            "max_recoveries": self.max_context_recoveries,
            "error_type": error_type,
            "previous_history_tokens": (
                previous.compiled.estimated_tokens
            ),
            "recovery_history_budget": recovery_history_budget,
            "previous_estimated_request_tokens": previous.estimated_request_tokens(schema_tokens),
        }
        if recovered is not None:
            data.update(
                {
                    "recovered_history_tokens": (
                        recovered.compiled.estimated_tokens
                    ),
                    "recovered_estimated_request_tokens": recovered.estimated_request_tokens(schema_tokens),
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
        prepared: PreparedContext,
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
            if not prepared.recheck_fits(
                self._run_context, history, self.context_limits,
                selection.estimated_tool_schema_tokens, completion_item,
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
        phase = self.coding_phase_snapshot
        data: dict[str, object] = {
            "coding_phase": phase.phase.value,
            "changed_command_intervals": phase.changed_command_intervals,
            "changed_command_gaps": phase.changed_command_gaps,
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
    ) -> list[ToolResult]:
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
                    try:
                        event = started_tool.run_resource.take_event(
                            started_tool.name, step, tool_call.call_id,
                        )
                        if event is not None:
                            self._emit(event)
                    except Exception as exc:
                        # Optional diagnostics must not interrupt tool-pair commit.
                        self.listener_errors.append(exc)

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
        return tool_results
