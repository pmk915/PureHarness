"""Assemble one ephemeral model request from compiled history and rendered messages."""

from dataclasses import dataclass, replace

from pureharness.context import (
    CompiledContext, ContextBudgetExceeded, ContextBuilder, ContextCompileError,
    ContextLimits, RunContext,
)
from pureharness.messages import AgentItem, Message
from pureharness.skills import Skill, render_skill
from pureharness.task_state import TaskState, render_task_state


@dataclass(frozen=True)
class PreparedContext:
    """A request value. History selection stays with the configured context builder."""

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
    def pinned_tokens(self) -> int:
        return (self.estimated_skill_tokens + self.estimated_task_state_tokens
                + self.estimated_completion_recheck_tokens)

    @property
    def optional_tokens(self) -> int:
        return (self.completion_guidance_tokens + self.verification_context_tokens
                + self.estimated_stagnation_advisory_tokens)

    def estimated_request_tokens(self, schema_tokens: int) -> int:
        return self.compiled.estimated_tokens + self.pinned_tokens + self.optional_tokens + schema_tokens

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

    def history_capacity(self, limits: ContextLimits, schema_tokens: int) -> int:
        pinned = self.pinned_tokens + schema_tokens
        available = limits.usable_input_tokens - pinned
        if available <= 0:
            raise ContextBudgetExceeded(
                "Pinned non-history context (active Skills, TaskState, "
                "completion recheck guidance, and exposed tool schemas) "
                f"requires {pinned} estimated input tokens, leaving "
                "no positive history budget within the usable input "
                f"capacity of {limits.usable_input_tokens}."
            )
        return available

    def bounded(self, context: RunContext, history: list[AgentItem], available: int) -> "PreparedContext":
        bounded = replace(self, compiled=context.bounded(history, available))
        if bounded.needs_request and not self.needs_request:
            # The full request was inside the trajectory. Charge it separately
            # and select complete units again now that the copy was evicted.
            available -= self.request_tokens
            if available <= 0:
                raise ContextBudgetExceeded("Cannot retain the complete current request.")
            bounded = replace(self, compiled=context.bounded(history, available))
        return bounded

    def recheck_fits(
        self, context: RunContext, history: list[AgentItem], limits: ContextLimits | None,
        schema_tokens: int, item: Message,
    ) -> bool:
        if limits is None:
            return True
        try:
            candidate = replace(
                self, completion_recheck_item=item,
                estimated_completion_recheck_tokens=context.builder.estimate_tokens([item]),
            )
            available = candidate.history_capacity(limits, schema_tokens)
            if candidate.compiled.estimated_tokens > available:
                candidate.bounded(context, history, available)
            return True
        except ContextCompileError:
            return False

    def recover(
        self, context: RunContext, history: list[AgentItem], history_budget: int,
    ) -> "PreparedContext":
        previous = self.compiled.estimated_tokens
        if history_budget <= 0:
            raise ContextBudgetExceeded(
                "Provider context recovery cannot derive a positive "
                "history budget from the previous estimated history "
                f"size of {previous}."
            )
        compiled = context.bounded(history, history_budget)
        if compiled.estimated_tokens >= previous:
            raise ContextBudgetExceeded(
                "Provider context recovery did not produce strictly "
                "smaller estimated history."
            )
        recovered = replace(self, compiled=compiled)
        if recovered.needs_request and not self.needs_request:
            if compiled.estimated_tokens + self.request_tokens >= previous:
                raise ContextBudgetExceeded("Recovery cannot retain the complete current request.")
        return recovered

    def without_guidance(self) -> "PreparedContext":
        """Keep the selected history intact when a retry becomes answer-only."""
        return replace(
            self, completion_recheck_item=None, estimated_completion_recheck_tokens=0,
            completion_guidance=None, completion_guidance_tokens=0,
            verification_item=None, verification_context_tokens=0,
            stagnation_advisory_item=None, estimated_stagnation_advisory_tokens=0,
        )

    def with_optional(
        self, builder: ContextBuilder, spare_tokens: int | None, *,
        guidance: Message | None, verification: Message | None, advisory: Message | None,
    ) -> "PreparedContext":
        # Allocation priority is independent of the message order in model_items.
        def admit(item: Message | None) -> tuple[Message | None, int]:
            nonlocal spare_tokens
            if item is None:
                return None, 0
            cost = builder.estimate_tokens([item])
            if spare_tokens is not None:
                if cost > spare_tokens:
                    return None, 0
                spare_tokens -= cost
            return item, cost

        guidance, guidance_cost = admit(guidance)
        verification, verification_cost = admit(verification)
        advisory, advisory_cost = admit(advisory)
        return replace(
            self,
            completion_guidance=guidance, completion_guidance_tokens=guidance_cost,
            verification_item=verification, verification_context_tokens=verification_cost,
            stagnation_advisory_item=advisory, estimated_stagnation_advisory_tokens=advisory_cost,
        )

    def measurements(self, step: int, history_count: int, skill_ids: tuple[str, ...]) -> dict[str, object]:
        """Return context facts without emitting events or changing the request."""
        compiled = self.compiled
        task_state = self.task_state
        data: dict[str, object] = {
            "step": step,
            "history_item_count": history_count,
            "context_item_count": len(self.model_items),
            "trajectory_item_count": len(compiled.items),
            "context_strategy": compiled.strategy,
            "estimated_history_tokens": compiled.estimated_tokens,
            "active_skill_count": len(skill_ids),
            "active_skill_ids": list(skill_ids),
            "estimated_skill_tokens": self.estimated_skill_tokens,
            "estimated_task_state_tokens": self.estimated_task_state_tokens,
            "completion_recheck_present": (
                self.estimated_completion_recheck_tokens > 0
            ),
            "estimated_completion_recheck_tokens": (
                self.estimated_completion_recheck_tokens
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
        if self.verification_item is not None:
            data["verification_context_tokens"] = self.verification_context_tokens
        if self.completion_guidance is not None:
            data["completion_guidance_tokens"] = self.completion_guidance_tokens
        return data


def prepare_context(
    context: RunContext, history: list[AgentItem], task_state: TaskState, *,
    cursor: int = 0, skills: tuple[Skill, ...] = (), include_task_state: bool = True,
    state_after_history: bool = False, recheck: Message | None = None,
) -> PreparedContext:
    """Compile the base request before tool selection and optional guidance."""
    builder = context.builder
    skill_items = tuple(render_skill(skill) for skill in skills)
    skill_tokens = builder.estimate_tokens(skill_items) if skill_items else 0
    required_request = None
    task_state_item = None
    if include_task_state:
        view = task_state
        request = next((m for m in reversed(history)
                        if isinstance(m, Message) and m.role == "user"), None)
        if request and task_state.current_request != request.content:
            required_request = request
            view = replace(task_state, current_request="See the full user message.")
        task_state_item = render_task_state(view)
    state_tokens = builder.estimate_tokens([task_state_item]) if task_state_item else 0
    recheck_tokens = builder.estimate_tokens([recheck]) if recheck else 0
    return PreparedContext(
        task_state=task_state, compiled=context.compile(history, cursor),
        skill_items=skill_items, estimated_skill_tokens=skill_tokens,
        state_after_history=state_after_history, required_request=required_request,
        request_tokens=builder.estimate_tokens([required_request]) if required_request else 0,
        state_view_tokens=state_tokens, task_state_item=task_state_item,
        completion_recheck_item=recheck, estimated_completion_recheck_tokens=recheck_tokens,
    )
