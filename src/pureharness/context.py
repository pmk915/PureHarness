import json

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from pureharness.messages import (
    AgentItem,
    Message,
    ToolCall,
    ToolResult,
)
from pureharness.tool_result_projection import (
    DeterministicToolResultProjector,
    ToolResultProjector,
)
from pureharness.tool_history import (
    ToolHistoryError,
    match_tool_interactions,
)
from pureharness.token_estimation import approximate_text_tokens
from pureharness.trajectory_compaction import (
    CompactedTrajectory,
    DeterministicToolTrajectoryCompactor,
    IdentityTrajectoryCompactor,
    ModelContextUnit,
    TrajectoryCompactionError,
    TrajectoryCompactor,
    default_compactor_for_history_budget,
)


class ContextCompileError(RuntimeError):
    """Raised when history cannot be compiled safely."""


class ContextBudgetExceeded(ContextCompileError):
    """Raised when the newest atomic unit cannot fit the history budget."""


@dataclass(frozen=True)
class ContextUnit:
    items: tuple[AgentItem, ...]


class TokenEstimator(Protocol):
    def estimate(
        self,
        items: Sequence[AgentItem],
    ) -> int:
        ...


class ApproximateTokenEstimator:
    """Estimate history tokens from deterministic serialized character size."""

    def estimate(
        self,
        items: Sequence[AgentItem],
    ) -> int:
        if not items:
            return 0

        serialized = json.dumps(
            [_serialize_item(item) for item in items],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )

        return approximate_text_tokens(serialized)


@dataclass(frozen=True)
class ContextBudget:
    max_estimated_tokens: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.max_estimated_tokens, int)
            or isinstance(self.max_estimated_tokens, bool)
            or self.max_estimated_tokens <= 0
        ):
            raise ValueError(
                "max_estimated_tokens must be greater than 0"
            )


@dataclass(frozen=True)
class ContextLimits:
    context_window_tokens: int
    reserved_output_tokens: int

    def __post_init__(self) -> None:
        for name, value in (
            ("context_window_tokens", self.context_window_tokens),
            ("reserved_output_tokens", self.reserved_output_tokens),
        ):
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value <= 0
            ):
                raise ValueError(f"{name} must be greater than 0")

        if self.reserved_output_tokens >= self.context_window_tokens:
            raise ValueError(
                "reserved_output_tokens must be less than "
                "context_window_tokens"
            )

    @property
    def usable_input_tokens(self) -> int:
        return self.context_window_tokens - self.reserved_output_tokens


@dataclass
class CompiledContext:
    items: list[AgentItem]
    estimated_tokens: int
    total_units: int
    included_units: int
    dropped_units: int
    strategy: str
    history_token_budget: int | None = None
    projected_tool_results: int = 0
    compacted_tool_results: int = 0
    raw_tool_result_chars: int = 0
    projected_tool_result_chars: int = 0
    trajectory_compacted: bool = False
    compacted_source_units: int = 0
    compacted_tool_actions: int = 0
    original_trajectory_estimated_tokens: int = 0
    compacted_trajectory_estimated_tokens: int = 0
    recent_raw_units: int = 0
    recent_raw_estimated_tokens: int = 0
    trajectory_compaction_strategy: str = "Identity"
    working_set_retained: int | None = None
    working_set_evicted: int = 0
    working_set_obsolete: int = 0
    summary_indices: tuple[int, ...] | None = None


@dataclass(frozen=True)
class _UnitProjectionStats:
    projected_tool_results: int = 0
    compacted_tool_results: int = 0
    raw_tool_result_chars: int = 0
    projected_tool_result_chars: int = 0


class ContextBuilder:
    strategy = "FullHistory"

    def __init__(
        self,
        token_estimator: TokenEstimator | None = None,
        tool_result_projector: ToolResultProjector | None = None,
        trajectory_compactor: TrajectoryCompactor | None = None,
    ) -> None:
        self.token_estimator = (
            token_estimator
            if token_estimator is not None
            else ApproximateTokenEstimator()
        )
        self.tool_result_projector = (
            tool_result_projector
            if tool_result_projector is not None
            else DeterministicToolResultProjector()
        )
        self.trajectory_compactor = (
            trajectory_compactor
            if trajectory_compactor is not None
            else DeterministicToolTrajectoryCompactor()
        )

    def _prepare(
        self,
        history: Sequence[AgentItem],
    ) -> CompactedTrajectory:
        return self._compact(self._project(history))

    def _project(self, history: Sequence[AgentItem]) -> list[ModelContextUnit]:
        raw_units = _group_context_units(history)
        units, projection_stats = _project_context_units(
            raw_units,
            self.tool_result_projector,
        )
        costs = _estimate_units(units, self.token_estimator)
        return [
            ModelContextUnit(
                items=unit.items,
                estimated_tokens=cost,
                projected_tool_results=(
                    stats.projected_tool_results
                ),
                compacted_tool_results=(
                    stats.compacted_tool_results
                ),
                raw_tool_result_chars=(
                    stats.raw_tool_result_chars
                ),
                projected_tool_result_chars=(
                    stats.projected_tool_result_chars
                ),
            )
            for unit, cost, stats in zip(
                units,
                costs,
                projection_stats,
                strict=True,
            )
        ]

    def _compact(
        self,
        model_units: list[ModelContextUnit],
        cache: dict[int, tuple[ModelContextUnit, int]] | None = None,
    ) -> CompactedTrajectory:
        compactor = self.trajectory_compactor
        try:
            if cache is not None and type(compactor) is DeterministicToolTrajectoryCompactor:
                trajectory = compactor._compact(model_units, self.token_estimator, cache)
            else:
                trajectory = compactor.compact(model_units, self.token_estimator)
        except (ToolHistoryError, TrajectoryCompactionError) as exc:
            raise ContextCompileError(str(exc)) from exc

        _validate_compacted_trajectory(trajectory)
        return trajectory

    def compile(
        self,
        history: Sequence[AgentItem],
    ) -> CompiledContext:
        trajectory = self._prepare(history)

        return self._compile_prepared(trajectory)

    def compile_bounded(
        self,
        history: Sequence[AgentItem],
        max_estimated_tokens: int,
    ) -> CompiledContext:
        """Compile history with an additional hard atomic-unit budget."""
        return self._bound(self._prepare(history), max_estimated_tokens)

    def _bound(
        self, trajectory: CompactedTrajectory, max_estimated_tokens: int,
    ) -> CompiledContext:
        dynamic_budget = ContextBudget(max_estimated_tokens)
        normal_start, normal_budget = self._selection(trajectory)
        effective_budget = dynamic_budget.max_estimated_tokens
        if normal_budget is not None:
            effective_budget = min(effective_budget, normal_budget)

        start = _budgeted_start(
            trajectory.units,
            effective_budget,
            minimum_start=normal_start,
        )

        return _compiled_context(
            trajectory,
            start=start,
            strategy=self.strategy,
            history_token_budget=effective_budget,
        )

    def _compile_prepared(
        self,
        trajectory: CompactedTrajectory,
    ) -> CompiledContext:
        start, history_token_budget = self._selection(trajectory)
        return _compiled_context(
            trajectory,
            start=start,
            strategy=self.strategy,
            history_token_budget=history_token_budget,
        )

    def _selection(
        self,
        trajectory: CompactedTrajectory,
    ) -> tuple[int, int | None]:
        del trajectory
        return 0, None

    def build(
        self,
        history: list[AgentItem],
    ) -> list[AgentItem]:
        """Compatibility view over the canonical compile path."""
        return self.compile(history).items

    def estimate_tokens(
        self,
        items: Sequence[AgentItem],
    ) -> int:
        """Estimate and validate model-facing items with this compiler."""
        return _estimate_items(items, self.token_estimator)


class RecentContextBuilder(ContextBuilder):
    strategy = "Recent"

    def __init__(
        self,
        max_items: int = 20,
        token_estimator: TokenEstimator | None = None,
        tool_result_projector: ToolResultProjector | None = None,
        trajectory_compactor: TrajectoryCompactor | None = None,
    ) -> None:
        if max_items <= 0:
            raise ValueError(
                "max_items must be greater than 0"
            )

        super().__init__(
            token_estimator,
            tool_result_projector,
            trajectory_compactor,
        )
        self.max_items = max_items

    def _selection(
        self,
        trajectory: CompactedTrajectory,
    ) -> tuple[int, int | None]:
        units = trajectory.units
        total_items = sum(len(unit.items) for unit in units)

        if total_items <= self.max_items:
            start = 0
        else:
            start = len(units)
            included_items = 0

            while start > 0 and included_items < self.max_items:
                start -= 1
                included_items += len(units[start].items)

            while start > 0 and not _is_user_message(units[start]):
                start -= 1

        return start, None


class TokenBudgetContextBuilder(ContextBuilder):
    strategy = "TokenBudget"

    def __init__(
        self,
        budget: ContextBudget,
        token_estimator: TokenEstimator | None = None,
        tool_result_projector: ToolResultProjector | None = None,
        trajectory_compactor: TrajectoryCompactor | None = None,
    ) -> None:
        if trajectory_compactor is None:
            trajectory_compactor = default_compactor_for_history_budget(
                budget.max_estimated_tokens
            )

        super().__init__(
            token_estimator,
            tool_result_projector,
            trajectory_compactor,
        )
        self.budget = budget

    def _selection(
        self,
        trajectory: CompactedTrajectory,
    ) -> tuple[int, int | None]:
        return (
            _budgeted_start(
                trajectory.units,
                self.budget.max_estimated_tokens,
            ),
            self.budget.max_estimated_tokens,
        )


@dataclass(frozen=True)
class WorkingSet:
    active: frozenset[int]
    obsolete: frozenset[int]


class WorkingSetContextBuilder(TokenBudgetContextBuilder):
    """Select projected units by recency and relevance, then restore source order."""

    strategy = "WorkingSet"

    def __init__(
        self, budget: ContextBudget,
        select: Callable[[Sequence[ModelContextUnit]], WorkingSet],
        *, tool_result_projector: ToolResultProjector | None = None,
    ) -> None:
        super().__init__(budget, tool_result_projector=tool_result_projector,
                         trajectory_compactor=IdentityTrajectoryCompactor())
        self.select = select

    def _compile_prepared(self, trajectory: CompactedTrajectory) -> CompiledContext:
        return self._bound(trajectory, self.budget.max_estimated_tokens)

    def _bound(self, trajectory: CompactedTrajectory, max_estimated_tokens: int) -> CompiledContext:
        limit = min(ContextBudget(max_estimated_tokens).max_estimated_tokens,
                    self.budget.max_estimated_tokens)
        units = trajectory.units
        working = self.select(units)
        if units and units[-1].estimated_tokens > limit:
            raise ContextBudgetExceeded("Newest indivisible context unit exceeds history budget.")
        # Protect recent observations first, skipping obsolete versions. The
        # newest unit is mandatory even when larger than the recent allowance.
        remaining = limit
        kept = set()
        active_cost = sum(units[i].estimated_tokens for i in working.active)
        # Shrink the optional recent window when that saves a full working set.
        allowance = min(limit // 3, max(0, limit - active_cost))
        for i in reversed(range(len(units))):
            if i in working.obsolete and i != len(units) - 1:
                continue
            cost = units[i].estimated_tokens
            if kept and limit - remaining + cost > allowance:
                break
            kept.add(i)
            remaining -= cost
        recent_count = len(kept)
        recent_tokens = limit - remaining
        # Under pressure preserve the freshest observation, then maximize
        # whole-file coverage. Equal costs prefer more recent evidence.
        candidates = working.active - kept
        if candidates:
            freshest = max(working.active)
            for i in sorted(candidates, key=lambda i: (
                i != freshest, units[i].estimated_tokens, -i,
            )):
                if units[i].estimated_tokens <= remaining:
                    kept.add(i)
                    remaining -= units[i].estimated_tokens
        for i in reversed(range(len(units))):
            if i in kept or i in working.obsolete or i in working.active:
                continue
            if units[i].estimated_tokens <= remaining:
                kept.add(i)
                remaining -= units[i].estimated_tokens
            elif _is_user_message(units[i]):
                break
        selected = tuple(unit for i, unit in enumerate(units) if i in kept)
        compiled = _compiled_context(trajectory, start=0, strategy=self.strategy,
                                     history_token_budget=limit, selected_units=selected)
        compiled.recent_raw_units = recent_count
        compiled.recent_raw_estimated_tokens = recent_tokens
        compiled.working_set_retained = len(working.active & kept)
        compiled.working_set_evicted = len(working.active - kept)
        compiled.working_set_obsolete = len(working.obsolete - kept)
        # Only omitted, still-current observations are safe summary sources.
        compiled.summary_indices = tuple(sorted(working.active - kept))
        return compiled


class RunContext:
    """Reuse closed projected units within a run, reselecting the window each step.

    Agent preflights IDs across batches and appends only complete pairs after
    the initial user message. Custom builders keep their public compile hooks.
    """

    def __init__(self, builder: ContextBuilder, *, reuse_compaction: bool = True):
        self._cache: dict[int, tuple[ModelContextUnit, int]] | None = (
            {} if reuse_compaction and type(builder.token_estimator) is ApproximateTokenEstimator
            else None
        )
        self.builder = builder
        self.units: list[ModelContextUnit] = []
        self.trajectory: CompactedTrajectory | None = None

    def compile(self, history: list[AgentItem], cursor: int) -> CompiledContext:
        builder = self.builder
        builtins = (ContextBuilder, RecentContextBuilder, TokenBudgetContextBuilder,
                    WorkingSetContextBuilder)
        compactors = (DeterministicToolTrajectoryCompactor, IdentityTrajectoryCompactor)
        if type(builder) not in builtins or type(builder.trajectory_compactor) not in compactors:
            return builder.compile(history)
        if not cursor:
            self.units.clear()
            if self._cache is not None:
                self._cache.clear()
        if cursor < len(history):
            self.units.extend(builder._project(history[cursor:]))
        self.trajectory = builder._compact(self.units, self._cache)
        return builder._compile_prepared(self.trajectory)

    def bounded(self, history: list[AgentItem], limit: int) -> CompiledContext:
        if self.trajectory is None:
            return self.builder.compile_bounded(history, limit)
        return self.builder._bound(self.trajectory, limit)


def _budgeted_start(
    units: Sequence[ModelContextUnit],
    max_estimated_tokens: int,
    *,
    minimum_start: int = 0,
) -> int:
    start = len(units)
    estimated_tokens = 0

    while start > minimum_start:
        cost = units[start - 1].estimated_tokens

        if estimated_tokens + cost > max_estimated_tokens:
            if start == len(units):
                raise ContextBudgetExceeded(
                    "Newest indivisible context unit requires "
                    f"{cost} estimated history tokens, exceeding "
                    f"the budget of {max_estimated_tokens}."
                )
            break

        start -= 1
        estimated_tokens += cost

    return start


def _group_context_units(
    history: Sequence[AgentItem],
) -> list[ContextUnit]:
    units: list[ContextUnit] = []
    tool_items: list[ToolCall | ToolResult] = []

    for item in history:
        if isinstance(item, Message):
            if tool_items:
                units.extend(_tool_context_units(tool_items))
                tool_items = []

            units.append(ContextUnit(items=(item,)))
        else:
            tool_items.append(item)

    if tool_items:
        units.extend(_tool_context_units(tool_items))

    return units


def _tool_context_units(
    items: Sequence[ToolCall | ToolResult],
) -> list[ContextUnit]:
    """Split a validated span only where all preceding calls are closed.

    Flat AgentItems have no assistant-turn envelope. Independent closed pairs
    can be selected separately; overlapping calls and their results stay in
    one batch, in original order. Validate the whole span first so duplicate
    IDs and legacy name/order matching retain their existing semantics.
    """
    try:
        match_tool_interactions(items)
    except ToolHistoryError as exc:
        raise ContextCompileError(str(exc)) from exc

    units: list[ContextUnit] = []
    start = 0
    pending_calls = 0
    for index, item in enumerate(items):
        # The canonical matcher guarantees each result closes one earlier,
        # distinct call; no additional call-ID matching is needed here.
        pending_calls += 1 if isinstance(item, ToolCall) else -1
        if pending_calls == 0:
            units.append(ContextUnit(items=tuple(items[start:index + 1])))
            start = index + 1

    # Preserve existing support for an incomplete trailing batch. It remains
    # indivisible and is ineligible for complete-tool trajectory compaction.
    if start < len(items):
        units.append(ContextUnit(items=tuple(items[start:])))
    return units


def _estimate_units(
    units: Sequence[ContextUnit],
    token_estimator: TokenEstimator,
) -> list[int]:
    costs = []

    for unit in units:
        costs.append(_estimate_items(unit.items, token_estimator))

    return costs


def _estimate_items(
    items: Sequence[AgentItem],
    token_estimator: TokenEstimator,
) -> int:
    cost = token_estimator.estimate(items)

    if (
        not isinstance(cost, int)
        or isinstance(cost, bool)
        or cost < 0
    ):
        raise ContextCompileError(
            "TokenEstimator must return a non-negative integer."
        )

    return cost


def _project_context_units(
    units: Sequence[ContextUnit],
    projector: ToolResultProjector,
) -> tuple[list[ContextUnit], list[_UnitProjectionStats]]:
    projected_units = []
    unit_stats = []

    for unit in units:
        projected_items: list[AgentItem] = []
        projected_tool_results = 0
        compacted_tool_results = 0
        raw_tool_result_chars = 0
        projected_tool_result_chars = 0

        for item in unit.items:
            if not isinstance(item, ToolResult):
                projected_items.append(item)
                continue

            projection_input = ToolResult(
                name=item.name,
                content=item.content,
                call_id=item.call_id,
                is_error=item.is_error,
                exit_code=item.exit_code,
                confirmed_paths=item.confirmed_paths,
            )
            projected = projector.project(projection_input)
            _validate_projected_tool_result(item, projected)
            projected_items.append(projected)
            projected_tool_results += 1
            raw_tool_result_chars += len(item.content)
            projected_tool_result_chars += len(
                projected.content
            )

            if projected.content != item.content:
                compacted_tool_results += 1

        projected_units.append(
            ContextUnit(items=tuple(projected_items))
        )
        unit_stats.append(
            _UnitProjectionStats(
                projected_tool_results=projected_tool_results,
                compacted_tool_results=compacted_tool_results,
                raw_tool_result_chars=raw_tool_result_chars,
                projected_tool_result_chars=(
                    projected_tool_result_chars
                ),
            )
        )

    return projected_units, unit_stats


def _validate_projected_tool_result(
    raw: ToolResult,
    projected: ToolResult,
) -> None:
    if not isinstance(projected, ToolResult):
        raise ContextCompileError(
            "ToolResultProjector must return a ToolResult."
        )

    if (
        projected.name != raw.name
        or projected.call_id != raw.call_id
        or projected.is_error is not raw.is_error
        or projected.exit_code != raw.exit_code
        or projected.confirmed_paths != raw.confirmed_paths
    ):
        raise ContextCompileError(
            "ToolResultProjector must preserve name, call_id, "
            "and is_error."
        )

    if not isinstance(projected.content, str):
        raise ContextCompileError(
            "Projected ToolResult content must be text."
        )


def _compiled_context(
    trajectory: CompactedTrajectory,
    *,
    start: int,
    strategy: str,
    history_token_budget: int | None = None,
    selected_units: tuple[ModelContextUnit, ...] | None = None,
) -> CompiledContext:
    units = trajectory.units
    if selected_units is None:
        selected_units = units[start:]
    total_units = sum(unit.source_unit_count for unit in units)
    included_units = sum(
        unit.source_unit_count for unit in selected_units
    )

    return CompiledContext(
        items=[
            item
            for unit in selected_units
            for item in unit.items
        ],
        estimated_tokens=sum(
            unit.estimated_tokens for unit in selected_units
        ),
        total_units=total_units,
        included_units=included_units,
        dropped_units=total_units - included_units,
        strategy=strategy,
        projected_tool_results=sum(
            unit.projected_tool_results
            for unit in selected_units
        ),
        compacted_tool_results=sum(
            unit.compacted_tool_results
            for unit in selected_units
        ),
        raw_tool_result_chars=sum(
            unit.raw_tool_result_chars
            for unit in selected_units
        ),
        projected_tool_result_chars=sum(
            unit.projected_tool_result_chars
            for unit in selected_units
        ),
        history_token_budget=history_token_budget,
        trajectory_compacted=trajectory.trajectory_compacted,
        compacted_source_units=trajectory.compacted_source_units,
        compacted_tool_actions=trajectory.compacted_tool_actions,
        original_trajectory_estimated_tokens=(
            trajectory.original_estimated_tokens
        ),
        compacted_trajectory_estimated_tokens=(
            trajectory.compacted_estimated_tokens
        ),
        recent_raw_units=trajectory.recent_raw_units,
        recent_raw_estimated_tokens=(
            trajectory.recent_raw_estimated_tokens
        ),
        trajectory_compaction_strategy=trajectory.strategy,
    )


def _validate_compacted_trajectory(
    trajectory: CompactedTrajectory,
) -> None:
    if not isinstance(trajectory, CompactedTrajectory):
        raise ContextCompileError(
            "TrajectoryCompactor must return CompactedTrajectory."
        )

    if not isinstance(trajectory.units, tuple):
        raise ContextCompileError(
            "CompactedTrajectory units must be a tuple."
        )

    for unit in trajectory.units:
        if not isinstance(unit, ModelContextUnit):
            raise ContextCompileError(
                "CompactedTrajectory must contain ModelContextUnit "
                "values."
            )

        _validate_non_negative_integer(
            "ModelContextUnit estimated_tokens",
            unit.estimated_tokens,
        )

        if (
            not isinstance(unit.source_unit_count, int)
            or isinstance(unit.source_unit_count, bool)
            or unit.source_unit_count <= 0
        ):
            raise ContextCompileError(
                "ModelContextUnit source_unit_count must be a "
                "positive integer."
            )

        for name in (
            "projected_tool_results",
            "compacted_tool_results",
            "raw_tool_result_chars",
            "projected_tool_result_chars",
        ):
            _validate_non_negative_integer(
                f"ModelContextUnit {name}",
                getattr(unit, name),
            )

    for name in (
        "compacted_source_units",
        "compacted_tool_actions",
        "original_estimated_tokens",
        "compacted_estimated_tokens",
        "recent_raw_units",
        "recent_raw_estimated_tokens",
    ):
        _validate_non_negative_integer(
            f"CompactedTrajectory {name}",
            getattr(trajectory, name),
        )

    if not isinstance(trajectory.trajectory_compacted, bool):
        raise ContextCompileError(
            "CompactedTrajectory trajectory_compacted must be bool."
        )

    if not isinstance(trajectory.strategy, str) or not trajectory.strategy:
        raise ContextCompileError(
            "CompactedTrajectory strategy must be non-empty text."
        )

    actual_tokens = sum(
        unit.estimated_tokens for unit in trajectory.units
    )
    if actual_tokens != trajectory.compacted_estimated_tokens:
        raise ContextCompileError(
            "CompactedTrajectory token total does not match its units."
        )

    if trajectory.trajectory_compacted != (
        trajectory.compacted_source_units > 0
    ):
        raise ContextCompileError(
            "CompactedTrajectory compaction metrics are inconsistent."
        )


def _validate_non_negative_integer(name: str, value: int) -> None:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 0
    ):
        raise ContextCompileError(
            f"{name} must be a non-negative integer."
        )


def _is_user_message(unit: ContextUnit | ModelContextUnit) -> bool:
    return (
        len(unit.items) == 1
        and isinstance(unit.items[0], Message)
        and unit.items[0].role == "user"
    )


def _serialize_item(item: AgentItem) -> dict[str, object]:
    if isinstance(item, Message):
        return {
            "type": "message",
            "role": item.role,
            "content": item.content,
        }

    if isinstance(item, ToolCall):
        return {
            "type": "tool_call",
            "name": item.name,
            "arguments": item.arguments,
            "call_id": item.call_id,
        }

    return {
        "type": "tool_result",
        "name": item.name,
        "content": item.content,
        "call_id": item.call_id,
        "is_error": item.is_error,
    }
