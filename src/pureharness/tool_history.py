from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass

from pureharness.messages import ToolCall, ToolResult


class ToolHistoryError(ValueError):
    """Raised when a raw tool execution group is structurally invalid."""


@dataclass(frozen=True)
class ToolInteraction:
    call: ToolCall
    result: ToolResult


def match_tool_interactions(
    items: Sequence[ToolCall | ToolResult],
) -> tuple[ToolInteraction, ...]:
    """Match results to earlier calls using the canonical history rules."""
    calls: list[ToolCall] = []
    # Insertion-ordered indexes preserve first compatible legacy matches.
    by_name: dict[str, OrderedDict[int, None]] = {}
    anonymous: dict[str, OrderedDict[int, None]] = {}
    by_id: dict[str, int] = {}
    call_ids: set[str] = set()
    interactions: list[ToolInteraction] = []

    for item in items:
        if isinstance(item, ToolCall):
            if item.call_id is not None:
                if item.call_id in call_ids:
                    raise ToolHistoryError(
                        "Tool history contains duplicate ToolCall "
                        f"call_id {item.call_id!r}."
                    )

                call_ids.add(item.call_id)

            index = len(calls)
            calls.append(item)
            by_name.setdefault(item.name, OrderedDict())[index] = None
            if item.call_id is None:
                anonymous.setdefault(item.name, OrderedDict())[index] = None
            else:
                by_id[item.call_id] = index
            continue

        if item.call_id is None:
            match = next(iter(by_name.get(item.name, {})), None)
        else:
            match = next(iter(anonymous.get(item.name, {})), None)
            exact = by_id.get(item.call_id)
            if exact is not None and calls[exact].name == item.name:
                if match is None or exact < match:
                    match = exact

        if match is None:
            raise ToolHistoryError(
                "ToolResult has no matching ToolCall in its "
                f"execution group: {item.name!r}."
            )

        call = calls[match]
        del by_name[call.name][match]
        if call.call_id is None:
            del anonymous[call.name][match]
        else:
            del by_id[call.call_id]
        interactions.append(
            ToolInteraction(
                call=calls[match],
                result=item,
            )
        )

    return tuple(interactions)
