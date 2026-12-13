from copy import deepcopy
from dataclasses import dataclass, field

from pureharness.messages import AgentItem, ToolCall, ToolResult


@dataclass
class Session:
    items: list[AgentItem] = field(
        default_factory=list
    )

    def append(
        self,
        item: AgentItem,
    ) -> None:
        self.items.append(item)

    def commit_pair(self, call: ToolCall, result: ToolResult) -> int:
        """Publish a closed tool interaction and return its rollback boundary."""
        if call.name != result.name or call.call_id != result.call_id:
            raise ValueError("Mismatched tool interaction")
        self.items.extend((call, result))
        return len(self.items)

    def refresh(self, history: list[AgentItem]) -> int:
        """Extend an isolated run snapshot, invalidating modified prefixes."""
        cursor = len(history)
        if self.items[:cursor] != history:
            history.clear()
            cursor = 0
        history.extend(deepcopy(self.items[cursor:]))
        return cursor

    def snapshot(
        self,
    ) -> list[AgentItem]:
        return deepcopy(self.items)
