from dataclasses import dataclass


@dataclass
class Message:
    role: str
    content: str


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, object]
    call_id: str | None = None


@dataclass
class ToolResult:
    name: str
    content: str
    call_id: str | None = None
    is_error: bool = False
    exit_code: int | None = None
    confirmed_paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.confirmed_paths, tuple) or not all(
            isinstance(path, str) and path for path in self.confirmed_paths
        ):
            raise ValueError("confirmed_paths must be a tuple of non-empty strings")
        if self.exit_code is not None and type(self.exit_code) is not int:
            raise ValueError("exit_code must be an integer or None")


AgentItem = Message | ToolCall | ToolResult