from dataclasses import dataclass
from typing import Protocol

from pureharness.messages import AgentItem, Message, ToolCall, ToolResult
from pureharness.tools import Tool


ModelOutput = Message | list[ToolCall]


@dataclass(frozen=True)
class ModelUsage:
    """Optional provider observations for one response."""
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int | None = None

    def fields(self) -> dict[str, int]:
        return {k: v for k, v in vars(self).items() if type(v) is int and v >= 0}


class ModelError(RuntimeError):
    """Base failure raised by a model implementation."""


class ContextWindowExceededError(ModelError):
    """The provider rejected a request that exceeded its context window."""


class RecoverableModelError(ModelError):
    """A model failure that may be retried within the same request."""


class MalformedModelOutputError(RecoverableModelError):
    """Raised when provider output cannot form a valid ModelOutput."""


def validate_model_output(output: ModelOutput, history: list[AgentItem]) -> None:
    """Validate the whole response before dispatching any side effects."""
    if isinstance(output, Message):
        if output.role != "assistant" or not isinstance(output.content, str):
            raise MalformedModelOutputError("Expected an assistant message.")
        return
    if not isinstance(output, list) or not output:
        raise MalformedModelOutputError("Expected a non-empty tool batch.")
    seen = set()
    for item in reversed(history):
        if isinstance(item, Message):
            break
        if isinstance(item, ToolCall) and item.call_id is not None:
            seen.add(item.call_id)
    for call in output:
        if (not isinstance(call, ToolCall) or not isinstance(call.name, str)
                or not call.name or not isinstance(call.arguments, dict)):
            raise MalformedModelOutputError("Invalid tool call.")
        if call.call_id is not None:
            if not isinstance(call.call_id, str) or not call.call_id or call.call_id in seen:
                raise MalformedModelOutputError("Invalid or duplicate ToolCall call_id.")
            seen.add(call.call_id)


class Model(Protocol):
    def generate(
        self,
        messages: list[AgentItem],
        tools: list[Tool],
    ) -> ModelOutput:
        ...


class EchoModel:
    def generate(
        self,
        messages: list[AgentItem],
        tools: list[Tool],
    ) -> ModelOutput:
        last_message = messages[-1]

        if not isinstance(last_message, Message):
            raise ValueError("EchoModel expects a Message.")

        return Message(
            role="assistant",
            content=f"Echo: {last_message.content}",
        )


class AddModel:
    def generate(
        self,
        messages: list[AgentItem],
        tools: list[Tool],
    ) -> ModelOutput:
        last_message = messages[-1]

        if isinstance(last_message, ToolResult):
            return Message(
                role="assistant",
                content=f"The result is {last_message.content}",
            )

        return [
            ToolCall(
                name="add",
                arguments={
                    "a":12,
                    "b":17,
                },
                call_id="1",
            )
        ]
