from dataclasses import dataclass
from enum import Enum

from pureharness.events import ToolEventBuffer


@dataclass(frozen=True)
class CommandImpact:
    """Run-local facts for working-set confirmation and verification freshness."""

    stable_paths: frozenset[str] = frozenset()
    changed: bool = False
    incomplete: bool = True
    gap_changed: bool = False
    gap_unknown: bool = True


class CommandEvidenceBuffer(ToolEventBuffer):
    """Typed per-call evidence shared independently of the scan implementation."""

    impact = CommandImpact()

    def take_impact(self) -> CommandImpact:
        # Working-set confirmation has already read the path filter.
        impact, self.impact = self.impact, CommandImpact()
        return impact


class CommandPurpose(str, Enum):
    GENERAL = "general"
    VERIFICATION = "verification"


class VerificationOutcome(str, Enum):
    EXIT_ZERO = "exit_zero"
    EXIT_NONZERO = "exit_nonzero"
    TOOL_ERROR = "tool_error"


@dataclass(frozen=True)
class CommandToolObservation:
    purpose: CommandPurpose
    exit_code: int
    content: str

    def __post_init__(self) -> None:
        if not isinstance(self.purpose, CommandPurpose):
            raise ValueError("purpose must be CommandPurpose")
        if not isinstance(self.exit_code, int) or isinstance(
            self.exit_code,
            bool,
        ):
            raise ValueError("exit_code must be an integer")
        if not isinstance(self.content, str):
            raise ValueError("content must be text")

    def __str__(self) -> str:
        return self.content
