"""Optional workspace evidence at the synchronous command boundary."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from pureharness.events import AgentEvent
from pureharness.execution import CommandResult, ExecutionBackend, ExecutionTimeoutError
from pureharness.verification import CommandEvidenceBuffer, CommandImpact
from pureharness.workspace_files import (
    ScanLimits,
    WorkspaceChanges,
    WorkspaceFiles,
    _CommandCache,
    capture_workspace_files,
    compare_workspace_files,
)


@dataclass(frozen=True)
class CommandWorkspaceEvidence:
    changes: WorkspaceChanges
    outcome: str
    exit_code: int | None
    bytes_read: int | None
    scan_seconds: float
    reused_bytes: int = 0


def _impact(
    previous: WorkspaceFiles | None, before: WorkspaceFiles, after: WorkspaceFiles,
    changes: WorkspaceChanges, returned: bool,
) -> CommandImpact:
    # A path hidden by an earlier scan issue can be absent from the diff.
    # Require positive matching file evidence on both sides.
    original = {item.path: item for item in before.files}
    stable = frozenset(f.path for f in after.files if original.get(f.path) == f)
    gap = None
    if previous is not None and previous.root_identity == before.root_identity:
        gap = compare_workspace_files(previous, before)
    return CommandImpact(
        stable_paths=stable,
        changed=bool(changes.created or changes.modified or changes.deleted),
        incomplete=bool(changes.unknown) or not returned,
        gap_changed=gap is not None and bool(gap.created or gap.modified or gap.deleted),
        gap_unknown=gap is None or bool(gap.unknown),
    )


class CommandWorkspaceTracker(CommandEvidenceBuffer):
    """Hold the previous bounded snapshot until the next command or run cleanup."""

    def __init__(
        self,
        observer: Callable[[CommandWorkspaceEvidence], None] | None = None,
        *,
        limits: ScanLimits = ScanLimits(),
        cache_bytes: int = 0,
    ) -> None:
        if type(cache_bytes) is not int or not 0 <= cache_bytes <= limits.max_total_bytes:
            raise ValueError("cache_bytes must be between zero and max_total_bytes")
        self.cache_bytes = cache_bytes
        self.limits = limits
        self.observer = observer
        self.reset_run_state()

    def reset_run_state(self) -> None:
        super().reset_run_state()
        self.observer_errors = 0
        self._previous: WorkspaceFiles | None = None
        self.impact = CommandImpact()

    def cleanup_run_state(self) -> None:
        super().cleanup_run_state()
        self._previous = None
        self.impact = CommandImpact()

    def _capture(self, workspace: Path, cache: _CommandCache | None) -> WorkspaceFiles | None:
        try:
            if cache is not None:
                return capture_workspace_files(workspace, self.limits, _cache=cache)
            return capture_workspace_files(workspace, self.limits)
        except Exception:
            # A missing root or unavailable scanner must not change tool behavior.
            return None

    def execute(
        self, backend: ExecutionBackend, workspace: Path, argv: list[str], *,
        cwd: Path, timeout: float,
    ) -> CommandResult:
        self.impact = CommandImpact()
        start = perf_counter()
        cache = _CommandCache(self.cache_bytes) if self.cache_bytes else None
        before = self._capture(workspace, cache)
        if cache is not None:
            cache.remaining = 0
        elapsed = perf_counter() - start
        outcome = "error"
        code = None
        try:
            result = backend.execute(argv, cwd=cwd, timeout=timeout)
            code = result.exit_code
            outcome = "returned"
            return result
        except ExecutionTimeoutError:
            outcome = "timeout"
            raise
        except KeyboardInterrupt:
            outcome = "interrupted"
            raise
        finally:
            start = perf_counter()
            try:
                after = self._capture(workspace, cache)
            finally:
                if cache is not None:
                    cache.entries.clear()
            changes = WorkspaceChanges((), (), (), (".",))
            size = None
            if before is not None and after is not None:
                size = before.bytes_read + after.bytes_read
                try:
                    changes = compare_workspace_files(before, after)
                    self.impact = _impact(self._previous, before, after, changes, outcome == "returned")
                except Exception:
                    # Different root identities cannot establish any file changes.
                    self.impact = CommandImpact()
            self._previous = after
            elapsed += perf_counter() - start
            self._pending_event = AgentEvent(type="command_workspace_observed", data={
                "outcome": outcome, "exit_code": code,
                "created_count": len(changes.created),
                "modified_count": len(changes.modified),
                "deleted_count": len(changes.deleted),
                "unknown_count": len(changes.unknown),
                "scan_bytes": size, "scan_seconds": elapsed,
            })
            if self.observer is not None:
                try:
                    self.observer(CommandWorkspaceEvidence(
                        changes, outcome, code, size, elapsed, cache.reused if cache else 0,
                    ))
                except Exception:
                    self.observer_errors += 1
