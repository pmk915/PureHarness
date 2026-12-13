"""Identify current file observations from structured coding calls only."""

from collections.abc import Sequence
from pathlib import PurePosixPath

from pureharness.context import WorkingSet
from pureharness.messages import Message, ToolCall, ToolResult
from pureharness.trajectory_compaction import ModelContextUnit


def coding_working_set(units: Sequence[ModelContextUnit]) -> WorkingSet:
    """Index whole-file reads. Never resolve paths or inspect the live workspace."""
    current: dict[str, int] = {}
    obsolete = set()
    for index, unit in enumerate(units):
        if isinstance(unit.items[0], Message):
            if unit.items[0].role == "user":
                obsolete.update(current.values())
                current.clear()
            continue
        if (len(unit.items) != 2 or not isinstance(unit.items[0], ToolCall)
                or not isinstance(unit.items[1], ToolResult)):
            # Overlapping batches remain indivisible, with unknown effects.
            obsolete.update(current.values())
            current.clear()
            continue
        call, result = unit.items
        if call.name in {"list_files", "find_files", "search_text", "read_file_range",
                         "git_status", "git_diff"}:
            continue
        if call.name == "run_command" and not result.is_error:
            for key in current.keys() - set(result.confirmed_paths):
                obsolete.add(current.pop(key))
            continue
        path = call.arguments.get("path")
        if (call.name not in {"read_file", "write_file", "apply_patch"}
                or not isinstance(path, str) or not path
                or ".." in PurePosixPath(path).parts or PurePosixPath(path).is_absolute()):
            # A command or unknown tool can change any file, even on failure.
            obsolete.update(current.values())
            current.clear()
            continue
        key = str(PurePosixPath(path))
        if key in current:
            obsolete.add(current.pop(key))
        if call.name == "read_file" and not result.is_error:
            current[key] = index
    return WorkingSet(frozenset(current.values()), frozenset(obsolete))
