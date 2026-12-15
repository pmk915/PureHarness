"""Bounded, in-memory observations of regular files in a coding workspace."""

import hashlib
import os
import stat
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path

# The scope is fixed across captures. Never infer anything about excluded names.
_EXCLUDED = frozenset({
    ".git", ".venv", ".pytest_cache", ".mypy_cache", ".ruff_cache", "__pycache__",
    ".env",
})


@dataclass(frozen=True)
class ScanLimits:
    max_entries: int = 4096
    max_file_bytes: int = 4 * 1024 * 1024
    max_total_bytes: int = 32 * 1024 * 1024
    max_depth: int = 32

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_depth > 128:
            raise ValueError("max_depth cannot exceed 128")


@dataclass(frozen=True)
class FileFingerprint:
    path: str
    size: int
    sha256: str = field(repr=False)


@dataclass(frozen=True, order=True)
class ScanIssue:
    path: str
    reason: str


@dataclass(frozen=True)
class WorkspaceFiles:
    root_identity: tuple[int, int] = field(repr=False)
    files: tuple[FileFingerprint, ...]
    issues: tuple[ScanIssue, ...]
    bytes_read: int


@dataclass(frozen=True)
class WorkspaceChanges:
    created: tuple[str, ...]
    modified: tuple[str, ...]
    deleted: tuple[str, ...]
    unknown: tuple[str, ...]

    @property
    def unchanged(self) -> bool:
        """Only a fully observed comparison can establish unchanged content."""
        return not (self.created or self.modified or self.deleted or self.unknown)


def compare_workspace_files(before: WorkspaceFiles, after: WorkspaceFiles) -> WorkspaceChanges:
    """Compare captures without filesystem access. Unknown paths cover descendants."""
    if before.root_identity != after.root_identity:
        raise ValueError("Cannot compare different workspace roots")
    unknown = {issue.path for snapshot in (before, after) for issue in snapshot.issues}
    if not unknown and before.files == after.files:
        return WorkspaceChanges((), (), (), ())

    def known(snapshot: WorkspaceFiles) -> dict[str, FileFingerprint]:
        if not unknown:
            return {item.path: item for item in snapshot.files}
        return {
            item.path: item for item in snapshot.files
            if item.path not in unknown
            and not any(parent.as_posix() in unknown for parent in Path(item.path).parents)
        }

    old, new = known(before), known(after)
    return WorkspaceChanges(
        created=tuple(sorted(new.keys() - old.keys())),
        modified=tuple(sorted(p for p in old.keys() & new.keys() if old[p] != new[p])),
        deleted=tuple(sorted(old.keys() - new.keys())),
        unknown=tuple(sorted(unknown)),
    )


def _version(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


class _CommandCache:
    """Private to one command. Never attach raw blocks to a snapshot."""

    def __init__(self, budget: int) -> None:
        self.remaining = budget
        self.reused = 0
        self.entries: dict[str, tuple[list[bytes], FileFingerprint]] = {}


def capture_workspace_files(
    workspace: Path, limits: ScanLimits = ScanLimits(), *, _cache: _CommandCache | None = None,
) -> WorkspaceFiles:
    """Scan a trusted root on systems supporting descriptor-relative traversal.

    Opening an invalid root raises OSError. Child failures become scoped issues.
    No model, tool, command, listener or persistence layer participates.
    """
    if (
        os.open not in os.supports_dir_fd or os.scandir not in os.supports_fd
        or os.stat not in os.supports_dir_fd or os.stat not in os.supports_follow_symlinks
        or not all(hasattr(os, flag) for flag in ("O_NOFOLLOW", "O_DIRECTORY", "O_NONBLOCK"))
    ):
        raise NotImplementedError("Safe descriptor-relative scanning is unavailable")
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    files: list[FileFingerprint] = []
    issues: list[ScanIssue] = []
    remaining = limits.max_entries
    bytes_read = 0

    def fingerprint(fd: int, path: str, info: os.stat_result) -> None:
        nonlocal bytes_read
        if info.st_size > limits.max_file_bytes:
            issues.append(ScanIssue(path, "file_limit"))
            return
        if info.st_size > limits.max_total_bytes - bytes_read:
            issues.append(ScanIssue(path, "byte_limit"))
            return
        cached = _cache.entries.pop(path, None) if _cache is not None else None
        if cached and cached[1].size != info.st_size:
            cached = None
        store = _cache is not None and 0 < info.st_size <= _cache.remaining
        blocks: list[bytes] = []
        matched = 0
        digest = hashlib.sha256()
        left = info.st_size
        while left:
            requested = min(left, 65536)
            block = os.read(fd, requested)
            if not block:
                issues.append(ScanIssue(path, "unstable"))
                return
            bytes_read += len(block)
            left -= len(block)
            if cached:
                prior, _ = cached
                if prior[matched] == block:
                    matched += 1
                    continue
                # Rebuild the digest from the exact prefix on the first mismatch.
                for prefix in prior[:matched]:
                    digest.update(prefix)
                cached = None
            digest.update(block)
            if store:
                store = len(block) == requested
                blocks.append(block)
        if cached:
            _cache.reused += info.st_size
            files.append(cached[1])
            return
        item = FileFingerprint(path, info.st_size, digest.hexdigest())
        files.append(item)
        if store:
            _cache.entries[path] = (blocks, item)
            _cache.remaining -= info.st_size

    def visit(parent: int, name: str, path: str, depth: int) -> None:
        info = os.stat(name, dir_fd=parent, follow_symlinks=False)
        if info.st_dev != root_info.st_dev:
            issues.append(ScanIssue(path, "other_device"))
            return
        directory = stat.S_ISDIR(info.st_mode)
        if directory:
            if depth > limits.max_depth:
                issues.append(ScanIssue(path, "depth_limit"))
                return
            flags = directory_flags
        elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        else:
            issues.append(ScanIssue(path, "unsupported_entry"))
            return
        start = len(files)
        fd = os.open(name, flags, dir_fd=parent)
        try:
            if _version(os.fstat(fd)) != _version(info):
                issues.append(ScanIssue(path, "unstable"))
                return
            if directory:
                walk(fd, path, depth)
            else:
                fingerprint(fd, path, info)
            if _version(os.fstat(fd)) != _version(info):
                del files[start:]
                issues.append(ScanIssue(path, "unstable"))
        except OSError:
            del files[start:]
            raise
        finally:
            os.close(fd)

    def walk(fd: int, prefix: str, depth: int) -> None:
        nonlocal remaining
        with os.scandir(fd) as entries:
            names = [entry.name for entry in islice(entries, remaining + 1)]
        if len(names) > remaining:
            remaining = 0
            issues.append(ScanIssue(prefix or ".", "entry_limit"))
            return
        remaining -= len(names)
        start = len(files)
        names.sort()
        for name in names:
            if name in _EXCLUDED:
                continue
            path = f"{prefix}/{name}" if prefix else name
            try:
                visit(fd, name, path, depth + 1)
            except OSError:
                issues.append(ScanIssue(path, "io_error"))

        # A new entry need not change directory size or a coarse timestamp.
        # Check the names again, bounded even if the directory is growing.
        with os.scandir(fd) as entries:
            current = sorted(entry.name for entry in islice(entries, len(names) + 1))
        if names != current:
            del files[start:]
            issues.append(ScanIssue(prefix or ".", "unstable"))

    root = os.open(workspace, directory_flags)
    try:
        root_info = os.fstat(root)
        try:
            walk(root, "", 0)
            if _version(os.stat(workspace, follow_symlinks=False)) != _version(root_info):
                files.clear()
                issues.append(ScanIssue(".", "unstable"))
        except OSError:
            files.clear()
            issues.append(ScanIssue(".", "io_error"))
    finally:
        os.close(root)
    return WorkspaceFiles(
        (root_info.st_dev, root_info.st_ino), tuple(sorted(files, key=lambda f: f.path)),
        tuple(sorted(set(issues))), bytes_read,
    )
