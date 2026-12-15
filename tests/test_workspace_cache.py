import hashlib
import os

import pytest

import pureharness.command_workspace as tracking
from pureharness.command_workspace import CommandWorkspaceTracker
from pureharness.execution import CommandResult
from pureharness.workspace_files import ScanLimits, WorkspaceChanges


pytestmark = pytest.mark.skipif(
    os.open not in os.supports_dir_fd or os.scandir not in os.supports_fd,
    reason="requires descriptor-relative traversal",
)


class Backend:
    def __init__(self, change):
        self.change = change

    def execute(self, argv, *, cwd, timeout):
        self.change()
        return CommandResult(0, "", "")


def run(root, tracker, change=lambda: None):
    tracker.execute(Backend(change), root, ["test"], cwd=root, timeout=5)


@pytest.mark.parametrize("size", [True, -1, 1.0, 11])
def test_cache_bound(size):
    with pytest.raises(ValueError, match="cache_bytes"):
        CommandWorkspaceTracker(limits=ScanLimits(max_total_bytes=10), cache_bytes=size)


@pytest.mark.parametrize("budget,reused", [(0, 0), (2, 0), (3, 3), (6, 6)])
def test_reuse_keeps_byte_budget_and_gap_detection(tmp_path, budget, reused):
    for name in "abc":
        (tmp_path / name).write_bytes(b"abc")
    seen = []
    tracker = CommandWorkspaceTracker(seen.append, limits=ScanLimits(max_total_bytes=6),
                                      cache_bytes=budget)
    run(tmp_path, tracker)
    (tmp_path / "a").write_bytes(b"xyz")
    run(tmp_path, tracker)
    assert tracker.impact.gap_changed and tracker.impact.gap_unknown
    for obs in seen:
        assert obs.changes == WorkspaceChanges((), (), (), ("c",))
        assert obs.bytes_read == 12
        assert obs.reused_bytes == reused


@pytest.mark.parametrize("tail", [b"different", b"", b"longer than original"])
def test_late_mismatch_rehashes_prefix_even_with_restored_mtime(tmp_path, tail):
    prefix = b"x" * 65536
    path = tmp_path / "data"
    path.write_bytes(prefix + b"unchanged")
    stamp = path.stat().st_mtime_ns
    seen = []
    tracker = CommandWorkspaceTracker(seen.append, cache_bytes=100000)

    def edit():
        path.write_bytes(prefix + tail)
        os.utime(path, ns=(stamp, stamp))

    run(tmp_path, tracker, edit)
    assert seen[0].changes.modified == ("data",)
    assert seen[0].reused_bytes == 0
    assert tracker._previous.files[0].sha256 == hashlib.sha256(prefix + tail).hexdigest()


def test_cleanup_on_interrupt_and_missing_file(tmp_path, monkeypatch):
    path = tmp_path / "data"
    path.write_bytes(b"private")
    seen = []
    tracker = CommandWorkspaceTracker(seen.append, cache_bytes=100)
    caches = []
    capture = tracking.capture_workspace_files

    def observe(*args, **kwargs):
        caches.append(kwargs["_cache"])
        return capture(*args, **kwargs)

    def interrupt():
        assert "data" in caches[0].entries
        path.unlink()
        raise KeyboardInterrupt

    monkeypatch.setattr(tracking, "capture_workspace_files", observe)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, tracker, interrupt)
    assert seen[0].changes.deleted == ("data",)
    assert not caches[0].entries
    assert "private" not in repr(seen)


def test_cache_hit_still_requires_read_access(tmp_path, monkeypatch):
    (tmp_path / "data").write_bytes(b"data")
    seen = []
    tracker = CommandWorkspaceTracker(seen.append, cache_bytes=100)

    def denied(fd, size):
        raise PermissionError

    run(tmp_path, tracker, lambda: monkeypatch.setattr(os, "read", denied))
    assert seen[0].changes.unknown == ("data",)
    assert not tracker.impact.stable_paths
    assert seen[0].reused_bytes == 0


def test_short_read_after_matching_prefix_falls_back_to_full_digest(tmp_path, monkeypatch):
    data = b"x" * 65536 + b"tail"
    (tmp_path / "data").write_bytes(data)
    read = os.read
    seen = []
    tracker = CommandWorkspaceTracker(seen.append, cache_bytes=len(data))

    def short_read(fd, size):
        return read(fd, 1 if size < 65536 else size)

    run(tmp_path, tracker, lambda: monkeypatch.setattr(os, "read", short_read))
    assert seen[0].changes.unchanged
    assert seen[0].reused_bytes == 0
    assert seen[0].bytes_read == 2 * len(data)
