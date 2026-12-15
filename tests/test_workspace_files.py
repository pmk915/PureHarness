import hashlib
import os
import shutil
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from pureharness.execution import LocalExecutionBackend
from pureharness.workspace_files import (
    ScanIssue, ScanLimits, WorkspaceChanges, capture_workspace_files, compare_workspace_files,
)

pytestmark = pytest.mark.skipif(os.open not in os.supports_dir_fd or os.scandir not in os.supports_fd,
                                reason="requires descriptor-relative traversal")


def test_raw_content_changes_are_ordered_immutable_and_replayable(tmp_path):
    nested = tmp_path / "src"
    nested.mkdir()
    file = nested / "a"
    file.write_bytes(b"x\r\n")
    stamp = file.stat().st_mtime_ns
    (tmp_path / "remove").touch()
    (tmp_path / "same").write_bytes(b"original")
    before = capture_workspace_files(tmp_path)
    assert before.files[-1].sha256 == hashlib.sha256(b"x\r\n").hexdigest()
    assert "original" not in repr(before)
    assert str(tmp_path) not in repr(before)
    assert before.files[-1].sha256 not in repr(before)
    with pytest.raises(FrozenInstanceError):
        before.files[-1].size = 0
    file.write_bytes(b"x\x00\n")
    os.utime(file, ns=(stamp, stamp))
    (tmp_path / "remove").unlink()
    (tmp_path / "same").touch()
    (tmp_path / "z").write_bytes(b"\xff")
    (nested / "b").touch()
    after = capture_workspace_files(tmp_path)
    shutil.rmtree(nested)
    assert compare_workspace_files(before, after) == WorkspaceChanges(
        ("src/b", "z"), ("src/a",), ("remove",), (),
    )


def test_identical_bytes_and_excluded_names(tmp_path):
    path = tmp_path / "file"
    path.write_text("hello")
    before = capture_workspace_files(tmp_path)
    path.unlink()
    path.write_text("hello")
    (tmp_path / ".env").write_text("private")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("private")
    after = capture_workspace_files(tmp_path)
    assert after.bytes_read == 5
    assert compare_workspace_files(before, after).unchanged


def test_unsupported_entries_never_follow_or_claim_deletion(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    folder = root / "folder"
    folder.mkdir()
    (folder / "item").write_text("before")
    before = capture_workspace_files(root)
    folder.rename(tmp_path / "outside")
    folder.symlink_to(tmp_path / "outside", target_is_directory=True)
    (root / "link").symlink_to(folder / "item")
    os.link(folder / "item", root / "hardlink")
    os.mkfifo(root / "pipe")
    after = capture_workspace_files(root)
    assert after.bytes_read == 0
    delta = compare_workspace_files(before, after)
    assert delta.unknown == ("folder", "hardlink", "link", "pipe")
    assert not delta.deleted and not delta.unchanged
    assert not compare_workspace_files(after, before).created


def test_budget_preserves_known_changes_and_avoids_false_absence(tmp_path):
    for name in ("c", "b", "a"):
        (tmp_path / name).write_bytes(b"12")
    before = capture_workspace_files(tmp_path)
    (tmp_path / "a").write_bytes(b"34")
    (tmp_path / "b").write_bytes(b"123")
    limited = capture_workspace_files(tmp_path, ScanLimits(max_file_bytes=2, max_total_bytes=3))
    assert limited.bytes_read == 2
    assert limited.issues == (ScanIssue("b", "file_limit"), ScanIssue("c", "byte_limit"))
    assert compare_workspace_files(before, limited) == WorkspaceChanges(
        (), ("a",), (), ("b", "c"),
    )
    truncated = capture_workspace_files(tmp_path, ScanLimits(max_entries=2))
    assert truncated.issues == (ScanIssue(".", "entry_limit"),)
    assert compare_workspace_files(before, truncated) == WorkspaceChanges((), (), (), (".",))


def test_depth_and_io_errors_are_scoped(tmp_path, monkeypatch):
    (tmp_path / "first" / "second").mkdir(parents=True)
    (tmp_path / "first/second/nested").touch()
    (tmp_path / "unreadable").write_text("text")
    before = capture_workspace_files(tmp_path)

    def denied(fd, size):
        raise PermissionError("private")

    monkeypatch.setattr(os, "read", denied)
    after = capture_workspace_files(tmp_path, ScanLimits(max_depth=1))
    assert after.issues == (ScanIssue("first/second", "depth_limit"),
                            ScanIssue("unreadable", "io_error"))
    assert not compare_workspace_files(before, after).deleted


def test_concurrent_growth_is_bounded_and_unknown(tmp_path, monkeypatch):
    path = tmp_path / "changing"
    path.write_bytes(b"1234")
    read = os.read

    def grow(fd, size):
        with path.open("ab") as stream:
            stream.write(b"extra")
        return read(fd, size)

    monkeypatch.setattr(os, "read", grow)
    snapshot = capture_workspace_files(tmp_path, ScanLimits(max_total_bytes=4))
    assert snapshot.bytes_read == 4
    assert snapshot.files == ()
    assert snapshot.issues == (ScanIssue("changing", "unstable"),)


def test_different_roots_and_symlink_root_rejected(tmp_path):
    root = tmp_path / "folder"
    root.mkdir()
    alias = tmp_path / "link"
    alias.symlink_to(root, target_is_directory=True)
    with pytest.raises(OSError):
        capture_workspace_files(alias)
    with pytest.raises(ValueError, match="different workspace"):
        compare_workspace_files(capture_workspace_files(root), capture_workspace_files(tmp_path))


@pytest.mark.parametrize("kwargs", [
    {"max_entries": False}, {"max_total_bytes": 0}, {"max_depth": 129},
    {"max_file_bytes": -1}, {"max_depth": 1.5},
])
def test_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        ScanLimits(**kwargs)


def test_m31_command_only_drift_from_verified_content(tmp_path):
    fixture = Path("benchmarks/v2/tasks/release_channel/workspace")
    root = shutil.copytree(fixture, tmp_path / "copy")
    active = root / "active.txt"
    active.write_text("stable\n")
    verified = capture_workspace_files(root)
    backend = LocalExecutionBackend()
    assert backend.execute([sys.executable, "check.py"], cwd=root, timeout=5).exit_code == 0
    assert compare_workspace_files(verified, capture_workspace_files(root)).unchanged
    command = [sys.executable, "-c", "from pathlib import Path; Path('active.txt').write_text('preview')"]
    assert backend.execute(command, cwd=root, timeout=5).exit_code == 0
    assert compare_workspace_files(verified, capture_workspace_files(root)).modified == ("active.txt",)


def test_directory_change_discards_only_affected_subtree(tmp_path, monkeypatch):
    folder = tmp_path / "sub"
    folder.mkdir()
    (folder / "a").write_bytes(b"x")
    (tmp_path / "other").touch()
    before = capture_workspace_files(tmp_path)
    read = os.read

    def add_entry(fd, size):
        (folder / "new").touch()
        return read(fd, size)

    monkeypatch.setattr(os, "read", add_entry)
    after = capture_workspace_files(tmp_path)
    assert [item.path for item in after.files] == ["other"]
    assert after.issues == (ScanIssue("sub", "unstable"),)
    assert compare_workspace_files(before, after) == WorkspaceChanges((), (), (), ("sub",))


def test_chunked_hash_and_newline_changes(tmp_path):
    path = tmp_path / "data"
    data = b"a" * 65536 + b"\r\n"
    path.write_bytes(data)
    before = capture_workspace_files(tmp_path, ScanLimits(max_total_bytes=len(data)))
    assert before.files[0].sha256 == hashlib.sha256(data).hexdigest()
    path.write_bytes(data.replace(b"\r\n", b"\n"))
    assert compare_workspace_files(before, capture_workspace_files(tmp_path)).modified == ("data",)
