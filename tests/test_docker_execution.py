import json
import subprocess
import uuid

from pathlib import Path

import pytest

import pureharness.execution as execution_module
from pureharness.coding_tools import create_coding_tools
from pureharness.execution import (
    DEFAULT_DOCKER_IMAGE,
    DockerExecutionBackend,
    ExecutionError,
    ExecutionTimeoutError,
)


def _backend(workspace: Path) -> DockerExecutionBackend:
    return DockerExecutionBackend(
        workspace,
        user_id=1000,
        group_id=1000,
    )


def test_docker_backend_builds_constrained_invocation(
    tmp_path,
    monkeypatch,
):
    nested = tmp_path / "nested"
    nested.mkdir()
    calls = []

    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(
            argv,
            0,
            stdout="application output",
            stderr="application error",
        )

    monkeypatch.setenv(
        "PUREHARNESS_TEST_SECRET",
        "do-not-expose",
    )
    monkeypatch.setattr(
        execution_module.subprocess,
        "run",
        fake_run,
    )
    backend = DockerExecutionBackend(
        tmp_path,
        memory_limit="768m",
        cpu_limit=1.5,
        pids_limit=64,
        user_id=1234,
        group_id=5678,
    )

    result = backend.execute(
        ["python", "-c", "print('hello')"],
        cwd=nested,
        timeout=7.0,
    )

    assert result.exit_code == 0
    assert result.stdout == "application output"
    assert result.stderr == "application error"
    assert len(calls) == 1

    docker_argv, kwargs = calls[0]
    assert docker_argv[:3] == ["docker", "run", "--rm"]
    assert "--pull" in docker_argv
    assert docker_argv[docker_argv.index("--pull") + 1] == "never"
    assert docker_argv[docker_argv.index("--network") + 1] == "none"
    assert "--read-only" in docker_argv
    assert docker_argv[docker_argv.index("--cap-drop") + 1] == "ALL"
    assert (
        docker_argv[docker_argv.index("--security-opt") + 1]
        == "no-new-privileges:true"
    )
    assert docker_argv[docker_argv.index("--memory") + 1] == "768m"
    assert docker_argv[docker_argv.index("--cpus") + 1] == "1.5"
    assert docker_argv[docker_argv.index("--pids-limit") + 1] == "64"
    assert docker_argv[docker_argv.index("--user") + 1] == "1234:5678"
    assert (
        docker_argv[docker_argv.index("--tmpfs") + 1]
        == "/tmp:rw,nosuid,nodev,noexec,size=64m,mode=1777"
    )
    assert docker_argv.count("--mount") == 1
    assert docker_argv[docker_argv.index("--mount") + 1] == (
        f"type=bind,source={tmp_path.resolve()},target=/workspace"
    )
    assert (
        docker_argv[docker_argv.index("--workdir") + 1]
        == "/workspace/nested"
    )
    assert "HOME=/tmp" in docker_argv
    assert "TMPDIR=/tmp" in docker_argv
    assert "LANG=C.UTF-8" in docker_argv
    assert "PYTHONDONTWRITEBYTECODE=1" in docker_argv
    assert "do-not-expose" not in docker_argv
    assert "/var/run/docker.sock" not in " ".join(docker_argv)
    assert "--privileged" not in docker_argv
    assert "--network=host" not in docker_argv
    assert docker_argv[-4:] == [
        DEFAULT_DOCKER_IMAGE,
        "python",
        "-c",
        "print('hello')",
    ]
    assert kwargs == {
        "capture_output": True,
        "text": True,
        "timeout": 7.0,
        "check": False,
    }


def test_docker_backend_maps_workspace_root(
    tmp_path,
    monkeypatch,
):
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(
        execution_module.subprocess,
        "run",
        fake_run,
    )

    _backend(tmp_path).execute(
        ["python", "--version"],
        cwd=tmp_path,
        timeout=5.0,
    )

    docker_argv = calls[0]
    assert (
        docker_argv[docker_argv.index("--workdir") + 1]
        == "/workspace"
    )


def test_docker_backend_resolves_workspace_symlink(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    workspace_link = tmp_path / "workspace-link"
    workspace_link.symlink_to(
        workspace,
        target_is_directory=True,
    )

    backend = _backend(workspace_link)

    assert backend.workspace == workspace.resolve()


def test_docker_backend_never_uses_root_identity(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(execution_module.os, "getuid", lambda: 0)
    monkeypatch.setattr(execution_module.os, "getgid", lambda: 0)

    backend = DockerExecutionBackend(tmp_path)

    assert backend.user_id == 65534
    assert backend.group_id == 65534


@pytest.mark.parametrize("escape_kind", ["outside", "symlink"])
def test_docker_backend_rejects_cwd_escape(
    tmp_path,
    escape_kind,
):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    if escape_kind == "symlink":
        cwd = workspace / "escape"
        cwd.symlink_to(
            outside,
            target_is_directory=True,
        )
    else:
        cwd = outside

    with pytest.raises(
        ExecutionError,
        match="Docker cwd escapes workspace",
    ):
        _backend(workspace).execute(
            ["python", "--version"],
            cwd=cwd,
            timeout=5.0,
        )


def test_docker_backend_returns_normal_nonzero_result(
    tmp_path,
    monkeypatch,
):
    def fake_run(argv, **kwargs):
        return subprocess.CompletedProcess(
            argv,
            1,
            stdout="test output",
            stderr="test failure",
        )

    monkeypatch.setattr(
        execution_module.subprocess,
        "run",
        fake_run,
    )

    result = _backend(tmp_path).execute(
        ["python", "-m", "pytest"],
        cwd=tmp_path,
        timeout=5.0,
    )

    assert result.exit_code == 1
    assert result.stdout == "test output"
    assert result.stderr == "test failure"


def test_docker_backend_preserves_successful_application_stderr(
    tmp_path,
    monkeypatch,
):
    application_stderr = "Error response from daemon is application text"

    def fake_run(argv, **kwargs):
        return subprocess.CompletedProcess(
            argv,
            0,
            stdout="",
            stderr=application_stderr,
        )

    monkeypatch.setattr(
        execution_module.subprocess,
        "run",
        fake_run,
    )

    result = _backend(tmp_path).execute(
        ["python", "application.py"],
        cwd=tmp_path,
        timeout=5.0,
    )

    assert result.exit_code == 0
    assert result.stderr == application_stderr


@pytest.mark.parametrize(
    "return_code, stderr",
    [
        (125, "docker: Error response from daemon: image missing"),
        (1, "Cannot connect to the Docker daemon"),
    ],
)
def test_docker_backend_reports_infrastructure_failure(
    tmp_path,
    monkeypatch,
    return_code,
    stderr,
):
    def fake_run(argv, **kwargs):
        return subprocess.CompletedProcess(
            argv,
            return_code,
            stdout="",
            stderr=stderr,
        )

    monkeypatch.setattr(
        execution_module.subprocess,
        "run",
        fake_run,
    )

    with pytest.raises(
        ExecutionError,
        match="Docker execution infrastructure failed",
    ):
        _backend(tmp_path).execute(
            ["python", "--version"],
            cwd=tmp_path,
            timeout=5.0,
        )


def test_docker_backend_reports_missing_cli(
    tmp_path,
    monkeypatch,
):
    def missing_cli(argv, **kwargs):
        raise FileNotFoundError("docker not found")

    monkeypatch.setattr(
        execution_module.subprocess,
        "run",
        missing_cli,
    )

    with pytest.raises(
        ExecutionError,
        match="Could not start Docker execution",
    ):
        _backend(tmp_path).execute(
            ["python", "--version"],
            cwd=tmp_path,
            timeout=5.0,
        )


def test_docker_backend_timeout_forces_container_cleanup(
    tmp_path,
    monkeypatch,
):
    calls = []

    class FixedUuid:
        hex = "fixed-container-id"

    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))

        if argv[1] == "run":
            raise subprocess.TimeoutExpired(
                argv,
                kwargs["timeout"],
            )

        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(
        execution_module.uuid,
        "uuid4",
        lambda: FixedUuid(),
    )
    monkeypatch.setattr(
        execution_module.subprocess,
        "run",
        fake_run,
    )

    with pytest.raises(
        ExecutionTimeoutError,
        match="Docker command timed out",
    ):
        _backend(tmp_path).execute(
            ["python", "-c", "import time; time.sleep(5)"],
            cwd=tmp_path,
            timeout=0.01,
        )

    assert len(calls) == 2
    assert calls[1][0] == [
        "docker",
        "rm",
        "--force",
        "pureharness-fixed-container-id",
    ]


def _docker_integration_skip_reason() -> str | None:
    try:
        version = subprocess.run(
            [
                "docker",
                "version",
                "--format",
                "{{.Server.Version}}",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"Docker is unavailable: {exc}"

    if version.returncode != 0:
        return "Docker daemon is unavailable"

    try:
        image = subprocess.run(
            [
                "docker",
                "image",
                "inspect",
                DEFAULT_DOCKER_IMAGE,
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"Docker image inspection is unavailable: {exc}"

    if image.returncode != 0:
        return (
            "Docker integration image is not installed locally: "
            f"{DEFAULT_DOCKER_IMAGE}"
        )

    return None


@pytest.fixture(scope="module")
def docker_integration_image():
    skip_reason = _docker_integration_skip_reason()

    if skip_reason is not None:
        pytest.skip(skip_reason)

    return DEFAULT_DOCKER_IMAGE


def test_docker_integration_security_and_workspace(
    tmp_path,
    monkeypatch,
    docker_integration_image,
):
    (tmp_path / "visible.txt").write_text(
        "visible",
        encoding="utf-8",
    )
    monkeypatch.setenv(
        "PUREHARNESS_TEST_SECRET",
        "do-not-expose",
    )
    script = """
import json
import os
import socket
from pathlib import Path

root_write_failed = False
try:
    Path("/pureharness-root-write-test").write_text("blocked")
except OSError:
    root_write_failed = True

Path("/tmp/pureharness-test").write_text("temporary")
Path("workspace-output.txt").write_text("from container")

print(json.dumps({
    "uid": os.geteuid(),
    "secret": os.environ.get("PUREHARNESS_TEST_SECRET"),
    "interfaces": [name for _, name in socket.if_nameindex()],
    "workspace_input": Path("visible.txt").read_text(),
    "root_write_failed": root_write_failed,
    "tmp_writable": Path("/tmp/pureharness-test").read_text() == "temporary",
}))
"""
    backend = DockerExecutionBackend(
        tmp_path,
        image=docker_integration_image,
    )

    result = backend.execute(
        ["python", "-c", script],
        cwd=tmp_path,
        timeout=10.0,
    )

    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["uid"] != 0
    assert data["secret"] is None
    assert data["interfaces"] == ["lo"]
    assert data["workspace_input"] == "visible"
    assert data["root_write_failed"] is True
    assert data["tmp_writable"] is True
    assert (tmp_path / "workspace-output.txt").read_text(
        encoding="utf-8"
    ) == "from container"


def test_docker_integration_git_tools(
    tmp_path,
    docker_integration_image,
):
    subprocess.run(
        ["git", "init", "--quiet"],
        cwd=tmp_path,
        check=True,
    )
    target = tmp_path / "example.py"
    target.write_text("value = 1\n", encoding="utf-8")
    subprocess.run(
        ["git", "add", "example.py"],
        cwd=tmp_path,
        check=True,
    )
    target.write_text("value = 2\n", encoding="utf-8")
    backend = DockerExecutionBackend(
        tmp_path,
        image=docker_integration_image,
    )
    tools = {
        tool.name: tool
        for tool in create_coding_tools(
            tmp_path,
            execution_backend=backend,
        )
    }

    status = tools["git_status"].execute({})
    diff = tools["git_diff"].execute(
        {"path": "example.py"}
    )

    assert "example.py" in status
    assert "-value = 1" in diff
    assert "+value = 2" in diff


def test_docker_integration_timeout_cleanup(
    tmp_path,
    monkeypatch,
    docker_integration_image,
):
    container_suffix = uuid.uuid4().hex

    class FixedUuid:
        hex = container_suffix

    monkeypatch.setattr(
        execution_module.uuid,
        "uuid4",
        lambda: FixedUuid(),
    )
    backend = DockerExecutionBackend(
        tmp_path,
        image=docker_integration_image,
    )

    with pytest.raises(
        ExecutionTimeoutError,
        match="Docker command timed out",
    ):
        backend.execute(
            ["python", "-c", "import time; time.sleep(5)"],
            cwd=tmp_path,
            timeout=0.5,
        )

    inspect = subprocess.run(
        [
            "docker",
            "container",
            "inspect",
            f"pureharness-{container_suffix}",
        ],
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
    )
    assert inspect.returncode != 0


def test_docker_integration_fresh_verification_after_repair(tmp_path, docker_integration_image):
    from pureharness.agent import Agent
    from pureharness.completion import FreshVerificationPolicy
    from pureharness.messages import Message, ToolCall
    from pureharness.tool_executor import ToolExecutor
    from pureharness.tools import ToolRegistry
    from pureharness.workspace_discipline import WorkspaceDiscipline

    (tmp_path / "value.txt").write_text("broken")
    (tmp_path / "check.py").write_text(
        "from pathlib import Path\nassert Path('value.txt').read_text() == 'fixed'\n"
    )
    check = {"argv": ["python3", "check.py"], "purpose": "verification"}

    class Script:
        def __init__(self):
            self.requests = []
            self.outputs = iter([
                [
                    ToolCall("read_file", {"path": "value.txt"}, "read"),
                    ToolCall("run_command", check, "before"),
                    ToolCall("apply_patch", {
                        "path": "value.txt", "old_text": "broken", "new_text": "fixed",
                    }, "edit"),
                ],
                Message("assistant", "candidate"),
                [ToolCall("run_command", check, "after")],
                Message("assistant", "checked"),
            ])

        def generate(self, messages, tools):
            self.requests.append((messages, tools))
            return next(self.outputs)

    backend = DockerExecutionBackend(tmp_path, image=docker_integration_image)
    registry = ToolRegistry()
    for tool in create_coding_tools(tmp_path, execution_backend=backend):
        registry.register(tool)
    model = Script()
    agent = Agent(
        model, tools=registry, max_steps=4, completion_policy=FreshVerificationPolicy(),
        tool_executor=ToolExecutor(registry, precondition=WorkspaceDiscipline(tmp_path)),
    )
    assert agent.run("repair and verify") == "checked"
    assert agent.coding_evidence_snapshot.verification_exit_nonzero == 1
    assert agent.coding_evidence_snapshot.verification_exit_zero == 1
    assert agent.coding_evidence_snapshot.completion_evidence_state.value == "exit_zero"
    assert "Completion Recheck" in str(model.requests[2][0])
    assert not model.requests[3][1]
    assert agent.completion_rechecks_used == 1


@pytest.mark.parametrize("fresh", [False, True])
def test_docker_stale_probe_uses_live_continuation_only_after_recheck(
    fresh, docker_integration_image,
):
    from pureharness.messages import Message, ToolCall
    from scripts.m3033 import probe

    class Continuation:
        attempts = 0

        def generate(self, messages, tools):
            self.attempts += 1
            if self.attempts == 1:
                assert "Completion Recheck" in str(messages)
                return [ToolCall("run_command", {
                    "argv": ["python3", "-c", "from calculator import add; assert add(2,3)==5"],
                    "purpose": "verification",
                }, "after")]
            return Message("assistant", "verified")

    result = probe(fresh, Continuation())
    assert result["end_reason"] == "completed"
    assert result["oracle_exit_code"] == 0
    assert result["timeline"][1]["exit_code"] == 1
    assert result["successful_edit_calls"] == 1
    assert result["live"]["attempts"] == (2 if fresh else 0)
    assert result["marked_checks_since_last_edit"] == int(fresh)
    assert result["last_marked_check"] == ("zero" if fresh else "nonzero")


def test_docker_workspace_tracking_observes_bind_mount_after_nonzero(tmp_path, docker_integration_image):
    from pureharness.cli import main
    from pureharness.messages import Message, ToolCall

    (tmp_path / "active.txt").write_text("stable\n")
    (tmp_path / "sub").mkdir()
    task = ToolCall("run_command", {
        "cwd": "sub",
        "argv": [
            "python3", "-c",
            "from pathlib import Path; Path('../active.txt').write_text('preview'); raise SystemExit(3)",
        ],
    }, "drift")

    class Script:
        def __init__(self):
            self.responses = iter([[task], Message("assistant", "done"), Message("assistant", "done")])

        def generate(self, messages, tools):
            return next(self.responses)

    lines = []
    assert main(["run", "test", "--workspace", str(tmp_path), "--output", "jsonl",
                 "--track-workspace-changes", "--docker-commands"],
                model_factory=lambda _: Script(), output_fn=lines.append) == 0
    event, = [row for row in map(json.loads, lines) if row["event"] == "command_workspace_observed"]
    payload = event["payload"]
    assert payload["call_id"] == "drift"
    assert payload["modified_count"] == 1 and payload["unknown_count"] == 0
    assert payload["exit_code"] == 3
    assert (tmp_path / "active.txt").read_text() == "preview"
    assert "active.txt" not in json.dumps(event)


@pytest.mark.parametrize("write", [False, True])
def test_docker_tracked_freshness_and_working_set(tmp_path, docker_integration_image, write):
    from pureharness.cli import main
    from pureharness.messages import Message, ToolCall, ToolResult

    (tmp_path / "keep").write_text("original")
    (tmp_path / "target").write_text("start")

    def command(key, source, purpose):
        return ToolCall("run_command", {
            "argv": ["python3", "-c", "from pathlib import Path; " + source], "purpose": purpose,
        }, key)

    class Script:
        def __init__(self):
            self.requests = []
            self.outputs = iter([
                [ToolCall("read_file", {"path": name}, name) for name in ("keep", "target")],
                [ToolCall("apply_patch", {
                    "path": "target", "old_text": "start", "new_text": "fixed",
                }, "edit"), command("check", "assert Path('target').read_text() == 'fixed'", "verification")],
                [ToolCall("read_file", {"path": "target"}, "fresh"),
                 command("general", "Path('target').write_text('drift')" if write
                         else "assert Path('target').is_file()", "general")],
                Message("assistant", "candidate"), Message("assistant", "reviewed"),
            ])

        def generate(self, messages, tools):
            self.requests.append(messages)
            return next(self.outputs)

    model = Script()
    lines = []
    assert main(["run", "test", "--workspace", str(tmp_path), "--output", "jsonl",
                 "--docker-commands", "--track-workspace-changes", "--fresh-verification",
                 "--working-set", "--history-token-budget", "2000"],
                model_factory=lambda _: model, output_fn=lines.append) == 0
    events = list(map(json.loads, lines))
    reasons = [e["payload"]["reason"] for e in events if e["event"] == "completion_recheck_requested"]
    assert reasons == (["verification_stale"] if write else [])
    reads = [r.call_id for r in model.requests[3] if isinstance(r, ToolResult) and r.name == "read_file"]
    assert reads == (["keep"] if write else ["keep", "fresh"])
    evidence = [e["payload"] for e in events if e["event"] == "coding_evidence_snapshot"][-1]
    assert evidence["fresh_verification_state"] == ("stale" if write else "exit_zero")
    assert evidence["workspace_mutations"] == 1
    assert evidence["last_verification_exit_code"] == 0
    assert len(model.requests) == (5 if write else 4)
