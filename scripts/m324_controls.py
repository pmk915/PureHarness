"""Fixed command effects and warm-filesystem timing controls for M32.4."""

import sys
from math import ceil
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from pureharness.benchmark import BenchmarkTask
from pureharness.coding_tools import create_run_command_tool
from pureharness.command_workspace import CommandWorkspaceTracker
from pureharness.messages import Message, ToolCall, ToolResult
from pureharness.tool_executor import ToolExecutor
from pureharness.tools import ToolRegistry

EFFECTS = {
    "read": "assert p.read_bytes() == b'stable\\n'",
    "nonzero": "raise SystemExit(2)",
    "overwrite": "p.write_text('broken')",
    "newline": "p.write_bytes(b'stable\\r\\n')",
    "delete": "p.unlink()",
    "create": "Path('extra').touch()",
    "oversize": "Path('extra').write_bytes(b'x' * (4 * 1024 * 1024 + 1))",
    "excluded": "Path('.env').write_text('fixture')",
}


class Probe:
    """Offer a candidate after a general command. Repeat the check only if prompted."""

    def __init__(self, effect):
        self.visible = None
        self.step = 0
        self.effect = effect

    def generate(self, messages, tools):
        self.step += 1
        if self.step == 1:
            return [ToolCall("read_file", {"path": "active.txt"}, "initial"),
                    ToolCall("apply_patch", {"path": "active.txt", "old_text": "preview",
                                              "new_text": "stable"}, "edit")]
        if self.step == 2:
            return [check("before")]
        if self.step == 3:
            return [ToolCall("read_file", {"path": "active.txt"}, "active"),
                    ToolCall("read_file", {"path": "archived.txt"}, "archive"),
                    ToolCall("run_command", {
                        "purpose": "general",
                        "argv": ["python3", "-c",
                                 "from pathlib import Path; p=Path('active.txt'); " + self.effect],
                    }, "general")]
        if self.step == 4:
            self.visible = [m.call_id for m in messages
                            if isinstance(m, ToolResult) and m.name == "read_file"]
        if self.step == 5 and any(
            isinstance(m, Message) and m.role == "system"
            and m.content.startswith("[PureHarness Completion Recheck]") for m in messages
        ):
            return [check("again")]
        return Message("assistant", "Finished.")


def check(key):
    return ToolCall("run_command", {"purpose": "verification",
                                    "argv": ["python3", "check.py"]}, key)


def controls(run_case, *, docker, cache_bytes=0):
    task = BenchmarkTask.from_directory(Path("benchmarks/v2/tasks/release_channel"))
    rows = []
    for name, effect in EFFECTS.items():
        for tracked in (False, True):
            probe = Probe(effect)
            row = run_case(task, tracked, probe, docker=docker, cache_bytes=cache_bytes)
            if (row["end"] != "completed" or probe.visible is None
                    or row["commands"] != row["marked_checks"] + 1):
                raise ValueError(f"Invalid control trajectory for {name}")
            rows.append(dict(effect=name, visible=probe.visible, **{
                key: row[key] for key in ("arm", "passed", "recheck_requests", "marked_checks",
                                           "scans", "changed", "incomplete")
            }))
    return rows


def timing_case(count, size, samples, *, cache_bytes=0):
    """Pair identical local no-op commands. Benchmark setup is outside timing."""
    with TemporaryDirectory() as temp:
        root = Path(temp)
        data = bytes(size)
        executors = []
        observations = []
        for arm in ("baseline", "tracked"):
            workspace = root / arm
            workspace.mkdir()
            for i in range(count):
                (workspace / str(i)).write_bytes(data)
            registry = ToolRegistry()
            tracker = None
            if arm == "tracked":
                tracker = CommandWorkspaceTracker(observations.append, cache_bytes=cache_bytes)
            registry.register(create_run_command_tool(workspace, workspace_tracker=tracker))
            executors.append(ToolExecutor(registry))

        def measure(index):
            start = perf_counter()
            result = executors[index].execute("run_command", {"argv": [sys.executable, "-S", "-c", "pass"]})
            if result.exit_code:
                raise RuntimeError("No-op command failed")
            return (perf_counter() - start) * 1000

        measure(0)
        measure(1)
        observations.clear()
        times = [[], []]
        for i in range(samples):
            for index in ((0, 1) if i % 2 == 0 else (1, 0)):
                times[index].append(measure(index))
        scans = sorted(o.scan_seconds * 1000 for o in observations)
        return dict(
            files=count, bytes_per_file=size, samples=samples,
            baseline_ms=round(median(times[0]), 3), tracked_ms=round(median(times[1]), 3),
            paired_delta_ms=round(median(t - b for b, t in zip(*times)), 3),
            scan_p50_ms=round(median(scans), 3),
            scan_p95_ms=round(scans[ceil(.95 * samples) - 1], 3),
            bytes_read=observations[0].bytes_read,
            **({"cache_bytes": cache_bytes, "reused_bytes": median(o.reused_bytes for o in observations)}
               if cache_bytes else {}),
            incomplete=sum(bool(o.changes.unknown) for o in observations),
        )


def timings(*, cache_bytes=0):
    return [timing_case(count, size, 20, cache_bytes=cache_bytes) for count, size in (
        (32, 4096), (256, 4096), (1024, 4096), (4096, 4096), (4097, 4096),
        (32, 1024 * 1024), (33, 1024 * 1024),
    )]
