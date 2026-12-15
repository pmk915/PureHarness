import os
import subprocess
import sys
from pathlib import Path

import pureharness


def test_package_import():
    assert pureharness.__version__ == "0.3.0"


from pureharness.messages import ToolCall


def test_tool_call():
    tool_call = ToolCall(
        name="add",
        arguments={
            "a": 12,
            "b": 17,
        },
    )

    assert tool_call.name == "add"
    assert tool_call.arguments["a"] == 12
    assert tool_call.arguments["b"] == 17


def test_core_import_does_not_require_optional_dependencies():
    project_root = Path(__file__).parents[1]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(
        project_root / "src"
    )

    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            (
                "import pureharness; "
                "from pureharness.agent import Agent"
            ),
        ],
        cwd=project_root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_runtime_import_boundaries_in_clean_interpreters():
    """Check transitive imports without pytest's already loaded providers and adapters."""
    root = Path(__file__).parents[1]
    adapters = {"deepseek_model", "coding_tools", "cli", "benchmark", "experiment",
                "evaluation", "interactive", "rich_terminal", "harbor_agent"}
    boundaries = {
        "agent": adapters,
        "request_context": adapters | {"agent", "model", "tool_executor", "session_store"},
        "execution": adapters | {"agent", "context", "model", "observability"},
    }
    for module, forbidden in boundaries.items():
        result = subprocess.run(
            [sys.executable, "-S", "-c",
             f"import sys, pureharness.{module}; "
             "print(' '.join(m.split('.')[1] for m in sys.modules if m.startswith('pureharness.')))"],
            env=dict(os.environ, PYTHONPATH=str(root / "src")),
            cwd=root, capture_output=True, text=True, check=True,
        )
        loaded = set(result.stdout.split())
        assert module in loaded
        assert not loaded & forbidden, (module, loaded & forbidden)
