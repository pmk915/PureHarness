"""Observe coding phases in the M35.1 scripted CLI runs without a provider."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from pureharness.benchmark import BenchmarkTask
from pureharness.cli import main
from scripts.m31_controls import Script
from scripts.m351 import ROOT, scenarios


def controls(*, docker=False):
    task = BenchmarkTask.from_directory(ROOT)
    baseline = json.loads(Path("benchmarks/results/m351-controls.json").read_text())
    expected = {r["scenario"]: r for r in baseline if r["arm"] == "budget"}
    rows = []
    for name, actions in scenarios().items():
        case = expected[name]
        limit = str(case["limit"])
        lines = []
        with TemporaryDirectory() as tmp:
            workspace = shutil.copytree(ROOT / "workspace", Path(tmp) / "workspace")
            args = ["run", task.prompt, "--workspace", str(workspace), "--output", "jsonl",
                    "--history-token-budget", "600", "--working-set", "--fresh-verification",
                    "--max-steps", limit, "--max-model-attempts", limit,
                    "--budget-advisory", "--track-workspace-changes"]
            if docker:
                args.append("--docker-commands")
            code = main(args, model_factory=lambda _: Script(actions), output_fn=lines.append)
        events = [json.loads(line) for line in lines]
        hints = [e["payload"] for e in events if e["event"] == "runtime_advisory_emitted"]
        snapshots = [e["payload"] for e in events if e["event"] == "coding_evidence_snapshot"]
        terminal = snapshots[-1]
        if (code or not terminal["terminal"]
                or [h["delivered_at_step"] for h in hints] != case["advisory_steps"]
                or terminal["changed_command_intervals"] != case["changed_commands"]
                or sum(e["event"] == "model_started" for e in events) != case["steps"]):
            raise ValueError(f"CLI deviated from the fixed trajectory for {name}")
        rows.append(dict(
            scenario=name,
            advisories=[dict(step=h["delivered_at_step"], phase=h["coding_phase"]) for h in hints],
            final_phase=terminal["coding_phase"], edits=terminal["workspace_mutations"],
            changed_intervals=terminal["changed_command_intervals"],
            changed_gaps=terminal["changed_command_gaps"],
        ))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docker", action="store_true")
    print(json.dumps(controls(docker=parser.parse_args().docker), indent=2))
