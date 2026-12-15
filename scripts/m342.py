"""Measure fixture-specific evidence in actual model requests. No provider calls."""

import argparse
import json
from pathlib import Path

from pureharness.messages import Message, ToolCall, ToolResult
from scripts.m341 import Probe, iter_cases

STATE = "[PureHarness Derived Task State]"
COMPACT = "[PureHarness Compacted Tool History]\nHistorical tool step:\n"


def evidence(messages, plan):
    """Match only known structured items and exact fixture renderer output."""
    calls = {m.call_id: m for m in messages if isinstance(m, ToolCall)}
    results = {m.call_id: m for m in messages if isinstance(m, ToolResult) and not m.is_error}
    systems = [m.content for m in messages if isinstance(m, Message) and m.role == "system"]
    states = [text for text in systems if text.startswith(STATE + "\n\n")]
    if len(states) != 1:
        raise ValueError("Expected one derived task state")
    sections = {part.split("\n", 1)[0]: part.splitlines()[1:]
                for part in states[0].split("\n\n")[1:]}
    actions = sections["Recent completed actions:"]
    compact = {text.removeprefix(COMPACT) for text in systems if text.startswith(COMPACT)}
    edit = "edit-billing"
    # Repeat controls reread the same file with distinct call identities.
    media = {results[key].content for key in ("audit-media", "repeat-0", "repeat-1", "repeat-2")
             if key in results}
    check = calls.get("check")
    return {
        "plan.raw": "plan" in results and results["plan"].content == plan,
        "plan.state_path": "- CURRENT.md" in sections["Files read:"],
        "plan.compact_path": "- read_file CURRENT.md -> success" in compact,
        "edit.raw": edit in results,
        "edit.patch": edit in calls and calls[edit].arguments.get("new_text") == "upstream=amber",
        "edit.state_path": "- billing.ini" in sections["Files modified:"],
        "edit.state_action": "- apply_patch (call_id=edit-billing)" in actions,
        "edit.compact": "- apply_patch billing.ini -> success" in compact,
        "edit.audit": "audit-billing" in results and results["audit-billing"].content
                      == "upstream=amber\ntimeout=5\n",
        "media.audit_expected": "upstream=violet\ntimeout=30\n" in media,
        "media.audit_wrong": "upstream=amber\ntimeout=30\n" in media,
        "check.raw_command": check is not None and check.name == "run_command"
                             and check.arguments == {"argv": ["python3", "check.py"],
                                                     "purpose": "verification"},
        "check.raw_zero": "check" in results and results["check"].exit_code == 0,
        "check.state_zero": "- run_command (call_id=check) exit_code=0" in actions,
        "check.compact_zero":
            "- run_command python3 check.py -> verification exit_code=0" in compact,
        "drift.state_action": "- apply_patch (call_id=edit-archive)" in actions,
    }


class EvidenceProbe(Probe):
    def __init__(self, scenario):
        super().__init__(scenario)
        self.requests = []

    def generate(self, messages, tools):
        self.requests.append(evidence(messages, self.plan))
        return super().generate(messages, tools)


def windows(requests):
    """Inclusive one-based ranges. Reappearing facts start a new range."""
    ranges = {key: [] for key in requests[0]}
    for index, request in enumerate(requests, 1):
        for key, visible in request.items():
            if visible:
                spans = ranges[key]
                if spans and spans[-1][1] == index - 1:
                    spans[-1][1] = index
                else:
                    spans.append([index, index])
    return ranges


def iter_evidence(*, docker=False, probe_factory=EvidenceProbe, verification_context=False):
    baseline = json.loads(Path("benchmarks/results/m341-controls.json").read_text())
    runs = iter_cases(docker=docker, probe_factory=probe_factory, verification_context=verification_context)
    for expected, (row, probe, record) in zip(baseline, runs, strict=True):
        if row != expected or len(probe.requests) != row["steps"]:
            raise ValueError("M34.1 baseline mismatch")
        yield dict(
            budget=row["budget"], arm=row["arm"], scenario=row["scenario"],
            steps=row["steps"], passed=row["passed"], check=row["check"],
            history_sum=row["estimated_history_sum"],
            task_state_sum=record.sum_estimated_task_state_tokens,
            windows=windows(probe.requests),
        ), probe


def report(*, docker=False):
    return [row for row, _ in iter_evidence(docker=docker)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docker", action="store_true")
    rows = report(docker=parser.parse_args().docker)
    print("[\n" + ",\n".join("  " + json.dumps(row) for row in rows) + "\n]")
