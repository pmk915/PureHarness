"""Check the optional verification view against the unchanged M34.2 trajectories."""

import argparse
import json
from pathlib import Path

from pureharness.context import ContextBuilder
from pureharness.messages import Message
from scripts.m342 import EvidenceProbe, iter_evidence, windows


class VerificationProbe(EvidenceProbe):
    def __init__(self, scenario):
        super().__init__(scenario)
        self.scenario = scenario
        self.costs = []
        self.states = []
        self.estimator = ContextBuilder()

    def generate(self, messages, tools):
        items = [m for m in messages if isinstance(m, Message) and m.role == "system"
                 and m.content.startswith("[PureHarness Latest Verification]")]
        prefix = ("[PureHarness Latest Verification] run_command #1 call_id=check "
                  "purpose=verification exit_code=0 status=")
        expected = None
        if len(self.requests) >= 15:
            expected = "stale" if self.scenario == "late_drift" and len(self.requests) == 23 else "fresh"
        if [m.content for m in items] != ([prefix + expected] if expected else []):
            raise ValueError("Unexpected verification context")
        self.costs.append(self.estimator.estimate_tokens(items) if items else 0)
        self.states.append({state: any(m.content == prefix + state for m in items)
                            for state in ("fresh", "stale")})
        return super().generate(messages, tools)


def report(*, docker=False):
    baseline = json.loads(Path("benchmarks/results/m342-evidence.json").read_text())
    runs = iter_evidence(docker=docker, probe_factory=VerificationProbe, verification_context=True)
    rows = []
    for expected, (row, probe) in zip(baseline, runs, strict=True):
        if row != expected:
            raise ValueError("M34.2 evidence or cost changed")
        rows.append(dict(
            budget=row["budget"], arm=row["arm"], scenario=row["scenario"],
            steps=row["steps"], passed=row["passed"], check=row["check"],
            verification_windows=windows(probe.states),
            added_tokens=sum(probe.costs), max_added_per_request=max(probe.costs),
        ))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docker", action="store_true")
    print(json.dumps(report(docker=parser.parse_args().docker), indent=2))
