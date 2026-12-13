"""Offline repetition evidence for coding trajectories. No execution authority."""

from collections.abc import Sequence
from itertools import groupby

from pureharness.run_record import RunRecord
from pureharness.stagnation import StagnationObservation
from pureharness.tool_history import match_tool_interactions


READS = frozenset({"list_files", "search_text", "find_files", "read_file",
                   "read_file_range", "git_status", "git_diff"})
EDITS = frozenset({"write_file", "apply_patch"})
_KNOWN = READS | EDITS | {"run_command"}


def coding_timeline(record: RunRecord) -> list[dict]:
    """Project closed tool pairs without exposing arguments, outputs or hashes."""
    timeline = []
    previous = {}
    for step in record.trace.steps:
        if not isinstance(step.output, list):
            continue
        pairs = match_tool_interactions([*step.output, *(step.tool_result or [])])
        for pair in pairs:
            call, result = pair.call, pair.result
            name = call.name if call.name in _KNOWN else "other"
            event = dict(step=step.index, tool=name, error=result.is_error)
            identity = StagnationObservation.from_interaction(pair)
            key = identity.action_identity
            if key is not None:
                value = (identity.result_identity, result.exit_code)
                if key in previous:
                    index, old = previous[key]
                    event.update(repeat_of=index, unchanged=old == value)
                previous[key] = len(timeline), value
            if name == "run_command":
                event.update(verification=call.arguments.get("purpose") == "verification",
                             exit_code=result.exit_code)
            timeline.append(event)
    return timeline


def repetition_evidence(timeline: Sequence[dict]) -> dict:
    """Find maximal spans of at least two entirely repetitive logical steps.

    Compare only with earlier steps after the last uncertain effect. Marked
    commands can change files too, so each ends the read comparison interval.
    An isolated repeat is counted but cannot establish a sustained pattern.
    """
    counts = {"exploration": 0, "verification_zero": 0, "verification_nonzero": 0}
    spans = []
    start = previous_step = None
    kinds = set()
    read_floor = check_floor = 0

    def finish():
        if start is not None and previous_step > start:
            spans.append(dict(start_step=start, end_step=previous_step,
                              kinds=sorted(kinds)))

    for step, group in groupby(enumerate(timeline), key=lambda entry: entry[1]["step"]):
        gap = previous_step is not None and step != previous_step + 1
        if gap:
            finish()
            start = None
            kinds.clear()
        step_kinds = set()
        all_repeated = True
        for index, event in group:
            if gap:
                read_floor = check_floor = index
                gap = False
            tool = event["tool"]
            if event["error"] is False and tool in READS:
                kind = "exploration"
                floor = read_floor
            elif (tool == "run_command" and event.get("verification") is True
                  and event["error"] is False and type(event.get("exit_code")) is int):
                kind = "verification_zero" if event["exit_code"] == 0 else "verification_nonzero"
                floor = check_floor
                read_floor = index + 1
            else:
                # Edits, opaque tools, missing exit evidence and errors.
                read_floor = check_floor = index + 1
                all_repeated = False
                continue
            prior = event.get("repeat_of")
            if (event.get("unchanged") is True and type(prior) is int
                    and floor <= prior < index and timeline[prior]["step"] < step
                    and timeline[prior]["tool"] == tool
                    and timeline[prior].get("exit_code") == event.get("exit_code")):
                counts[kind] += 1
                step_kinds.add(kind)
            else:
                all_repeated = False
        if all_repeated:
            if start is None:
                start = step
            kinds.update(step_kinds)
        else:
            finish()
            start = None
            kinds.clear()
        previous_step = step
    finish()
    return {"repeated_actions": counts, "stagnation_spans": spans}


def inspect_repetition(record: RunRecord) -> dict:
    timeline = coding_timeline(record)
    return dict(schema_version=1, end_reason=record.end_reason,
                unpaired_calls=record.tool_call_count - len(timeline),
                **repetition_evidence(timeline))
