# M35.1 · When does exploration start repeating?

The migration baseline in the [live pilot](verification_pilot.md) reached
26 attempts with 13 repeated actions, four repetitive spans, one tool error
and no successful structured edit. Its aggregate does not preserve the order
of those actions. The following analysis uses eight older reports with
ordered tool pairs and a separate scripted reproduction of the pattern.

## Historical observations

The [offline scorer](../../scripts/m351.py) reads the same 38 cases as
[M31](README.md#archive-audit). It uses the existing strict repetition
definition. An eligible step consists entirely of successful read actions
whose results match the previous identical action from an earlier step.
Changed results, novel actions, unpaired evidence and gaps cannot establish
a continuous sequence. Multiple calls within one step cannot establish two
repeated steps. The scorer rejects incomplete records.

| Selection | Failed verifier (14) | Passed verifier (24) |
|---|---:|---:|
| Any strict repetitive span, including checks and later reads | 14 | 3 |
| Two consecutive repeated read steps before the first command, error or non-read | 8 | 0 |
| Two consecutive repeated read steps before the first successful structured edit | 14 | 0 |
| Three such steps | 13 | 0 |
| Four such steps | 13 | 0 |

The [archive rows](../results/m351-archive.json) report the earliest next
logical step at each threshold, starting at zero. The initial read prefix
ends at the first non-read or error. The second rule allows a new read
interval after each command, error or failed edit. Every command resets
read comparisons, including a marked check. The step containing the first
successful patch or write is excluded. A candidate based on the preceding
steps may coincide with that edit.

Six failures issued a command before qualifying. In the 14 failures the
two-step rule first identified step 3 twice, step 4 ten times, step 5 once
and step 6 once. A candidate is a point at which to consider guidance.
The next request may have no room for an intervention or may never occur.
The archive reuses tasks across configurations and influenced the choice
of rules. These counts cannot estimate out-of-sample accuracy or the
benefit of intervening.

## Controlled counterexamples

The [18 runs](../results/m351-controls.json) use a fresh copy of the
migration fixture for each arm. Each script runs once with the existing
budget advisory off and once with it on. Both use a 600-token working set,
bounded workspace tracking, fresh verification and a separate verifier.
Step and attempt limits are 26 except for the four-step final-answer control.
The scripted model ignores all guidance. Local and Docker results matched.
The table shows observed budget messages in the enabled arm. The candidate
column uses the two-step rule before the first successful structured edit.

| Script | Candidate step | Budget message step | Verifier |
|---|---:|---:|---|
| Normal migration | — | — | Pass |
| Four bursts of identical reads | 3 | 3 | Fail |
| Three calls in one batch | — | — | Fail |
| Repeats interleaved with new reads | — | — | Fail |
| Delayed but successful edit | 3 | 3 | Pass |
| Repeated audit after a check | — | 23 | Pass |
| Error before the reads | 4 | 4 | Fail |
| Final answer reserved | 3 | — | Fail |
| Migration through a command | 4 | 4 | Pass |

The four-burst script matches the M34.4 counts of repeats, spans and errors
in 19 steps. It receives just one advisory because the policy stays latched
until an edit or marked check. The script cannot measure model response.
The delayed edit starts at step 5. In the command migration the tracker
observed a change before any repeated read and the external verifier passed
without a structured patch. The archived inputs lack this filesystem signal.

## Decision

Keep runtime behavior unchanged. The existing budget reminder already
addresses the simple repeated-read pattern. For a follow-up experiment,
compare it with guidance that accounts for prior command effects and
remaining tool opportunities. Separate successful edits, observed command
changes, unknown coverage and post-check audits. Never require an edit
from repetition alone. Measure the next action and the independent verdict
separately. Include successful delayed edits and read-only tasks as controls.

## Reproduce

```bash
.venv/bin/python -m scripts.m351 --archive
.venv/bin/python -m scripts.m351 --controls
.venv/bin/python -m scripts.m351 --controls --docker
```

Archive analysis is passive. Controls execute trusted fixture commands.
None of these modes calls a model provider.

## M35.2 coding phases

The [CLI probe](../../scripts/m352.py) runs the nine M35.1 scripts on
fresh copies with the budget advisory and workspace tracking enabled.
It checks JSONL delivery steps, model requests and changed command
intervals against the M35.1 controls. It records only phase labels and
counts. The independent task verdicts belong to the M35.1 benchmark.
The CLI probe never scores the final answer.

```bash
.venv/bin/python -m scripts.m352
.venv/bin/python -m scripts.m352 --docker
```

Both modes produced the same [nine results](../results/m352-phases.json).
The five delivered reminders illustrate why their timing alone is ambiguous.

| Scenario | Reminder step | Phase at delivery | Final phase |
|---|---:|---|---|
| Four bursts | 3 | exploration | exploration |
| Delayed edit | 3 | exploration | post_check |
| Failed read before repetition | 4 | exploration | exploration |
| Migration through a command | 4 | workspace_changed | post_check |
| Repeated audit | 23 | post_check | post_check |

The command migration showed one changed interval and zero structured edits.
The two step-3 reminders still looked identical before the next action even
though only one trajectory later passed. The phase alone cannot justify
forcing a write or ending a run. Prompt content and delivery rules remain
unchanged. The [phase definitions](../../docs/architecture.md#coding-phase-at-budget-advisory-delivery-m352)
also cover structured edits, uncertain execution and incomplete scans.

## M35.3 recovery advisory

The [recovery controls](../results/m353-recovery.json) use the same nine
scripts and verifier as M35.1 with only the advisory mode changed. Run
`.venv/bin/python -m scripts.m351 --recovery` or add `--docker`.
Local and Docker rows matched. Steps are zero-based. Estimates cover
only the added system messages across each run.

| Scenario | Budget reminder steps | Recovery steps | Recovery tokens |
|---|---|---|---:|
| Four bursts | 3 | 3, 7 | 192 |
| Delayed edit | 3 | 3 | 88 |
| Post-check audit | 23 | None | 0 |
| Error before reads | 4 | 4 | 88 |
| Command migration | 4 | 4 | 81 |
| Normal migration, one batch, alternating reads, reserved answer | None | None | 0 |

Five reminders in each mode were distributed differently. The recovery
mode allowed a second suggestion during persistent exploration and skipped
the audit after a marked zero. It still addressed the successful delayed
edit. The command migration suggestion asked for confirmation of current
state without assuming who made the change.

The scripts ignored suggestions, so all action counts and verifier verdicts
were unchanged. These controls measure delivery, suppression and estimated
cost. A model comparison should measure the next action, subsequent
verification, external success and total usage separately.
