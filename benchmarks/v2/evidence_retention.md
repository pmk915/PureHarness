# M34.2 · Which evidence survives?

In the 600-token wrong-route control, all three strategies showed the
incorrect media configuration at the final request. Only the working set
also showed the original routing plan needed to identify the discrepancy.
All three still showed a successful smoke check in task state. That check
accepts either live upstream.

## Method

The [probe](../../scripts/m342.py) observes the inputs to the scripted model
during the [M34.1 migration](route_migration.md). It compares each completed
case with the saved baseline, including its four original checkpoints, action
counts, history estimates, completion and external verdict. A mismatch stops
the report. The probe records only fixture-specific flags and counts.
There are 558 requests across 24 cases. Local and Docker runs produced
identical [visibility windows](../results/m342-evidence.json).

```bash
.venv/bin/python -m scripts.m342
.venv/bin/python -m scripts.m342 --docker
```

Each window uses inclusive request numbers starting at one. A tool executed
at step 15 first contributes to request 16. An empty list means that the
probe never observed that representation. Separate ranges indicate
disappearance and return. No provider calls or runtime policy changes are
involved.

## When evidence changes form

The correct trajectory ends at request 22. All ranges below use a history
budget of 600 estimated tokens.

| Evidence | Recent | Compact | Working set |
|---|---|---|---|
| Original plan text | 2–9 | 2–6 | 2–22 |
| Plan read in compacted history, path only | — | 7–15 | — |
| Plan path in task state | 2–22 | 2–22 | 2–22 |
| First patch value and result | 5–13 | 5–7 | 5–13 |
| First edit in compacted history, path and success | — | 8–18 | — |
| First edit path and action in task state | 5–22 | 5–22 | 5–22 |
| First service content from later audit | 17–22 | 17–19 | 17–22 |
| Original verification command and zero result | 16–22 | 16–18 | 16–21 |
| Compacted verification command, purpose and zero | — | 19–22 | — |
| Command ID and zero in task state | 16–22 | 16–22 | 16–22 |

At 2,400 tokens all three strategies kept the plan, patch and verification
through completion. The correct trajectory also consumed an estimated 5,182
task-state tokens summed over 22 requests in each arm, outside the history
budget. These estimates exclude billing and do not measure provider usage.

## What can still go wrong

- **Wrong route.** The final read exposes the wrong service value in all six
  cases. The external verifier rejects all six despite the zero exit code.
  The prompt names the plan file but does not supply the routing rules.
- **Late drift.** All six final task states show both the earlier zero
  and the later archive edit. The M31 scorer independently marks the check
  stale. Task state lists the actions in order without an explicit stale
  label. A visible zero alone cannot establish freshness.
- **Repeated reads.** At request 25 the first edit drops out of the
  20-action task-state window. Its modified path remains. Repeated media
  observations count as the same value even if the first read was evicted.

## Measurement boundary and next experiment

The probe recognizes known call IDs, exact fixture values and the fixed
system renderer formats. The compacted lines identify unique fixture
operations by target and status. A read path does not count as plan text,
an edit action does not encode the replacement, and a later audit shows
observed content without proving which operation produced it. The probe
does not interpret arbitrary tool text, measure model recall or evaluate
a learned summarizer. These cases use deterministic compaction only.

For M34.3, compare the working set against an opt-in strategy that preserves
the latest verification identity, purpose and status alongside current
file reads. Exercise the stale case explicitly. At 600 tokens, check whether
the plan and audited media value remain visible and measure any extra
task-state cost separately. Keep the external verifier as the success metric.

## M34.3 optional verification context

Run `.venv/bin/python -m scripts.m343` locally or append `--docker`. Both
produced the same [24 cases](../results/m343-verification.json). The
[probe](../../scripts/m343.py) enables only the verification view and checks
every M34.1 row and M34.2 window, including history and task-state costs.
The existing completion intervention remains off. No model API is involved.

At 600 history tokens the working set still showed the plan and audited
media value at finish. Request 22 also received the latest check identity,
purpose, result and status despite losing the raw command pair. The same
message also appears when the raw pair remains visible. This redundancy
makes the freshness assessment explicit.

| Trajectory | Fresh requests | Stale requests | Added estimated tokens per run |
|---|---|---|---:|
| Correct | 16–22 | — | 280 |
| Wrong route | 16–22 | — | 280 |
| Late drift | 16–23 | 24 | 360 |
| Repeat | 16–25 | — | 400 |

The fixture adds 40 estimated tokens per included message across all arms
and budgets. Other identifiers, outcomes and estimators can change that
cost. These runs have no overall input cap. Under an explicit cap the
message can be omitted. See [request behavior](../../docs/architecture.md#optional-verification-context-m343).

The wrong route still fails external verification despite a fresh zero.
These scripted controls measure evidence visibility and estimated cost.
A live comparison is needed to assess effects on model choices.
