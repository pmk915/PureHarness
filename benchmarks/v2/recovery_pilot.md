# M35.4 · Live recovery advisory pilot

**Keep recovery guidance off by default.** In the matched repair case,
all three arms requested two reads and then an edit. The recovery arm
spent two more provider requests on that task. Its cheaper migration run
received no recovery message, so the difference cannot be attributed to
the suggestion.

The [six saved cases](../results/m354-live.json) contain 70 provider
attempts. Each task ran once per arm with deepseek-v4-flash. Independent
verifiers passed five runs. All six runs produced final answers.

## Natural migration

The model controlled the entire route migration. Arms ran in table order.
Each had up to 26 steps and attempts.

| Arm | Attempts | Input + output tokens | Strict repeated reads | Marked checks | Verifier |
|---|---:|---:|---:|---:|---|
| Off | 14 | 30,981 | 0 | 3 | Pass |
| Budget | 26 | 54,293 | 19 | 0 | Fail |
| Recovery | 7 | 12,268 | 0 | 2 | Pass |

The budget message appeared on provider request 7. The response requested
another read. The run exhausted its allowance with no successful structured
edit, observed command interval change or marked check. This trajectory
already differed from the other two before that request. The failed
verdict cannot establish that the reminder caused the loop.

The off arm recorded six structured edits. The recovery arm recorded zero
structured edits and one changed command interval. This illustrates why
an edit count alone cannot establish workspace progress. The migration
verifier checked the final service and archive files. It does not certify
that the requested audit procedure was followed.

## Matched repair

Each copy of the text-to-average fixture started with three scripted
`read_file` calls on SPEC.md through the normal Agent and tool executor.
They seeded two unchanged repeats. Each arm then had up to ten provider
attempts. The first provider request in each enabled arm contained the
corresponding advisory. An offline regression test compares those first
requests, including exposed tool definitions, after removing the advisory.

| Arm | Attempts | Input + output tokens | Estimated hint tokens | Marked checks | Verifier |
|---|---:|---:|---:|---:|---|
| Budget | 7 | 12,918 | 107 | 1 | Pass |
| Recovery | 9 | 16,970 | 88 | 2 | Pass |
| Off | 7 | 12,722 | 0 | 1 | Pass |

All three runs recorded two successful structured edits and zero additional
strict repeated reads. The first six response categories matched across
arms. After the first check, recovery requested a read and another check
before answering. The extra actions account for two additional requests.
The pilot cannot establish whether they were necessary. There was no
live second recovery message. The [fixed controls](exploration.md#m353-recovery-advisory)
exercise that path.

## Measurement boundaries

- Each case used a fresh workspace copy. Host file tools and Docker command
  tools shared that copy. A separate Docker verifier scored the final files.
  The working set used 600 estimated history tokens. All arms enabled
  workspace tracking, fresh verification and verification context. Static
  exposure, deterministic result projection, identity trajectory handling
  and a 1,024-token output cap were fixed.
- The three scripted steps count toward the repair runtime's 13-step and
  13-attempt limits. They do not call the provider. Their retained history
  contributes to provider input. Provider totals include cached input once.
  Advisory estimates are already represented in input usage.
- Response actions are sanitized categories of requested calls. A request
  can contain multiple calls. An answer candidate can be reconsidered.
  An empty action list can indicate a failed provider attempt. Tool
  outcomes and verifier results are scored separately.
- Per-case `repeats` and `spans` include all closed pairs. `read_repeats`
  excludes the two scripted repeats and retains later matches against
  earlier observations. Advisory counts measure physical requests that
  contained a hint, including retries. They differ from logical delivery
  counts when a request is retried.
- These are two different tasks with different starting conditions. The
  aggregate totals describe this pilot only. Repeated matched runs,
  especially after an observed workspace change or failed verification,
  would be needed to estimate any benefit from the intervention.

## Reproduction

Run `.venv/bin/python -m pytest tests/test_m354.py` to recompute the
saved totals and test the matched input without Docker or an API key.

The [driver](../../scripts/m354.py) requires Docker and DEEPSEEK_API_KEY
for the first command below. It issues up to 108 paid requests and needs
a new output path. The second command aggregates the saved rows offline.

```bash
.venv/bin/python -m scripts.m354 --live benchmarks/results/new-m354.jsonl
.venv/bin/python -m scripts.m354 --report benchmarks/results/new-m354.jsonl
```
