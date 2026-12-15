# M34.1 · Long-horizon context baseline

Can a model still see an early routing decision and a later verification
result when it submits the final answer? The [route migration task](tasks/route_migration/task.json)
requires six coordinated edits, a frozen rollback configuration and a
post-check audit. The [driver](../../scripts/m341.py) fixes the actions so
changes in the context builder cannot change the workload.

## Reproduce

Run either command at the repository root. No provider credentials are needed.
The local option executes trusted fixture code. The Docker option runs
commands and independent verification in separate containers.

```bash
.venv/bin/python -m scripts.m341
.venv/bin/python -m scripts.m341 --docker
```

Both produced the same [24 rows](../results/m341-controls.json). Each run
gets a fresh workspace. The visible smoke check accepts either live upstream.
The external verifier checks exact bytes for the six assignments, timeouts
and frozen archive, rejecting symlinks. It runs after termination and never
imports workspace code. Other files are outside the verdict.

## Protocol

The probe reads the plan and archive, reads and patches each service,
runs a marked check, audits six files and proposes completion. One call
per tool step keeps the evidence ordered. Four scripts run under each
configuration, with a 26-step cap and completion intervention disabled.

| Script | Steps | Latest structured check state | External verdict |
|---|---:|---|---|
| correct | 22 | Zero | Pass |
| wrong_route | 22 | Zero despite a wrong live upstream | Fail |
| late_drift | 24 | Stale after editing the archive | Fail |
| repeat | 25 | Zero with three extra identical reads | Pass |

All runs completed. The balanced outcomes are intentional controls.
The fixed probe cannot measure the likelihood of a real model making a
mistake, the utility of a repeat or the causal effect on task success.

Each arm uses deterministic tool-result projection, task state and static
tool selection. The history budget excludes tool schemas and task state.
Recent uses token-budget history, compact adds deterministic trajectory
compaction and working_set prioritizes current reads. The 2,400-token
arm is a capacity control. Compaction never triggered there.

## Read the results

At four requests (first edit, last service edit, first audit and finish),
the probe inspects successful ToolResults by call ID. Plan requires the
full original text. First edit requires its result. Check requires the
marked result with exit code zero. A result may remain visible after its
evidence goes stale. Derived summaries and task state may retain information
even when the original result disappears. These flags measure direct access
to evidence and cannot establish model recall.

| Correct script at finish | Plan | First edit | Check zero | Sum of estimated history tokens |
|---|---|---|---|---:|
| 600 recent | No | No | Yes | 10,655 |
| 600 compact | No | No | No | 10,245 |
| 600 working_set | Yes | No | No | 10,320 |
| 2,400 recent | Yes | Yes | Yes | 17,622 |
| 2,400 compact | Yes | Yes | Yes | 17,622 |
| 2,400 working_set | Yes | Yes | Yes | 13,184 |

The sums cover history across all requests and exclude provider billing.
The M31 scorer independently tracks repeated pairs, verification freshness
and verifier results. At 600 tokens only working_set still carried the
original plan before the last service edit. All arms carried the successful
check at the first audit. At finish none carried all three observations.
The [M34.2 follow-up](evidence_retention.md) tracks the same evidence in
task state and compacted history on every request.
