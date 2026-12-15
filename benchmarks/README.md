# PureHarness benchmark

This directory contains a small, deterministic benchmark for comparing
PureHarness context and tool-exposure configurations. It is not a leaderboard
or a general benchmark platform.

[Benchmark v2](v2/README.md) adds offline failure analysis, metrics for saved
experiments and eight scripted controls. Run `.venv/bin/python -m scripts.m31 --history`
to inspect the archived pilots without executing tools or calling models.

The [workspace tracking report](v2/workspace_tracking.md) compares local
scan costs, scripted command effects and paired Docker runs with a live model.

The [route migration baseline](v2/route_migration.md) measures access to early
constraints and later checks across 22–25 steps without a model API.

The [recovery advisory pilot](v2/recovery_pilot.md) compares no guidance,
budget reminders and phase-specific suggestions across two tasks.

## What is measured

Each case is one task and one named configuration in a fresh copied workspace.
The Agent produces the canonical per-run `RunRecord`. After the Agent stops,
the harness independently executes the task's argv verifier. A zero verifier
exit code means `task_success=True`; an Agent
`end_reason="completed"` does not by itself mean the task succeeded.

The four standard configurations use an explicit 8,000 estimated-history-token
budget where applicable:

| Config | History | ToolResult projection | TaskState injection | Trajectory compaction | Tool exposure |
| --- | --- | --- | --- | --- | --- |
| `raw_baseline` | FullHistory | identity | disabled | identity | all |
| `budget_only` | TokenBudget | identity | disabled | identity | all |
| `context_engineered` | TokenBudget | deterministic | enabled | deterministic | all |
| `full_pureharness` | TokenBudget | deterministic | enabled | deterministic | task-declared static names |

`raw_baseline` is the closest baseline supported by PureHarness; it is still
the PureHarness runtime, not a raw provider request. Static selective exposure
is curated task metadata, not semantic or intelligent tool selection.
`declared_required_tools` is descriptive metadata only and is not a success
oracle or proof that a tool is necessary.

## Tasks

The five curated fixtures cover a short arithmetic fix, multi-file navigation,
large diagnostic output, a two-defect feedback repair, and a tool-exposure-sensitive
edit. Visible specifications and local diagnostics supply task requirements;
separate hidden verifiers check behavior. See [VALIDITY.md](VALIDITY.md) for
per-task contracts, deterministic controls and limits on mechanism attribution.
Task metadata is static JSON. Verification uses argv lists without a
shell, with a centralized 30-second timeout.

The on-disk trust boundary is explicit:

```text
benchmarks/tasks/<task>/
    task.json       static task/configuration metadata
    workspace/      canonical input copied for every case
    verifier/       trusted oracle, never copied into Agent workspace
```

Each task keeps its trusted verifier outside the canonical workspace fixture.
For every task/config pair, only the fixture is copied to a writable temporary
workspace and coding tools are bound to that copy. The runner snapshots the
trusted verifier before Agent execution, checks that the canonical verifier did
not change, and materializes the snapshot at a separate random path only after
the Agent stops. Verification runs against the copied workspace, then all
temporary files are removed. Editing a workspace-local `verify.py` therefore
cannot forge success.

A verifier non-zero exit is an ordinary task failure. Failure to start the
verifier, verifier timeout, and trusted-verifier mutation are distinct
benchmark infrastructure errors. The trusted verifier path is not sent to the
model. The default local command backend is still not a hostile-code sandbox;
Docker or a stronger future isolation boundary is required if arbitrary Agent
commands must be prevented from exploring other readable host paths.

## Results

`BenchmarkResult` schema version 1 embeds the M11 RunRecord and bounded
verification stdout/stderr previews. JSONL output stores one complete result per
line under a caller-selected path; generated `benchmarks/results/*.jsonl`
files are ignored by Git.

Per-config summaries retain raw success counts/rates, end reasons, model/tool
calls, steps, estimated history/TaskState/tool-schema token sums, and compaction
counts. Estimated tokens are cumulative provider-neutral model-facing
estimates. They are neither unique-context size nor provider billing tokens.
No weighted composite score is calculated.

Unit tests use only deterministic scripted models and local temporary
workspaces. They require no API key or network access. Comparable experiments
must supply a model factory that creates a fresh, equivalent model for every
case; result metadata records configuration identity but does not attempt to
enforce provider determinism.

M13 adds an optional controlled real-model runner and repeated-trial evidence
format. See [REAL_MODEL_EXPERIMENT.md](REAL_MODEL_EXPERIMENT.md). It remains
manual, API-backed, potentially costly, and outside deterministic pytest.

Third-party Harbor / Terminal-Bench evidence is separate from this controlled
benchmark. See [external evidence receipts](external/README.md) for the offline
extractor, task-matched Oracle health gates, and reward/runtime distinctions.

From a repository checkout, the installed CLI exposes the same benchmark and
experiment abstractions:

```bash
pureharness benchmark \
  --task simple_fix \
  --config raw_baseline \
  --repetitions 1 \
  --output benchmarks/results/first-run.jsonl
```

The default tasks root is relative to the current working directory, so run
this command from the repository root or pass `--tasks-root`. The harness is a
small controlled study: five curated tasks, approximate provider-neutral token
estimates, no provider usage accounting, no statistical analysis, and no claim
that success generalizes beyond these fixtures. The benchmark harness does not
automatically rerun failed cases; configured repetitions are separate trials.
Within each case, the Agent's bounded model-request retries and context recovery
still apply.

## Offline context ablation

Run from the repository root with the original Harbor jobs present locally.
The public receipts alone contain insufficient data to reconstruct tool pairs.

```bash
.venv/bin/python -m scripts.context_ablation benchmarks/external/receipts/*.json --repeats 3
```

The script checks each RunRecord digest and run ID against its receipt. It
uses the fixed user message `Recorded task` because the original prompt is
absent. It appends recorded tool pairs in execution order without invoking
models, tools, policies or verifiers. It omits Skills, schemas, ephemeral
guidance and provider serialization. JSONL output contains aggregate measures
and receipt filenames. Keep the underlying jobs private.

The timing experiment fixes the engineered context configuration and rotates
the order of three implementations. It checks the complete TaskState, rendered
state and CompiledContext for equality at every recorded step. Full rebuild
uses the current Session snapshot, reducer and compiler, not a historical
checkout. Incremental reuses the prefix and projected units. Cached also
reuses deterministic representations of old tool units within a run. All
three reselect the recent window and apply the history budget. Timings include
snapshot preparation, reduction, compilation and state rendering. They exclude
input loading, equality checks, history appends, model calls and tool execution.

Local sample with an 8,000 estimated-token history budget. Each cell is median
elapsed milliseconds for one entire trajectory across three passes.

| Receipt | Steps | Full rebuild | Incremental | Cached |
|---|---:|---:|---:|---:|
| regex-log | 10 | 1.253 | 0.447 | 0.454 |
| sqlite-db-truncate | 113 | 222.145 | 91.293 | 15.803 |
| MIPS baseline | 300 | 2621.752 | 624.963 | 105.946 |
| MIPS advisory | 300 | 2575.491 | 716.222 | 97.783 |
| MIPS advisory repeat 2 | 300 | 2655.520 | 621.780 | 103.699 |

All 1,023 comparisons agreed. Long MIPS traces dominate this sample. The
shortest trace showed no measurable benefit from caching old units.

The separate component comparison holds the recorded actions fixed.
Budget-only compilation overflowed at 36 prefixes. ToolResult projection
reduced that count to zero. Each overflow is counted independently and later
prefixes are still evaluated. Adding trajectory compaction reduced cumulative
dropped units from 189,988 to 98,317. A dropped unit may count at many steps.
Among the 1,018 adjacent request pairs, placing changing state after history
increased the sum of identical leading items from 0 to 21,928. This is a
message-level proxy with constant Skills excluded. Actual provider cache
usage, billing, semantic retention and task success require separate trials.
