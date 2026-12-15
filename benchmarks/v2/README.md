# Benchmark v2

- [M35.4 live comparison](recovery_pilot.md) separates spontaneous loops from a matched repeated-read starting point.
- [M35.3 recovery advisory](exploration.md#m353-recovery-advisory) compares phase-specific suggestions and existing reminders on fixed trajectories.
- [M35.2 coding phases](exploration.md#m352-coding-phases) distinguishes repeated exploration, observed changes and post-check reads at advisory delivery.
- [M35.1 repeated exploration](exploration.md) compares candidate intervention points with existing budget reminders.
- [M34.4 live pilot](verification_pilot.md) compares four Docker-backed runs with and without verification context.
- [M34.3 verification context](evidence_retention.md#m343-optional-verification-context) adds freshness without displacing the migration plan.
- [M34.2 evidence retention](evidence_retention.md) tracks raw results, task state and compacted history across 558 requests.
- [M34.1 long-horizon context baseline](route_migration.md) compares three strategies across 22–25 steps.
- [M32–M33 workspace tracking](workspace_tracking.md) covers change detection and scan costs.

## Measurement boundaries (M36.6)

Use a fresh [CaseMetrics](../../scripts/benchmark_metrics.py) for each
task/configuration pair. The listener collects counts, scan time and step
indices without retaining prompts, tool output or workspace paths.

```python
from scripts.benchmark_metrics import CaseMetrics

metrics = CaseMetrics()
result = runner.run_case(task, config, listener=metrics.observe)
```

| Question | Evidence |
|---|---|
| Did the task pass? | The independent verifier supplies `result.task_success`. An Agent can finish with an incorrect workspace. |
| How many commands changed files? | Each observed interval with at least one creation, modification or deletion counts once. Partial coverage is counted separately and can overlap a change. |
| When was a reminder delivered? | M35.1 and M35.3 use `runtime_advisory_emitted` and the matching `context_built` estimate. Retries share one logical delivery. |
| What actually reached the model? | M34 visibility probes and live pilot meters inspect the model input. A retry can carry a hint again. Keep these measurements separate from delivery counts. |
| How many tokens were used? | M32.4, M34.4 and M35.4 sum reported input and output. Cached input is included in input. Missing usage propagates as unknown for that field. |

Run the regression checks from the repository root with
`.venv/bin/python -m pytest -q tests/test_benchmark_metrics.py tests/test_benchmark.py tests/test_smoke.py tests/test_m3*.py`.
These tests run fixed local fixtures and recompute saved reports without a
paid provider. Archive equality checks cover the recorded cases only. They
cannot establish that an advisory improves task success.

## M31 failure analysis

The most common failure in the archived coding pilots was reaching the step
limit during repeated exploration without a successful structured edit.
**Eight other runs reached the limit with a correct workspace.** Keep the
verifier result and the runtime end reason as separate axes.

## Reproduce from the repository root

```bash
.venv/bin/python -m scripts.m31 --history
.venv/bin/python -m scripts.m31 --controls
.venv/bin/python -m scripts.m31 --controls --docker
.venv/bin/python -m scripts.m31 --experiment /path/to/experiment.jsonl
.venv/bin/python -m scripts.m31 --external /path/to/run-record.json /path/to/receipt.json
```

Only the two control modes execute tools. They use fixed scripts, fresh
workspace copies and a trusted verifier outside each copy. The Docker option
uses the existing command backend and separate post-run Docker verifier.
The local mode is for this trusted fixture only. None of the modes calls a
provider. JSON output excludes raw commands, tool results and model text.
Use non-sensitive task, model and configuration identifiers.

The experiment reader consumes the existing ExperimentResult JSONL format.
Use one file per experiment with unique model/config/task/repetition keys.
Keep budgets, fixtures and policy settings fixed within a configuration.
Results group by model and configuration and retain individual task rows.
Use matched task sets and repetitions when comparing arms. The original
five-task suite, wire formats and runtime defaults remain unchanged.

## Archive audit

The [offline scorer](../../scripts/m31.py) reads eight reports containing
ordered coding diagnostics. Each count below describes archived rows.
Different pilots reuse fixtures and vary multiple settings. A comparison
between rows cannot identify the causal effect of a single policy.

| Report | Runs | Oracle passes | Step limit | Passed at limit |
|---|---:|---:|---:|---:|
| [600 history tokens](../results/m29-600.json) | 4 | 0 | 4 | 0 |
| [2,400 history tokens](../results/m29-2400.json) | 4 | 4 | 0 | 0 |
| [Working set](../results/m29-working-set.json) | 4 | 2 | 2 | 0 |
| [Adaptive](../results/m29-adaptive.json) | 9 | 8 | 6 | 5 |
| [Summary follow-up](../results/m293-summary-followup.json) | 2 | 2 | 1 | 1 |
| [Budget advisory](../results/m30-budget.json) | 6 | 1 | 6 | 1 |
| [Advisory follow-up](../results/m302-followup.json) | 3 | 1 | 3 | 1 |
| [Completion](../results/m30-completion.json) | 6 | 6 | 0 | 0 |
| **Archive counts** | **38** | **24** | **22** | **8** |

- All 14 failed workspaces showed a strict repeated span, no successful
  structured edit and step exhaustion. Three passing workspaces also showed
  a repeated span. An automatic stop on repetition would risk cutting off
  useful work. The oracle ran at termination only.
- Of eight passes at the limit, four ended with a marked post-edit zero,
  two with a stale check, one with a nonzero and one with no marked check.
  There are two separate questions for future trials. Does the model reach a
  useful edit earlier, and can it report an already verified result in time?
- The [M28 marker probe](../results/m28-pilot.json) stays separate. In C
  and D the marker was visible in 4/4 runs each, yet exact answers occurred
  in 2/4 and 3/4. A and B had zero visible markers and zero exact answers.
  M28 coding rows lack timelines. The M30 repetition report reuses earlier
  evidence and the M30.3.3 probe fixes the first two responses. All three
  are excluded from the coding counts.

## External failure analysis

All three [MIPS trials](../external/README.md) returned reward zero after
300 steps. The matched external oracle succeeded. The table combines the
receipts and [offline profiles](../results/m31-mips.json). Each local
RunRecord matched its receipt's SHA-256 digest and run ID. Use `--external`
with the corresponding originals to regenerate an individual profile.
The raw traces stay outside the repository.

| Trial | Whole-file reads | Commands | Strict repeated explorations | Successful edit steps (zero-based) | Final gap in active steps |
|---|---:|---:|---:|---|---:|
| Baseline | 225 | 189 | 149 | none | 300 |
| Advisory | 173 | 209 | 85 | 136 | 163 |
| Advisory repeat | 205 | 220 | 146 | none | 300 |

The first advisory run had fewer strict repeated explorations but still
spent 163 active steps after its last progress anchor. The final gap includes
novel operations too. All 618 command pairs lack structured exit codes in
these older traces. No marked validation was recorded. Shell mutations,
test outcomes and the exact cause of the failed implementation remain
unknown. [Gap definitions](../../docs/progress_gap_audit.md)

[M32.4 workspace tracking](workspace_tracking.md) compares command effects,
scan costs and six live runs. Tracking avoided two checks after unchanged
commands and caught a stale read after newline conversion. Both live arms
passed all three tasks. Tracking remains opt-in.

## Deterministic controls

[One isolated fixture](tasks/release_channel/task.json) supplies current and
obsolete instructions. Its visible check covers only the active channel.
The trusted verifier checks exact bytes for both files and rejects symlinks.
Eight scripted trajectories exercise the scorer with a four-step limit
and completion intervention disabled. Local and Docker output matched the
[recorded baseline](../results/m31-controls.json). Expected oracle failures
are deliberate negative controls. Their pass fraction measures no model skill.

| Control | Expected outcome |
|---|---|
| distractor | Follow current instructions and pass |
| wrong_target | Visible check passes despite damage to the archive, oracle fails |
| failed_then_fixed | Repeated nonzero checks followed by repair and a zero |
| stale_check | Check before edit in the same batch, final workspace passes |
| drift_after_check | A general command undoes a verified edit, oracle fails |
| repeat_to_limit | Unchanged reads until the limit, oracle fails |
| pass_at_limit | Correct workspace at the step limit |
| provider_failure | Provider exception after a correct edit, oracle passes |

User interruption is a separate durability control. Run
`.venv/bin/python -m pytest tests/test_durable_cli.py -k interrupt` to verify
that passive resume does not replay effects. The benchmark runner still
propagates KeyboardInterrupt. A provider failure is a distinct outcome.

## Metric contract

- Success uses independent verifier exit zero. Budget exhaustion counts
  both step and execution limits. Both rates divide by all cohort runs.
- Steps, tokens and estimated USD per pass include failed runs in the
  numerator. Pilot token totals include main and summary inputs and outputs
  exactly once per aggregate. USD uses archived estimates only. Missing
  usage, missing prices and zero denominators yield JSON null. Estimated
  history size never substitutes for provider usage.
- Repeated pairs use the [strict scorer](../../src/pureharness/evaluation/repetition.py)
  over closed pairs. A span needs at least two consecutive fully repetitive
  steps. The repeated pair rate divides repeated actions by all closed pairs.
- Post-edit coverage counts marked check attempts after the last successful
  structured edit, including unknown outcomes. The denominator excludes
  unpaired runs and runs without an observed edit. A later command or opaque
  operation flags a prior zero as uncertain. This is a conservative offline
  signal. It cannot certify a filesystem state.
- The later-zero rate counts runs with a marked nonzero followed by a
  marked zero among runs with a marked nonzero. Checks can differ. This
  describes a sequence of observations and cannot establish that a recovery
  policy caused a fix.
