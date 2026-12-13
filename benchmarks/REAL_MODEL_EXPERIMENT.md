# Controlled real-model experiment

## Purpose

This optional experiment measures whether PureHarness context and tool-exposure
configurations produce observable differences with the same real model. It does
not establish general model quality or statistical significance.

The frozen comparison dimensions are:

- the same curated task prompt and trusted verifier;
- a fresh copy of the same fixture for every case;
- the same DeepSeek model name;
- the same default ToolPolicy and local ExecutionBackend;
- the same `max_steps`;
- the four named M12 configs: `raw_baseline`, `budget_only`,
  `context_engineered`, and `full_pureharness`.

Only the declared context/projection/TaskState/compaction/exposure configuration
changes between comparable cases.

The internal fixtures are controlled micro-benchmarks, not leaderboard evidence;
see [VALIDITY.md](VALIDITY.md) for their visible contracts and hidden oracles.
Retain the fixture Git revision separately: results from different prompt/oracle
revisions must not be pooled as the same frozen experiment. A single run is a
pilot, and task success alone does not prove the intended mechanism occurred.

## Running

Real experiments are manual and require `DEEPSEEK_API_KEY`. Load it from the
environment or a local uncommitted `.env`, then start with one task, one config,
and one repetition to understand cost:

```bash
.venv/bin/python examples/run_real_benchmark.py \
  --task simple_fix \
  --config raw_baseline \
  --repetitions 1 \
  --output benchmarks/results/first-run.jsonl
```

Repeat `--task` or `--config` to select multiple values. Omitting them runs
all five tasks and all four configs. Total API-backed Agent runs are:

```text
selected tasks × selected configs × repetitions
```

This can incur material API cost. The runner executes cases serially and does
not automatically rerun failed cases; configured repetitions are separate
trials. Within each case, the Agent's bounded model-request retries and context
recovery still apply.

## Evidence and metrics

Each JSONL line is an `ExperimentResult` schema-version-1 object containing:

- model ID and one-based repetition;
- monotonic wall-clock duration for the complete benchmark case;
- the complete `BenchmarkResult`, including oracle outcome and bounded
  verifier evidence;
- the M11 RunRecord with end reason, steps, model/tool calls, tool-result
  errors, approximate context/TaskState/schema token sums, and compaction
  counts.

The terminal summary reports per config run/success counts, success rate,
average steps, model calls, tool calls, tool failures, and duration. The Python
summary also exposes cumulative estimated token and compaction metrics. No
weighted score is calculated.

Provider-exact input/output token usage is not currently available through the
Model protocol and is not added to RunRecord for this experiment.

## Interpretation and limitations

Model outputs are nondeterministic even under frozen harness conditions. Use
multiple repetitions and retain raw JSONL evidence. Small sample differences
must not be described as statistically significant or as proof that one config
is universally best.

Task success comes only from the trusted external verifier. Agent
`end_reason="completed"` remains a separate runtime outcome. Estimated tokens
are provider-neutral approximations, not billing usage. The default local
execution backend is not a security sandbox.

Ordinary pytest never runs this script, reads an API key, or makes network
requests. No real-model experiment result is committed or claimed by M13 unless
the command is deliberately run by a user.

## M28 context pilot

This separate pilot uses a 600 estimated-token history window. Task state,
tool schemas and provider framing can increase actual input beyond that window.
A rebuilds the derived state and context each step. B uses incremental updates.
C adds one optional model summary of old tool evidence. D also places derived
state after history. All four retain the raw Session. Provider cache hits are
independent observations and can carry across cases.

The paid runner needs a DeepSeek key. Coding cases also need Docker and a local
`python:3.12-bookworm` image. Agent commands run against a fresh copy. A separate
container gets the trusted verifier after the run. The runner creates new files
exclusively. Use fresh output names when repeating the experiment.

```bash
for rotation in 0 1 2 3; do
  .venv/bin/python -m scripts.m28 --task retention --rotation "$rotation" \
    --output "benchmarks/results/m28-retention-$((rotation+1)).jsonl" || break
done
.venv/bin/python -m scripts.m28 --task long_horizon --rotation 2 \
  --output benchmarks/results/m28-coding-1.jsonl
.venv/bin/python -m scripts.m28_report benchmarks/results/m28-*-?.jsonl
```

Only the last command is offline. Supply one complete four-arm file per
rotation. Each retention case allows one step and three model attempts. Each
coding case allows eight steps and ten attempts. Summary calls share the
attempt budget. Main and summary output limits are 1024 and 128 respectively.

### 2026-12-13 pilot

[Aggregate usage and outcomes](results/m28-pilot.json) cover four retention
rotations and one coding rotation. Each retention rotation shares a new random
identifier buried in the first of 20 synthetic tool results. Visibility measures
whether the identifier reached the main request. Success requires an exact
answer after trimming outer whitespace. The one-step probe cannot measure
incremental reuse across steps.

| Arm | Identifier visible | Exact answer | Coding verifier | Main input tokens across both tasks | Summary input tokens |
| --- | --- | --- | --- | ---: | ---: |
| A | 0/4 | 0/4 | 0/1 | 15806 | 0 |
| B | 0/4 | 0/4 | 1/1 | 16037 | 0 |
| C | 4/4 | 2/4 | 0/1 | 15902 | 7290 |
| D | 4/4 | 3/4 | 0/1 | 15977 | 7280 |

Every coding run exhausted eight steps. Only the external verifier determines
coding success. These samples cannot rank the arms or isolate the effect of
state placement. C and D generate independent summaries, and provider cache
warmth varies. Keep summaries and reordered state opt-in pending replication.

The offline estimate uses [Flash off-peak pricing](https://api-docs.deepseek.com/quick_start/pricing/)
in USD per million tokens ($0.003 cached input, $0.15 uncached input, $0.60
output). The legacy model identifier routes to Flash. The 58 measured calls
cost an estimated $0.007454 including $0.001753 for summaries. Missing usage
leaves the affected estimate unknown. Billing records remain authoritative.

## M29.1 coding trajectory diagnostics

The coding runner now projects each finished BenchmarkResult into an ordered
timeline. RunRecord and Session schemas are unchanged. To diagnose older
ExperimentResult JSONL offline, run the following command from the project root.

```bash
.venv/bin/python -m scripts.m29 benchmarks/results/m24-level5-long-horizon.jsonl
```

M28 aggregate files lack tool traces. The two new runs below use fresh
workspaces and the same CDAB order, model, task and eight-step limit. The first
command inside the loop is paid and requires Docker. The second is offline.
Keep budgets separate when aggregating.

```bash
for budget in 600 2400; do
  output="benchmarks/results/repeat-$budget.jsonl"
  .venv/bin/python -m scripts.m28 --task long_horizon --rotation 2 \
    --history-budget "$budget" --output "$output" || break
  .venv/bin/python -m scripts.m28_report "$output"
done
```

Timeline steps and repeat references are zero-based. Each repeat points to the
previous identical action, ignoring call IDs. Unchanged reads require equal
result text, error state and exit code, and exclude failed reads. Arguments,
paths, output text and fingerprints are omitted. Only explicit edit tools
count as edits. A successful edit call does not establish a useful change.
Shell commands may also change files. Only a command marked for verification
counts as a local check. Missing exit codes remain unknown. Tool errors,
nonzero exits and trusted oracle outcomes are recorded separately.

| History budget | Oracle passes | Unchanged repeats / reads | Successful edit calls | Post-edit marked checks | Total input tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| [600](results/m29-600.json) | 0/4 | 48/60 | 0 | 0 | 52,294 |
| [2400](results/m29-2400.json) | 4/4 | 0/12 | 4 | 8 | 36,714 |

At 600 all four runs spent eight steps reading files. At 2400 they finished
in four to six steps. Neither summary-enabled arm requested a summary at 2400.
The budget also changes the compaction trigger and the raw recent window.
The offline probe in `tests/test_m29.py` compiles all six orders of three
fixture reads with synthetic call IDs. Only the last raw result survives at
600. All three survive at 2400. This reproduces a mechanism for lost detail
without claiming that the probe reconstructs any particular live request.

Each cell has one sample per arm. The lower budget ran first, cache warmth
varied and model outputs were stochastic. The earlier M28 B run passed at
600. These results support testing raw history retention across more tasks
before changing runtime defaults.

## M29.2 working set comparison

[Two paired runs](results/m29-working-set.json) used the same eight steps,
600 estimated history tokens, task state, tool selection and Docker verifier
as M29.1. B uses incremental deterministic trajectory compaction. W uses
incremental projection with working set selection and identity trajectory
compaction. Neither requests model summaries. The paired comparison measures
the combined change in selection and compaction.

| Arm | Oracle passes | Unchanged repeated reads | Model calls | Input tokens | Output tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| B | 0/2 | 20 | 16 | 25,127 | 981 |
| W | 2/2 | 2 | 12 | 19,256 | 1,058 |

One W run used more input tokens than its paired baseline. Across both pairs
input fell by 23.4%. The sample is small and limited to one fixture. The
offline probe in `tests/test_working_set.py` covers six read orders using
25-character call IDs. Longer IDs and larger files can still force evictions.

To repeat, use fresh output names. The first two commands require Docker and
a paid model key. The last command aggregates offline.

```bash
.venv/bin/python -m scripts.m28 --task long_horizon --compare-working-set --rotation 0 --output benchmarks/results/m292-bw.jsonl
.venv/bin/python -m scripts.m28 --task long_horizon --compare-working-set --rotation 1 --output benchmarks/results/m292-wb.jsonl
.venv/bin/python -m scripts.m28_report benchmarks/results/m292-bw.jsonl benchmarks/results/m292-wb.jsonl
```

## M29.3 adaptive working set

[Initial comparison](results/m29-adaptive.json) across three fixtures, one
run per arm per fixture. B retains the deterministic baseline. W adds adaptive
working set selection and post-command checks. S also permits one summary
call. Each run allows eight steps and ten model attempts, including summaries.
For large_output all arms use the same short projection above 1,450 characters,
retaining a 650-character head, a 450-character tail and an omission marker.
This keeps the large report within the 600 estimated-token history budget.

| Arm | Long horizon | Multi-file | Large output | Unchanged repeated reads | Input tokens including summaries |
| --- | --- | --- | --- | ---: | ---: |
| B | Pass | Pass | Fail | 26 | 42,669 |
| W | Pass | Pass | Pass | 1 | 42,740 |
| S | Pass | Pass | Pass | 1 | 42,576 |

Only the trusted verifier determines pass or fail. Fewer repeated reads
coincided with similar total input. The two initial summary calls produced
no visible summary. The summary prompt now accounts for message framing
and requests a shorter response. In a [separate follow-up](results/m293-summary-followup.json)
both S cases passed. Long horizon included a summary and large output needed
no summary call. These data do not establish a summary advantage.

The commands below run the current code, including the revised prompt.
The first three require Docker and a paid provider key. Use fresh filenames.

```bash
.venv/bin/python -m scripts.m28 --task long_horizon --adaptive --rotation 0 --output benchmarks/results/m293-long_horizon.jsonl
.venv/bin/python -m scripts.m28 --task multi_file --adaptive --rotation 1 --output benchmarks/results/m293-multi_file.jsonl
.venv/bin/python -m scripts.m28 --task large_output --adaptive --rotation 2 --output benchmarks/results/m293-large_output.jsonl
.venv/bin/python -m scripts.m28_report benchmarks/results/m293-*.jsonl
```

## M30.1 offline repetition evidence

Use the following commands to inspect one saved RunRecord or reproduce the
[historical comparison](results/m30-repetition.json) from the saved M29
reports. Neither command invokes a model, tool, verifier or backend.

```bash
.venv/bin/pureharness inspect run.json --repetition
.venv/bin/python -m scripts.m30 benchmarks/results/m29-*.json benchmarks/results/m293-summary-followup.json
```

The standalone inspection returns one JSON document with its own schema
version, end reason, unpaired call count, repeated action counts and spans.
The existing `inspect --json` still returns the RunRecord. New coding
diagnostics include the same counts and spans under `repetition_evidence`.

A counted repeat matches an earlier step's exact action, result text, error
state and exit code. Only successful read tools and explicitly marked checks
with known exit codes qualify. Counts separate reads, zero exits and nonzero
exits. Edits, general commands, unknown tools, errors, missing exit codes on
checks and step gaps reset comparison. A marked check also resets earlier
read comparisons because it may change files. A step qualifies only if all
its actions qualify. A span covers at least two consecutive qualifying steps
with inclusive zero-based endpoints. The threshold is a diagnostic choice
for short runs. The runtime's opt-in stagnation advisory remains unchanged.

| M29 cohort | Runs | Runs with spans | Oracle passes among flagged runs |
| --- | ---: | ---: | ---: |
| 600-token pilot | 4 | 4 | 0 |
| 2400-token pilot | 4 | 0 | 0 |
| Paired working set | 4 | 2 | 0 |
| Adaptive comparison | 9 | 3 | 2 |
| Summary follow-up | 2 | 0 | 0 |

All nine flagged runs contained repeated exploration. Two other runs each
had one repeated zero-exit verification. No sustained verification span
appeared. The two flagged passes were the adaptive baseline's long_horizon
and multi_file runs. Both repeated reads at steps 5 through 7. The oracle
ran only at termination, so the first step at which the solution was correct
is unknown. The cohorts use different configurations and overlap in task
choice. These counts describe this archive and cannot establish a stopping
rule or predict whether another step would help.

## M30.2 budget advisory

The [initial pilot](results/m30-budget.json) paired B with G, which adds the
two-step advisory to the same incremental deterministic baseline. Both used
600 estimated history tokens, eight steps, ten physical attempts, no summary
and the same Docker verifier. The large output case used the short projection.
The meter records one-based physical request numbers containing a system
budget hint. A retry can therefore appear twice for one logical delivery.

| Task | B oracle | G oracle | G hint requests | Revised G oracle | Revised G hint requests |
| --- | --- | --- | --- | --- | --- |
| Long horizon | Fail | Fail | 7 | Fail | 5 |
| Multi-file | Pass | Fail | 5 | Pass | 8 |
| Large output | Fail | Fail | None | Fail | 5 |

The first implementation discarded all reads in a step containing a command.
The revised version retains the read suffix as a baseline. The [separate G
follow-up](results/m302-followup.json) used the revised logic. All nine runs
exhausted their eight steps. The final multi-file hint arrived on the last
request. The external verifier establishes the result after the run and
cannot attribute the repair to that hint. The small sample and unmatched
follow-up provide no evidence for enabling this option by default.

To run fresh comparisons with the revised logic, use fresh output paths.
The first three commands require Docker and incur model charges. The last
command aggregates offline.

```bash
.venv/bin/python -m scripts.m28 --task long_horizon --compare-budget --output benchmarks/results/m302-new-long.jsonl
.venv/bin/python -m scripts.m28 --task multi_file --compare-budget --rotation 1 --output benchmarks/results/m302-new-multi.jsonl
.venv/bin/python -m scripts.m28 --task large_output --compare-budget --output benchmarks/results/m302-new-large.jsonl
.venv/bin/python -m scripts.m28_report benchmarks/results/m302-new-*.jsonl
```

## M30.3.2 fresh verification comparison

The [six-run pilot](results/m30-completion.json) compares the default coding
completion policy (W) with fresh verification (F). Both use the adaptive
working set, 600 estimated history tokens, eight steps, ten physical attempts
and the Docker verifier. Both use short result projection for large_output.
The model receives no semantic summaries or budget advisories.

| Arm | Final answers | Oracle passes | Model calls | Input tokens | Output tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| W | 3/3 | 3/3 | 22 | 41,245 | 2,310 |
| F | 3/3 | 3/3 | 21 | 39,111 | 1,833 |

All F runs received completion evidence guidance. Only large_output used the
reserved answer step. No live case triggered a reconsideration. A scripted
Docker integration test separately exercises a failed check, a subsequent
edit in the same batch, a premature answer, rechecking and a tool-free final
answer. The pilot has one run per task and policy. It cannot establish a
reliable efficiency or success advantage. In the diagnostic output,
`completion_hints` uses one-based physical attempt numbers and
`reserved_answer_steps` uses zero-based logical steps.

The first three commands use Docker and a paid model. Use fresh output paths.
The final command aggregates the results offline.

```bash
.venv/bin/python -m scripts.m28 --task long_horizon --compare-completion --output benchmarks/results/m3032-long_horizon.jsonl
.venv/bin/python -m scripts.m28 --task multi_file --compare-completion --rotation 1 --output benchmarks/results/m3032-multi_file.jsonl
.venv/bin/python -m scripts.m28 --task large_output --compare-completion --output benchmarks/results/m3032-large_output.jsonl
.venv/bin/python -m scripts.m28_report benchmarks/results/m3032-*.jsonl
```

## M30.3.3 controlled stale verification

The [paired probe](results/m3033-stale.json) fixes the first two model
outputs on independent copies of simple_fix. Each run reads calculator.py,
fails a marked arithmetic check, patches the function, runs a general
version command and offers an early answer. All tools run through Agent.
The version command supplies execution evidence while leaving the marked
check stale. The external Docker verifier checks the final workspace.

| Policy | Live calls | Marked checks after edit | Last marked exit | Oracle exit |
| --- | ---: | ---: | ---: | ---: |
| Default W | 0 | 0 | 1 | 0 |
| Fresh F | 3 | 1 | 0 | 0 |

W accepted the scripted candidate. F requested reconsideration. DeepSeek
read the file again, ran a passing marked check and answered. Its three
calls used 3,998 input tokens and 323 output tokens. Hint indices count
only live calls. Both arms already had the correct patch. This single
controlled case tests the response to a forced early answer. It cannot
estimate natural trigger frequency, task success gains or cost savings.

Run `.venv/bin/python -m scripts.m3033` from the project root with Docker
and DeepSeek credentials. Each arm allows up to three paid calls after the
two scripted steps. The script prints sanitized JSON to stdout.
