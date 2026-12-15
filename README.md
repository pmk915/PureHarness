English | [简体中文](README.zh-CN.md)

# PureHarness

[![CI](https://github.com/pmk915/PureHarness/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pmk915/PureHarness/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)](pyproject.toml)
[![Version 0.2.0](https://img.shields.io/badge/version-0.2.0-167D67)](CHANGELOG.md)
[![MIT](https://img.shields.io/badge/license-MIT-555555)](LICENSE)

**A small Python runtime for long-running agents that use tools.** Preserve
raw history across turns, control what the model can see and do, and
inspect why a run ended. Coding tasks are the primary test workload.

[Quick start](#quick-start) · [Architecture](#architecture) · [Context engineering](#context-engineering) · [Benchmarks](#benchmark-results) · [Changelog](CHANGELOG.md)

**In 0.2.0** you can keep recent file reads in a small context window,
measure repeated work and reserve the last model attempt for a final answer.
The new request policies are opt-in.

<p><a href="docs/assets/cli-compact.png"><img src="docs/assets/cli-compact.png" alt="Offline CLI demo reading two files, applying a patch and verifying the result" width="800"></a></p>

*The model responses are scripted. The CLI reads files, applies a patch and
runs a check in a temporary workspace.* [Reproduce this run](docs/cli_demo.md)

## Quick Start

Use Python 3.11+ on Linux, macOS or WSL. The demo runs offline after installation.

```bash
git clone https://github.com/pmk915/PureHarness.git
cd PureHarness
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[cli]'
.venv/bin/python examples/cli_demo.py
```

At the prompt, enter each line separately.

```text
Fix add in calculator.py and verify it with check_add.py.
/eval
/exit
```

Look for **5 steps, 4 tool calls, 1 edit and 1 successful verification**.
Run `.venv/bin/python examples/cli_demo.py --verbose` to see how context
and tool visibility change between steps.

### Run with a model

Set `DEEPSEEK_API_KEY` in your environment or an untracked `.env`.
Provider calls can incur charges. Start with a disposable, trusted workspace.
Local commands inherit your OS permissions. `--docker-commands` runs command
and Git tools in Docker and disables background process tools. File tools
still access the workspace directly. [Execution boundaries](docs/security.md)

```bash
.venv/bin/pureharness run "Fix the failing test and verify the change" \
  --workspace /path/to/workspace --record run.json
.venv/bin/pureharness inspect run.json --repetition
```

Inspection runs offline. The repetition report includes counts and spans
without raw arguments or result text.

## Architecture

`Agent` advances one synchronous loop. Each model request sees a derived
view of the session and a selected set of tool definitions.

```mermaid
flowchart TD
    S["Session · raw history"] --> C["Context + TaskState"]
    C --> M["Model request"]
    T["ToolSelector · visibility"] --> M
    M -->|tool calls| X["ToolExecutor · policy and approval"]
    X -->|allowed| B["Tools and execution backend"]
    B -->|raw call and result pairs| S
    M -->|candidate answer| F["CompletionPolicy"]
    F -->|recheck| C
    F -->|accept| R["Finish run · RunRecord"]
    R --> E["Offline evaluation"]
    O["Independent verifier"] --> E
```

An accepted answer enters the session. Every run produces a `RunRecord`,
including failures and interruptions. Live events feed the CLI and JSONL
renderers. [Runtime design](docs/architecture.md) · [Event formats](docs/observability.md)

## Context engineering

A command can return thousands of lines. PureHarness keeps the original
result in `Session` and budgets the representation sent to the model.

```mermaid
flowchart TD
    H["Raw history"] --> U["Group complete tool calls and results"]
    U --> P["Project large results"]
    P --> D["Select history or compact older units"]
    P --> W["Optional working set · prioritize current reads"]
    D --> V["Selected history"]
    W --> V
    H -.-> A["Optional summary of omitted pairs"]
    A -.-> V
    V --> L["Check configured request limits"]
    K["TaskState, skills, guidance and tool schemas"] --> L
    L --> Q["Model input"]
```

The compiler keeps tool interactions intact. If a required unit cannot fit,
the request fails explicitly. Summaries expire at the end of the run and
never replace raw history.

| One-shot option | What changes |
|---|---|
| `--working-set --history-token-budget 600` | Prioritize recent whole-file reads. After a command, retain only confirmed unchanged reads. The pilot used 600 estimated history tokens. |
| `--summary-model MODEL` | Send eligible raw tool pairs to another model. Requires a history budget or context limits. Review sensitive data and extra costs first. |
| `--state-after-history` | Move dynamic state after history for cache experiments. |
| `--track-workspace-changes` | Report bounded workspace change counts around each `run_command`, locally or with Docker. Adds two scans per command. [Event fields](docs/observability.md#command-workspace-evidence) [Scan costs and coverage](benchmarks/v2/workspace_tracking.md) |
| `--budget-advisory` | Show remaining budget after two unchanged repeated read-only steps. Mutually exclusive with `--stagnation-advisory`. |
| `--verification-context` | Show the latest marked check, exit status and freshness when space permits. [Evidence and cost](benchmarks/v2/evidence_retention.md#m343-optional-verification-context) |
| `--fresh-verification` | Request at most one recheck after an edit. Reserve the final step or attempt, including retries, for a tool-free answer. A one-step run exposes no tools. |

Use `run --output jsonl` and inspect `payload.completion_evidence_state` on
`coding_evidence_snapshot` events. A marked zero exit describes a command.
Combine `--track-workspace-changes` with `--working-set` or `--fresh-verification`
to discard affected reads or flag stale checks. Inspect `payload.fresh_verification_state`
for the [bounded freshness assessment](docs/architecture.md#working-set-and-verification-freshness-m323).
[Context settings](docs/architecture.md#run-local-context-and-optional-experiments) · [Verification limits](docs/architecture.md#request-budgets-and-evidence-scope-m3033)

## Benchmark results

[Benchmark v2](benchmarks/v2/README.md) tracks evidence across long tasks.
In a [four-run Docker pilot](benchmarks/v2/verification_pilot.md), both
runs with verification context passed the external verifier, as did one
baseline run. The failed baseline never reached a marked check. The sample
is too small to attribute the difference to the new option.

In a [working set pilot](benchmarks/results/m29-adaptive.json),
`deepseek-v4-flash` ran once per configuration on each of three fixtures
with a 600-token history budget. A separate verifier checked the workspace.

| Configuration | Verifier passes | Repeated reads of unchanged files | Input tokens |
|---|---:|---:|---:|
| Deterministic baseline | 2/3 | 26 | 42,669 |
| Adaptive working set | 3/3 | 1 | 42,740 |
| Working set with optional summary | 3/3 | 1 | 42,576 |

Repeated reads fell while total input stayed similar. Neither summary
generated in this pilot reached the main model. This small sample cannot
establish a general success rate or a summary benefit.

A [separate verification pilot](benchmarks/results/m30-completion.json)
recorded 3/3 passes with each policy. No run triggered reconsideration.
A [controlled early answer](benchmarks/results/m3033-stale.json) did trigger
a recheck and a passing post-edit command. [Method and limitations](benchmarks/REAL_MODEL_EXPERIMENT.md) · [External trials, including failures](#terminal-bench-external-evidence)

## Interactive CLI demo

Launch `.venv/bin/pureharness --workspace /path/to/workspace` for a live
session. The [offline demo](docs/cli_demo.md) also supports plain and JSONL output.

With the CLI extra and a real terminal, the default compact Rich display shows
the workspace/model/session header, relevant file and command activity,
verification outcomes, failures, and a separated assistant response.
The commands below assume the installed executable is on your PATH:

```bash
pureharness
pureharness --verbose
pureharness --plain
pureharness --locale en
pureharness --locale zh-CN
```

`--verbose` exposes detailed human observability; `--plain` forces deterministic
plain text. Redirected output also falls back to plain text.
The default locale is English; Chinese localization applies to Rich rendering,
while plain output remains English. `--plain --verbose` is rejected.

Verbose mode exposes context construction, history/context accounting, model
invocation, exposed-tool counts and estimated schema tokens, tool policy
decisions, and tool execution. The real capture below shows early repeated
model/tool cycles, not final completion; the compact image above shows the full
flow. It uses the same offline scripted model, not a live LLM provider.

<details>
<summary>Verbose runtime observability — real screenshot</summary>

<p><a href="docs/assets/cli-verbose.png"><img src="docs/assets/cli-verbose.png" alt="Real verbose offline scripted CLI demo showing context accounting, model requests, exposed-tool metadata, policy decisions, and file-read cycles" width="760"></a></p>

</details>

Try a small task in a disposable workspace, then inspect the session:

| Command | Purpose |
|---|---|
| `/help` | Show available commands |
| `/status` | Show workspace, model, latest run, and context usage |
| `/session` | Show durable identity and history/run counts |
| `/runs` | List the latest 10 RunRecords |
| `/eval` | Inspect execution metrics, diagnosis, and recovery guidance |
| `/exit` | Save and leave |

Optional input editing supports in-memory history and slash-command completion.
Enter submits; Alt+Enter inserts a newline. Ctrl+C cancels input or interrupts
the current run; Ctrl+D exits. See the [CLI architecture](docs/architecture.md)
for input fallback, embedding, and approval details.

```bash
pureharness sessions
pureharness resume <session-id>
pureharness --workspace /path/to/workspace --continue
```

Sessions default to `~/.pureharness/sessions`; `PUREHARNESS_HOME` relocates them.
Resume restores raw history and waits for a new turn, never repeating historical
model calls or tools. `--continue` requires a matching saved workspace.
`--record-dir PATH` exports an additional RunRecord per interactive turn.

For a separate provider-backed example, the
[coding demo](examples/coding_agent_demo.py) uses a temporary workspace and
real provider calls; it is not an offline test.

## Reliability mechanisms

- Context selection preserves complete tool-call/result units; deterministic
  projection and compaction leave raw Session history intact.
- Structured edits require prior observation of existing files and recheck
  freshness before execution. Indirect command mutations are not inferred.
- Explicit `purpose="verification"` observations can trigger a bounded neutral
  completion recheck. PureHarness neither automatically runs tests nor decides
  whether the task is correct.
- Recoverable model-output errors and provider context overflow have bounded
  retry/rebuild paths. Interrupted, uncertain tool effects are never
  automatically retried.
- Strict stagnation evidence describes exact unchanged repetition. The optional
  bounded advisory is separate; offline progress-gap evidence records activity
  without new structured mutation/verification anchors. Neither is task failure.
- Skills provide versioned procedural guidance, not authorization or an
  independent source of state.

Policy, approval, and isolation are different boundaries. Approval is one-time
and fails closed without an explicit approving decision; one-shot mode has no
interactive approval handler. Local execution is not isolated; the optional
Docker backend is not a hardened hostile multi-tenant boundary.
Read the [security model](docs/security.md) before exposing workspaces or secrets.

## Observability

`RunRecord` is finalized per-run evidence; JSONL events are live occurrence-time
observations. `ProgressSnapshot` tracks action counts and repetition, while
coding evidence tracks structured mutations and explicitly marked verification.
Offline stagnation and progress-gap evaluation distinguish exact repeats,
novel actions, and missing structured anchors without judging task correctness.

Machine output is separate from the interactive display:

```bash
pureharness run "fix the failing test" --workspace /path/to/workspace --output jsonl
pureharness inspect run.json --json
pureharness sessions --json
```

JSONL mode emits only JSON events on stdout; diagnostics go to stderr.
Observational replay never executes models or tools. Versioned external
receipts combine bounded runtime facts with separately recorded external
outcomes. See the [observability guide](docs/observability.md).

## Evaluation

Three complementary evidence layers keep execution and correctness separate:

1. **Internal deterministic benchmarks:** isolated copied workspaces and trusted
   verifiers compare context/tool-exposure configurations. Unit tests use
   scripted models; real-model experiments are explicitly API-backed.
   See the [benchmark guide](benchmarks/README.md),
   [fixture validity audit](benchmarks/VALIDITY.md), and
   [experiment protocol](benchmarks/REAL_MODEL_EXPERIMENT.md).
2. **External Terminal-Bench pilots:** task-matched Oracle health gates and
   recorded rewards remain separate from runtime end reasons.
   See the [external evidence pack](benchmarks/external/README.md).
3. **Failure analysis and receipts:** deterministic metrics, rule-based
   diagnosis, reports, and recovery guidance consume trajectories offline;
   strict stagnation and progress-gap evidence describe observed behavior.
   See the [evaluation package](src/pureharness/evaluation/) and
   [progress-gap audit](docs/progress_gap_audit.md).

The CLI's protocol-completion metric is not verified task success. Recovery
guidance does not execute changes. There is no universal AgentScore or aggregate
external ranking.

For project introductions, engineering stories, and evidence-grounded Q&A,
see the [interview guide](docs/interview_guide.md).

## Terminal-Bench external evidence

Failures are part of the evidence. The committed pack includes these five
individual pilots, all recorded with `deepseek-v4-flash`:

| Task | Treatment / revision | External reward | Runtime end reason | Steps |
|---|---|---:|---|---:|
| sqlite-db-truncate | context-atomicity fix / `83abbf4` | 1 | completed | 113 |
| regex-log | context-atomicity fix / `83abbf4` | 1 | completed | 10 |
| make-mips-interpreter | baseline / `83abbf4` | 0 | max_steps_exceeded | 300 |
| make-mips-interpreter | bounded advisory / `afca7d2` | 0 | max_steps_exceeded | 300 |
| make-mips-interpreter | bounded advisory, repeat2 / `afca7d2` | 0 | max_steps_exceeded | 300 |

The generic context-atomicity correction is covered by
[regression tests](tests/test_context_atomicity.py); the recorded post-fix
sqlite-db-truncate pilot completed with reward 1. The regex-log pilot also
completed with reward 1. These outcomes do not establish a general success rate.

make-mips-interpreter remained unsolved under the evaluated DeepSeek /
300-step configuration. Advisory delivery is recorded in both advisory-enabled
pilots, but reliable task-level improvement has not been established.
Each receipt links to a separately recorded, task-matched Oracle trial with
reward 1 and exceptions 0; the MIPS receipts share the same Oracle trial.
Oracle health is not agent success.

See the [receipt index and limitations](benchmarks/external/README.md) for full
revisions, task identities/checksums, source hashes, and individual JSON receipts.
Pack validation checks committed receipt/index consistency—not source
authenticity or task correctness—and does not rerun Harbor.
Runtime completion, external reward, mutation evidence, and advisory delivery
must not be conflated. These are pilots, not a leaderboard or causal study.

## Repository structure

```text
src/pureharness/       Runtime interfaces and concrete adapters
  evaluation/         Offline metrics, diagnosis, reports, and evidence
tests/                Deterministic regression tests
docs/                 Architecture, security, and observability details
examples/             Small runnable demonstrations
scripts/              Experiment runners and offline evidence checks
benchmarks/
  tasks/              Controlled fixtures and separate trusted verifiers
  results/            Model experiment results
  external/           Versioned external receipts and their index
```

## Design principles

- Keep the kernel small; prefer explicit Python abstractions to framework magic.
- Session is raw source truth; TaskState, context, and summaries are derived.
- Tool exposure is not authorization; approval is not isolation.
- A Session spans turns; each run produces its own RunRecord.
- Resume restores state; replay observes evidence. Neither re-executes history.
- Interruption preserves evidence but cannot roll back uncertain tool effects.
- Observers consume events and cannot control execution; listener failures are
  isolated.
- Runtime completion is not externally verified task success.

Concurrent session writers, branching/relocation, full-screen TUI, web services,
multi-agent orchestration, and production security containment are not current
capabilities.

## Development and contribution

Install development dependencies and run the offline checks:

```bash
.venv/bin/python -m pip install -e '.[cli,dev]'
.venv/bin/python -m pytest
.venv/bin/python scripts/validate_external_evidence.py
```

The configured tests require no API key or model calls; Docker-specific tests
skip when unavailable. Normal push/PR CI also validates the committed external
evidence pack without `jobs/`, Harbor, Docker, or secrets.
Follow the [contributor guide](AGENTS.md): inspect first, preserve architectural
boundaries, add focused tests, and run the full suite plus `git diff --check`.
Keep this English README canonical and update the Chinese mirror alongside it;
deep technical documents remain linked rather than duplicated.

## License

PureHarness is licensed under the [MIT License](LICENSE).
