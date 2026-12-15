# PureHarness architecture

This document separates the implementation that exists today from the intended
architecture. Sections marked **Current** describe implemented repository
behavior. Sections marked **Target**
describe direction, not implemented APIs.

## 1. Project positioning

PureHarness is a small, inspectable agent runtime: it coordinates a model,
conversation state, context selection, tools, execution traces, and observable
events through an explicit loop. Its product values are transparency,
reliability, and measurability.

The coding agent is the primary workload and benchmark used to develop that
runtime. File reading, file writing, and command execution demonstrate what the
runtime can host, but these capabilities are not part of the kernel's identity.
Removing the coding tools should leave a coherent agent runtime.

PureHarness favors a small kernel, replaceable integrations, and ordinary Python
over a broad framework or a coding-agent product.

## 2. Current architecture

**Current:** the repository is a compact Python package under
`src/pureharness`. The runtime flow is:

```text
             optional pinned Skills -> system guidance -----------------+
                             +-> TaskStateReducer -> system state view --+
CLI/user input -> Agent -> Session.snapshot()                            +-> Model
  |                          +-> Context compiler -> trajectory view ----+    ^
  |                                                                           |
  |              ToolRegistry -> ToolSelector -> selected tool schemas -------+
  |                                                                           |
  |                                            Message or ToolCall(s) <--------+
  +-> exposure/budget validation -> ToolExecutor -> ToolRegistry lookup
                    -> workspace precondition? -> ToolPolicy
                    -> ApprovalHandler? -> Tool callable
  +-> Session + RunTrace + AgentEvent listeners
                                  |-> human renderer
                                  `-> JSONL renderer
                    |
                    +-> finalized RunRecord -> observational replay

External lifecycle -> SessionStore <-> Session -> Agent

RunRecord -> inspect / observational replay

External benchmark -> fresh Agent workspace -> trusted verifier -> Experiment
```

The installed `pureharness` command is a thin composition layer around these
components. CLI input, terminal rendering, benchmark selection, and provider
construction do not enter the Agent kernel.

M23 integrates post-run evaluation into human presentation through this
one-way dependency flow:

```text
CLI / presentation
        |
        v
Agent Runtime
        |
        v
RunRecord (finalized)
        |
        v
Evaluation Layer
        + Metrics
        + Diagnosis
        + Report
        + Recovery Signal
        |
        v
human presentation
```

CLI presentation reads evaluation; evaluation never controls Agent execution.
RecoverySignal remains advisory, and protocol completion is not trusted task
correctness. Machine JSONL output has a separate listener and remains separate
from Rich human rendering.

### Run-local context and optional experiments

The built-in reducer and context builders independently advance from an
isolated run snapshot. Session checks the previous prefix for changes and
copies only new items on append. Prefix checks and window selection still
scan history. Projected units and estimates are reused, while the recent
window and compaction decisions are recalculated each step. Custom builders
and custom trajectory compactors retain their full compilation hooks.
The Agent validates call IDs over the continuous tool span before dispatch.
TaskState retains all paths, displaying up to 32 per list. A request too
long for its preview is preserved as a user message even after eviction
from selected history. Insufficient request capacity fails explicitly.

The shared stagnation tracker is independent of the offline RunRecord
adapter. With advisory enabled, callers may supply a `stagnation_evaluator`
with an experimental `min_unchanged_ratio` in (0, 1]. The default 1.0
requires unchanged repeats throughout the active window. Lower values
tolerate some novel actions. Changed observations, missing evidence and
structured progress still block the warning. A warning can only request
bounded reconsideration. It cannot end the task or change the oracle.

The following one-shot options are off by default.

- `--working-set` requires `--history-token-budget`. The coding selector
  identifies the latest successful whole-file read per relative path in the
  current user turn. New reads, failed reads and edit attempts supersede older
  reads of that path. Unknown operations, ambiguous paths and overlapping
  batches invalidate tracked reads. CLI and benchmark working sets enable
  `WorkspaceDiscipline(confirm_after_command=True)`. After a command returns,
  including nonzero exits, this checks up to 64 recently read regular files
  and 4 MiB of data against normalized UTF-8 read fingerprints. Missing,
  unconfirmed, changed or symlinked paths lose their working set entries.
  A tool error clears all entries. Checks provide point-in-time evidence.
  They grant no write permissions and cannot detect subsequent external edits.
  Nonempty confirmations are recorded as optional `confirmed_paths` arrays on
  command results in Session and RunRecord. Older results default to no
  confirmations. Older strict readers may reject this optional field.
  Selection and replay use recorded evidence without accessing the filesystem.

  The generic builder reuses projected units with identity trajectory
  compaction. It protects the newest unit. The optional recent allowance
  shrinks from one third of the effective limit as active file costs grow.
  The freshest active read gets first choice, followed by smaller whole
  observations, with recency breaking ties. Remaining space admits other
  history. Selection restores chronological order. A tighter limit or recovery
  budget repeats selection. Oversized newest units fail explicitly.

  With `--summary-model`, only omitted active reads are eligible. The model
  receives their raw complete pairs. The checkpoint is keyed by the exact
  ordered source indices and cleared when the run prefix changes. It can use
  spare space only. Oversized summaries are discarded in full.
  The `context_built` event reports `working_set_retained` and
  `working_set_evicted` for active reads and `working_set_obsolete` for
  superseded reads. No file contents or paths are added to those counters.

- `--state-after-history` moves dynamic state and guidance behind the history.
  Compare reported cache usage only on providers supporting this ordering.
- `--summary-model MODEL` enables `SummaryPolicy` with a history budget or
  context limits. Outside working set mode, after selection drops units, the optional
  model receives raw complete tool pairs and any prior run-local summary.
  A checkpoint records a summary and its covered offset together. It may
  displace already compacted old pairs, preserving selected raw units.
  It expires on prefix change or run end. The summary model receives no
  tools. At most two attempts per run share the execution budget, reserving
  one attempt for the main request. Input and accepted summary estimates
  default to 8,000 and 256 tokens. Generation failure or oversized input
  falls back to deterministic context. Summary evidence remains unverified.
- `--docker-commands` selects container execution for command and Git tools.
  See [security](security.md). CLI whole-file replacement requires delivery
  of the complete read to a successful model request. The library and
  scripted benchmark still allow same-batch reads and writes by default.

DeepSeek SDK retries are disabled. The Agent owns transient retries.
Live JSONL `model_completed` can include provider-reported `input_tokens`,
`output_tokens` and `cached_input_tokens` for successful main responses.
Missing values remain absent. Optional `context_built` fields
`summary_attempts` and `summary_tokens` report cumulative summary attempts
and the estimated summary tokens included in that request. RunRecord
continues to count logical main requests. These are not billing totals.

`context_ablation_configs()` enables projection, compaction and TaskState
display one at a time at fixed history budget and tool exposure. Use
`protocol_completion_score` for runtime completion. The historical
`task_success_score` name remains compatible. Only the external verifier
determines benchmark task success.

### Agent

`Agent` owns the synchronous execution loop. At the start of each run it resets
the per-run trace, events, and listener errors, appends the user message to its
session, and iterates up to `max_steps`. Each step builds model context from a
session snapshot and calls the model. It independently derives TaskState from
raw history and compiles the model-facing trajectory, then places optional
pinned Skill system messages and the derived system state view before the
trajectory. An accepted assistant `Message` completes the run; one or more
`ToolCall` objects are executed before the next model step.

#### Request preparation boundary (M36.5)

`request_context.prepare_context()` assembles an ephemeral `PreparedContext`
from the history snapshot, TaskState, Skills and any scheduled recheck.
`RunContext` delegates history selection to the configured context builder.
Once the exposed tool schemas are known, the request can calculate how much
history fits, account for an evicted full user request and admit optional
messages. Recheck preflight uses the same capacity calculation.

Agent retains control of tool selection, summary attempts, model dispatch,
event emission and recovery decisions. During provider overflow it asks the
prepared request for a smaller history view. An answer-only retry keeps the
selected history and replaces guidance without generating a new summary.
These request transformations leave Session and the previous request intact.
The existing Agent constructor and public record formats remain unchanged.

#### Run limits and failure handling

Tool exceptions are converted into error `ToolResult` observations. A context
compilation error, an unrecovered model request error, or exhaustion of the step
limit fails the run with a recorded end reason. The session remains across calls
to `run`; an existing `Session` can be supplied to `Agent`.

Run bounds remain separate: `max_steps` limits logical loop progress,
`ExecutionBudget` optionally limits cumulative physical model attempts and
accepted tool-dispatch calls, and `max_model_retries` /
`max_context_recoveries` bound recovery for one logical model request. An
omitted execution limit is unlimited. `Agent.execution_usage` exposes an
immutable per-run snapshot of physical `model_attempts` and accepted
`tool_calls`; it resets at the start of each `run()`.

`Agent.progress_snapshot` composes those authoritative usage values with
immutable, factual per-run activity telemetry: completed logical steps, tool
result outcomes, exact tool-action repetition, model retries, reactive context
recoveries, proactive context pressure, and provider context-window
rejections. It resets for every `Agent.run()` even when the Session retains
earlier history. Progress telemetry is observation only: it is not semantic
task progress, a quality or productivity score, loop/stall detection, or a
stop/replanning policy, and none of its counters feeds runtime decisions.

`Agent.coding_evidence_snapshot` is a separate immutable per-Run view maintained
by `CodingEvidenceTracker`. It records successful structured workspace
mutations from the existing M19 `WorkspaceMutation` source, actual started
`run_command` and process operations, their ToolResult errors, and the ordering
of `run_command` / `start_process` after the latest mutation. It resets at every
Run even when Session history persists. A long-horizon coding Run can complete
at the protocol level without producing a workspace mutation or post-mutation
execution; M21.1 exposes that fact without changing completion behavior.

M21.4A additionally records outcome evidence only for native one-shot
`run_command` calls explicitly marked with model-declared
`purpose="verification"`. A frozen `CommandToolObservation` carries the
declared purpose and process exit code beside the unchanged rendered content.
The Agent keeps that raw value long enough for `CodingEvidenceTracker` to
observe it, then stores the rendered text and structured exit code in the
Session `ToolResult`. Exit zero, non-zero, and Tool-level failure are factual
outcomes, not proof of task correctness. General commands and background
process tools have no verification semantics, and no argv, command-name,
output, or task-text heuristic is used.

The built-in command declares `Tool.result_type=CommandToolObservation`.
This runtime-only field stays with the tool when its callable is wrapped.
Older Python functions with the concrete return annotation remain supported.
A matching declaration and purpose schema identify the attempt. The returned
observation must also carry the requested purpose to establish a check outcome.

The tracker observes sequential calls in the existing execution path. A
successful mutation resets its post-mutation execution count immediately, so a
later command in the same tool-call batch counts as subsequent execution.
Exposure, batch budget, schema, workspace-precondition, policy, and approval
rejections do not reach `tool_started` and do not count as execution. Process
start, poll, and stop have distinct counters; only start is an execution action
for ordering purposes. No command text is classified by intent.

#### Shared command transitions (M36.2)

The synchronous tracker classifies verification at tool start. It keeps that
decision through the call, even if the arguments change. At completion it
consumes the workspace observation once and updates both the coding phase
and verification freshness from the same facts. A result cannot promote a
general command to a verification attempt.

The views answer different questions. A completed nonzero check can leave
the phase at `post_check` while reporting failure. A zero exit during a
workspace change remains a recorded zero, but the phase and freshness are
unknown. For general commands, a known change invalidates a previous check
even when incomplete coverage leaves the phase unknown. No phase or
freshness decision is written back into Session or RunRecord.

#### Completion evidence state (M30.3.1)

Read `agent.coding_evidence_snapshot.completion_evidence_state` in Python or
`payload.completion_evidence_state` on a `coding_evidence_snapshot` JSONL event.
The immutable snapshot derives this state from the current run's counters and
the latest structured outcome. A new run starts at `no_mutation` even when it
shares a Session with an earlier run.

| State | Evidence in this run |
| --- | --- |
| `no_mutation` | No structured edit, command execution or process start has been observed. |
| `execution_only` | A command or process started without a recorded structured edit. |
| `unverified` | A structured edit occurred and no marked verification has started. |
| `stale` | The last marked verification preceded the latest structured edit. |
| `outcome_unknown` | Evidence is incomplete, for example when a post-edit verification was interrupted. |
| `exit_zero` | The latest post-edit marked command exited with code zero. |
| `exit_nonzero` | The latest post-edit marked command exited with a nonzero code. |
| `tool_error` | The latest post-edit marked command failed at the tool boundary. |

A new verification attempt clears the previous outcome immediately. For
calls within one model step, `verifications_since_last_mutation` distinguishes
edit then check from check then edit. A general command can count as execution
while leaving the edit unverified. Only structured edits invalidate earlier
checks. Shell writes and external changes can escape this accounting.

The default coding completion policy uses the derived state and retains the existing
one-recheck limit and reasons. A repair following a failed check can still
be accepted with stale evidence. Exit zero only describes the marked command.
The benchmark verifier determines task success independently. The derived
state is an additive live JSONL v1 field and stays out of TaskState, Session,
RunRecord and BenchmarkResult.

#### Fresh verification policy (M30.3.2)

One-shot `--fresh-verification` selects `FreshVerificationPolicy()` in place
of the default coding policy. Python callers can pass it to Agent or
BenchmarkRunner as `completion_policy`. The policy uses observed evidence.
It does not infer intent from the prompt, commands or stdout.

- Without command tracking or a structured mutation it accepts the candidate, including
  execution-only runs. This also covers edits made solely through a shell.
- After an edit, missing, stale and unknown verification request one
  reconsideration with reason `verification_missing`, `verification_stale`
  or `verification_unknown`. A nonzero exit or tool error retains the
  existing failure reason. Reconsideration is bounded to one per run.
- After a marked zero exit, optional guidance suggests reporting the outcome
  if the check covers the request. Further work remains available.
- When a plugin with declared side effects or a non-read risk level starts
  after a fresh zero, the previous assurance becomes unknown, even if the
  tool fails. A reported structured edit then takes precedence. An opaque
  operation alone adds no edit to the workspace counters. Read-only tools
  and rejected calls preserve the evidence.
- With only one logical step or one physical attempt left at the start of a
  request, or no tool calls left, `FinalAnswerSelector` exposes no tools.
  This includes a run configured with one step. A candidate is retained when
  a recheck would consume the reserved answer opportunity. The skip reason
  is `final_answer_reserve` unless a prior limit already prevents the recheck.
  Summaries must leave two model attempts available before taking a new
  attempt. The reservation also applies to retries and context recovery.

Guidance uses spare input capacity only. The optional
`context_built.completion_guidance_tokens` count is included in estimated
request totals. The selector strategy `FinalAnswer` is visible on
`model_started` and in RunRecord invocations. These mechanisms cannot
guarantee an answer, a fresh verification or task success. The benchmark
oracle remains independent.

#### Request budgets and evidence scope (M30.3.3)

The original `CompletionPolicy` contract still requires only `max_rechecks`
and `assess`. A policy explicitly inherits `AnswerReservationPolicy` to
reserve an answer and provide `guidance`. Unrelated attributes on existing
policies are ignored. `RequestBudget` uses the current execution counters
to decide whether a summary can run and whether only an answer fits.
The Agent applies those decisions through the existing selector and
context preparation paths. Authorization remains with ToolPolicy.

When a retry or context recovery takes the last physical attempt, the
Agent preserves the prepared history, drops obsolete tool instructions
and uses any spare capacity for final guidance. It does not run another
summary. The actual selection governs dispatch. The live `model_started`
event describes the original logical request and the RunRecord invocation
describes its final selection. A provider failure or an invalid response
can still exhaust the budget.

The snapshot and live JSONL field `execution_after_check` tracks a command
or process start following the last marked check, including in the same
batch. A new marked check resets it. The original exit code stays intact.
Without tracking, for a post-edit zero exit followed by further execution, fresh verification
suppresses the success hint and requests one bounded reconsideration with
`verification_unknown`. Even a harmless command can cause this conservative
recheck. An execution-only run has no observed structured edit and can
still finish. Shell writes, running background processes and external
changes are outside this evidence guarantee.

#### Skills and completion policy

M21.2 adds Skills-lite: a frozen, versioned procedural-guidance value and a
strict package-resource loader for PureHarness's small built-in Skill document
format. The generic `Agent` has no active Skills by default. The coding CLI and
normal internal coding benchmark statically activate `coding-task@1`; benchmark
callers can pass an explicit empty Skill sequence, independently of completion
policy configuration. A full lower-level baseline uses `skills=()` together
with `completion_policy=None`. There is no directory discovery, dynamic
selection, installation, dependency system, executable helper, or plugin
mechanism.

Active Skills are deterministically rendered as pinned system messages before
TaskState and the compiled trajectory on every inference. They are Agent
configuration, never Session items, so repeated runs re-inject one copy without
persisting or accumulating guidance. M21.1 CodingEvidence is factual
observation; an M21.2 Skill is procedural guidance. They remain separate
configuration and observation layers.

M21.3 adds an optional stateless `CompletionPolicy` seam. Generic Agents still
have no policy and accept a final Message immediately. The coding CLI and normal
internal benchmark enable `EvidenceAwareCodingCompletionPolicy`, which may
request at most one new logical model step when it observes either execution
without a successful structured mutation or a structured mutation without a
later `run_command` / `start_process`. No activity, or mutation followed by
execution, is accepted directly. Under the original M21.3 rules, command
arguments, output, exit status, final text, TaskState wording, and task intent
are never inspected.

M21.4B lets that same immutable, stateless policy consume M21.4A's structured
verification outcome. Its highest-priority rule requests reconsideration when
the latest mutation is followed by an explicitly verification-marked native
command whose factual outcome is `exit_nonzero` or `tool_error`. A successful
verification is accepted, and a later mutation proves that the agent reacted to
the earlier failure. Actual sequential
`verifications_since_last_mutation` state disambiguates same-step tool order;
no command, output, path, or task-correctness inference is introduced.

M22.1 adds a separate, side-effect-free trajectory evaluation layer. Its frozen
`Trajectory` input is adapted from completed runtime evidence rather than
embedded in `Agent.run()`, and its deterministic evaluator reports task
completion, step efficiency, and tool reliability without changing execution.
M22.2 adds ordered, rule-based failure diagnosis beside those metrics:

```text
Trajectory
    |
Metrics
    |
Diagnosis
    |
Report
    |
Recovery Signal
```

Completed trajectories map to no failure; incomplete trajectories with a tool
failure ratio of at least one half map to tool failure, and unmatched
incomplete trajectories remain unknown. The remaining taxonomy values are
stable placeholders, not implemented inference. Recovery scoring remains an
interface only. Future repair or deeper diagnosis can consume these evaluation
facts, while the runtime kernel, RunRecord, benchmark execution, and
task-success oracle remain independent.

M22.3's frozen `EvaluationReport` is only a deterministic artifact composer:
its builder invokes the existing evaluator and diagnoser, then exposes their
results as JSON-compatible data or simple Markdown. It does not recalculate
metrics, reinterpret diagnosis signals, persist reports, or add runtime, CLI,
dashboard, database, or model behavior.

M22.4's frozen `RecoverySignal` is deterministic guidance derived from a
`DiagnosisResult`. `RecoveryAdvisor` maps failure categories to advisory
actions and does not execute a tool, retry work, modify prompts, or otherwise
change runtime behavior.

M24.3A adds an offline-only `StagnationEvaluator` beside M22 evaluation, without
changing `Trajectory`, reports, diagnosis rules, progress events, or persistence.
Activity is not progress: exact repetition alone is insufficient. The default
warning requires a full trailing window of 16 consecutive active logical steps,
no new exact action identities, unchanged observations for every repeated
action, and explicit zero structured-mutation and verification-attempt deltas.
A changed observation, new identity, mutation, or verification attempt vetoes
the warning. Short or inactive windows and unavailable evidence do not warn.
This is observational evidence, not proof of failed planning, recovery, or task
correctness, and it never stops execution or injects prompts.

`StagnationObservation.from_interaction()` reuses the ProgressTracker action
fingerprint: sorted canonical JSON, meaningful list order, no call IDs. Result
identity hashes exact UTF-8 content and the error flag; outputs and arguments
are not stored in evidence. Repeats and new identities are relative to the
entire supplied prefix, while counts/progress deltas describe the trailing
window. Changed results compare against the immediately preceding observation
of that same action, including an observation before the window. Semantic
equivalence, shell intent, whitespace normalization, and embeddings are out of
scope. The evaluator retains bounded window aggregates plus one last-result
hash per distinct prefix action; it is not constant-memory over novel actions.

`stagnation_steps_from_run_record()` adapts completed call/result pairs using
the existing tool-history matcher. RunRecord lacks coding counters, so callers
may supply same-run post-step `CodingEvidenceSnapshot` values for every step
(for example, from JSONL); missing evidence is unknown, never inferred from
tool names or shell text. Structured-mutation counts are not a filesystem
audit, and marked verification attempts are not necessarily successful checks.
The window size is a conservative observation horizon, not a stop threshold;
legitimate unchanged polling or repeated reads can still produce a warning.
Future diagnosis may combine this evidence with other facts when considering
`PLANNING_FAILURE` or `RECOVERY_FAILURE`; M22's current rules remain unchanged.

#### Shared advisory lifecycle (M36.4)

When enabled, `RunAdvisory` starts a fresh tracker for each run. It observes
completed call/result pairs directly from the execution loop. It reads tool
metadata for short-window comparisons and keeps fingerprints and evidence
counters between steps. It does not need to inspect a RunRecord or replay
Session history. `StagnationAdvisoryPolicy` governs eligibility, rearming
and the shared limit of two deliveries per run.

| Mode | Observation window | Follow-up rule |
|---|---|---|
| Stagnation | Configurable, 16 steps by default, with prefix comparisons | Requires a structured edit or a marked verification attempt |
| Budget | Two repeated read-only steps after a baseline | Same progress requirement, with a fresh baseline after errors or possible effects |
| Recovery | Same read-only window as budget mode | Waits for a new window after the cooldown and suppresses suggestions after a successful check in the post-check phase |

Agent controls context admission, model dispatch and event emission. A budget
hint snapshots the allowance before a possible summary. Recovery checks the
remaining allowance after summarization. Only the first admitted dispatch
counts as delivery. On exit the tracker and pending suggestion are released,
while the delivery count remains available until the next run.

M24.3B introduced the long-window mode of `StagnationAdvisoryPolicy`, enabled by
`Agent(stagnation_advisory=True)` or the one-shot CLI's `--stagnation-advisory`.
The incremental factual tracker shares the offline evaluator's exact rules;
the policy, not the evaluator or event listeners, controls guidance. After a
completed tool step N updates progress/coding facts, an ARMED policy may queue
one generic system advisory for logical request N+1. At actual budget-admitted
model dispatch it increments the intervention count and becomes LATCHED.
Continuous detections, a false signal, a new action, or a changed observation
cannot re-arm it. Only a structured mutation or marked verification-attempt
count increase after delivery can re-arm; at most two advisories are delivered
per run. Every new run resets state, regardless of the Session's old history.

Guidance is optional ephemeral context, ordered after completion-recheck guidance.
Once admitted it survives ordinary physical retries and context recovery
of that same logical request and is consumed after a valid model response;
failure/interrupt cleanup discards pending guidance. It is never appended to
Session or persisted, and changes neither tool selection nor completion
policy. Its estimated tokens are accounted separately from the unchanged
history budget and included in explicit ContextLimits/recovery request totals.
If it cannot fit alongside selected history and higher-priority evidence, guidance is omitted
without counting delivery or introducing a new failure. Step/model budget
exhaustion similarly cannot produce a false delivery event.

Disabled runs instantiate no stagnation tracker and preserve existing context
and event payloads. Interactive CLI remains disabled. The Harbor adapter passes
the explicit one-shot opt-in as its only experiment intervention, retaining
its pinned install, model restriction, 300 steps, and 8000 history-token budget.
This is advisory-only intervention, not automatic stopping, verification,
mutation, or recovery. A signal clearing is not proof of task progress.

M30.2 adds a mutually exclusive short-window mode via
`Agent(budget_advisory=True)` or one-shot `--budget-advisory`. The window is
fixed at two consecutive steps of unchanged repeated observations from
tools declared READ without side effects. It uses registered tool metadata
rather than the offline coding tool names. The first read establishes a
baseline. An inactive step clears comparisons. An error or possible effect
breaks the window, but reads after the last such action in a mixed batch
can seed the next comparison. The shared delivery cap and rearming rules
apply. Explicit context limits suppress a hint that would displace selected
history. All execution limits remain hard.

The `runtime_advisory_emitted` event uses `kind=budget` and includes
`remaining_steps`, `remaining_model_attempts` and `remaining_tool_calls`.
Counts are snapshots at logical step start including the upcoming request.
Unconfigured physical limits are null. Retries and summaries consume the
same physical attempt allowance. A retry retains the original snapshot.
The prompt recommends reporting unresolved work when no tool calls remain
or the step or attempt allowance is down to one. The model still chooses
its response and the completion policy still applies.

M24.3C adds offline-only `ProgressGapEvaluator` and frozen
`ProgressGapEvidence`, independently of strict stagnation and its advisory
policy. It reuses `StagnationStep`/the existing RunRecord adapter and exact
prefix action/result identities. A narrow observed anchor is a successful
structured workspace mutation or an explicitly marked verification attempt,
including a failed attempt. Neither is proof of useful task progress or health.
There is no new boolean detector, threshold, diagnosis rule, or runtime hook.

The evaluator exposes activity, novelty, exact/unchanged repetition, changed
observations, errors, and logical distance from anchors at every completed
step. New actions, changed results, and inactive steps do not reset anchor age.
Before the first anchor, age counts the supplied prefix's observed steps;
distances to never-observed individual anchors remain `None`. Missing progress
evidence marks the open span incomplete, rather than silently becoming zero.
Anchor batches are excluded in full from the next span: aggregate post-step
counters cannot safely identify intra-batch ordering. Prefix fingerprint state
survives anchors, so old actions do not become novel after a reset.

`iter_evidence()` is a single-pass offline iterator retaining scalar aggregates
and one last-result hash per distinct action (O(unique actions), not constant
memory). `evaluate_steps()` optionally materializes the O(steps) output timeline.
It changes no Agent/Harbor behavior, persistence or JSONL schema, M22 report or
diagnosis rules. The [progress-gap audit](progress_gap_audit.md) compares existing
successful controls with failed trajectories; long exploration is not itself
failure, and structured counters do not audit indirect shell writes.

The rejected final is retained as a completed `StepTrace` but is not appended to
Session. The next logical request receives one ephemeral neutral completion
recheck system message. The message disappears after that request produces a
valid model decision; it survives same-request malformed-output retry and
provider-overflow recovery. A second suspicious final is accepted after an
observable `recheck_limit` skip. Step, first-attempt, and context-capacity
preflights likewise skip the optional recheck and accept the original final
rather than introducing a new terminal failure. This is a heuristic runtime
control, not proof of task correctness.

A dispatched tool action is identified internally by a stable hash of canonical
JSON containing its tool name and arguments. Dictionary keys are sorted, list
order remains meaningful, and `call_id` is ignored. Raw arguments and hashes
are never emitted in progress events. An action is observed immediately before
an exposed, batch-budget-admitted call enters `ToolExecutor`, so policy or
approval denial and tool failure still count; hidden calls and atomically
rejected batches do not. If arguments cannot be canonicalized, repeat
classification for that action is skipped without affecting dispatch and no
shared fallback identity is invented. For observed identities,
`unique_tool_actions` is the distinct count, `repeated_tool_actions` is the sum
of every occurrence after each identity's first, and
`max_identical_tool_action_count` is the largest identity count.

The loop is organized as explicit run, step, state-reduction, context-preparation,
tool-selection, model-request, tool-execution, observation, and completion
stages. `Agent` still owns and advances that synchronous loop. Focused private
methods prepare each stage, while `RuntimeController` only makes deterministic
lifecycle decisions about failures; it does not inspect task meaning, choose
tools, call the model, or execute effects.

`RuntimeFailure` records the failing step and `RuntimeStage`, original exception
type, broad `FailureCategory`, and whether recovery is supported. The categories
are `CONTEXT`, `MODEL`, `BUDGET`, `TOOL`, and `POLICY`. An
`ExecutionBudgetExceeded` at the `EXECUTION` stage records the runtime's
intentional refusal to start expensive work and ends with
`execution_budget_exceeded`. `RuntimeController` distinguishes
two bounded actions. An explicit `RecoverableModelError` at `MODEL_REQUEST`
returns `RETRY` while the same-context attempt budget remains. A provider-
normalized `ContextWindowExceededError` is classified as
`CONTEXT_PREPARATION` / `CONTEXT` and returns `REBUILD_CONTEXT` while the
independent context-recovery budget remains. Otherwise it returns `FAIL`.

The defaults `max_model_retries=1` and `max_context_recoveries=1` permit one
same-context model retry and one smaller-context rebuild respectively. Both
stay on the same logical Agent step and reuse its TaskState. Selection is
reused unless an explicit answer reservation takes effect on the retry.
Neither mutates Session. The latest
classified failure remains available as `last_runtime_failure` even when a
later attempt succeeds; after a successful overflow recovery it therefore
retains the overflow unless a later failure supersedes it. Ordinary tool and
policy exceptions remain model-visible error `ToolResult` observations rather
than Run-level failures and are not retried. Backoff, provider fallback, and
broader recovery policy remain future work.

For every inference, after TaskState and trajectory compilation, the Agent asks
the injected `ToolSelector` for a model-facing view of the complete registry.
It validates and measures that view before emitting `model_started`. A model
call to a tool absent from that inference's view becomes an error ToolResult
before ToolExecutor is reached; this is protocol consistency, not authorization.
Such an unexposed call does not consume tool-call budget. Before any exposed
call in a model-produced batch enters ToolExecutor, the Agent checks and
consumes budget for the entire exposed portion of that batch. If it cannot all
fit, no call in the batch is appended to Session, evaluated by policy, sent for
approval, or executed. Calls admitted to ToolExecutor consume usage even when
policy or approval denies them or execution returns an error observation.

For the standard coding-tool composition, M19 injects a run-scoped
`WorkspaceDiscipline` precondition into `ToolExecutor`. The complete order is:

```text
execution-budget batch preflight
    -> progress action observation
    -> basic closed-schema argument validation
    -> workspace prepare (read-before-edit and initial freshness check)
    -> ToolPolicy
    -> ApprovalHandler when required
    -> workspace revalidation
    -> tool execution
    -> workspace success recording (known-state refresh and mutation ledger)
```

Only a successful structured `read_file` records prior observation of its exact
canonical workspace-relative path. That evidence resets at every `Agent.run()`
and never comes from Session or TaskState history. Existing-file `write_file`
and `apply_patch` calls without evidence become recoverable error ToolResults;
policy, approval, and the underlying tool are not reached. New-file
`write_file` remains allowed. M19.2 fingerprints the exact UTF-8 text returned
by a successful read, checks observed content during prepare, and revalidates
the prepared expectation immediately before `tool_started`. A stale observation
is invalidated; an intended creation is blocked if its absent target appears.
A successful structured mutation refreshes its canonical target's known state.
M19.3 records only successful structured mutations in an ordered per-Run ledger
and immutable diagnostic snapshot. Budget usage and progress attempted-action
accounting occur before the per-call workspace prepare step.
The coding CLI, benchmark workspace, and coding demo use this same composition;
the Harbor adapter reaches it through the public coding CLI. Generic Agents and
ToolExecutors remain usable without any filesystem workspace or discipline.

Each known completion or failure path finalizes one `RunRecord`. The existing
`run()` return value remains the assistant text for compatibility; callers read
the structured result from `agent.last_run_record`. Recording consumes facts
already produced by context compilation, TaskState reduction, tool selection,
execution, and the trace. It does not control any of those operations.

TaskState model injection is enabled by default. Setting
`include_task_state=False` keeps deriving the same deterministic TaskState for
ToolSelectionContext and lifecycle statistics, but does not render or prepend
the system message and records zero estimated TaskState tokens.

### Workspace file evidence (M32.1)

The standalone [workspace files module](../src/pureharness/workspace_files.py)
observes regular-file bytes in a trusted coding workspace. It is opt-in
Python code. The command tracker below opts in at the coding tool boundary.
Agent and execution backends do not scan the filesystem.
The existing `WorkspaceDiscipline.snapshot` continues to describe structured
tool observations and mutations. File evidence grants no edit permission
and has no effect on completion, working sets, Session or RunRecord.

```python
from pathlib import Path
from pureharness.workspace_files import capture_workspace_files, compare_workspace_files

root = Path("benchmarks/v2/tasks/release_channel/workspace")
before = capture_workspace_files(root)
after = capture_workspace_files(root)
changes = compare_workspace_files(before, after)
assert changes.unchanged  # With a stable fixture and complete coverage.
```

Captures hold sorted relative paths, sizes, SHA-256 digests of raw bytes,
bytes read and scoped issues. Binary and newline-only changes count.
Comparisons use only the two immutable captures and require the same root
device and inode. They report created, modified and deleted files. Renames
appear as deletion and creation. Empty directories and metadata-only
changes between scans are outside the content comparison.

An issue on either side places that path and its descendants outside the
known diff. The `unknown` tuple lists the affected paths or subtree roots.
A dot covers the entire root. Even an empty known diff cannot establish
`unchanged` when this tuple is nonempty.

- `ScanLimits` defaults to 4,096 directory entries, depth 32 below the
  root, 4 MiB per file and 32 MiB of reads per capture. Names are counted
  before filtering. A directory exceeding the remaining entry budget
  becomes unknown in full. The scanner rechecks names with bounded lookahead.
- The fixed scope excludes entries named `.git`, `.venv`, `.env`,
  `.pytest_cache`, `.mypy_cache`, `.ruff_cache` or `__pycache__` at any level.
  Files outside that scope have no change guarantee. Other paths and hashes
  can also be sensitive. Keep captures local.
- The scanner requires descriptor-relative operations and no-follow opens.
  Invalid root opens raise `OSError`. Unsupported platforms raise
  `NotImplementedError`. Symlinks, multiply linked files, other devices,
  special entries, I/O errors and observed races produce scoped issues.
- This is a bounded best-effort observation of a trusted tree. Directory
  descriptors and metadata checks cannot provide atomic snapshots, isolate
  hostile mounts, identify the writer or detect changes reverted between
  observations. Reading can update filesystem access times.

### Command workspace tracking (M32.2)

One-shot `run --track-workspace-changes` opts into a pair of host-side
captures for each native `run_command` backend invocation. This also works
with `--docker-commands` on the bind-mounted workspace. The capture root is
the whole configured workspace, even for commands with a nested cwd.
Git tools, background process tools and structured file tools are outside
this observation boundary.

Python callers can attach a synchronous observer to receive relative paths.
Use a separate tracker for each synchronous tool set.

```python
from pureharness.coding_tools import create_coding_tools
from pureharness.command_workspace import CommandWorkspaceTracker
from pureharness.workspace_files import ScanLimits

observations = []
tracker = CommandWorkspaceTracker(observations.append, limits=ScanLimits())
tools = create_coding_tools(workspace, workspace_tracker=tracker)
```

Register these tools with the normal registry and ToolExecutor. The callback
receives immutable `CommandWorkspaceEvidence` containing `changes`, `outcome`,
`exit_code`, `bytes_read` and `scan_seconds`. Store relative paths only
where appropriate. An observer exception increments `tracker.observer_errors`
for the current run and leaves the command outcome intact.

The first scan follows exposure, authorization, approval and command argument
checks. The second runs in a finally block, including on nonzero exit,
backend error, timeout or interruption. Scan failures or incomparable roots
produce unknown coverage. A failed or interrupted command may have effects
after the scan. No automatic retry is performed. The backend timeout excludes
scanning. Both scans incur I/O and contribute to the tool duration.

A single pending diagnostic event on the tool's run resource carries only
aggregate evidence. Agent supplies call identity and dispatches it through
normal listeners, including before propagating an interruption. The
[event contract](observability.md#command-workspace-evidence) is independent
of Session and RunRecord. Scans never authorize edits or increment structured
mutation counters.

### Command-local fingerprint reuse (M33)

Complete identical captures skip path indexing. Complete changed captures
compare paths directly. A single issue on either side keeps the full
ancestor checks for unknown subtrees.

Python callers can opt in with `CommandWorkspaceTracker(cache_bytes=8388608)`.
The default is zero, including in the CLI. The budget covers raw file bytes
up to the per-capture read limit. Python objects and transient read buffers
add memory overhead. Only enable this on trusted workspaces where retaining
file contents in host memory during a command is acceptable.

The first capture keeps blocks for whole files that fit. The second capture
still opens and reads files, checks identity and stability, and charges every
byte against the same scan limits. Matching size and exact block equality
allow SHA-256 reuse. On a mismatch, hashing includes the matched prefix.
Metadata alone never establishes equality. Unreadable files remain unknown.
The tracker clears cached blocks before observer delivery, including after
backend interruptions. Between commands only the previous fingerprint
snapshot survives for gap detection.

The Python observer's `reused_bytes` counts bytes whose second digest was
reused. It measures skipped hashing work, independent of whether later
stability checks discarded a file. The wire event and `scan_bytes` retain
their original meanings. See [M33 timings](../benchmarks/v2/workspace_tracking.md#m33-fingerprint-reuse).

### Working set and verification freshness (M32.3)

Tracking by itself leaves the default completion policy intact. The two
existing opt-in policies consume typed command facts directly, independently
of observers and JSONL delivery. No extra command, model call or filesystem
scan is required to compute the comparison.

- **Working set.** With `--working-set --history-token-budget 600`, a read
  must pass the existing bounded text confirmation and have an identical
  raw file fingerprint on both sides of the command. A newline conversion
  invalidates the read even when text normalization hides the change.
  Missing, excluded and uncertain files lose eligibility. Known stable
  siblings can remain. Command tool errors still clear all reads. The
  existing `confirmed_paths` field carries the result through Session and
  RunRecord round trips. Rebuilding context performs no filesystem I/O.
- **Completion.** With `--fresh-verification`, a general command that
  changes a file in scope requires verification even without a structured
  edit. The state becomes `unverified` before the first check or `stale`
  after a prior check. A complete unchanged interval preserves an existing
  zero, even for a nonzero general command. Partial scans, timeouts and
  background starts cannot confirm an earlier zero. A subsequent clean
  general command cannot repair lost evidence. A new marked check may
  establish a fresh zero only with complete, unchanged observations.
  A first check that changes files or has an incomplete scan cannot
  certify the resulting workspace, even without an earlier structured edit.
  A complete, unchanged check can verify a change observed before it began.
  With no observed change or uncertainty, a standalone check retains the
  execution-only behavior. The existing one-recheck cap and answer
  reservation still apply.

The tracker compares the preceding post-command capture with the next
pre-command capture to catch intervening changes. It releases that snapshot
at run cleanup. There is no scan on final answer delivery. Changes outside
the [scan scope](#workspace-file-evidence-m321), after the last scan or
reverted between snapshots can escape detection. Observed differences
cannot identify the writer or establish test coverage.

The fresh policy reads `fresh_verification_state`. The original
`completion_evidence_state`, exit status and structured mutation ledger
retain their existing semantics. Neither state determines oracle success.

### Optional verification context (M34.3)

One-shot `run --verification-context`, `Agent(verification_context=True)`
and `BenchmarkRunner(verification_context=True)` enable one optional system
message per request after the first native marked verification in a run.
The default is off. This view works independently of task state, workspace
tracking and completion policy. It never schedules checks or reserves an
answer. The run-local tracker supplies the verification ordinal and a call
ID when it contains 1–48 ASCII letters, digits, underscores or hyphens.
The message omits argv, command output and paths. A later marked attempt
supersedes the prior one, including on tool error. A new run starts empty
even when raw history is resumed.

The renderer uses the existing `fresh_verification_state`. A zero after
an observed edit appears as `fresh` while that evidence holds. A later
edit can make it `stale`. An unconfirmed interval can make it `unknown`.
A check alone can show `no_observed_edit`. Failure states include
`exit_nonzero` and `tool_error`. The observed result remains separate from
its relationship to the latest change. A fresh zero cannot establish test
coverage or task success. The tracking limitations above still apply.

The optional message follows completion guidance in priority. With explicit
context limits it uses only spare input capacity after history selection,
tool selection and other guidance. Without those limits it adds to total
input outside the history budget. Reserved retries rebuild it once.
Session and RunRecord never receive the generated message.

### Coding phase at budget advisory delivery (M35.2)

`CodingEvidenceTracker` maintains a run-local `CodingPhase` in tool execution
order. Read the immutable `agent.coding_phase_snapshot` separately from the
completion policy input. It describes the most recent observation and cannot establish
intent, progress toward the user's goal, test coverage or task success.

| Phase | Evidence |
|---|---|
| `exploration` | Initial state, including ordinary reads and unsuccessful reads before any observed edit or execution |
| `structured_edit` | Workspace discipline confirmed a structured write or patch |
| `workspace_changed` | A tracked general command exposed a change during its interval or in a complete preceding gap |
| `post_check` | A marked command returned a typed result, including a nonzero exit. When tracking is enabled its own interval must be complete and unchanged |
| `unknown` | A command is pending, failed, has incomplete observations or changed files during verification. Untracked general commands and process starts also enter this state |

An unchanged general command preserves the previous phase when its coverage
is complete. The first command has no prior gap to compare. Later uncertain
gaps yield `unknown` unless there is newer evidence such as a complete
changed command interval or a completed check. A later clean general
command cannot restore lost evidence. A new structured edit or completed
check establishes its own phase. Use `fresh_verification_state` and exit
status separately when assessing checks.

The two change counters count observed intervals, including partial ones
with known differences. A gap may contain a structured edit already counted
by workspace discipline. The counters cannot be added to derive a count
of distinct edits. Scans cannot identify the writer. An interrupted call
without a closed result leaves the phase unknown and its counts remain
available only on the separate workspace event when present.

At budget advisory delivery the Agent copies the phase into the live event.
The phase does not change prompt text, advisory eligibility, rearming,
completion or execution. It needs no new scan and is never persisted in
Session or RunRecord. See the [fixed controls](../benchmarks/v2/exploration.md#m352-coding-phases).

### Phase-specific recovery advisory (M35.3)

One-shot `--recovery-advisory`, `Agent(recovery_advisory=True)` and
`BenchmarkRunner(recovery_advisory=True)` enable a third advisory mode.
It is off by default and mutually exclusive with the budget and long-window
modes. The existing two-step read-only detector supplies the signal. The
policy uses the current coding phase and the latest marked exit code.
Reads after an error or possible effect must establish a new baseline.

- Exploration guidance asks what evidence is missing and permits finishing
  a read-only task. A structured edit suggests a focused check.
- Observed changes call for reviewing the current workspace before another
  modification. Uncertain execution calls for safe confirmation or reporting
  the uncertainty. Workspace tracking remains an independent opt-in.
- Repeated reads after a marked zero in the post-check phase receive no
  advisory. After a nonzero check the suggestion focuses on the failure.
  The zero suppression lasts until the phase changes. This can also conceal
  a genuine loop after a weak check.

The first eligible window queues a suggestion for the next logical step.
After delivery at step N, the earliest eligible repeat window is N+2 and
N+3, for delivery at N+4. This mode allows one follow-up even without an
edit or check. It asks the model to report a concrete blocker if needed.
Both messages together count toward a two-delivery cap per run. An ordinary
retry keeps its original guidance without another delivery. A reserved
answer retry removes guidance.

The message uses only spare input after history, completion guidance and
verification context. It is omitted when fewer than two steps or model
attempts remain, when the tool budget is exhausted or when it does not fit.
Without explicit context limits it adds input outside the history budget.
The policy makes no tool calls, changes no permissions and cannot force an
edit, a retry or termination. Session and RunRecord omit the suggestion.

### Model

`Model` is a structural `Protocol` with a synchronous `generate` method. It
receives context items and the selected `Tool` objects, then returns either an
assistant `Message` or a list of `ToolCall` objects. `EchoModel` and `AddModel`
are small local implementations used by tests and examples.

`DeepSeekModel` is the concrete provider adapter. It translates core messages
and tools to the OpenAI Responses client format and reads
`DEEPSEEK_API_KEY`. Malformed or non-object tool-call argument JSON is normalized
to the provider-neutral `MalformedModelOutputError`, a
`RecoverableModelError`. Context overflow is normalized to the provider-neutral
`ContextWindowExceededError` only from an OpenAI SDK `BadRequestError` whose
decoded, flattened `error` body has an explicit `context_length_exceeded` or
`context_window_exceeded` code/type, the DeepSeek
`quota_limit_reached` / `api_error` tuple with the exact input-token-limit
message shape, or the structured `invalid_request_error` maximum-context-length
message shape. Other 400s and provider/API errors remain fatal `ModelError`
instances. This intentionally narrow matcher may fail closed if DeepSeek adds a
new overflow payload shape. The Agent depends on the `Model` protocol, not this
adapter.

### Tool, ToolRegistry, ToolPolicy, and ToolExecutor

`Tool` currently combines a name, description, JSON-schema-like parameters, and
the Python callable that executes the tool. M2 adds explicit `category`,
`RiskLevel`, and `side_effects` capability metadata while retaining sensible
read-only defaults for backward compatibility. `RiskLevel` contains only
`READ`, `WRITE`, `EXECUTE`, and the reserved `DESTRUCTIVE` value.

`ToolRegistry` registers tools by name, looks them up, and lists its full
capability set. Registration replaces an existing tool with the same name. It
also deduplicates optional run-scoped resources attached to tools so Agent can
reset and clean those resources without learning their concrete type. It does
not execute tools, select tools, enforce policy, inspect model context, or
choose an execution backend.

`ToolSelector` is the narrow per-inference visibility port. Its input is the
registry-ordered complete Tool sequence plus a frozen
`ToolSelectionContext(step, task_state)`. The context makes future deterministic
selectors possible without changing the port, but both M10 implementations
ignore TaskState: `AllToolsSelector` preserves the pre-M10 all-tools behavior,
and `StaticToolSelector` selects an explicit set of names. Static configuration
with unknown names fails; an empty set intentionally produces tool-free model
inference. No profiles, request keywords, semantic classification, model calls,
embeddings, policy lookup, or backend inspection are used.

Every selector result is validated against the exact registered Tool instances,
rejects duplicates and unregistered objects, and is normalized back to registry
order. Selection therefore never mutates or filters the registry itself. Whole
Tool definitions are the atomic exposure unit; descriptions and parameter
schemas are never truncated or rewritten.

`ToolExecutor` is the canonical runtime path from an Agent tool call to a tool
implementation. It looks up the tool, validates the basic declared object
contract (unknown fields for explicitly closed schemas and missing required
fields), then evaluates an optional run-scoped
execution precondition, and then asks the injected `ToolPolicy` to classify the
tool and arguments. The precondition is state validity, not authorization, and
generic executors have none by default. `ALLOW` proceeds directly; `DENY`
raises a concise `ToolPolicyError`; `REQUIRE_APPROVAL` constructs an `ApprovalRequest`
and consults the injected `ApprovalHandler`. Only `ApprovalDecision.APPROVE`
continues to `Tool.execute()`. A denied decision raises `ToolApprovalError`, and
no handler is equivalent to denial. The Agent converts both rejection paths to
distinct model-visible `ToolResult(is_error=True)` observations.

`ApprovalHandler` is a synchronous replaceable port that only obtains a host
decision. `AutoDenyApprovalHandler` is the safe automation baseline;
`AutoApproveApprovalHandler` is available only for explicit composition and
tests. `TerminalApprovalHandler` lives in a terminal adapter module, receives
injected input/output callables, displays a bounded redacted argument preview,
and approves only explicit `y`/`yes` input. It catches EOF and Ctrl+C as denial.
Neither ToolExecutor, Agent, nor ToolPolicy calls `input()`.

`ToolPolicy` is a replaceable protocol. `DefaultToolPolicy` uses `RiskLevel`
directly and has this complete mapping:

| Risk level | Default decision |
| --- | --- |
| `READ` | `ALLOW` |
| `WRITE` | `ALLOW` |
| `EXECUTE` | `ALLOW` |
| `DESTRUCTIVE` | `DENY` |

`category` and `side_effects` remain descriptive metadata; the default mapping
does not combine them into extra rules.

Tool policy, approval interaction, and backend execution remain independent.
Approval does not change the policy classification, and an ApprovalHandler
never executes a tool. Command-based tool callables may delegate to the
separately injected `ExecutionBackend` only after policy and, when required,
approval authorization.

ToolSelector and ToolPolicy are deliberately orthogonal: hidden does not mean
policy-denied, and exposed does not mean authorized. Calls to exposed tools
still resolve through the complete registry and pass through ToolExecutor and
ToolPolicy. A hidden call is rejected before that path only because the model
violated the schema contract it received.

### Context compiler

The retained `ContextBuilder` name now provides the canonical `compile()` path
and the FullHistory strategy. `build()` is only a compatibility view that
delegates to `compile()` and returns its items. `RecentContextBuilder` and
`TokenBudgetContextBuilder` use the same compiler semantics, so the Agent has no
parallel legacy selection path.

```text
Session.snapshot() (complete raw trajectory)
        |
        v
ContextUnit grouping
        |
        v
ToolResultProjector
  |-- IdentityToolResultProjector
  `-- DeterministicToolResultProjector
        |
        v
TokenEstimator (model-facing representation)
        |
        v
TrajectoryCompactor
  |-- IdentityTrajectoryCompactor
  `-- DeterministicToolTrajectoryCompactor
        |
        v
FullHistory | Recent | TokenBudget strategy
        |
        v
CompiledContext.items -> Model
```

`ContextUnit(items: tuple[AgentItem, ...])` is the atomic selection unit.
Ordinary messages are individual units. Each contiguous tool-only span is
validated with `match_tool_interactions()`, then split only where every
preceding call has a result. Independent completed interactions therefore
form separate units; overlapping calls and their results remain one atomic
batch in original order. Flat AgentItems have no assistant-turn envelope, so
the runtime's interleaved multi-call layout can retain or drop whole closed
pairs without orphaning results. Explicit calls-before-results batches remain
indivisible, as do trailing incomplete batches. This prevents long tool-only
trajectories from becoming one artificially oversized newest unit. Results
must match an earlier call in the same unit;
missing legacy `call_id` values are matched deterministically by tool name and
order, while clearly unmatched results fail with `ContextCompileError`.

After grouping raw history, the compiler projects each `ToolResult` into a
fresh model-facing copy. `ToolResultProjector` is a narrow replaceable protocol.
`IdentityToolResultProjector` supplies an unmodified-copy baseline, while the
default `DeterministicToolResultProjector` leaves normal results unchanged and
compacts results over 12,000 characters by retaining 6,000 leading and 4,000
trailing characters around an explicit omission marker. The marker reports the
omitted, original, and retained character counts. Projection changes only
content; `name`, `call_id`, `is_error`, order, and tool-unit atomicity are
preserved. The compacting projector is the default so the normal Agent path
handles oversized results, while its threshold preserves existing small-result
behavior and explicit identity injection preserves raw-text benchmarks.

The raw `Session` objects are never changed. Projection is derived independently
for each compilation, and the JSONL persistence representation continues to
store the complete raw result. This result-level operation is not an LLM
summary, `TaskState`, or compaction of an older trajectory. Head/tail retention
is not semantic summarization and may omit important middle content. The token
estimate remains provider-neutral rather than using a provider-specific
tokenizer.

The current strategies are:

- **FullHistory:** represent every semantic unit in original order. Its
  model-facing result text may still be projected; inject the identity
  projector when a raw-text benchmark baseline is required.
- **Recent:** preserve the existing `max_items`-based recent-user-turn behavior,
  but expand selection only across whole semantic units.
- **TokenBudget:** walk newest units backward, include the newest contiguous
  suffix that fits, then return it in chronological order. If the newest
  indivisible unit alone exceeds the budget, raise `ContextBudgetExceeded`
  rather than truncating it.

Projection occurs before token estimation and strategy selection. Consequently,
`TokenEstimator` estimates the actual model-facing `AgentItem` representation
produced by the projector, not the raw `ToolResult`. This lets an otherwise
oversized unit fit a `TokenBudget` without weakening the budget. If the newest
atomic unit remains too large after projection, compilation still raises
`ContextBudgetExceeded` and does not split or repeatedly truncate the unit.

After projection and its first estimate, `TrajectoryCompactor` provides the M9
replaceable boundary. `IdentityTrajectoryCompactor` disables trajectory
compaction for benchmarks. The default
`DeterministicToolTrajectoryCompactor` performs no work at or below its
high-water trigger. Above it, the compactor walks complete projected units
backward by estimated tokens to reserve a recent raw suffix. The newest unit is
kept whole even when it alone exceeds the reserve. Every unit is therefore
entirely OLD or RECENT; multi-tool units are never split.

Only complete OLD ToolCall/ToolResult units are eligible. Each eligible unit is
replaced in place, and only when the replacement is smaller, by one explicit
system-role message headed `[PureHarness Compacted Tool History]`. Its stable
structural lines retain tool name, success/failure, and bounded safe targets:
known path tools use `path`, `search_text` uses bounded query/path fields, and
`run_command` uses at most six bounded/redacted argv entries. Successful output
bodies and patch/file content are omitted. Failed actions may include only a
bounded generic tail. Unpaired calls, all User and Assistant messages, and all
RECENT units remain unchanged. Multiple compact blocks are intentionally kept
where natural-language messages separate tool activity, preserving chronology.

FullHistory and Recent use centralized absolute defaults: a 12,000 estimated
token high-water trigger and a 4,000-token recent raw reserve. TokenBudget uses
a centralized budget-relative default: a trigger at integer 80% of the history
budget and a recent reserve at integer one third, with safe minimums for tiny
budgets. Explicit compactor injection overrides these defaults. These estimates
are provider-neutral, and the compacted representation is re-estimated using
the same `TokenEstimator`.

The authoritative TokenBudget suffix selection runs after M9 and can still
drop complete old units—including old natural-language messages—when required
by the hard budget. M9 itself never rewrites or drops those messages. If the
newest indivisible post-projection/post-compaction unit cannot fit, the existing
`ContextBudgetExceeded` behavior remains. Deterministic tool compaction reduces
historical cost but does not guarantee that every trajectory fits every budget;
large natural-language history or a huge recent atomic unit can still prevent
that.

`TokenEstimator` is a replaceable protocol over a sequence of `AgentItem`s. The
default `ApproximateTokenEstimator` deterministically serializes Message
content, ToolCall names/arguments, and projected ToolResult content, then
applies a simple character heuristic. `CompiledContext` reports the selected
model-facing items, estimated history tokens, total/included/dropped unit
counts, strategy, optional history budget, and aggregate selected-result
projection statistics: projected/compacted result counts and raw/projected
character counts. M9 additionally reports whether trajectory compaction ran,
source-unit/action counts, original and compacted trajectory estimates, recent
raw unit/token estimates, and the compactor strategy. These are approximate
**historical trajectory** tokens only. Active Skills, TaskState, completion
recheck, stagnation advisory, and tool definitions are measured separately;
provider wrappers and provider-specific system instructions remain outside
these estimates.

M10 measures selected Tool schemas separately. It serializes each complete
model-facing function definition (`type`, `name`, `description`, and
`parameters`) as Unicode-safe stable JSON with sorted object keys, then applies
the same provider-neutral character heuristic used for trajectory estimates.
`estimated_tool_schema_tokens` remains separate from TaskState and history
estimates. Selection also reports registered/exposed counts, the all-tools
schema estimate, and estimated savings. None of these fields is an exact
provider input-token count.

`CompiledContext.items` remains the trajectory view and does not mix in Skills,
TaskState, completion guidance, or stagnation advisory. Immediately before a
model call the Agent prepends each active Skill as a deterministic
`Message(role="system")`, followed by the derived TaskState system message when
enabled and then any pending
completion-recheck system message and any pending stagnation-advisory system
message. All are estimated separately through the same `TokenEstimator`;
Skill estimates are reported as
`estimated_skill_tokens`, while TaskState uses
`estimated_task_state_tokens` and completion guidance uses
`estimated_completion_recheck_tokens`. Stagnation advisory has a separate runtime
estimate and does not add a persisted RunRecord field. `estimated_history_tokens`
and an optional history budget (including CLI `--history-token-budget`) retain
their trajectory-only meanings; that budget does not bound the total model
request. The M12-introduced TaskState-disabled mode omits only that state
message and records zero for its estimate without changing active Skills,
Session, trajectory compilation,
TaskState derivation, or selector input.

Tool selection does not belong to `CompiledContext`. Model request preparation
keeps independently measurable pinned Skill, derived TaskState, optional
completion-recheck, optional stagnation advisory, compiled trajectory, and
selected complete Tool-schema components. Their sum is the known request
estimate, not an exact provider input-token count, because provider wrappers,
instructions, and tokenization
remain outside these estimates.

M18.4A adds optional proactive request bounds through the immutable
`ContextLimits(context_window_tokens, reserved_output_tokens)` value object.
Both values are positive integers and the output reserve must be smaller than
the context window. Limits are explicit: no provider capacity is inferred or
enabled by default. With no limits, compilation, event order, benchmark
configuration, and model invocation behavior remain unchanged.

When limits are configured, the Agent obtains the existing selected-schema
estimate before accepting the final context and applies these provider-neutral
calculations:

```text
usable_input_tokens = context_window_tokens - reserved_output_tokens
pinned_tokens = Skills + TaskState (including any separate request) + scheduled completion recheck
history_capacity = usable_input_tokens - pinned_tokens - exposed tool schemas
optional_tokens = accepted completion guidance + verification context + advisory
known_request_tokens = compiled history + pinned_tokens + exposed tool schemas + optional_tokens
available_history_tokens = history_capacity - optional_tokens
```

All components are estimates. Absent or disabled components contribute zero.

M36.3 allocates optional messages only after history selection. An optional
summary that exceeds the whole request limit falls back to the selected
history. Its generation still counts against the model attempt budget.
The Agent considers completion guidance first, then the latest verification,
then one of the three advisory modes. Each message must fit in full. A
skipped item costs zero and leaves capacity for later items. This allocation
order preserves the existing message order in the model input. A hint alone
cannot trigger context pressure or evict a selected history unit.

If the normally compiled candidate fits, it is used unchanged. If its known
request estimate exceeds usable input, the Agent asks the same configured
`ContextBuilder` for a bounded compilation using
`history_capacity`. That seam reruns the existing grouping, ToolResult
projection, token estimation, trajectory compaction, and strategy selection,
then applies the existing newest-contiguous atomic-unit budget selection. For a
builder that already has a history budget, the tighter bound wins. The Agent
does not slice messages or implement a second compactor.

The final `context_built` event and `ModelInvocationRecord` measurements describe
the accepted bounded view, not the discarded candidate. Raw Session items and
TaskState derivation remain untouched. If non-history costs leave no positive
history budget, or if the newest indivisible unit cannot fit, a
`ContextBudgetExceeded` failure occurs at context preparation before any model
call. Skills and a scheduled completion recheck are pinned non-history context and
are never dropped to make room for history. Before scheduling the optional
M21.3 recheck, the Agent repeats this calculation without emitting events or
mutating Session and uses the same `compile_bounded()` semantics. If the new
request cannot be built, it emits a `context_capacity` skip and accepts the
original final.

M18.4B adds the distinct reactive path for the approximation gap that remains
after proactive accounting. If the provider rejects an attempted request with
`ContextWindowExceededError`, one emergency rebuild is allowed by default:

```text
recovery_history_budget = floor(previous_estimated_history_tokens / 2)
```

The Agent calls the same configured `ContextBuilder.compile_bounded()` against
the raw step Session snapshot. The result must have strictly fewer estimated
history tokens. Active Skills, TaskState, pending completion/advisory guidance,
and exposed tools remain unchanged, and the smaller context is retried in the
same logical step. This works whether or not explicit
`ContextLimits` were configured because it derives the emergency budget from
the history actually attempted rather than guessing a provider capacity.

The supported `max_context_recoveries` values are zero and one; zero fails
immediately. A zero derived budget, atomic unit that cannot fit, or
non-shrinking result fails as context preparation without another provider
call. A second provider overflow after the one allowed rebuild also terminates
with `context_error`; it does not become a same-context model retry or
`max_steps_exceeded`. Adaptive shrinking, provider token calibration, and
additional emergency tiers remain deferred.

### Session

`Session` contains the ordered `Message`, `ToolCall`, and `ToolResult` history.
It owns only this in-memory domain state: `append()` extends the history and
`snapshot()` returns a deep copy for context/runtime consumers. The history is
the source of truth. `Session` does not own file paths, serialization, schema
versions, or persistence identity.

### Session stores

`SessionStore` is the current persistence port, with only `save(session_id,
session)` and `load(session_id)`. `MemorySessionStore` is an in-memory adapter
that deep-copies on both operations so callers cannot mutate stored state
without another save. `JsonlSessionStore` is a local JSONL adapter that writes a
complete Session snapshot for each save. The external lifecycle chooses a
session ID and explicitly loads or saves; the Agent receives only a `Session`
and never imports or invokes a concrete store.

Each JSONL file begins with schema metadata, followed by one record per item:

```json
{"type": "session_meta", "schema_version": 1}
{"type": "message", "role": "user", "content": "你好"}
{"type": "tool_call", "name": "read_file", "arguments": {"path": "a.py"}, "call_id": "1"}
{"type": "tool_result", "name": "read_file", "content": "...", "call_id": "1", "is_error": false}
```

The metadata record is not an `AgentItem`. Saves write and flush a temporary
file in the destination directory and atomically replace the target, preserving
the prior valid file when failure occurs before replacement. Unsupported
versions, malformed data, missing sessions, and filesystem failures raise
`SessionStoreError`. This is snapshot persistence, not an append-only event log.
TaskState is not persisted: loading this unchanged schema-version-1 Session and
running the reducer reconstructs it. RunRecord serialization is separate from
this basic format.

M14 adds `JsonlDurableSessionStore` for CLI lifecycle ownership. It reuses the
same AgentItem serialization and atomic JSONL replacement boundary, but stores
one complete durable session asset per file:

```text
durable metadata (schema, identity, timestamps, workspace, model)
Session items (raw logical history)
finalized RunRecords (execution evidence for this session)
```

Run count and last-run status are derived from the RunRecords rather than
maintained as duplicate counters. The CLI stores these files under
`$PUREHARNESS_HOME/sessions`, defaulting to `~/.pureharness/sessions`; Session
itself does not know that path. Saves flush a temporary file and atomically
replace the complete prior snapshot, so conversation state and associated run
evidence cross the commit boundary together. Schema version 1 is strict;
malformed, inconsistent, or unsupported files fail closed and are not
overwritten during load.

The CLI writes a new session identity before the first Agent turn. After every
finalized Run—including `interrupted`—it saves the safe Session state and its
RunRecord. A hard process crash before that commit leaves the previous complete
snapshot. Concurrent multi-process writers for one session are not supported.
The durable-session schema remains version 1 because each nested RunRecord
carries and validates its own persistence version. A session may therefore
contain historical RunRecord v1 values followed by current v2 values; loading or
resuming does not rewrite the historical records.

### Trace

`RunTrace` is a per-run record of step outputs, associated tool results,
structured resolved approval decisions, and an
end reason (`completed`, `max_steps_exceeded`, `context_error`, `model_error`,
`tool_selection_error`, `execution_budget_exceeded`, or `interrupted`). It is
reset for
each `Agent.run` call, unlike the conversation session. Explicit `to_dict()` and
`from_dict()` support make this existing trace the step-level portion of a
RunRecord rather than introducing another trace system.

### RunRecord and observational replay

`RunRecord` describes exactly one `Agent.run()` invocation. `Session` remains
the complete semantic history and may span any number of runs:

```text
                  Session
             semantic task history
                    |
            multiple Agent.run()
                    |
        +-----------+-----------+
        |                       |
        v                       v
   RunRecord A             RunRecord B
        |
        +-- RunTrace snapshot
        +-- per-inference metrics
        +-- canonical end reason
        +-- tool/context/exposure aggregates
        |
        v
observational replay (never execution replay)
```

The optional `session_id` belongs to external lifecycle metadata supplied to
Agent; it is not added to Session. A trusted runtime UUID is the default
`run_id`, with a small injectable factory for deterministic tests. Finalized
records use frozen outer value objects, immutable invocation tuples, and an
isolated trace snapshot, so a later run cannot alter an earlier record.

Each `ModelInvocationRecord` captures one logical Agent step's model request,
including its context and selector strategy, estimated history and TaskState
tokens, registered/exposed tool counts, estimated selected-schema tokens, and
existing ToolResult/trajectory compaction facts. Run-level sums are cumulative
provider-neutral estimates derived once per logical invocation, not provider
billing tokens. Both supported RunRecord schema versions preserve
`model_call_count == len(model_invocations)`; physical retry attempts do not add
invocation records. If overflow recovery changes the context, the current
logical invocation's metrics are replaced with the last effective context
actually attempted; attempt-level before/after metrics remain live runtime
evidence. Abandoned physical attempts and their token/cost metrics are not
persisted in RunRecord v1 or v2. Retry-attempt cost accounting is deferred.
Physical `ExecutionUsage` counters and execution-budget event payloads likewise
remain runtime evidence and are not added to either persisted schema.
Skill token accounting is observable in live `context_built` telemetry in
M21.2 but is not persisted in RunRecord v2. It is not folded into history or
TaskState estimates, whose meanings remain unchanged. A future RunRecord schema
may add a dedicated Skill metric if persistence is justified.
Completion-recheck token cost is likewise live `context_built` telemetry only
in M21.3. A rejected final and the subsequent recheck are separate logical
steps and model invocations, so existing RunTrace and `model_call_count`
naturally preserve both without a new persisted field or end reason. The final
accepted outcome remains `completed`.
`tool_call_count` counts requests returned by the model, including calls
rejected before execution;
`tool_execution_count` counts calls that actually passed exposure and policy
checks and began execution. `tool_result_error_count` counts error observations
and is intentionally not named an execution-error count.

RunRecord JSON-compatible serialization supports two explicit versions with the
same persisted structure. Version 1 retains the original closed end-reason set:
`completed`, `max_steps_exceeded`, `model_error`, `context_error`,
`tool_selection_error`, and `interrupted`. Version 2 includes
`execution_budget_exceeded` and now accepts `runtime_error` for unhandled
runtime extension failures. Session and trace tool results may now include
an integer `exit_code`. Absent values remain unknown. Older strict readers
can reject these extended documents. Current writers always emit version 2; current
readers preserve and validate both versions without rewriting historical data.
Older PureHarness readers are not expected to read version 2. The outer record
version supplies the allowed set when its nested RunTrace is deserialized, so a
version 1 record cannot carry the version 2 reason. Unsupported versions are
rejected explicitly. Records contain the RunTrace and safe structured
statistics, not a Session copy, lifecycle-event dump, full prompts or schemas,
or hidden chain-of-thought. Their duplicated `end_reason` is validated against
the canonical RunTrace value.

`replay_run(record)` returns a deterministic tuple of frozen `ReplayEntry`
values in recorded step and tool-call order. Entries expose only recorded
summaries and structured metadata. Replay imports no Agent, Model, Tool,
ToolExecutor, ToolPolicy, registry, or ExecutionBackend and performs no I/O;
it cannot rerun or reconstruct prompts, hidden details, or side effects.
Resolved approvals appear as `approval_decision` entries between their recorded
tool call and result, so evidence distinguishes approve/deny without replaying
the handler.

On `KeyboardInterrupt`, Agent finalizes the active record with
`end_reason="interrupted"` and retains the prefix through the last closed
call/result pair, reverting to pre-run history when none completed.
A partially executed batch can have closed pairs in Session even though
RunTrace records only completed steps. A tool may already have produced an external
side effect when interruption arrives; the runtime deliberately records no
guess and never retries or resumes that call automatically.

### Deterministic benchmark

M12 adds a separate benchmark consumer around the runtime:

```text
Runtime
  |
  v
RunRecord
  |
  v
BenchmarkRunner
  |-- fresh fixture workspace per task/config
  |-- explicit BenchmarkConfig
  |-- independent argv verification oracle
  `-- BenchmarkResult
         |
         +-> JSONL
         `-> per-config summary
```

M36.6 adds an optional keyword-only `listener` to
`BenchmarkRunner.run_case(task, config, listener=...)`. It receives copies
of the Agent's live events for that case. The runner passes no listener
by default. The callback runs synchronously and should collect only the
facts needed for the experiment. Ordinary listener exceptions are isolated
by Agent. Results still use the independent verifier for task success.
The callback's data stays outside Session, RunRecord and BenchmarkResult.
See the [measurement boundaries](../benchmarks/v2/README.md#measurement-boundaries-m366).

`BenchmarkTask` is inspectable static metadata: task ID, prompt, canonical
fixture path, verification argv, and optional curated tool-name metadata.
`BenchmarkConfig` names one explicit combination of context strategy,
ToolResult projection, TaskState injection, trajectory compaction, and tool
exposure. The four standard configurations are `raw_baseline`,
`budget_only`, `context_engineered`, and `full_pureharness`; they are not
generated as a factorial matrix.

For each task/config pair, the runner copies the canonical fixture into a new
temporary directory and constructs coding tools bound only to that copy.
Trusted verifier source lives outside the fixture. The runner snapshots it
before Agent execution, verifies that the canonical source remains unchanged,
and materializes the snapshot at a separate temporary path only after the Agent
stops. Workspace-local verifier edits therefore cannot forge success. It
creates a fresh model through the caller's model factory and runs cases
serially in task-then-config order. Agent failures that have a finalized
RunRecord still proceed to verification. Missing fixtures, workspace-copy
failures, invalid construction, verifier start/timeout failures, verifier
integrity failures, or an Agent failure without a RunRecord are benchmark
infrastructure errors.

Verification is a separate low-level argv execution with no shell and a
centralized 30-second timeout. It does not pass through ToolSelector,
ToolExecutor, or ToolPolicy because it judges the system under evaluation
rather than acting as that system. A zero verifier exit code alone defines
`task_success`. Therefore:

```text
end_reason = runtime outcome
task_success = external oracle outcome

completed != task_success
```

`BenchmarkResult` schema version 1 embeds a versioned RunRecord rather than
recomputing runtime metrics, retains bounded verifier output previews, and
records minimal stable configuration identity. JSONL output uses one result per
line. Its end reason is validated against the embedded RunRecord's schema, so
historical v1 and current v2 records coexist without changing the benchmark
schema. Frozen per-config summaries report raw success counts/rates, end reasons,
calls, steps, cumulative estimated model-facing token categories, and
compaction counts. No composite score, provider-exact usage, model comparison,
LLM judge, parallel runner, or generic RunRecordStore is present.

### Experiment runner and CLI

**Current:** `ExperimentRunner` composes the deterministic benchmark API into a
serial repeated-trial matrix. Its ordering is repetition, task, then
configuration. Every case still delegates to `BenchmarkRunner`, which creates a
fresh model and workspace. `ExperimentResult` wraps the complete
`BenchmarkResult` with model identity, one-based repetition, and monotonic case
duration. Versioned JSONL is the machine-readable evidence format; per-config
summaries report success, duration, runtime counts, estimated token totals, and
compaction counts. Provider-exact usage is intentionally absent because the
generic Model protocol does not currently expose it.

`pureharness` provides five thin command paths plus interactive mode:

```text
pureharness                 one Session, repeated Agent.run() turns
pureharness run PROMPT      one Agent run
pureharness inspect PATH    read-only RunRecord inspection
pureharness benchmark       BenchmarkRunner + ExperimentRunner
pureharness sessions        discover durable sessions, newest first
pureharness resume ID       restore a logical Session, then await input
pureharness --continue      resume newest session for the resolved workspace
```

Interactive `/help`, `/status`, `/session`, `/runs`, `/eval`, and `/exit` are CLI concerns. Structured Agent
events feed a terminal renderer, and the renderer never controls execution. A
Session spans interactive turns and process restarts, while each turn has a
distinct RunRecord. Resume is passive until a new ordinary message lazily
creates the provider and Agent with the loaded Session. It invokes no historical
model or tool work. Ctrl+D exits cleanly; Ctrl+C cancels prompt input or marks
the active run interrupted before returning to the prompt.

`cli.py` remains the composition root. The small `InteractiveCommands` adapter
dispatches slash commands against the current `DurableSession` and renders
read-only views. `/status` keeps identity, latest Run status and existing context
usage; `/session` presents factual metadata and counts; `/runs` lists the latest
10 records. These commands do not create a provider or Agent. After a finalized
interactive Run is saved, compact evaluation calls
`trajectory_from_run_record()`, `EvaluationReportBuilder`, and `RecoveryAdvisor`.
`/eval` uses the same path for a detailed view of the latest record, including
historical v1 records loaded on resume. It neither duplicates M22 rules nor
persists derived evaluation in Session/RunRecord. The UI labels the internal
`task_success_score` as Completion and states its protocol-only meaning.

Default interactive output selects the existing `RichTerminalRenderer` only
when Rich is installed, stdout is a TTY, and no custom output callable was
supplied. `--plain` forces `PlainTerminalRenderer`; redirected and injected
output also retain deterministic plain text. `--locale en|zh-CN` reuses the
Rich renderer's localization, defaulting to English. Its interactive mode
adds a compact startup header and assistant separators, uses Run-completion
wording, and presents structured verification evidence without interpreting
command output or judging correctness. No full-screen application or streaming
model protocol is introduced.

The CLI explicitly selects `detail_level="compact"` by default; `--verbose`
selects the existing detailed human event path. Direct renderer construction
still defaults to verbose. Compact presentation hides routine context/model
diagnostics, ALLOW decisions and completion-recheck details, while retaining
semantic tool actions, exceptional events and new verification outcomes. Small
per-Run renderer state pairs synchronous tool events by step/name/call ID and
deduplicates cumulative verification snapshots by attempt count (or structured
verification identity when that count is absent). Only the latest outcome in
each snapshot is available; it does not reconstruct intermediate attempts.
Compact automatic evaluation shows protocol completion and diagnosis; `/eval`
remains detailed, and verbose/plain automatic evaluation stays unchanged.
`--verbose` works on either side of `resume` and with `--continue`, never forces
Rich into redirected/injected output, and conflicts with `--plain`. These choices
do not filter runtime events, change persisted evidence or alter JSONL output.

The optional `PromptToolkitInput` adapter is selected only for builtin input
and output with both stdin and stdout attached to terminals. It keeps history
within the process, supplies slash completion and terminal editing, and binds
Enter to submit and Alt+Enter to newline. Approval input remains an ordinary
one-time prompt and is excluded from task history. Missing optional dependencies,
pipes, and injected callables preserve the original input/output boundary.

`--continue` resolves the selected workspace, filters existing durable session
summaries by exact persisted workspace equality, and chooses the most recently
updated match. It then uses the same load and passive interactive resume path
as explicit `resume ID`, preserving the saved model and workspace. No match is
a friendly CLI error, not a new session. Neither path replays historical tools
or reopens approvals, and no persistence schema changes are needed.

Interactive Agent construction injects `TerminalApprovalHandler` using the
REPL's input/output adapters. It is called only after `REQUIRE_APPROVAL`.
One-shot `run` intentionally has no interactive handler and therefore fails
closed rather than blocking a pipe or CI job.

One-shot `run --output jsonl` replaces the human listener with the JSONL
listener and suppresses final response prose. `inspect --json` writes the
existing versioned RunRecord document, while `sessions --json` writes a
versioned newest-first summary derived from durable metadata and RunRecords.
Machine-mode stdout contains only JSON/JSONL; CLI diagnostics use stderr.
Interactive mode is intentionally not a JSON control protocol.

The default command-line provider adapter is DeepSeek, but the Agent continues
to depend only on the Model protocol. Deterministic tests inject scripted model
factories and make no network calls. Real-model trials are explicit, manual,
nondeterministic, and potentially paid.

One-shot and interactive/resumed Agent construction accept the optional paired
flags `--context-window-tokens N` and `--reserved-output-tokens N`. Omitting
both preserves the unbounded default. Supplying only one, non-positive values,
or an output reserve greater than or equal to the window fails during CLI
configuration. The CLI does not assign a provider-specific default.

They also accept independent optional `--max-model-attempts N` and
`--max-tool-calls N` flags. Values must be positive integers and omission keeps
that resource unlimited. These Run-level physical-action bounds do not alter
`--max-steps` or the per-request retry/recovery limits. Harbor does not set
either execution limit and therefore retains unlimited defaults.

### Events and listeners

The Agent emits a structured lifecycle for agent, context, model, approval, and
tool phases. Every `AgentEvent` captures an aware UTC occurrence timestamp and
the Agent attaches the active `run_id` and optional `session_id` before
observers receive it. Events are retained on the Agent for the current run and
synchronously delivered to callable listeners:

```text
agent_started
  context_build_started -> context_built | context_build_failed
  selection -> model_started -> context_window_exceeded (occurrence)
                            -> context_recovering (bounded, zero or one)
                            -> model_retrying (bounded, zero or more)
                            -> model_completed | model_failed
                            -> execution_budget_exhausted (terminal)
  final candidate -> completion_recheck_requested -> next logical step
                  |-> completion_recheck_skipped -> accepted completion
  workspace_precondition_failed | tool_policy_evaluated (zero or more tools)
    ALLOW -> workspace revalidation -> tool_started -> tool_completed
      successful structured mutation -> workspace_mutated
    DENY -> model-visible denial, no approval/tool execution event
    REQUIRE_APPROVAL -> approval_requested
      APPROVE -> approval_granted -> workspace revalidation
        -> tool_started -> tool_completed
      DENY -> approval_denied -> model-visible denial, no tool execution event
agent_completed | agent_interrupted | agent_failed
```

After every completed tool step the Agent emits `progress_snapshot` with
`terminal=false`. A successful final-answer step and a terminal runtime failure
emit one final snapshot with `terminal=true` immediately before
`agent_completed` or `agent_failed`. Model retries are counted only after the
global model-attempt budget gate admits the physical retry. Reactive context
recovery is counted after a smaller context is successfully rebuilt; provider
overflow occurrences and proactive configured-limit pressure are separate
counters.

For a requested completion recheck, the rejected final is appended to RunTrace
before `completion_recheck_requested`, followed by non-terminal progress and
coding-evidence snapshots. No `agent_completed` is emitted until a later final
is accepted. If the recheck is skipped, `completion_recheck_skipped` precedes
the ordinary terminal snapshots and single `agent_completed` event.

Each completed tool-call batch also emits `coding_evidence_snapshot` after the
progress snapshot. Its terminal form follows terminal progress and precedes the
agent completion/failure event; interruption emits terminal coding evidence
before `agent_interrupted`. It contains only coding-specific mutation and
started-execution facts and never controls the lifecycle.

The lifecycle inside the loop repeats for each model step. A recoverable
malformed-output failure emits `model_retrying`. A provider overflow that can
be rebuilt emits `context_window_exceeded` and then `context_recovering`; it
does not emit terminal `model_failed`. Disabled or exhausted overflow recovery
emits `context_window_exceeded` followed by `agent_failed`, without
`context_build_failed`, because the rejected context was already successfully
built and sent. If the bounded recovery compilation itself fails,
`context_build_failed` is emitted before `agent_failed`.
`model_failed` is emitted only for a terminal model-category request failure
and is followed by `agent_failed`. An allowed tool that starts and
then raises retains a `tool_completed` event with `is_error=True`. A policy rejection creates a
model-visible `ToolResult(is_error=True)` without `tool_started` or
`tool_completed`, because tool execution never began. Approval rejection has
the same no-execution property but distinct approval events and error text.
Events describe runtime
execution while ToolResult describes the observation supplied to the model.
`context_build_failed` is followed by `agent_failed`, and no model request is
made with partial or malformed context. Invalid selector configuration/output
emits `agent_failed(reason="tool_selection_error")` without `model_started` or a
model request; M10 adds no retry behavior. A cumulative budget refusal emits
`execution_budget_exhausted` followed by `agent_failed`, without inventing a
model, tool, or context failure for work that never started.
An unmet read-before-edit condition or stale target emits
`workspace_precondition_failed` and a model-visible error ToolResult, then
execution may continue. Initial prepare failures emit no policy, approval,
`tool_started`, or `tool_completed` event. A post-approval stale failure follows
the recorded approval events but still emits no `tool_started`. A successful
structured mutation emits `workspace_mutated` after `tool_completed`.

Event payloads use the following current contract:

| Event | Payload |
| --- | --- |
| `agent_started` | `history_item_count` before the new user message |
| `context_build_started` | `step`, `history_item_count` |
| `context_built` | `step`, history/final-context/trajectory counts, strategy, active Skill count/versioned IDs, completion-recheck presence, separate estimated Skill/history/TaskState/recheck tokens, safe TaskState aggregate counts, total/included/dropped units, projected/compacted result counts, raw/projected result character counts, aggregate trajectory-compaction statistics, optional history budget, and—when explicit limits are configured—window/reserve/usable-input values, final known-request estimate, available history, pressure detection, and whether bounded history was applied |
| `context_window_exceeded` | `step`, normalized error type, whether recovery remains available, optional next recovery attempt, and maximum context recoveries |
| `context_recovering` | `step`, recovery attempt/limit, overflow error type, previous history/request estimates, emergency history budget, and optional recovered history/request estimates when recompilation succeeds |
| `completion_recheck_requested` | stable reason, one-based recheck number/limit, bounded mutation/execution counters, and optional factual verification outcome/exit code for verification-failure reconsideration |
| `completion_recheck_skipped` | stable reason, skip reason, used/maximum rechecks, bounded mutation/execution counters, and optional factual verification outcome/exit code for verification-failure reconsideration |
| `context_build_failed` | `step`, `reason`, `error_type` |
| `execution_budget_exhausted` | `step`, `resource`, `used`, `limit`, and optional batch `requested` / `remaining` |
| `progress_snapshot` | `step`, completed logical steps, physical model attempts/tool calls, successful/failed tool results, unique/repeated/max-identical tool-action counts, model retries, context recoveries, proactive pressure count, provider overflow count, and `terminal` |
| `coding_evidence_snapshot` | `step`, `completion_evidence_state`, structured mutation count, command execution/error counts, process start/poll/stop and error counts, executions and explicit verification attempts since latest mutation, verification zero/non-zero/Tool-error totals and latest factual outcome/exit code/step, last mutation/execution steps, and `terminal` |
| `model_started` | `step`, selector strategy, registered/exposed counts, selected/all schema-token estimates, estimated savings |
| `model_retrying` | `step`, next `attempt`, `max_attempts`, `error_type`, `failure_category` |
| `model_completed` | `step`, `output_kind`, `tool_call_count` |
| `model_failed` | `step`, `reason`, `error_type` |
| `tool_policy_evaluated` | `step`, `name`, `call_id`, `risk_level`, `decision` |
| `workspace_precondition_failed` | `step`, `name`, `call_id`, canonical workspace-relative `path`, `reason`, and optional stale `change` |
| `workspace_mutated` | `step`, `name`, `call_id`, canonical workspace-relative `path`, and `operation` |
| `approval_requested` | `step`, `name`, `call_id`, redacted `arguments_preview` |
| `approval_granted` / `approval_denied` | `step`, `name`, `call_id`, `approval_decision` |
| `tool_started` | `step`, `name`, `call_id`, `arguments_preview` |
| `tool_completed` | `step`, `name`, `call_id`, `is_error`, `duration_seconds`, `result_character_count` |
| `agent_completed` | `reason`, `step_count` |
| `agent_interrupted` | `reason`, `step_count` |
| `agent_failed` | `reason`, `step_count` |

Policy events contain no arguments. `arguments_preview` is deterministic,
limited to eight fields and 120 characters
per value, and recursively redacts obvious sensitive keys. Events do not include
complete tool results, model reasoning, or hidden chain-of-thought. Result
character count is metadata, not content. Selection metrics contain no Tool
names, descriptions, parameter schemas, or user text.

Listener exceptions are caught, stored in `listener_errors`, and do not stop the
run or block later listeners. The callable listener API is the current event
consumer boundary; there is no event-sink framework or persistent event log.

`RichTerminalRenderer` is an optional callable listener with explicit English
and Simplified Chinese templates. It imports Rich only from its adapter module,
and Rich is provided by the `cli` optional dependency. The Agent neither imports
Rich nor invokes terminal APIs. A renderer can be added or removed without
changing runtime execution. Its context summary includes one concise count of
compacted tool outputs and one concise TaskState line with modified-file and
recent-error counts. When M9 actually replaces old tool units, it adds exactly
one concise trajectory-compaction line; it never prints the derived history.
For each `model_started`, it adds one concise selected/all tool count and
approximate schema-token line without listing tool names or schemas.

M16 adds an independent `JsonlEventRenderer`. It maps every current public event
name explicitly into live-event wire schema version 1, preserves observation
order, uses the event's occurrence timestamp, promotes `step` to an optional
top-level field, and emits event-specific sanitized data under `payload`.
Unknown events, missing run identity, non-finite numbers, and unsupported Python
objects fail serialization rather than falling back to `repr`. M18.3 adds
`model_retrying` to this public live-event set without changing wire schema
version 1. M18.4A adds optional context-pressure fields to `context_built`
under the same additive compatibility rule. M18.4B adds the non-terminal
`context_window_exceeded` occurrence and `context_recovering` recovery event
under that rule. JSONL rendering does not alter Agent control flow; the CLI
detects listener failure after the run and reports an application/output error.

M18.5 adds `execution_budget_exhausted` under the same additive rule without
changing wire schema version 1.

M18.6 adds `progress_snapshot` under that additive rule. Snapshots remain live
runtime diagnostics: they are not written to RunRecord v2 or BenchmarkResult,
and they never change model, tool, budget, context, or termination behavior.

M19.1 adds `workspace_precondition_failed` under the same additive JSONL v1
rule. It is a recoverable tool-call occurrence, not a Run failure or persisted
schema change. M19.2 adds the optional factual stale `change`; M19.3 adds
`workspace_mutated`. Both remain additive JSONL v1 changes.

M21.1 adds `coding_evidence_snapshot` under the same additive JSONL v1 rule.
The snapshot remains live telemetry and is not written to RunRecord v2,
BenchmarkResult v1, or durable Session v1.

M21.2 adds `active_skill_count`, `active_skill_ids`, and
`estimated_skill_tokens` to `context_built` under that same additive JSONL v1
rule. It does not change the event wire version.

M21.3 adds `completion_recheck_requested` and
`completion_recheck_skipped`, plus `completion_recheck_present` and
`estimated_completion_recheck_tokens` on `context_built`, under the same
additive JSONL v1 rule. None is persisted in RunRecord v2.

M21.4A additively extends `coding_evidence_snapshot` with explicit verification
attempt/outcome counters, post-mutation ordering, and nullable latest outcome,
exit code, and step. It does not change live wire schema version 1 or persist
these fields in RunRecord v2, BenchmarkResult v1, or durable Session v1.

M21.4B adds the stable completion reason
`verification_failed_after_mutation` and optional `verification_outcome` /
`verification_exit_code` fields to the existing completion-recheck events
under the same additive JSONL v1 rule. It adds no event type or persisted field.

The live wire schema is not the RunRecord persistence schema. Live events are
transient execution observations; RunRecord remains finalized versioned
evidence, and replay remains a side-effect-free ordered reconstruction of that
evidence.

### Coding tools

`coding_tools.py` remains outside the runtime loop and exposes explicit factory
functions assembled by `create_coding_tools(workspace, execution_backend=...,
process_manager=...)`:

| Tool | Category | Risk | Side effects |
| --- | --- | --- | --- |
| `list_files` | filesystem | `READ` | no |
| `find_files` | filesystem | `READ` | no |
| `search_text` | filesystem | `READ` | no |
| `read_file_range` | filesystem | `READ` | no |
| `read_file` | filesystem | `READ` | no |
| `write_file` | filesystem | `WRITE` | yes |
| `apply_patch` | filesystem | `WRITE` | yes |
| `run_command` | execution | `EXECUTE` | yes |
| `start_process` | process | `EXECUTE` | yes |
| `poll_process` | process | `READ` | no |
| `stop_process` | process | `EXECUTE` | yes |
| `git_status` | git | `READ` | no |
| `git_diff` | git | `READ` | no |

Filesystem tools reject resolved paths outside the selected workspace.
`list_files` and `find_files` are deterministic and bounded and skip noisy
directories and symlinks. `search_text` retains case-sensitive literal matching
by default and adds bounded regex, case-insensitive, and file-glob filtering over
small UTF-8 files. `read_file_range` returns bounded line-numbered inspection;
`read_file` remains the full-file observation operation. `apply_patch` performs
one exact replacement only after proving the old text occurs exactly once.

M19 canonicalizes all structured file targets with these same workspace path
resolution rules, so aliases such as `src/./a.py` and `src/foo/../a.py` share
one identity and resolved escapes remain rejected. Only full, successful
`read_file` calls establish read-before-edit evidence; `read_file_range`,
`find_files`, `search_text`,
`list_files`, Git tools, `run_command`, TaskState, and previous Runs do not.
M19.1 establishes current-Run prior observation. M19.2 stores an internal
SHA-256 fingerprint of the exact model-visible UTF-8 read result, compares it
with current content before authorization, and revalidates after policy and
approval immediately before execution. `content_changed`, `target_missing`,
and an unexpectedly `target_appeared` intended creation invalidate or reject
the prepared evidence. A later successful read refreshes it; a successful
PureHarness structured mutation updates it without requiring another read.

M19.3 exposes an immutable current-Run snapshot containing observed paths,
unique modified paths in first-success order, an ordered ledger of successful
`created`, `overwritten`, and `patched` mutations, and separate read-required
and stale block counts. Fingerprints and file content are never exposed or
persisted. `run_command` behavior is not parsed or classified, but a later
structured edit detects command-induced content changes through the normal
freshness check. Revalidation narrows the TOCTOU window; it does not provide
filesystem locking, an atomic compare-and-swap, or transaction guarantees.

`run_command`, `git_status`, and `git_diff` send argv, a resolved working
directory, and a bounded timeout through the same injected `ExecutionBackend`.
`run_command` accepts workspace-relative `cwd`, a per-call timeout from one
to 120 seconds, and an optional `purpose` whose exact values are `general`
(default) and `verification`. Purpose is model-declared metadata for a
concrete check, not an independent quality judgment. Its model-facing stdout
and stderr are independently bounded
with deterministic head/tail retention; this does not claim an OS pipe-memory
limit. Git tools retain
fixed local read-only commands without arbitrary Git arguments or remote access;
`git_diff` also disables external diff drivers and text conversion. For
`run_command`, the tool layer wraps `CommandResult` in a frozen internal
`CommandToolObservation` containing structured purpose and exit code; its
string form is byte-for-byte the existing model-facing format. Purpose is not
passed to `ExecutionBackend`. Git tools preserve their existing string results
and non-zero handling. Filesystem tools continue to use direct Python
filesystem APIs; M5A still does not introduce a filesystem backend.

Every built-in object tool schema is explicitly closed with
`additionalProperties: false`. Basic contract errors and unavailable-tool calls
remain recoverable error ToolResults, with deterministic allowed/available-tool
feedback. PureHarness does not rewrite a mistaken tool name into another call.

### Command execution

`ExecutionBackend` is the current narrow process-execution port:

```text
                                      +-> LocalExecutionBackend -> host process
command tool -> ExecutionBackend -----|
                                      +-> DockerExecutionBackend -> container
```

`CommandResult` contains only `exit_code`, `stdout`, and `stderr`. A normal
non-zero exit remains a result. Failure to start a process, invalid local setup,
or timeout raises `ExecutionError`; the backend does not create Agent-domain
`ToolResult` objects or know command purpose or how the Agent observes tool
failures.

`LocalExecutionBackend` uses argv execution without a shell, captures text
stdout/stderr, enforces the supplied timeout, uses the supplied cwd, and forwards
an allowlist of environment settings. It runs with host process privileges and is **not a
sandbox**; it is suitable only for trusted local execution. The coding-tool
factory creates one local backend by default for backward compatibility, while
allowing a different backend to be injected.

`DockerExecutionBackend` is an explicitly selected adapter for practical
container isolation. Its trusted constructor owns the host workspace, image,
resource limits, numeric user/group IDs, and Docker executable; none of these
are model-facing tool arguments. It defaults to `python:3.12-bookworm`, which
matches the project's Python baseline and includes Git for `git_status` and
`git_diff`. `--pull never` prevents implicit image downloads, so the image must
be installed by the operator.

For every call it resolves `cwd`, rejects paths and symlinks escaping the
configured workspace, maps the workspace to writable `/workspace`, maps nested
working directories below that path, and starts a fresh named container with:

- `--rm`, network mode `none`, and no shell wrapping;
- a read-only root filesystem and a writable, bounded `/tmp` tmpfs;
- the host developer's numeric UID/GID, with a non-root fallback when the host
  identity is root;
- all Linux capabilities dropped and `no-new-privileges` enabled;
- default limits of 512 MiB memory, 1 CPU, and 128 PIDs;
- only fixed safe environment values (`HOME`, `TMPDIR`, locale, and Python
  bytecode behavior), never host environment values or secret variables; and
- exactly one host bind mount: the configured writable workspace. The Docker
  socket, host root, devices, and host namespaces are never mounted or enabled.

The Docker CLI is invoked directly with argv. Exit codes 125-127 and recognizable
daemon failures are infrastructure `ExecutionError`s; ordinary application
non-zero exits remain `CommandResult`s. On timeout the named container is
force-removed with an explicit best-effort cleanup call. Docker CLI and daemon
availability are checked only when this optional adapter is used. Unit tests do
not pull images; integration tests require the configured image to exist locally
and otherwise skip clearly.

Filesystem tools remain host-side while command and Git tools use the selected
backend. A Docker command can modify the same writable workspace immediately
visible to host-side tools. `ToolPolicy` authorization happens above both local
and Docker execution and does not inspect or select either backend.

### Background process capability

One-shot execution and background jobs are separate ports:

```text
run_command -----------------------> ExecutionBackend -> CommandResult
start/poll/stop_process -> ProcessManager -> ProcessObservation
```

`LocalProcessManager` owns a Run-scoped set of opaque UUID jobs. Start accepts
argv without a shell and a contained workspace-relative cwd. Poll returns status,
an exit code when available, and independently bounded stdout/stderr produced
since the previous poll. Stop sends graceful termination, waits for a bounded
interval, then force-kills if necessary. At most four jobs may be active.

The shared manager is attached to the three process tools as a run resource.
`ToolRegistry` deduplicates it, `ToolExecutor` exposes generic reset/cleanup, and
`Agent.run()` cleans remaining jobs on completion, failure, and interruption.
The Agent loop does not inspect jobs or implement process workflow. M20 provides
only local persistent processes; when a custom one-shot backend has no explicit
process manager, these tools fail with a capability-unavailable error. There is
no PTY, stdin streaming, interactive terminal, or cross-Run persistence.

Workspace Discipline remains a separate ToolExecutor precondition around
structured file observation and editing. It does not parse mutations performed
by `run_command` or a background process; a later structured edit still detects
changed content through its normal freshness check.

## 3. Design principles

- Keep the kernel small and execution-first: it coordinates components rather
  than absorbing provider, UI, persistence, sandbox, or coding behavior.
- Keep concrete providers and adapters behind narrow boundaries. The kernel must
  not depend directly on DeepSeek, Rich, Docker, JSONL storage, or coding tools.
- Keep concrete plugins independent of one another. They communicate through
  stable core domain types and ports rather than importing concrete peers.
- Preserve `Session` as the source of truth. Derived state and context must be
  reproducible or replaceable without erasing original history.
- Treat context as a per-inference projection, not as the session itself.
- Evolve tool specification, selection, policy, execution, and backend concerns
  separately, in their planned milestones.
- Expose execution through structured events. Renderers and observers consume
  events; they do not drive the Agent loop.
- Isolate auxiliary failures where practical. In particular, preserve current
  listener failure isolation.
- Treat requested actions as untrusted until policy and execution boundaries
  have evaluated them.
- Default sandbox adapters to least privilege: no network or host secrets,
  non-root execution, workspace-scoped files, resource limits, timeouts, and
  explicit environment values.
- Measure changes to context and execution strategies with benchmarks before
  claiming improvement.
- Prefer inspectable, explicit control flow to framework-style indirection.
- Preserve behavior and public APIs unless a milestone deliberately changes
  semantics.

## 4. Conceptual target architecture

**Target:** four conceptual planes clarify ownership without requiring four
packages or a class for every box:

```text
                    Brain plane
 Agent Runtime | Model | Context Compiler | Tool Selector
                         |
             decisions and tool calls
                         v
                    Action plane
 Tool Catalog -> Tool Executor -> Tool Policy
                         |-> ApprovalHandler?
                         `-> Tool -> ExecutionBackend
                         |
                  results and events
                         v
                     State plane
        Session | SessionStore | TaskState | RunRecord
                         |
                 structured events
                         v
                Observability plane
        Event sinks | terminal | logs | metrics
```

- The **Brain plane** decides the next step using a model and a compiled context.
- The **State plane** preserves history and derived working state.
- The **Action plane** controls and performs requested effects.
- The **Observability plane** presents and measures behavior without controlling
  execution.

The current `Agent` spans coordination concerns that will be separated only when
their roadmap milestones require it. It delegates authorization and invocation
to `ToolExecutor` while continuing to own runtime event and result orchestration.

## 5. Plugin boundary

Some concepts are stable domain language rather than plugins. Today these
include `Message`, `ToolCall`, `ToolResult`, `AgentEvent`, `StepTrace`,
`ApprovalRequest`, `ApprovalTrace`, `RunTrace`, `RunRecord`,
`ModelInvocationRecord`, and `ReplayEntry`.
Simple data objects should remain simple.

Capabilities with plausible alternative implementations belong behind narrow
ports. `Model`, `SessionStore`, `ExecutionBackend`, `ToolPolicy`,
`ApprovalHandler`,
`TokenEstimator`, `ToolResultProjector`, `TrajectoryCompactor`, and
`ToolSelector` are protocol-shaped ports. Context compilation strategies,
result projection, trajectory compaction, and tool exposure are replaceable by
constructor injection, and `ToolExecutor` is the small
policy-enforced invocation service. `EventSink` remains a planned port.

Adapters implement those ports: for example, DeepSeek for `Model`, the current
memory and JSONL adapters for `SessionStore`, the current local and Docker
adapters for `ExecutionBackend`, the terminal/automatic approval handlers, or a
terminal renderer for a future `EventSink`.
Concrete adapters must not import or control one another. This avoids
combinations such as a Docker backend coupled to a terminal renderer or a
context compiler coupled to JSONL persistence, and keeps each integration
replaceable and independently testable.

## 6. State, task state, and context

The intended distinction is:

```text
Session   = source-of-truth history of what happened
TaskState = derived working state for the active task
Context   = per-inference projection sent to the model
```

```text
                 Session
              raw source truth
               /          \
              v            v
    TaskStateReducer    Context compiler
              |            |
              v            v
         TaskState     trajectory view
              \            /
               v          v
                model context
```

**Current:** `TaskStateReducer.reduce(raw_items)` deterministically rebuilds a
frozen `TaskState` from the complete raw Session snapshot for every model step.
It records a bounded current request, bounded recent successful and failed
action identities, stable first-seen unique file-read/file-modification paths,
and bounded `recent_errors`. The latter means the most recent failed tool
observations, not logically unresolved errors. Action records retain only tool
name and existing call ID; they do not duplicate arguments or result bodies.

The reducer uses the same shared ToolCall/ToolResult matching rules as context
grouping. Only successful `read_file` calls contribute `files_read`; only
successful `write_file` and `apply_patch` calls contribute `files_modified`.
Paths come from structured `path` arguments and receive lexical POSIX
normalization. Arbitrary `run_command` argv is never parsed to infer filesystem
state. Failed operations remain failed actions/errors but do not claim a
successful read or modification.

TaskState contains no inferred goal, constraints, plan, pending actions,
priority, intent, or reasoning. It uses no LLM, embeddings, filesystem scan,
provider behavior, execution backend, or ToolPolicy decision. Current-request
and error text use deterministic head/middle-omission/tail bounds; completed
actions keep the latest 20, failed actions the latest 10, and recent errors the
latest 5. File tuples remain stable unique collections for the current scale.

The model-facing renderer produces one deterministic system-role message with
the current request, file lists, compact action identities, and recent errors.
The Agent prepends it to the independently compiled trajectory without writing
it to Session. Loading a Session and reducing it again recreates the same state;
there is no TaskState persistence schema or cache.

Current limitations are deliberate: runtime facts are not semantic task
understanding; successful arbitrary commands may change files without appearing
in TaskState; paths are based on trusted structured tool arguments rather than a
workspace rescan; file collections are not yet capped; token estimates remain
provider-neutral approximations. M9 compacts only old complete tool execution,
not natural-language history, and it is an ephemeral context view rather than a
persisted summary. M10 selectors are static/configuration-driven and do not
infer required tools from TaskState. There is no automatic checkpointing,
durable runtime event log, or execution replay.

## 7. Tool definition and execution

**Current:** model exposure and execution are separate flows:

```text
ToolRegistry -> ToolSelector -> selected complete schemas -> Model

Model ToolCall -> exposure validation -> ToolExecutor
                                      -> ToolRegistry lookup -> ToolPolicy
                                        |
                                     ALLOW only
                                        v
                                  Tool.function -> ToolResult

command Tool.function -> ExecutionBackend -> CommandResult
```

The same `Tool` object carries the model-facing definition, capability metadata,
and executable callable. `ToolExecutor` is the only production runtime invoker;
the registry remains the complete discovery and lookup source. The selector
chooses only the model-visible view. The default policy consumes
existing risk metadata without duplicating it. Command-based coding tools
delegate process execution through `ExecutionBackend`; other tools retain their
existing direct callable implementations. The Agent catches execution and policy
exceptions and turns them into error results. `AllToolsSelector` and
`StaticToolSelector` provide benchmark-ready visibility baselines.

**Target:** responsibilities should evolve, milestone by milestone, toward:

```text
ToolSpec -> ToolSelector -> ToolExecutor -> ToolPolicy -> Tool -> ExecutionBackend
```

`ToolSpec` describes an available operation. Selection limits what the model can
see. Policy allows, denies, or requests approval. The implemented selector
still consumes the current combined Tool object; splitting ToolSpec remains
future work. The implemented executor manages authorized invocation, while the
implemented backend port provides the process-execution replacement point.

## 8. Failure isolation

**Current:** listener exceptions are isolated from the Agent and from other
listeners. Tool exceptions become `ToolResult(is_error=True)` observations so a
model can react. Context compilation errors stop before the model request and
emit `context_build_failed` followed by `agent_failed`. This includes an
explicit proactive limit that leaves no positive history capacity or cannot
fit the newest atomic unit. Explicit recoverable
model-output failures may be retried within the same logical request and budget
without changing Session; intermediate failures emit `model_retrying`, while
only the terminal request failure emits `model_failed` and stops the run.
Provider context overflow instead performs at most one smaller deterministic
history rebuild by default; rebuild failure or exhaustion terminates as a
context failure without a terminal `model_failed` event. Provider rejection
alone does not emit `context_build_failed`; that event is reserved for local
context compilation failures, including failed bounded recovery compilation.
Unrecognized model exceptions, exhausted retry budgets, and maximum-step
exhaustion stop the run with explicit trace reasons and failure events. Context,
tool, policy, and backend failures gain no retry behavior in M18.3.

Requested Session persistence has explicit failure behavior through
`SessionStoreError`; unlike non-critical listener failures, store failures are
not swallowed. Local process start/setup/timeout failures become
`ExecutionError`, which follows the existing Agent tool-exception path. Docker
CLI, daemon, container-start, and timeout failures use the same error boundary.
Normal non-zero process exits remain `CommandResult` values. **Target:** event
sinks, metrics, and future backends should likewise have explicit failure
behavior. Policy denial and approval-required decisions already become ordinary
tool-error observations. Where recovery is reasonable,
backend or sandbox failure should become a structured tool failure instead of
destroying the whole run. Durable session lifecycle and runtime lifecycle should
also be separable. Isolation must not hide failures: errors remain observable.

## 9. Security boundary

**Current:** every production Agent tool invocation passes through
`ToolExecutor` and its injected `ToolPolicy` before `Tool.execute()`. This
establishes the invariant that no tool side effect occurs after `DENY`, or after
`REQUIRE_APPROVAL` without an explicit `APPROVE` decision. For command tools,
`ExecutionBackend.execute()` cannot be reached before both applicable gates.

Policy is capability-level, not an argument security analyzer. `RiskLevel`
describes a tool capability class, not the safety of every possible argument.
The default policy allows `EXECUTE` because tests and builds are a core coding
workflow; it does not parse argv, use command blacklists, or prove that an
arbitrary command is safe. A destructive command passed to an allowed
`run_command` tool can still damage the writable workspace.

Selective exposure is not a security boundary. A hidden-tool call is rejected
for model/runtime contract consistency, but authorization of every exposed call
still belongs to ToolPolicy. Selector configuration must not be used as proof
that an operation is safe.

Command-based coding tools use the replaceable `ExecutionBackend` port. The
default `LocalExecutionBackend` invokes a host subprocess, filters the child
environment, and provides no isolation. It is retained for lightweight, trusted
local use. Explicit `DockerExecutionBackend` injection adds the practical
container controls described above without changing Agent or tool semantics.

The local backend is **not a secure sandbox**. The Docker backend materially
reduces exposure, but its writable workspace is intentionally mutable, Docker
shares the host kernel, the Docker daemon remains a privileged host component,
and container/runtime/kernel vulnerabilities remain possible. It must not be
presented as a perfect boundary for hostile multi-tenant workloads.

M15 approval is authorization, not a safety proof: an approved command is not
necessarily sandboxed, reversible, or idempotent. Decisions are one-time and
are not persisted as trust rules. Resume does not reopen an old prompt or retry
an approval-gated call. Approval granted before an interrupted tool still leaves
unknown side-effect state and is never treated as safe to retry. Future
mitigations may include argument-aware policy, staged workspaces, diff/apply
approval, or restricted command profiles. `ToolPolicy` knows nothing about
local versus Docker execution, and `ExecutionBackend` remains responsible only
for where and how a command runs.

## 10. Roadmap

- **M0 — Architecture Baseline:** document current and target boundaries without
  changing runtime behavior.
- **M1 — Observable Runtime / Terminal UI:** consume structured runtime events in
  an inspectable terminal experience.
- **M2 — Tool Architecture v2 and CodingToolSet:** improve tool boundaries while
  keeping coding capabilities outside the kernel.
- **M3 — State Plane / SessionStore separation:** implemented; durable snapshot
  persistence is separate from the in-memory session model.
- **M4 — ExecutionBackend abstraction:** implemented; command-based coding tools
  share a replaceable process-execution boundary.
- **M5A — Docker Sandbox v0.1:** implemented; add explicit, constrained Docker
  command execution while keeping local execution as the default.
- **M5B — ToolPolicy + ToolExecutor:** implemented; add allow, deny, and
  approval-required decisions without changing backend isolation
  responsibilities.
- **M6 — Context Compiler v1:** implemented; select raw semantic units through
  measurable FullHistory, Recent, and TokenBudget strategies.
- **M7 — Structured Tool Output:** implemented; deterministically project
  oversized model-facing ToolResult text without losing raw Session history.
- **M8 — Deterministic TaskState v1:** implemented; rebuild bounded runtime-fact
  state from raw Session and prepend a non-persistent model-facing state view.
- **M9 — Deterministic Trajectory Compaction v1:** implemented; replace complete
  old tool-execution units with smaller structural context while preserving
  recent units, natural-language messages, and durable raw Session history.
- **M10 — Selective Tool Exposure v1:** implemented; choose and measure complete
  model-facing Tool definitions per inference while preserving ToolPolicy as
  the independent authorization boundary.
- **M11 — RunRecord + Observational Replay:** implemented; capture one
  serializable structured record per run and inspect it deterministically
  without replaying models, tools, backends, or side effects. Durable Session
  resume remains a separate lifecycle responsibility implemented in M14.
- **M12 — Deterministic Context Benchmark:** implemented; compare four explicit
  runtime/context configurations over isolated curated fixtures using an
  external argv oracle, M11 RunRecords, JSONL results, and multidimensional
  per-config summaries.
- **M13 — v0.1 Evidence and CLI Release:** implemented; harden trusted
  verifiers, add controlled repeated real-model experiment support and JSONL
  evidence, provide an installed multi-turn CLI, and document/test/package the
  release boundary.
- **M14 — Durable Session Runtime:** implemented; atomically persist interactive
  identity, raw Session history, and associated RunRecords; discover and resume
  sessions without replaying historical execution; formalize interruption.
- **M15 — Human Approval & Action Safety:** implemented; resolve
  approval-required tool calls through a replaceable fail-closed handler, emit
  and persist structured decisions, and provide one-time terminal approval.
- **M16 — Observability & Machine Interface:** implemented; expose occurrence-
  time runtime events as versioned JSONL and provide JSON views of RunRecord
  evidence and durable session summaries without coupling runtime to the CLI.
- **M23 — Interactive CLI Productization:** implemented; integrate optional Rich
  human rendering, deterministic post-run M22 evaluation, read-only interactive
  commands, workspace-scoped continue, and optional terminal input editing.

Future work may address concurrent session writers, session migration or
branching, workspace relocation, and stronger cancellation of synchronous
provider/backend operations. These are not current capabilities.

## 11. Non-goals for v0.1

- Multi-agent orchestration
- A full browser agent or web UI
- Vector-database memory
- A complex autonomous planner
- A large MCP ecosystem
- Distributed workers or a microVM sandbox
- Automatic Git push or pull-request creation
- Many model providers
- Enterprise authentication or role-based access control

These exclusions keep implementation effort focused on a reliable, measurable,
inspectable single-agent runtime.

Future selector benchmarks should compare AllTools, Static, and later smarter
strategies using task success, schema cost, selection mistakes, and
required-tool recall: whether every capability actually required for task
success was exposed. M10 does not implement an oracle or benchmark scorer.
