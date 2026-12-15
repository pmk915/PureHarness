# PureHarness 0.3.0 — Evidence-driven Runtime

- `BenchmarkRunner.run_case` accepts an optional keyword-only `listener` for
  case-local observations. Benchmark v2 shares workspace and advisory
  measurements and usage aggregation across experiments.
- Agent now delegates request assembly, history budgeting and recovery views
  to an internal request module. Existing constructor arguments and defaults
  remain available.
- Stagnation, budget and recovery advisories share one run lifecycle for
  observation, delivery and cleanup. The existing flags, windows, message
  text and event fields are unchanged.
- All advisory modes use only the capacity left after history, completion
  guidance and verification context. Under tight limits this can suppress
  a long-window stagnation hint that previously shortened history. Optional
  summaries also respect the full estimated request limit.
- Coding phase and verification freshness now share command transitions.
  Verification intent is fixed at tool start so changed arguments cannot
  create or erase a check at completion.
- Fresh verification treats a mutating or incompletely observed first check
  as uncertain and invalidates a fresh zero when an opaque effectful tool
  starts. Wrapped built-in commands retain their verification contract.
- A failed tool diagnostic no longer prevents Session from recording the
  completed tool call and result.
- One-shot runs can track bounded workspace changes around commands with
  `--track-workspace-changes`. Python callers can opt in to command-local
  fingerprint reuse. Both features are disabled by default.
- `--verification-context` shows the latest marked check and its freshness
  when space permits. Live JSONL v1 adds workspace observations, the fresh
  verification state and optional verification-context cost.
- `--recovery-advisory` offers up to two phase-specific suggestions after
  repeated reads. It is disabled by default. Live coding snapshots report
  the phase and observed changes during and between commands.
- [Benchmark v2](benchmarks/v2/README.md) adds offline failure analysis,
  migration and workspace fixtures, visibility windows and paired pilots.

# PureHarness 0.2.0

This release adds optional context and verification policies for long-running
coding tasks. Existing runs keep the default completion policy. Python 3.11+
is required.

## What changed

- **Context.** Prioritize recent whole-file reads with `--working-set` and
  a history budget. Use an optional summary model for omitted tool pairs.
  The raw session remains intact.
- **Diagnostics.** Inspect a saved run with `pureharness inspect run.json --repetition`.
  Use `--budget-advisory` to surface remaining capacity after repeated reads.
- **Completion.** `--fresh-verification` can request one reconsideration after
  an edit and reserve a tool-free final answer across retries and context
  recovery. Live events report verification state and later execution.
- **Execution.** One-shot runs support `--docker-commands` for command and Git
  tools. File tools still access the workspace directly.

## Compatibility and limits

- Summary calls share the model-attempt budget, can incur charges and may send
  full tool inputs and outputs to the summary provider.
- Working-set runs may record optional `confirmed_paths` on command results.
  Update strict readers before consuming those sessions or run records.
- A successful check can miss shell edits and external changes. A one-step
  run with fresh verification has no tools. Model errors can still prevent
  an answer.

## 中文摘要

本版新增自适应工作集、可选历史摘要、重复行为分析、预算提醒和修改后复查。
最终回答预留覆盖模型重试与上下文恢复。新增策略默认关闭，原始会话历史保留。
摘要调用可能发送完整工具输入输出并产生费用。工作集可能在命令结果中新增
`confirmed_paths`，严格校验字段的读取程序需要兼容该字段。

[Quick start](https://github.com/pmk915/PureHarness/blob/v0.2.0/README.md) ·
[中文指南](https://github.com/pmk915/PureHarness/blob/v0.2.0/README.zh-CN.md) ·
[Experiments](https://github.com/pmk915/PureHarness/blob/v0.2.0/benchmarks/REAL_MODEL_EXPERIMENT.md) ·
[Full comparison](https://github.com/pmk915/PureHarness/compare/v0.1.0...v0.2.0)
