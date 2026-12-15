# M34.4 · Live verification-context pilot

**Keep verification context opt-in.** The two enabled runs passed their
external verifiers. One of the two baseline runs passed. The pilot did
not establish an improvement in success rate, cost or repeated verification.

## Paired observations

The [saved results](../results/m344-live.json) contain four runs with
deepseek-v4-flash and 63 adapter attempts. Each task ran once per arm.
Route migration ran baseline first. The text-to-average repair ran with
the view first. Only the verification-context flag varied within a pair.

| Task | Arm | Attempts | Marked checks | Requests with view | Total tokens | External verifier |
|---|---|---:|---:|---:|---:|---|
| Route migration | Baseline | 26 | 0 | 0 | 56,041 | Fail |
| Route migration | View | 24 | 2 | 16 | 52,642 | Pass |
| Long horizon | View | 5 | 1 | 1 | 8,833 | Pass |
| Long horizon | Baseline | 8 | 2 | 0 | 14,684 | Pass |

All four runs ended with a final answer. The migration baseline used its
entire attempt budget and recorded 13 repeated actions in four spans.
It never issued a marked check. The view can appear only after such a
check, so the two trajectories had already diverged before exposure.
Both migration runs had one tool error and no successful structured edit
in the M31 scorer. That scorer only counts successful write and patch
calls. A command can also change files. The external verifier found the
exact expected files in the enabled run. The saved aggregates cannot
identify which command made a change.

Neither arm triggered a completion recheck or a strict repeated check
under the [M31 definition](README.md#metric-contract). Multiple checks
alone do not establish a repeat. All 17 delivered views carried a fresh
zero. The live cases give no evidence about how models respond to stale
or uncertain checks. The [scripted controls](evidence_retention.md#m343-optional-verification-context)
cover the stale transition.

| Metric | Baseline | View |
|---|---:|---:|
| Verifier passes | 1/2 | 2/2 |
| Completed with failed verifier | 1 | 0 |
| Adapter attempts | 34 | 29 |
| Provider input tokens | 68,559 | 59,219 |
| Of which cached | 35,840 | 32,128 |
| Provider output tokens | 2,166 | 2,256 |
| Total tokens | 70,725 | 61,475 |
| Estimated verification context | 0 | 782 |

The 9,250-token difference spans whole trajectories with different actions
and lengths. The local estimator measured 46 tokens per delivered view.
The provider input count already includes these messages. Do not add
the estimate or cached tokens to the total.

## Architecture and scope

- Both arms used working-set history with a 600-token estimate, deterministic
  tool-result projection, identity trajectory handling, task state and static
  tool selection. Both enabled fresh verification and bounded workspace
  tracking with the raw block cache disabled.
- The request view reads run-local evidence. It can be omitted for capacity.
  It does not change authorization, execute a check, persist messages or
  decide success. Existing history and task-state windows matched across
  the 24 scripted cases. Live trajectories can differ.
- Each case used a separate copied workspace. Command tools used Docker.
  File tools ran on the host. A separate Docker verifier checked the final
  workspace after the run. Neither the model's answer nor a marked zero
  contributes to the verifier verdict.
- The next useful comparison would start from matched post-check states,
  including stale checks, and repeat each condition. Run-level differences
  before a first check should be reported separately.

## Reproduction

The [driver](../../scripts/m344.py) caps steps and physical attempts at
26 for migration and 10 for repair, with 1,024 output tokens per attempt.
The first command calls a paid provider up to 72 times and requires Docker,
DEEPSEEK_API_KEY and a new output path. The second aggregates the file
offline. Only the aggregate and sanitized case metrics are checked in.

```bash
.venv/bin/python -m scripts.m344 --live benchmarks/results/new-m344.jsonl
.venv/bin/python -m scripts.m344 --report benchmarks/results/new-m344.jsonl
```

To verify the checked-in report offline, run
`.venv/bin/python -m pytest tests/test_m344.py`.
