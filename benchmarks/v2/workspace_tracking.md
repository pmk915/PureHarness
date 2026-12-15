# M32.4 · Command workspace tracking

**Keep `--track-workspace-changes` opt-in.** Consider enabling it on small
workspaces with `--working-set` or `--fresh-verification`. In scripted cases
it removed two unnecessary checks and caught a byte change hidden by text
normalization. The live pilot found no difference in task success. Every
command pays for two scans, and excluded paths can change undetected.

## Scripted effects

The [controls](../../scripts/m324_controls.py) edit the active channel, pass
a marked check, read two files, then run one general command. The probe records
which reads reach the next inference, proposes completion and repeats the check
only on request. It never repairs damage. Each case gets its own fixture copy
and an independent final verifier. Local and Docker runs produced the same
[16 rows](../results/m324-controls.json).

| General command | Recheck without tracking | Recheck with tracking | Final verifier in both arms |
|---|---|---|---|
| Read only | Yes | No | Pass |
| Exit 2 without writing | Yes | No | Pass |
| Overwrite active file | Yes | Yes | Fail |
| Convert LF to CRLF | Yes | Yes | Fail |
| Delete active file | Yes | Yes | Fail |
| Create unrelated file | Yes | Yes | Pass |
| Create file over 4 MiB | Yes | Yes | Pass |
| Write excluded synthetic .env | Yes | No | Pass |

Tracking detected all four in-scope changes and flagged neither unchanged
command. Of three altered active files, only the newline case retained a stale
read in the baseline. Tracking dropped all three stale reads and preserved the
archive read. The oversized file made both its creating command and the next
check incomplete. Marked checks fell from 16 to 13. Only two of the three
skipped checks followed confirmed unchanged commands. The excluded write
illustrates a blind spot. Changes reverted between captures are also invisible.

## Live paired pilot

[Six Docker cases](../results/m324-live.json) used deepseek-v4-flash once per
arm on each of long_horizon, multi_file and large_output, alternating which
arm ran first. Both arms used fresh verification, a 600-token working set
history budget, static tool selection, identity trajectory handling, eight
steps and eight model attempts at most, and a 1,024-token output cap per call.
Tool result projection was short for large_output and deterministic elsewhere.
The benchmark creates a fresh tracker per tracked case. An external Docker
verifier scores the workspace after each run.

| Metric | Baseline | Tracked |
|---|---:|---:|
| Completed runs | 3/3 | 3/3 |
| Verifier passes | 3/3 | 3/3 |
| Model attempts | 22 | 22 |
| Input tokens (including cached) | 40,346 | 39,706 |
| Cached input tokens | 24,576 | 24,448 |
| Output tokens | 2,094 | 1,974 |
| Total tokens per pass | 14,147 | 13,893 |
| Commands / marked checks | 7 / 6 | 6 / 5 |
| Recheck requests delivered | 0 | 0 |

Total usage fell from 42,440 to 41,680 tokens (1.79%). Neither arm received
a recheck request. The tracked long_horizon case repeated a failing check once.
The six tracked commands had no detected changes or incomplete observations
and used 1.942 ms of scan time in total. Each recorded `scans` unit covers
one command's two captures and comparison. With one pair per task and no
live recheck requests, these results cannot establish a token saving or a
reduction in redundant checks.

## Local cost per command

[Warm filesystem timings](../results/m324-timings.json) used Linux x86_64,
CPython 3.12.3, flat temporary directories of zero-filled files and a local
Python no-op through ToolExecutor. Each arm warmed up once before 20 pairs
with alternating order. Wall times are medians in milliseconds. Delta is the
median within-pair difference. Scan time excludes command execution and
observer delivery. The p95 uses nearest rank.

| Files × size | Baseline | Tracked | Delta | Scan p50 | Scan p95 | MiB read per pair of scans | Incomplete commands |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 × 4 KiB | 5.028 | 6.039 | +0.969 | 0.995 | 1.108 | 0.25 | 0/20 |
| 256 × 4 KiB | 5.008 | 12.412 | +7.339 | 7.176 | 7.615 | 2 | 0/20 |
| 1,024 × 4 KiB | 5.080 | 33.568 | +28.785 | 28.536 | 30.457 | 8 | 0/20 |
| 4,096 × 4 KiB | 5.485 | 119.646 | +114.107 | 114.189 | 135.028 | 32 | 0/20 |
| 4,097 × 4 KiB | 5.401 | 7.248 | +1.667 | 1.600 | 1.744 | 0 | 20/20 |
| 32 × 1 MiB | 5.188 | 37.453 | +32.243 | 32.006 | 32.924 | 64 | 0/20 |
| 33 × 1 MiB | 5.248 | 37.807 | +32.829 | 32.529 | 33.718 | 64 | 20/20 |

At 4,097 entries the root exceeded the entry limit, so the scanner skipped
file contents and reported unknown coverage. At 33 MiB it exhausted the
32 MiB budget on each capture. Cold caches, nested trees and other filesystems
may have different costs.

## Reproduce

Run the [driver](../../scripts/m324.py) from the repository root. The controls
use trusted fixture commands. The timing and control modes require no API key.

```bash
.venv/bin/python -m scripts.m324 --controls
.venv/bin/python -m scripts.m324 --controls --docker
.venv/bin/python -m scripts.m324 --timings
```

Only the first command below incurs model charges. It requires Docker,
DEEPSEEK_API_KEY and a new output path. Reporting reads the saved rows offline.

```bash
.venv/bin/python -m scripts.m324 --live benchmarks/results/new-pilot.jsonl
.venv/bin/python -m scripts.m324 --report benchmarks/results/new-pilot.jsonl
```

## M33 fingerprint reuse

The [three timing runs](../results/m33-timings.json) repeat the warm local
protocol above. The original column is a fresh run before changing the
scanner. The optimized column skips ancestor checks on complete scans and
indexing on identical complete captures. The final column also allows up to
32 MiB of raw blocks to survive until the second capture of each command.

| Files × size | Original p50 ms | Optimized p50 ms | With cache p50 ms | MiB of hashing skipped | Incomplete in each run |
|---|---:|---:|---:|---:|---:|
| 32 × 4 KiB | 1.042 | 0.640 | 0.526 | 0.125 | 0/20 |
| 256 × 4 KiB | 7.610 | 4.318 | 3.720 | 1 | 0/20 |
| 1,024 × 4 KiB | 29.493 | 17.298 | 14.838 | 4 | 0/20 |
| 4,096 × 4 KiB | 122.893 | 72.152 | 60.816 | 16 | 0/20 |
| 4,097 × 4 KiB | 1.519 | 1.725 | 1.505 | 0 | 20/20 |
| 32 × 1 MiB | 34.325 | 33.525 | 27.796 | 32 | 0/20 |
| 33 × 1 MiB | 36.647 | 34.236 | 28.063 | 32 | 20/20 |

These are combined scan and comparison times per command. The three
series ran sequentially on unchanged files. This favors reuse and leaves
room for machine load variation. All arms read the same byte counts.
The cache saves hashing at the cost of retaining raw bytes and Python
objects. Leave it disabled by default. The [Python API](../../docs/architecture.md#command-local-fingerprint-reuse-m33)
supports an explicit memory budget. No additional model calls were made.

Reproduce the two current configurations and compare the control outputs
with the [original cases](../results/m324-controls.json).

```bash
.venv/bin/python -m scripts.m324 --timings
.venv/bin/python -m scripts.m324 --timings --cache-mib 32
.venv/bin/python -m scripts.m324 --controls --cache-mib 32
.venv/bin/python -m scripts.m324 --controls --docker --cache-mib 32
```

All 16 rows matched the original cases exactly in both local and Docker
runs with the cache enabled.
